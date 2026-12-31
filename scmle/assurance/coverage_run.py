"""The coverage report of a run, measured on rows no interval was fit on.

A run that stores intervals or sets also says how often they held. After the
final test rows are released for the evaluation, every interval method the
bundle has (`residual`, `cv_plus` and `quantile` for regression, pooled and
class-conditional sets for classification) is applied to those rows at each
requested level, and `coverage.Coverage.report` turns the hits into the exact
interval, the tier and, for sets, the coverage within each true class. The
rows are read once, by the evaluation that already opened them; this module
asks for nothing more of custody.

The claim is fixed first. `Served.claim` states, before the rows are
released, the levels, the methods, the tolerance and the rule; its hash
(its `signing.Signer.digest`) is registered by the run (the
custody log of a charter run, the event log always) and the report carries it,
so a report for a different claim is detectable (`claims verify`).

The tier is `confirmed` only when the Clopper-Pearson lower limit reaches the
nominal level less the tolerance. A shortfall is reported as `unverified`,
and nothing here tunes a level or an interval after seeing the rows.
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance import coverage_slices
from scmle.contracts import errors
from scmle.evaluation import coverage

logger = logging.getLogger(__name__)

CLAIM_FILE = "coverage_claim.json"
REPORT_FILE = "coverage_report.json"
REGISTRATION_EVENT = "coverage_claim_registered"


class Served(abc.ABC):
    """What a bundle serves for one family of tasks: intervals or sets.

    Each family is a subclass, registered under each of its task values
    through `__init_subclass__`.

    Attributes:
        registry: The family of each task value.
        kind: The conformal calibrator kind of the family.
        tasks: The task values the family serves.
        methods: The interval or set methods the claim names.
        primary: The one served method the registered claim on `C` tests.
    """

    registry: ClassVar[dict[str, type["Served"]]] = {}
    kind: ClassVar[str]
    tasks: ClassVar[tuple[str, ...]]
    methods: ClassVar[tuple[str, ...]]
    primary: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the family under each task value it serves.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.tasks:
            Served.registry[task] = cls

    @classmethod
    def find(cls, task: str) -> "Served | None":
        """The family serving a task, or None.

        Args:
            task: The task type value.

        Returns:
            The family, or None for a task that stores no interval or set.
        """
        found = cls.registry.get(task)
        return None if found is None else found()

    @classmethod
    def calibrated(cls, bundle: Any) -> "Served":
        """The family of a bundle, by the kind of its conformal calibration.

        Args:
            bundle: The frozen bundle; a bundle without conformal calibration
                is taken as regression (it can hold only quantile models).

        Returns:
            The family whose calibrator kind matches.

        Raises:
            ArtifactError: If no family has the calibrator's kind.
        """
        kind = (
            bundle.conformal.kind
            if bundle.conformal is not None
            else Intervals.kind
        )
        for member in cls.registry.values():
            if member.kind == kind:
                return member()
        logger.error("no coverage family for calibrator kind %s", kind)
        raise errors.ArtifactError(
            f"no coverage family for calibrator kind {kind!r}"
        )

    @classmethod
    def serving(cls, method: str) -> "Served":
        """The family whose primary method is `method`.

        Args:
            method: A primary method (`residual` or `pooled`).

        Returns:
            The family.

        Raises:
            InputError: If no family has that primary method.
        """
        for member in cls.registry.values():
            if member.primary == method:
                return member()
        logger.debug("refused unknown primary coverage method %s", method)
        raise errors.InputError(f"unknown primary coverage method {method!r}")

    def claim(
        self,
        task: str,
        *,
        levels: Sequence[float],
        tolerance: float,
        split: str,
        charter: str | None,
        columns: Sequence[str] = (),
    ) -> dict[str, Any]:
        """The coverage claim, fixed before the final rows are read.

        `columns` are the charter's declared slice columns; they are part
        of the hashed document, so the slices read are the slices declared.

        Args:
            task: The task type value.
            levels: Coverage levels to be measured.
            tolerance: Slack below each level that still counts as met.
            split: Fingerprint of the data split.
            charter: Hash of the charter, or None without one.
            columns: Declared slice columns.

        Returns:
            The document.
        """
        return {
            "schema_version": 1,
            "task": task,
            "levels": [float(v) for v in levels],
            "methods": list(self.methods),
            "tolerance": float(tolerance),
            "rule": "for each method the bundle holds and each level, the "
            "exact Clopper-Pearson lower limit of the coverage on the final "
            "test rows reaches the level less the tolerance; a shortfall is "
            "reported unverified and nothing is retuned",
            "rows_read": "once, by the final evaluation",
            "split_fingerprint": split,
            "charter_hash": charter,
            **({"slice_columns": list(columns)} if columns else {}),
        }

    @abc.abstractmethod
    def held(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        level: float,
    ) -> numpy.ndarray:
        """Whether the primary interval or set holds, per released row.

        Args:
            bundle: The frozen bundle that serves intervals and sets.
            features: Features of the released rows.
            target: True values (regression) or labels (classification).
            level: The coverage level of the primary method.

        Returns:
            A boolean array: True where the value lies in the interval, or
            the label is in the prediction set.
        """

    @abc.abstractmethod
    def measure(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        levels: Sequence[float],
        slices: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Coverage reports of each method the bundle holds.

        Args:
            bundle: The frozen bundle that serves intervals or sets.
            features: Features of the released rows.
            target: True values or labels of those rows.
            levels: Coverage levels to measure.
            slices: Slice labels by declared column, or None.

        Returns:
            By method and level, a `coverage.Coverage.report`.
        """

    @classmethod
    def report(
        cls,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        levels: Sequence[float],
        digest: str | None = None,
        slices: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """The `coverage_report.json` body, or None without intervals or sets.

        `digest` is the hash of the claim registered before the rows were
        read; the report repeats it. `slices` maps each declared slice column
        to the slice label of every row (or None when it cannot be sliced);
        each level then also gets `coverage_slices.Gate.declare`,
        descriptive only.

        Args:
            bundle: The frozen bundle, calibration included.
            features: Features of the released rows.
            target: True values or labels of those rows.
            levels: Coverage levels to measure.
            digest: Hash of the registered claim, repeated in the report.
            slices: Slice labels by declared column, or None.

        Returns:
            The kind, claim hash, row count, a note and the coverage reports
            by method; None when the bundle has neither conformal calibration
            nor quantile models.
        """
        if bundle.conformal is None and bundle.quantile is None:
            logger.debug("no coverage report: the bundle serves no intervals")
            return None
        served = cls.calibrated(bundle)
        body = served.measure(bundle, features, target, levels, slices)
        logger.info(
            "coverage measured for %d methods on the final test rows",
            len(body),
        )
        return {
            "kind": served.kind,
            "claim_sha256": digest,
            "rows": len(features),
            "rows_read": "once, by the final evaluation",
            "note": (
                "coverage measured on the final test rows; the tier is "
                "'confirmed' only when the exact lower limit reaches the "
                "nominal level less the tolerance"
            ),
            "methods": body,
        }


class Intervals(Served):
    """Regression: `residual`, `cv_plus` and `quantile` intervals."""

    kind = "regression"
    tasks = ("regression",)
    methods = ("residual", "cv_plus", "quantile")
    primary = "residual"

    def held(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        level: float,
    ) -> numpy.ndarray:
        """Whether the `residual` interval holds, per released row.

        Args:
            bundle: The frozen bundle that serves intervals.
            features: Features of the released rows.
            target: True values of those rows.
            level: The coverage level.

        Returns:
            A boolean array: True where the value lies in the interval.
        """
        band = bundle.interval(features, coverage=level, method=self.primary)
        values = numpy.asarray(target, dtype=float)
        return numpy.asarray(
            (values >= band["lower"].to_numpy())
            & (values <= band["upper"].to_numpy())
        )

    def measure(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        levels: Sequence[float],
        slices: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Coverage reports of each interval method the bundle holds.

        Args:
            bundle: The frozen bundle that serves intervals.
            features: Features of the released rows.
            target: True values of those rows.
            levels: Coverage levels to measure.
            slices: Slice labels by declared column, or None.

        Returns:
            By method and level, a `coverage.Coverage.report`. For each method
            the levels are tried in order and the first level the bundle
            cannot serve (`ArtifactError`) ends that method, so it and the
            later levels are omitted; a method with no served level is
            omitted. The slice flags of `residual` and `quantile` test against
            the beta-binomial of their shared quantile of out-of-fold scores
            (approximate, as the scores come from fold models and the interval
            from the refit model); `cv_plus` has no shared quantile, so its
            flags use the binomial.
        """
        values = numpy.asarray(target, dtype=float)
        gate = coverage_slices.Gate.read() if slices else None
        reports: dict[str, Any] = {}
        shared = {
            "residual": None
            if bundle.conformal is None
            else len(bundle.conformal.scores),
            "quantile": None
            if bundle.quantile is None
            else len(bundle.quantile.band.scores),
        }
        for method in self.methods:
            found: dict[str, Any] = {}
            for level in levels:
                try:
                    band = bundle.interval(
                        features, coverage=level, method=method
                    )
                except errors.ArtifactError as error:
                    logger.info(
                        "coverage of %s stops at level %g: %s",
                        method,
                        level,
                        error,
                    )
                    break
                inside = (values >= band["lower"].to_numpy()) & (
                    values <= band["upper"].to_numpy()
                )
                widths = (band["upper"] - band["lower"]).to_numpy()
                found[f"{level:g}"] = coverage.Coverage(
                    covered=inside, nominal=level
                ).report(widths=widths)
                if gate is not None and slices is not None:
                    found[f"{level:g}"]["declared_slices"] = gate.declare(
                        inside, widths, slices, level, shared.get(method)
                    )
            if found:
                reports[method] = found
        return reports


class Sets(Served):
    """Classification: pooled and class-conditional prediction sets."""

    kind = "classification"
    tasks = ("binary_classification", "multiclass_classification")
    methods = ("pooled", "class_conditional")
    primary = "pooled"
    modes: ClassVar[tuple[str | None, ...]] = (None, "class")

    def held(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        level: float,
    ) -> numpy.ndarray:
        """Whether the label is in its pooled prediction set, per row.

        Args:
            bundle: The frozen bundle that serves prediction sets.
            features: Features of the released rows.
            target: True labels of those rows.
            level: The coverage level.

        Returns:
            A boolean array: True where the label is in the pooled set.
        """
        sets = bundle.sets(features, level, conditional=None)
        return numpy.array(
            [
                label in found
                for label, found in zip(list(target), sets, strict=True)
            ]
        )

    def measure(
        self,
        bundle: Any,
        features: pandas.DataFrame,
        target: Any,
        levels: Sequence[float],
        slices: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Coverage reports of pooled and class-conditional prediction sets.

        Args:
            bundle: The frozen bundle that serves prediction sets.
            features: Features of the released rows.
            target: True labels of those rows.
            levels: Coverage levels to measure.
            slices: Slice labels by declared column, or None.

        Returns:
            By `pooled` or `class_conditional` and level, a
            `coverage.Coverage.report` with the coverage within each class.
            The slice flags of pooled sets test against the beta-binomial of
            their shared quantile; class-conditional sets have one quantile
            per class, which no single beta-binomial describes, so their
            flags use the binomial.
        """
        truth = list(target)
        gate = coverage_slices.Gate.read() if slices else None
        reports: dict[str, Any] = {}
        pooled = len(bundle.conformal.scores)
        for method, mode in zip(self.methods, self.modes, strict=True):
            found: dict[str, Any] = {}
            for level in levels:
                sets = bundle.sets(features, level, conditional=mode)
                inside = numpy.array(
                    [
                        label in member
                        for label, member in zip(truth, sets, strict=True)
                    ]
                )
                sizes = numpy.array(
                    [len(member) for member in sets], dtype=float
                )
                found[f"{level:g}"] = coverage.Coverage(
                    covered=inside, nominal=level
                ).report(widths=sizes, classes=[str(t) for t in truth])
                if gate is not None and slices is not None:
                    found[f"{level:g}"]["declared_slices"] = gate.declare(
                        inside,
                        sizes,
                        slices,
                        level,
                        pooled if mode is None else None,
                    )
            reports[method] = found
        return reports
