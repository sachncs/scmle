"""The exploration phase: one registered hypothesis per feature.

For every usable feature the exploration plan registers a bivariate
hypothesis (feature against target) *before* any statistic is computed, then
the ledger tests them in registration order under the online rule. The plan is
a function of the feature names and the target kind only, never of any
result.

Nothing here imports custody or reads the confirmation set: the functions take
exploration data as arguments and cannot reach anything else (an import-graph
test enforces it for the whole package).
"""

from collections.abc import Sequence
import dataclasses
import functools
import logging
from typing import Any

import numpy
import pandas

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

NUMERIC = "numeric"
BINARY = "binary"
MULTICLASS = "multiclass"
FAMILY = "bivariate"
BINARY_CLASSES = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """An exploration target and how its task treats it.

    Attributes:
        values: The target.
        classification: Whether the task is classification.
    """

    values: pandas.Series
    classification: bool

    def classify(self) -> str:
        """Decides how the target is treated.

        Returns:
            `numeric` for regression, otherwise `binary` when the target has
            at most two distinct non-missing values and `multiclass` when it
            has more.
        """
        if not self.classification:
            return NUMERIC
        distinct = self.values.nunique(dropna=True)
        return BINARY if distinct <= BINARY_CLASSES else MULTICLASS

    def labels(self) -> tuple[Any, ...] | None:
        """The classes in coding order: distinct labels sorted as text.

        Returns:
            The sorted distinct non-missing labels for classification, None
            for regression.
        """
        if not self.classification:
            return None
        return tuple(sorted(self.values.dropna().unique(), key=str))

    def vectorize(self, classes: Sequence[Any] | None = None) -> pandas.Series:
        """Encodes the target as floats: class codes for classification.

        Codes follow the sorted order of the classes, compared as text (or
        `classes` when given, so the confirmation set is coded exactly as
        exploration was), so they do not depend on the order in which rows
        appear. Missing labels stay missing.

        Args:
            classes: Fixed class order for the codes, or None to use the
                sorted distinct labels of the target.

        Returns:
            A float series with the index of the target: the class code of
            each label for classification (NaN where the label is missing or
            not in `classes`), or the values themselves for regression.

        Raises:
            InputError: If a regression target is not numeric.
        """
        target = self.values
        if self.classification:
            known = self.labels() if classes is None else classes
            if known is None:
                logger.error("a classification target gave no labels")
                raise errors.ScmleError("a classification target has labels")
            order = list(known)
            codes = {label: float(i) for i, label in enumerate(order)}
            return target.map(codes).astype(float)
        if not pandas.api.types.is_numeric_dtype(target):
            logger.debug("refused a regression target that is not numeric")
            raise errors.InputError("a regression target must be numeric")
        return target.astype(float)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """Hypotheses to register, and the features that were left out.

    Attributes:
        specs: One specification per usable feature, in column order.
        skipped: (column, reason) for each feature not tested.
        task: `numeric`, `binary` or `multiclass`.
    """

    specs: tuple[scmle.assurance.ledger.ledger.Test, ...]
    skipped: tuple[tuple[str, str], ...]
    task: str

    @classmethod
    def hypothesize(
        cls,
        features: pandas.DataFrame,
        kind: str,
        exclude: tuple[str, ...] = (),
    ) -> "Plan":
        """Chooses the hypotheses from the feature columns and the target kind.

        Args:
            features: Exploration features.
            kind: `numeric`, `binary` or `multiclass`.
            exclude: Columns that are structure, not candidates (group,
                time).

        Returns:
            The plan, with a Kruskal-Wallis hypothesis per usable feature for
            a `multiclass` target and a Spearman one otherwise. Excluded,
            non-numeric, all-missing and constant features are listed in
            `skipped` and are not tested.
        """
        statistic = "kruskal" if kind == MULTICLASS else "spearman"
        specs = []
        skipped = []
        for name in features.columns:
            if name in exclude:
                skipped.append((str(name), "structure column, not a candidate"))
                continue
            column = features[name]
            if not pandas.api.types.is_numeric_dtype(column):
                skipped.append((str(name), "not numeric: descriptive only"))
                continue
            values = column.to_numpy(dtype=float)
            finite = values[numpy.isfinite(values)]
            if len(finite) == 0 or float(numpy.ptp(finite)) == 0.0:
                skipped.append((str(name), "constant or entirely missing"))
                continue
            specs.append(
                scmle.assurance.ledger.ledger.Test.create(
                    name=f"{name}~target",
                    family=FAMILY,
                    statistic=statistic,
                    null=(
                        f"{name} is not monotonically associated with the "
                        "target"
                        if statistic == "spearman"
                        else f"{name} has the same distribution in every class"
                    ),
                    column=str(name),
                )
            )
        logger.info(
            "planned %d hypotheses, skipped %d features",
            len(specs),
            len(skipped),
        )
        return cls(specs=tuple(specs), skipped=tuple(skipped), task=kind)

    def explore(
        self,
        ledger: scmle.assurance.ledger.ledger.Ledger,
        features: pandas.DataFrame,
        codes: pandas.Series,
    ) -> tuple[scmle.assurance.ledger.ledger.Outcome, ...]:
        """Registers every planned hypothesis, then tests them in order.

        Args:
            ledger: The run's ledger.
            features: Exploration features.
            codes: Encoded exploration target.

        Returns:
            The recorded results, in registration order.
        """
        handles = [ledger.register(spec) for spec in self.specs]
        return tuple(ledger.test(handle, features, codes) for handle in handles)

    def tally(
        self,
        config: online_fdr.Settings,
        features: pandas.DataFrame,
        codes: pandas.Series,
    ) -> int:
        """Counts the rejections of the whole exploration on the given data.

        It applies the same statistics and the same online rule as
        `explore`, without writing a ledger; the negative controls call it
        once per re-run.

        Args:
            config: Configuration of the online rule to build.
            features: Exploration features.
            codes: Encoded exploration target.

        Returns:
            The number of hypotheses the online rule rejects, counting those
            online e-BH rejects after they arrived (the final rejection set).
            A hypothesis arriving when the rule's level is zero is given
            ``p = 1``.
        """
        rule = config.build()
        state = online_fdr.State()
        target = codes.to_numpy(dtype=float)
        for spec in self.specs:
            if rule.level(state) == 0:
                p = 1.0
            else:
                column = features[spec.column].to_numpy(dtype=float)
                p = (
                    bivariate.Statistic.named(spec.statistic)
                    .calculate(column, target, spec.direction)
                    .p
                )
            state = rule.step(state, online_fdr.Evidence(p=p)).state
        return len(state.rejections)

    def survey(
        self,
        ledger: scmle.assurance.ledger.ledger.Ledger,
        charter: Any,
        diagnostics: Sequence[tuple[str, qualification.Check]],
        features: pandas.DataFrame,
        codes: pandas.Series,
        strata: numpy.ndarray | None,
        data: str,
    ) -> controls.Control:
        """Runs the exploration and its negative control in an open ledger.

        Before anything is tested the ledger records that every candidate of
        the run has seen `X` (``exposure``), so no promotion evidence can
        come from these rows.

        Args:
            ledger: The run's open ledger; it receives the diagnostics (only
                when it holds none yet), the results and the control.
            charter: The governing `Charter` (permutations and seed).
            diagnostics: (source, check) pairs from detectors run on `X`.
            features: Exploration features.
            codes: The target, coded as numbers.
            strata: Permutation labels for the permuted-target control.
            data: Fingerprint of the exploration rows.

        Returns:
            The negative control.

        Raises:
            LedgerError: If the ledger has no online rule.
        """
        if ledger.confirmation is None:
            ledger.expose("X", (data,))
        if diagnostics and not ledger.diagnostics:
            for source, found in diagnostics:
                ledger.inspect(found, source)
        config = ledger.config
        if config is None:  # pragma: no cover - open() always sets it
            raise scmle.assurance.ledger.ledger.LedgerError(
                "ledger has no rule"
            )
        results = self.explore(ledger, features, codes)
        # Read the decisions back from the ledger: online e-BH may reject a
        # hypothesis after the result returned for it.
        observed = sum(
            1 for r in results if ledger.results[r.hypothesis].rejected
        )
        control = controls.Control.placebo(
            functools.partial(self.tally, config),
            features,
            codes,
            observed=observed,
            b=charter.budget.permutations,
            seed=charter.seed,
            strata=strata,
        )
        ledger.negatives(control.encode())
        return control
