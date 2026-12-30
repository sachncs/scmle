"""Runs the detectors in order and reports what each may gate.

Order: sentinels, duplicates, missingness, labels, outliers. Sentinels run
first and their codes are recoded to missing before any later detector sees
the table, because a code such as 999 hides in every other statistic.

Every later detector is a `Step` subclass registered under its detector id.
Every detector's status is `gating` only if the certificate store holds a
current, passing certificate for the defect type; otherwise it is
`descriptive` and its decisions are limited to warnings.
"""

import abc
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import labels
from scmle.assurance.detectors import missingness
from scmle.assurance.detectors import outliers
from scmle.assurance.detectors import registry
from scmle.assurance.detectors import sentinels
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Declined(errors.ScmleError):
    """A detector did not run on the table; the message is the reason."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """What the caller supplies to the detectors besides the table.

    Attributes:
        target: Label column, if any; label noise needs a categorical one.
        seed: Run seed.
        provenance: Field provenance for outlier triage, or None.
    """

    target: str | None = None
    seed: int = 0
    provenance: Mapping[str, outliers.Pedigree] | None = None


class Step(abc.ABC):
    """A detector run after the sentinel recode, registered under its id.

    Attributes:
        key: Detector id the step is registered under, a key of
            `registry.SPECS`.
        members: Every registered step class, by detector id.
    """

    key: ClassVar[str] = ""
    members: ClassVar[dict[str, type["Step"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass under its detector id.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Step.members[cls.key] = cls

    @abc.abstractmethod
    def examine(self, frame: pandas.DataFrame, request: Request) -> Any:
        """Runs the detector.

        Args:
            frame: Exploration rows with sentinel codes recoded to missing.
            request: Target, seed and provenance.

        Returns:
            The detector's result object.

        Raises:
            Declined: If the detector cannot run on the table.
        """


class Duplication(Step):
    """Exact, near and text-near duplicate rows."""

    key = "f5-duplicates"

    def examine(
        self, frame: pandas.DataFrame, request: Request
    ) -> duplicates.Duplicates:
        """Counts the duplicates and label conflicts.

        Args:
            frame: Exploration rows.
            request: Its target is checked for conflicts.

        Returns:
            The duplicate report.
        """
        return duplicates.Detector().assess(frame, target=request.target)


class Gaps(Step):
    """The missingness mechanism."""

    key = "f5-missingness"

    def examine(
        self, frame: pandas.DataFrame, request: Request
    ) -> missingness.Missingness:
        """Collects the evidence about the missingness mechanism.

        Args:
            frame: Exploration rows.
            request: Its seed drives the permutations.

        Returns:
            The missingness report.
        """
        return missingness.Missingness.investigate(frame, request.seed)


class Flips(Step):
    """Label noise, declined with a reason rather than raised."""

    key = "f5-label-noise"

    def examine(
        self, frame: pandas.DataFrame, request: Request
    ) -> labels.Noise:
        """Runs both label-noise detectors on the numeric features.

        Args:
            frame: Exploration rows.
            request: Its target names the label column.

        Returns:
            The label-noise report.

        Raises:
            Declined: With no target column, no numeric features, or the
                detector's own refusal.
        """
        target = request.target
        if target is None or target not in frame.columns:
            raise Declined("no target column")
        numeric = frame.drop(columns=[target]).select_dtypes("number")
        if numeric.shape[1] == 0:
            raise Declined("no numeric features")
        try:
            return labels.Detector(seed=request.seed).detect(
                numeric.fillna(numeric.median()), frame[target]
            )
        except ValueError as error:
            raise Declined(str(error)) from error


class Triaging(Step):
    """Outlier triage by provenance."""

    key = "f5-outlier-triage"

    def examine(
        self, frame: pandas.DataFrame, request: Request
    ) -> outliers.Triage:
        """Classes every row by the supplied provenance.

        Args:
            frame: Exploration rows.
            request: Its provenance classes the rows.

        Returns:
            The triage.
        """
        return outliers.Provenance(fields=request.provenance).triage(frame)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Findings:
    """What the detectors found and how far each may be trusted.

    Attributes:
        order: Detector ids in the order they ran or were skipped.
        results: Detector id -> result object; a detector that did not run is
            absent.
        status: Detector id -> defect type -> gating status.
        log: Sentinel recodes applied before later detectors.
        skipped: Detector id -> reason it did not run.
    """

    order: tuple[str, ...]
    results: Mapping[str, Any]
    status: Mapping[str, Mapping[str, certificates.Authority]]
    log: tuple[sentinels.Recoding, ...]
    skipped: Mapping[str, str]

    @classmethod
    def run(
        cls,
        frame: pandas.DataFrame,
        target: str | None = None,
        store: certificates.Store | None = None,
        seed: int = 0,
        provenance: Mapping[str, outliers.Pedigree] | None = None,
    ) -> Self:
        """Runs all detectors on exploration rows.

        Args:
            frame: Exploration set `X` only.
            target: Label column, if any; label noise needs a categorical
                one.
            store: Certificates on file, or None (everything descriptive).
            seed: Run seed.
            provenance: Field provenance for outlier triage.

        Returns:
            The results in execution order with gating status per defect
            type.
        """
        request = Request(target=target, seed=seed, provenance=provenance)
        report = sentinels.Sentinels.hunt(frame)
        results: dict[str, Any] = {"f5-sentinel": report}
        skipped: dict[str, str] = {}
        order = ["f5-sentinel"]
        working, recoded = report.nullify(frame)
        for detector in registry.EXECUTION_ORDER[1:]:
            order.append(detector)
            try:
                results[detector] = Step.members[detector]().examine(
                    working, request
                )
            except Declined as reason:
                # handled: recorded in the skipped map with its reason
                logger.info("detector %s declined: %s", detector, reason)
                skipped[detector] = str(reason)
        status = {
            key: spec.authority(store) for key, spec in registry.SPECS.items()
        }
        return cls(
            order=tuple(order),
            results=results,
            status=status,
            log=tuple(recoded),
            skipped=skipped,
        )
