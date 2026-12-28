"""The test of whether being recorded is associated with the target."""

import dataclasses
import logging
import math
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.assurance.admissibility.leakage.kinds import Target
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.settings import EXPECTED_FISHER
from scmle.assurance.admissibility.leakage.settings import MIN_CLASSES
from scmle.assurance.admissibility.leakage.settings import MISSING
from scmle.assurance.admissibility.leakage.skill import Skill
from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Missingness:
    """Result of testing whether a feature's missingness depends on the target.

    Attributes:
        feature: Feature name.
        method: `fisher` or `chi2`.
        p_value: Test p-value.
        association: Strength of association.
        missing: Rows with the feature missing.
        n: Rows.
        suspect: There are at least `minimum` rows, p <= alpha and V is at
            least the association ceiling.
        check: Ledger record.
    """

    feature: str
    method: str
    p_value: float
    association: float
    missing: int
    n: int
    suspect: bool
    check: qualification.Check

    @staticmethod
    def associate(table: numpy.ndarray) -> float:
        """Computes Cramer's V of a contingency table (no bias correction).

        Args:
            table: Counts, rows by columns.

        Returns:
            V in [0, 1]; 0 when the table is empty or has a single row or
            column.
        """
        total = float(table.sum())
        smaller = min(table.shape) - 1
        if total == 0.0 or smaller <= 0:
            return 0.0
        statistic = float(stats.chi2_contingency(table, correction=False)[0])  # pyright: ignore[reportArgumentType]  # scipy.stats result types are untyped tuples
        return math.sqrt(statistic / (total * smaller))

    @classmethod
    def test(
        cls,
        feature: pandas.Series,
        target: pandas.Series,
        task: str,
        cfg: Config,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        subset: qualification.Subset = qualification.Subset.EXPLORATION,
    ) -> Self | None:
        """Tests whether recording a value depends on the outcome.

        Args:
            feature: The feature.
            target: The outcome.
            task: `classification` or `regression` (a regression target is
                binned to quartiles).
            cfg: Settings.
            gate: Whether the detector has a current certificate.
            subset: Set the rows belong to.

        Returns:
            The test, or None when the feature is never or always missing,
            or the target has a single level (after binning). Fisher's exact
            test is used for a 2x2 table with an expected count below 5,
            otherwise the chi-square without continuity correction.

        Raises:
            ValueError: If `feature` and `target` differ in length.
        """
        if len(feature) != len(target):
            logger.debug("refused a feature and target of unequal length")
            raise errors.InputError(
                "feature and target must have the same length"
            )
        missing = feature.isna().to_numpy()
        if missing.all() or not missing.any():
            return None
        classes = Target.named(task).bucket(target)
        table = pandas.crosstab(missing, classes).to_numpy()
        if table.shape[1] < MIN_CLASSES:
            return None
        if table.shape == (2, 2) and (
            stats.contingency.expected_freq(table).min() < EXPECTED_FISHER
        ):
            method = "fisher"
            p_value = float(stats.fisher_exact(table).pvalue)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        else:
            method = "chi2"
            p_value = float(stats.chi2_contingency(table, correction=False)[1])  # pyright: ignore[reportArgumentType]  # scipy.stats result types are untyped tuples
        v = cls.associate(table)
        powered = len(feature) >= cfg.minimum
        suspect = powered and p_value <= cfg.alpha and v >= cfg.ceiling
        path = f"{MISSING}.{feature.name}"
        check = qualification.Check(
            identifier=path,
            null=(
                "whether the value is recorded is independent of the outcome"
            ),
            statistic=v,
            p_value=p_value,
            interval=None,
            effect=v,
            n=len(feature),
            decision=Skill.decide(suspect, not powered, gate),
            subset=subset,
            seeds=randomness.Stream(
                seed=cfg.seed, component=path, index=0
            ).path(),
            tier=qualification.Tier.UNVERIFIED,
        )
        return cls(
            feature=str(feature.name),
            method=method,
            p_value=p_value,
            association=v,
            missing=int(missing.sum()),
            n=len(feature),
            suspect=suspect,
            check=check,
        )
