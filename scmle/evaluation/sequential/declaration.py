"""The declared estimand and the bounded estimation policy."""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

PROPENSITY_CLIP_CEILING = 0.5


MIN_PERIODS = 2


REGIME_COUNT = 2


COVARIANCE_DIMENSION = 2


SHA256_HEX_LENGTH = 64


MATRIX_NDIM = 2


# The number of cross-fitting folds (`Config.partition`). Each nuisance
# model is fitted on a share (K - 1) / K of the subjects, so its variance is
# K / (K - 1) times the full-sample fit's: 1.25 at K = 5, and the
# estimator's error from it is a product of two such errors, second order.
# Chernozhukov et al. (2018, section 3) report that 4 or 5 folds already
# give the full-sample behaviour, while more folds only add fits; 5 is also
# the largest K that keeps a training set of 4/5 of the smallest panel
# `Config` admits (30 subjects) above the 20 subjects a two-period history
# model needs.
FOLDS = 5


# Propensity trimming rules `Config.trimming` accepts: none (the default;
# the positivity check refuses a period whose fitted propensities leave the
# declared support) or the Crump et al. (2009) optimal rule
# (`estimator.Crump`).
TRIMMING = ("none", "crump")


REQUIRED_ASSUMPTIONS = frozenset(
    {
        "consistency",
        "positivity",
        "sequential_exchangeability",
        "no_unmeasured_time_varying_confounding",
        "time_varying_covariates_are_pre_treatment",
        "complete_follow_up",
    }
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimand:
    """Declaration of a sustained binary-treatment causal contrast.

    Attributes:
        name: Non-empty label of the estimand.
        subject: Column identifying each subject.
        time: Column giving the period of each row.
        treatment: Binary (0/1) treatment column.
        outcome: Outcome column; the value at the last period is analysed.
        baseline_covariates: Columns that must be constant within a subject.
        time_varying_covariates: Columns measured before treatment in each
            period; they enter the denominator propensity model.
        population: Non-empty description of the target population.
        assumptions: Declared identification assumptions; must include every
            member of `REQUIRED_ASSUMPTIONS`.
        target_treatment: Treatment value (0 or 1) held in every period by
            the target regime.
        comparator_treatment: Treatment value (0 or 1) held in every period
            by the comparator regime; differs from `target_treatment`.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "covariates": {
                "baseline_covariates": "baseline",
                "time_varying_covariates": "varying",
            },
            "regimes": {
                "target_treatment": "target",
                "comparator_treatment": "comparator",
            },
        }
    )

    name: str
    subject: str
    time: str
    treatment: str
    outcome: str
    baseline_covariates: tuple[str, ...]
    time_varying_covariates: tuple[str, ...]
    population: str
    assumptions: tuple[str, ...]
    target_treatment: int = 1
    comparator_treatment: int = 0

    def __post_init__(self) -> None:
        """Validates the declared columns, regimes, and assumptions.

        Raises:
            ValueError: If the name or population is empty, any column name
                is empty or not a string, column names repeat, no
                assumptions are given, a required assumption is missing, a
                treatment value is not 0 or 1, or the target and comparator
                treatments are equal.
        """
        name: object = self.name  # may be a non-string at runtime
        if not isinstance(name, str) or not name.strip():
            raise errors.InputError("estimand name must not be empty")
        names: tuple[object, ...] = (
            self.subject,
            self.time,
            self.treatment,
            self.outcome,
            *self.baseline_covariates,
            *self.time_varying_covariates,
        )
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise errors.InputError(
                "estimand column names must be non-empty strings"
            )
        if len(set(names)) != len(names):
            raise errors.InputError("estimand columns must be unique")
        population: object = self.population  # may be a non-string at runtime
        if not isinstance(population, str) or not population.strip():
            raise errors.InputError("estimand population must not be empty")
        if not self.assumptions:
            raise errors.InputError("estimand needs explicit assumptions")
        missing = REQUIRED_ASSUMPTIONS.difference(self.assumptions)
        if missing:
            raise errors.InputError(
                "estimand is missing required assumptions: "
                + ", ".join(sorted(missing))
            )
        if self.target_treatment not in (0, 1):
            raise errors.InputError("target_treatment must be 0 or 1")
        if self.comparator_treatment not in (0, 1):
            raise errors.InputError("comparator_treatment must be 0 or 1")
        if self.target_treatment == self.comparator_treatment:
            raise errors.InputError(
                "target and comparator treatments must differ"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible estimand metadata.

        Returns:
            The estimand fields keyed by field name.
        """
        return self.spelling.write(dataclasses.asdict(self))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Bounded numerical, support, and truncation policy.

    Attributes:
        confidence: Two-sided confidence level of the intervals, in
            (0, 1).
        clip: Positivity bound in (0, 0.5); fitted denominator
            propensities must lie within
            `[propensity_clip, 1 - propensity_clip]`.
        weight: Finite cap, greater than 1, applied to the
            cumulative stabilized weight.
        missingness: Either "reject" (any missing value is an error) or
            "complete_case" (subjects with a missing value are dropped).
        seed: Non-negative integer recorded with the policy.
        tolerance: Convergence threshold on the largest absolute Newton step
            of the propensity fit.
        iterations: Maximum Newton iterations per propensity fit.
        minimum_subjects: Minimum number of subjects in the analysed panel.
        minimum_arm_rows: Minimum number of subjects in each treatment arm
            per period and in each regime.
        minimum_effective_sample_size: Minimum Kish effective sample size of
            the truncated weights per period and per regime.
        reference: Largest absolute difference between a primary
            regime mean and its independent recomputation that still counts
            as agreement; a larger difference is recorded in the reference
            record and does not raise.
        trimming: A rule of `TRIMMING`. "none" (the default) analyses every
            subject; "crump" first drops the subjects whose fitted chance
            of continuing either regime, in some period, lies outside that
            period's Crump et al. (2009) band `[a, 1 - a]`
            (`estimator.Crump.select`) and then fits on the
            rest, so the contrast is that of a population defined by the
            covariate history, as the estimation's limitations state.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "minimums": {
                "minimum_subjects": "subjects",
                "minimum_arm_rows": "arm",
                "minimum_effective_sample_size": "ess",
            }
        }
    )

    confidence: float = 0.95
    clip: float = 0.01
    weight: float = 20.0
    missingness: str = "reject"
    seed: int = 0
    tolerance: float = 1e-8
    iterations: int = 100
    minimum_subjects: int = 30
    minimum_arm_rows: int = 2
    minimum_effective_sample_size: float = 5.0
    reference: float = 1e-6
    trimming: str = "none"

    def __post_init__(self) -> None:
        """Rejects an unbounded or ambiguous estimation policy.

        Raises:
            ValueError: If a field lies outside the range given in the class
                attributes, or `missingness` or `trimming` is not a
                recognised value.
        """
        if not 0.0 < self.confidence < 1.0:
            raise errors.InputError(
                "confidence_level must lie strictly between 0 and 1"
            )
        if not 0.0 < self.clip < PROPENSITY_CLIP_CEILING:
            raise errors.InputError(
                "propensity_clip must lie strictly between 0 and 0.5"
            )
        if not math.isfinite(self.weight) or self.weight <= 1.0:
            raise errors.InputError(
                "maximum_weight must be finite and greater than 1"
            )
        if self.missingness not in ("reject", "complete_case"):
            raise errors.InputError(
                "missingness must be reject or complete_case"
            )
        if self.trimming not in TRIMMING:
            raise errors.InputError(
                f"trimming must be one of {', '.join(TRIMMING)}"
            )
        seed: object = self.seed  # may be a non-integer at runtime
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise errors.InputError("seed must be a non-negative integer")
        self.check()

    def check(self) -> None:
        """Checks the tolerances, counts and effective sample size minimum.

        Raises:
            ValueError: If a tolerance is not positive and finite, a count is
                not a positive integer, or the effective sample size minimum
                is not positive.
        """
        for name, value in (
            ("tolerance", self.tolerance),
            ("reference_tolerance", self.reference),
        ):
            if not math.isfinite(float(value)) or value <= 0.0:
                raise errors.InputError(f"{name} must be positive and finite")
        counts: tuple[tuple[str, object], ...] = (
            ("max_iterations", self.iterations),
            ("minimum_subjects", self.minimum_subjects),
            ("minimum_arm_rows", self.minimum_arm_rows),
        )
        for name, count in counts:
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 1
            ):
                raise errors.InputError(f"{name} must be a positive integer")
        if (
            not math.isfinite(self.minimum_effective_sample_size)
            or self.minimum_effective_sample_size <= 0.0
        ):
            raise errors.InputError(
                "minimum_effective_sample_size must be positive"
            )

    def partition(self, subjects: int) -> numpy.ndarray:
        """Assigns each subject to a cross-fitting fold.

        Args:
            subjects: Number of subjects, in the estimator's subject order.

        Returns:
            A fold label in `0..FOLDS - 1` per subject, in sizes differing
            by at most one; the policy's seed makes the split reproducible.
        """
        rng = numpy.random.default_rng(self.seed)
        return rng.permutation(subjects) % FOLDS

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible policy metadata.

        Returns:
            The policy fields keyed by field name. `trimming` is written
            only when a rule is chosen, so a default policy, and every
            record written before the option existed, reads and digests
            as before.
        """
        fields = dataclasses.asdict(self)
        if self.trimming == TRIMMING[0]:
            del fields["trimming"]
        return self.spelling.write(fields)
