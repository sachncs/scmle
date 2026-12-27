"""The auditable evidence of one sequential estimation run."""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.envelope import Counts
from scmle.evaluation.envelope import Envelope
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import COVARIANCE_DIMENSION
from scmle.evaluation.sequential.declaration import Estimand
from scmle.evaluation.sequential.declaration import MIN_PERIODS
from scmle.evaluation.sequential.declaration import REGIME_COUNT
from scmle.evaluation.sequential.weighting import Weights

logger = logging.getLogger(__name__)

# The contrast of the two regime means, target minus comparator: its
# variance is `DIFFERENCE' covariance DIFFERENCE`.
DIFFERENCE = numpy.array([1.0, -1.0])


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Diagnostics:
    """Auditable propensity and cumulative-weight evidence for one period.

    Attributes:
        period: Label of the period.
        rows: Number of subjects in the period.
        treated: Number of subjects treated in the period.
        control: Number of subjects not treated in the period.
        denominator_propensity_min: Smallest fitted denominator propensity.
        denominator_propensity_max: Largest fitted denominator propensity.
        numerator_propensity_min: Smallest fitted numerator propensity.
        numerator_propensity_max: Largest fitted numerator propensity.
        truncated: Share of subjects whose cumulative weight
            exceeds the cap, in [0, 1].
        untruncated: Largest cumulative weight before the cap.
        weight: Largest cumulative weight after the cap.
        ess: Kish effective sample size of the capped
            cumulative weights.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "denominator": {
                "denominator_propensity_min": "low",
                "denominator_propensity_max": "high",
            },
            "numerator": {
                "numerator_propensity_min": "low",
                "numerator_propensity_max": "high",
            },
        }
    )

    period: str
    rows: int
    treated: int
    control: int
    denominator_propensity_min: float
    denominator_propensity_max: float
    numerator_propensity_min: float
    numerator_propensity_max: float
    truncated: float
    untruncated: float
    weight: float
    ess: float

    def __post_init__(self) -> None:
        """Validates finite, reconcilable period diagnostics.

        Raises:
            ValueError: If the period label is empty, a row count is not
                positive, arm counts do not sum to `rows`, a value is not
                finite, a propensity lies outside (0, 1), the truncated
                fraction lies outside [0, 1], or a weight bound or the
                effective sample size is not positive.
        """
        if not self.period:
            raise errors.InputError("period label must not be empty")
        if self.rows < 1 or self.treated < 1 or self.control < 1:
            raise errors.InputError("period row counts must be positive")
        if self.treated + self.control != self.rows:
            raise errors.InputError("period arm counts must reconcile to rows")
        self.check()
        if not 0.0 <= self.truncated <= 1.0:
            raise errors.InputError(
                "fraction_weight_truncated must lie between 0 and 1"
            )
        for name, value in (
            ("denominator_propensity_min", self.denominator_propensity_min),
            ("denominator_propensity_max", self.denominator_propensity_max),
            ("numerator_propensity_min", self.numerator_propensity_min),
            ("numerator_propensity_max", self.numerator_propensity_max),
        ):
            if not 0.0 < value < 1.0:
                raise errors.InputError(
                    f"{name} must lie strictly between 0 and 1"
                )
        if self.untruncated <= 0.0 or self.weight <= 0.0:
            raise errors.InputError("weight bounds must be positive")
        if self.ess <= 0.0:
            raise errors.InputError("effective_sample_size must be positive")

    def check(self) -> None:
        """Checks that every numeric field of the period is finite.

        Raises:
            ValueError: If a numeric field is not finite.
        """
        for name, value in (
            ("denominator_propensity_min", self.denominator_propensity_min),
            ("denominator_propensity_max", self.denominator_propensity_max),
            ("numerator_propensity_min", self.numerator_propensity_min),
            ("numerator_propensity_max", self.numerator_propensity_max),
            ("fraction_weight_truncated", self.truncated),
            ("maximum_untruncated_weight", self.untruncated),
            ("maximum_weight", self.weight),
            ("effective_sample_size", self.ess),
        ):
            if not math.isfinite(float(value)):
                raise errors.InputError(f"{name} must be finite")

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible period diagnostics.

        Returns:
            The diagnostic fields keyed by field name.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @staticmethod
    def label(value: Any) -> str:
        """Converts a period value into a stable report label.

        Args:
            value: A period value from the time column.

        Returns:
            The ISO 8601 text for a timestamp, otherwise `str` of the value
            with NumPy scalars unwrapped first.
        """
        if isinstance(value, pandas.Timestamp):
            return value.isoformat()
        if isinstance(value, numpy.generic):
            value = value.item()
        return str(value)

    @classmethod
    def record(
        cls,
        value: Any,
        arms: tuple[int, int],
        fits: tuple[numpy.ndarray, numpy.ndarray],
        cumulative: numpy.ndarray,
        policy: Config,
    ) -> "Diagnostics":
        """Builds one period's diagnostics and checks its effective size.

        Args:
            value: The period's time value.
            arms: Treated and control subjects in the period; their sum is
                the number of subjects.
            fits: Fitted numerator and denominator propensities of the
                period.
            cumulative: Untruncated cumulative weights through the period.
            policy: Supplies the weight cap and the effective-sample-size
                floor.

        Returns:
            The period's diagnostics.

        Raises:
            ValueError: If the effective sample size of the truncated
                weights is below the policy minimum.
        """
        numerator, denominator = fits
        truncated = numpy.minimum(cumulative, policy.weight)
        diagnostics = cls(
            period=cls.label(value),
            rows=len(cumulative),
            treated=arms[0],
            control=arms[1],
            denominator_propensity_min=float(numpy.min(denominator)),
            denominator_propensity_max=float(numpy.max(denominator)),
            numerator_propensity_min=float(numpy.min(numerator)),
            numerator_propensity_max=float(numpy.max(numerator)),
            truncated=float(numpy.mean(cumulative > policy.weight)),
            untruncated=float(numpy.max(cumulative)),
            weight=float(numpy.max(truncated)),
            ess=Weights(values=truncated).kish(),
        )
        if diagnostics.ess < policy.minimum_effective_sample_size:
            raise errors.InputError(
                f"period {value!r} has insufficient effective sample size"
            )
        return diagnostics


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """The mean outcome under one sustained treatment regime.

    Attributes:
        regime: Name of the regime, "always_treated" or "always_control".
        treatment: Treatment value (0 or 1) held in every period.
        estimate: Cross-fitted doubly robust mean of the final-period
            outcome under the regime (`augmentation.Augmentation.augment`).
        standard_error: Influence-function standard error of the estimate.
        interval: Lower and upper confidence limits of the estimate.
        rows: Number of subjects whose full history follows the regime.
        weights: Sum of the capped cumulative weights of those subjects.
        ess: Kish effective sample size of those weights.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"standard_error": "se"}
    )

    regime: str
    treatment: int
    estimate: float
    standard_error: float
    interval: tuple[float, float]
    rows: int
    weights: float
    ess: float

    def __post_init__(self) -> None:
        """Validates finite regime-level evidence.

        Raises:
            ValueError: If the regime name is empty, the treatment is not 0
                or 1, rows or weight sum are not positive, the effective
                sample size is not positive, a value is not finite, the
                standard error is negative, or the interval is reversed.
        """
        if not self.regime:
            raise errors.InputError("regime name must not be empty")
        if self.treatment not in (0, 1):
            raise errors.InputError("regime treatment must be 0 or 1")
        if self.rows < 1 or self.weights <= 0.0:
            raise errors.InputError("regime needs positive rows and weight sum")
        if self.ess <= 0.0:
            raise errors.InputError(
                "regime effective sample size must be positive"
            )
        for name, value in (
            ("estimate", self.estimate),
            ("standard_error", self.standard_error),
            ("interval_lower", self.interval[0]),
            ("interval_upper", self.interval[1]),
        ):
            if not math.isfinite(float(value)):
                raise errors.InputError(f"{name} must be finite")
        if self.standard_error < 0.0 or self.interval[0] > self.interval[1]:
            raise errors.InputError(
                "regime uncertainty must be ordered and non-negative"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible regime evidence.

        Returns:
            The regime fields keyed by field name.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def average(
        cls,
        regime: str,
        treatment: int,
        mask: numpy.ndarray,
        weights: numpy.ndarray,
        outcome: numpy.ndarray,
        policy: Config,
        critical: float,
    ) -> "Estimate":
        """Builds a normalized weighted regime mean and its standard error.

        Args:
            regime: Name of the regime.
            treatment: Treatment value held in every period.
            mask: Boolean flag per subject for following the regime.
            weights: Capped cumulative weight per subject.
            outcome: Final-period outcome per subject.
            policy: Supplies the support and effective-sample-size minimums.
            critical: Normal quantile that scales the standard error into
                the interval half-width.

        Returns:
            The weighted mean over the selected subjects with its standard
            error, interval, row count, weight sum, and effective sample
            size.

        Raises:
            ValueError: If fewer than `policy.minimum_arm_rows` subjects
                follow the regime, their weights sum to zero or less, or
                their effective sample size is below the policy minimum.
        """
        selected = weights[mask]
        observed = outcome[mask]
        if len(selected) < policy.minimum_arm_rows:
            raise errors.InputError(
                f"regime {regime!r} has insufficient treatment-history support"
            )
        total = float(numpy.sum(selected))
        if total <= 0.0:
            raise errors.InputError(
                f"regime {regime!r} has no weighted support"
            )
        ess = Weights(values=selected).kish()
        if ess < policy.minimum_effective_sample_size:
            raise errors.InputError(
                f"regime {regime!r} has insufficient effective sample size"
            )
        estimate = float(numpy.sum(selected * observed) / total)
        influence = selected * (observed - estimate) / total
        error = math.sqrt(max(float(numpy.sum(influence**2)), 0.0))
        return cls(
            regime=regime,
            treatment=treatment,
            estimate=estimate,
            standard_error=error,
            interval=(estimate - critical * error, estimate + critical * error),
            rows=len(selected),
            weights=total,
            ess=ess,
        )

    def covary(
        self,
        comparator: "Estimate",
        masks: tuple[numpy.ndarray, numpy.ndarray],
        weights: numpy.ndarray,
        outcome: numpy.ndarray,
    ) -> numpy.ndarray:
        """Estimates the subject-level covariance of two regime means.

        Args:
            comparator: The comparator regime estimate; this estimate is
                the target's.
            masks: Boolean flags per subject for following the target and
                the comparator regime.
            weights: Capped cumulative weight per subject.
            outcome: Final-period outcome per subject.

        Returns:
            A symmetric 2 by 2 array ordered target then comparator, holding
            sums over subjects of the products of the influence values.
        """
        influences = []
        for estimate, mask in zip((self, comparator), masks, strict=True):
            influence = numpy.zeros(len(outcome), dtype=float)
            influence[mask] = (
                weights[mask] * (outcome[mask] - estimate.estimate)
            ) / estimate.weights
            influences.append(influence)
        target, other = influences
        return numpy.asarray(
            [
                [numpy.sum(target**2), numpy.sum(target * other)],
                [numpy.sum(target * other), numpy.sum(other**2)],
            ],
            dtype=float,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Contrast:
    """The target regime mean minus the comparator regime mean.

    Attributes:
        estimate: Target mean minus comparator mean.
        se: Standard error of the contrast.
        interval: Lower and upper confidence limits of the contrast.
    """

    estimate: float
    se: float
    interval: tuple[float, float]

    def __post_init__(self) -> None:
        """Checks that the contrast, its error and its interval are valid.

        Raises:
            InputError: If a value is not finite, the standard error is
                negative, or the interval is reversed.
        """
        for name, value in (
            ("contrast estimate", self.estimate),
            ("contrast se", self.se),
            ("contrast interval lower", self.interval[0]),
            ("contrast interval upper", self.interval[1]),
        ):
            if not math.isfinite(float(value)):
                raise errors.InputError(f"{name} must be finite")
        if self.se < 0.0:
            raise errors.InputError("contrast se must not be negative")
        if self.interval[0] > self.interval[1]:
            raise errors.InputError("contrast interval must be ordered")

    @classmethod
    def difference(
        cls,
        regimes: tuple[Estimate, Estimate],
        covariance: numpy.ndarray,
        critical: float,
    ) -> "Contrast":
        """The target regime mean minus the comparator's, with its interval.

        Args:
            regimes: The target and comparator regime estimates.
            covariance: The covariance of the two regime means.
            critical: The normal quantile of the policy's confidence.

        Returns:
            The contrast, its standard error `sqrt(DIFFERENCE' covariance
            DIFFERENCE)`, and the Wald interval.
        """
        target, comparator = regimes
        estimate = target.estimate - comparator.estimate
        se = math.sqrt(max(float(DIFFERENCE @ covariance @ DIFFERENCE), 0.0))
        return cls(
            estimate=estimate,
            se=se,
            interval=(estimate - critical * se, estimate + critical * se),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trimming:
    """The subjects a propensity trimming rule dropped before estimation.

    Attributes:
        rule: The `Config.trimming` rule that ran.
        factor: The rule's variance factor (`estimator.Crump.factor`).
        thresholds: The band edge `a`, the band being `[a, 1 - a]`, of
            each period in time order (`estimator.Crump.select`); 0.0 for a
            period Crump's rule leaves untrimmed.
        subjects: Subjects dropped.
        rows: Their rows.
    """

    rule: str
    factor: float
    thresholds: tuple[float, ...]
    subjects: int
    rows: int

    def limitation(self) -> str:
        """States what the trimming leaves the contrast covering.

        Returns:
            The `trimming` statement of the estimation's limitations.
        """
        return (
            f"{self.subjects} subjects were dropped whose fitted chance "
            "of continuing either regime, in some period, lay outside the "
            f"{self.rule} overlap band of that period's propensity; the "
            "contrast is that of the remaining population, defined by the "
            "covariate history. It is the causal contrast of a population "
            "fixed before treatment only when earlier treatment does not "
            "affect the time-varying covariates, and equals the full "
            "population's only when the effect does not vary with the "
            "covariates. The trimming selection is treated as fixed in the "
            "intervals."
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimation(Envelope):
    """Complete auditable evidence for one sequential estimation run.

    Attributes:
        estimand: The declared estimand.
        policy: The policy the run used.
        periods: Per-period diagnostics, in time order; at least two.
        regimes: The target regime estimate followed by the comparator
            regime estimate.
        contrast: Target mean minus comparator mean, its standard error and
            its confidence interval.
        covariance: Symmetric 2 by 2 covariance of the two regime means,
            ordered target then comparator.
        rows: Rows in the supplied frame, analysed, and removed by the
            missingness policy.
        subjects: Distinct subjects in the supplied frame, analysed, and
            removed by the missingness policy.
        diagnostics: Method, model, and fit details.
        limitations: Statements of what the estimate does not cover.
        reference: Record of the independent recomputation of the regime
            means.
        digests: The lowercase SHA-256 digest of the supplied frame, under
            `frame`.
    """

    label = "sequential"

    estimand: Estimand
    policy: Config
    periods: tuple[Diagnostics, ...]
    regimes: tuple[Estimate, ...]
    contrast: Contrast
    covariance: tuple[tuple[float, ...], ...]
    rows: Counts
    subjects: Counts
    diagnostics: Mapping[str, Any]
    limitations: Mapping[str, Any]
    reference: Mapping[str, Any]
    digests: Mapping[str, str]

    def __post_init__(self) -> None:
        """Validates report shape before serialization.

        Raises:
            ValueError: If there are fewer than two periods, there are not
                exactly two regimes, the covariance is not a finite
                symmetric 2 by 2 matrix, or the digests are not exactly the
                frame's lowercase SHA-256 digest.
            TypeError: If `contrast` is not `Contrast`, `rows` or
                `subjects` is not `Counts`, or `diagnostics`,
                `limitations`, or `reference` is not a mapping.
        """
        if len(self.periods) < MIN_PERIODS:
            raise errors.InputError(
                "sequential result needs at least two periods"
            )
        if len(self.regimes) != REGIME_COUNT:
            raise errors.InputError(
                "sequential result needs target and comparator regimes"
            )
        self.invertible()
        if not isinstance(self.contrast, Contrast):
            raise errors.KindError("contrast must be Contrast")
        for name, counts in (("rows", self.rows), ("subjects", self.subjects)):
            if not isinstance(counts, Counts):
                raise errors.KindError(f"{name} must be Counts")
        for mapping_name, mapping_value in (
            ("diagnostics", self.diagnostics),
            ("limitations", self.limitations),
            ("reference", self.reference),
        ):
            if not isinstance(mapping_value, Mapping):
                raise errors.KindError(f"{mapping_name} must be a mapping")
        if set(self.digests) != {"frame"}:
            raise errors.InputError("digests must hold exactly the frame")
        Envelope.lowercase(self.digests["frame"], "digests.frame")

    def invertible(self) -> None:
        """Checks that the covariance is a finite symmetric 2 by 2 matrix.

        Raises:
            ValueError: If the covariance is not 2 by 2, has a non-finite
                value, or is not symmetric.
        """
        if len(self.covariance) != COVARIANCE_DIMENSION or any(
            len(row) != COVARIANCE_DIMENSION for row in self.covariance
        ):
            raise errors.InputError("covariance must be a 2 by 2 matrix")
        covariance = numpy.asarray(self.covariance, dtype=float)
        if not numpy.isfinite(covariance).all() or not numpy.allclose(
            covariance, covariance.T, rtol=1e-10, atol=1e-12
        ):
            raise errors.InputError("covariance must be finite and symmetric")

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible sequential report.

        Returns:
            All report fields keyed by field name. The estimand, policy,
            periods and regimes are the dictionaries from their own
            `encode` (tuples inside them stay tuples); the contrast, rows
            and subjects are objects; `covariance` is a list; `diagnostics`,
            `limitations`, `reference` and `digests` are shallow dictionary
            copies.
        """
        return {
            "estimand": self.estimand.encode(),
            "policy": self.policy.encode(),
            "periods": [item.encode() for item in self.periods],
            "regimes": [item.encode() for item in self.regimes],
            "contrast": {
                **dataclasses.asdict(self.contrast),
                "interval": list(self.contrast.interval),
            },
            "covariance": [list(row) for row in self.covariance],
            "rows": dataclasses.asdict(self.rows),
            "subjects": dataclasses.asdict(self.subjects),
            "diagnostics": dict(self.diagnostics),
            "limitations": dict(self.limitations),
            "reference": dict(self.reference),
            "digests": dict(self.digests),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Estimation":
        """Rebuilds a result from its JSON-compatible representation.

        A missing key raises `KeyError`.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The result built from the record; field validation runs on
            construction.
        """
        estimand_values = Estimand.spelling.read(dict(record["estimand"]))
        estimand_values["baseline_covariates"] = tuple(
            estimand_values["baseline_covariates"]
        )
        estimand_values["time_varying_covariates"] = tuple(
            estimand_values["time_varying_covariates"]
        )
        estimand_values["assumptions"] = tuple(estimand_values["assumptions"])
        policy = Config(**Config.spelling.read(dict(record["policy"])))
        periods = tuple(
            Diagnostics(**Diagnostics.spelling.read(dict(item)))
            for item in record["periods"]
        )
        regimes = tuple(
            Estimate(
                regime=str(item["regime"]),
                treatment=int(item["treatment"]),
                estimate=float(item["estimate"]),
                standard_error=float(item["se"]),
                interval=(
                    float(item["interval"][0]),
                    float(item["interval"][1]),
                ),
                rows=int(item["rows"]),
                weights=float(item["weights"]),
                ess=float(item["ess"]),
            )
            for item in record["regimes"]
        )
        return cls(
            estimand=Estimand(**estimand_values),
            policy=policy,
            periods=periods,
            regimes=regimes,
            contrast=Contrast(
                estimate=float(record["contrast"]["estimate"]),
                se=float(record["contrast"]["se"]),
                interval=(
                    float(record["contrast"]["interval"][0]),
                    float(record["contrast"]["interval"][1]),
                ),
            ),
            covariance=tuple(
                tuple(float(value) for value in row)
                for row in record["covariance"]
            ),
            rows=Counts(**record["rows"]),
            subjects=Counts(**record["subjects"]),
            diagnostics=dict(record["diagnostics"]),
            limitations=dict(record["limitations"]),
            reference=dict(record["reference"]),
            digests={
                key: str(value) for key, value in record["digests"].items()
            },
        )
