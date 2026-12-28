"""The serializable evidence of one longitudinal estimation run.

`Summary` and `Scope` build the diagnostics and limitations documents the
`Estimation` stores; their stored keys are unchanged.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.envelope import Envelope
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import Estimand
from scmle.evaluation.longitudinal.declaration import Period
from scmle.evaluation.longitudinal.weighting import Wave

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Summary:
    """The method, overlap and weight evidence of one run.

    Attributes:
        subjects: Number of distinct subjects analysed.
        waves: The fitted periods, in period order.
        method: The estimator's name.
        model: The propensity model's name.
        covariance: The covariance method's name.
        ordering: The time-ordering rule the panel checks.
    """

    method: ClassVar[str] = "period_specific_covariate_adjusted_hajek_ipw"
    model: ClassVar[str] = "deterministic_newton_logistic_with_ridge"
    covariance: ClassVar[str] = "subject-aligned_influence_function_sandwich"
    ordering: ClassVar[str] = "strictly_increasing_within_subject"

    subjects: int
    waves: tuple[Wave, ...]

    def encode(self) -> dict[str, Any]:
        """Returns the diagnostics document the estimation stores.

        Returns:
            The method and model names, the period and subject counts, the
            overlap and effective sample sizes of every period, the
            covariance method and the time-ordering rule.
        """
        return {
            "method": self.method,
            "propensity_model": self.model,
            "period_count": len(self.waves),
            "subject_count": self.subjects,
            "overlap": {
                item.period: {
                    "propensity_min": item.low,
                    "propensity_max": item.high,
                    "common_support_lower": item.contrast.lower,
                    "common_support_upper": item.contrast.upper,
                    "fraction_clipped": item.fraction,
                }
                for item in self.waves
            },
            "effective_sample_size": {
                item.period: {
                    "treated": item.contrast.treated,
                    "control": item.contrast.control,
                }
                for item in self.waves
            },
            "covariance_method": self.covariance,
            "time_ordering": self.ordering,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scope:
    """What the period estimates of one run do not cover.

    Attributes:
        missingness: The policy's missingness rule.
        dropped: Rows removed by the missingness policy.
    """

    missingness: str
    dropped: int

    def encode(self) -> dict[str, Any]:
        """Returns the limitations document the estimation stores.

        Returns:
            The prior, missingness, distribution-shift and longitudinal
            scope statements.
        """
        return {
            "prior": {
                "status": "not_applicable",
                "message": (
                    "This frequentist IPW estimator has no Bayesian prior."
                ),
            },
            "missingness": {
                "policy": self.missingness,
                "rows_dropped": self.dropped,
                "message": (
                    "Complete-case deletion is not a missing-at-random "
                    "proof; "
                    "the declared assumptions must cover missingness."
                ),
            },
            "distribution_shift": {
                "status": "not_evaluated",
                "message": "No target-population shift data were supplied.",
            },
            "longitudinal_scope": (
                "Period-specific cross-sectional weighting; not a full "
                "sequential g-formula or marginal structural model."
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimation(Envelope):
    """Complete serializable evidence for one longitudinal estimation run.

    Attributes:
        estimand: The declared estimand.
        policy: The policy the run used.
        periods: Per-period estimates, in time order, with unique labels.
        covariance: Symmetric covariance matrix of the period estimates, one
            row and column per period in the order of `periods`.
        rows: Rows in the supplied frame, analysed, and removed by the
            missingness policy.
        diagnostics: Method, overlap, and effective-sample-size details.
        limitations: Statements of what the estimates do not cover.
        reference: Record of the independent recomputation of the period
            estimates.
        digests: The lowercase SHA-256 digest of the supplied frame, under
            `frame`.
    """

    label = "longitudinal"

    estimand: Estimand
    policy: Config
    periods: tuple[Period, ...]
    covariance: tuple[tuple[float, ...], ...]
    rows: Counts
    diagnostics: Mapping[str, Any]
    limitations: Mapping[str, Any]
    reference: Mapping[str, Any]
    digests: Mapping[str, str]

    def __post_init__(self) -> None:
        """Validates the report shape before serialization.

        Raises:
            ValueError: If there are no periods, period labels repeat, the
                covariance is not square over the periods, not finite, or
                not symmetric, or the digests are not exactly the frame's
                lowercase SHA-256 digest.
            TypeError: If `rows` is not `Counts`, or `diagnostics`,
                `limitations`, or `reference` is not a mapping.
        """
        if not self.periods:
            raise errors.InputError(
                "longitudinal result needs at least one period"
            )
        labels = tuple(item.period for item in self.periods)
        if len(set(labels)) != len(labels):
            raise errors.InputError("period labels must be unique")
        self.invertible()
        if not isinstance(self.rows, Counts):
            raise errors.KindError("rows must be Counts")
        for name, item_value in (
            ("diagnostics", self.diagnostics),
            ("limitations", self.limitations),
            ("reference", self.reference),
        ):
            if not isinstance(item_value, Mapping):
                raise errors.KindError(f"{name} must be a mapping")
        if set(self.digests) != {"frame"}:
            raise errors.InputError("digests must hold exactly the frame")
        Envelope.lowercase(self.digests["frame"], "digests.frame")

    def invertible(self) -> None:
        """Checks that the covariance is square, finite and symmetric.

        Raises:
            ValueError: If the covariance is not square over the periods,
                has a non-finite value, or is not symmetric.
        """
        expected = len(self.periods)
        if len(self.covariance) != expected or any(
            len(row) != expected for row in self.covariance
        ):
            raise errors.InputError("covariance must be square over periods")
        covariance = numpy.asarray(self.covariance, dtype=float)
        if not numpy.isfinite(covariance).all():
            raise errors.InputError("covariance must contain finite values")
        if not numpy.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
            raise errors.InputError("covariance must be symmetric")

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible longitudinal report.

        Returns:
            All report fields keyed by field name, with nested objects
            converted to dictionaries and tuples to lists.
        """
        return {
            "estimand": self.estimand.encode(),
            "policy": self.policy.encode(),
            "periods": [item.encode() for item in self.periods],
            "covariance": [list(row) for row in self.covariance],
            "rows": dataclasses.asdict(self.rows),
            "diagnostics": dict(self.diagnostics),
            "limitations": dict(self.limitations),
            "reference": dict(self.reference),
            "digests": dict(self.digests),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Estimation":
        """Rebuilds a result from its JSON-compatible representation.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The result built from the record; field validation runs on
            construction. A missing key raises `KeyError`.
        """
        estimand_values = dict(record["estimand"])
        estimand_values["covariates"] = tuple(estimand_values["covariates"])
        estimand_values["assumptions"] = tuple(estimand_values["assumptions"])
        stored = [
            Period.spelling.read(dict(item)) for item in record["periods"]
        ]
        periods = tuple(
            Period(
                period=str(item["period"]),
                estimate=float(item["estimate"]),
                standard_error=float(item["standard_error"]),
                interval=(
                    float(item["interval"][0]),
                    float(item["interval"][1]),
                ),
                rows=int(item["rows"]),
                treated=int(item["treated"]),
                control=int(item["control"]),
                propensity_min=float(item["propensity_min"]),
                propensity_max=float(item["propensity_max"]),
                clipped=float(item["clipped"]),
                effective_sample_size_treated=float(
                    item["effective_sample_size_treated"]
                ),
                effective_sample_size_control=float(
                    item["effective_sample_size_control"]
                ),
                converged=bool(item["converged"]),
                iterations=int(item["iterations"]),
            )
            for item in stored
        )
        policy = Config(**Config.spelling.read(dict(record["policy"])))
        return cls(
            estimand=Estimand(**estimand_values),
            policy=policy,
            periods=periods,
            covariance=tuple(
                tuple(float(value) for value in row)
                for row in record["covariance"]
            ),
            rows=Counts(**record["rows"]),
            diagnostics=dict(record["diagnostics"]),
            limitations=dict(record["limitations"]),
            reference=dict(record["reference"]),
            digests={
                key: str(value) for key, value in record["digests"].items()
            },
        )
