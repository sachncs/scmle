"""Fits one covariate-adjusted Hajek IPW estimate per period."""

from collections.abc import Mapping
from collections.abc import Sequence
import logging
from typing import Any

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import Estimand
from scmle.evaluation.longitudinal.declaration import Period
from scmle.evaluation.longitudinal.panel import Panel
from scmle.evaluation.longitudinal.report import Estimation
from scmle.evaluation.longitudinal.weighting import Periods
from scmle.evaluation.longitudinal.weighting import Weighting

logger = logging.getLogger(__name__)


class Estimator:
    """Estimates period-specific binary-treatment ATEs with Hájek IPW.

    Attributes:
        estimand: The declared estimand.
        policy: The estimation policy; the default policy when none was
            supplied.
        weighting: Fits the propensities and weighs each period under the
            policy.
    """

    def __init__(
        self,
        estimand: Estimand,
        policy: Config | None = None,
    ) -> None:
        """Stores a validated declaration and policy.

        Args:
            estimand: The causal quantity to estimate.
            policy: Estimation policy; `Config()` is
                used when None.

        Raises:
            TypeError: If `estimand` is not a `Estimand`.
        """
        if not isinstance(estimand, Estimand):
            raise errors.KindError("estimand must be Estimand")
        self.estimand = estimand
        self.policy = policy or Config()
        self.weighting = Weighting(policy=self.policy)

    def fit(self, frame: pandas.DataFrame) -> Estimation:
        """Fits one covariate-adjusted period-specific ATE per time value.

        Args:
            frame: Long-format panel with one row per subject and period.

        Returns:
            The period estimates in ascending time order, their covariance,
            row accounting, diagnostics, and the independent recomputation.

        Raises:
            ValueError: If the time values cannot be sorted.  Invalid
                panels and periods that fail the support, overlap, or
                effective-sample-size checks raise `ValueError` from the
                panel checks and `wave`.
        """
        panel = Panel(frame=frame, estimand=self.estimand)
        prepared, dropped = panel.prepare(self.policy)
        fingerprint = panel.imprint()
        try:
            period_series = prepared[self.estimand.time].drop_duplicates()
            period_values: list[Any] = period_series.sort_values().tolist()
        except (TypeError, ValueError) as error:
            raise errors.InputError(
                "time values have invalid ordering"
            ) from error
        logger.info(
            "longitudinal fit over %d periods and %d rows",
            len(period_values),
            len(prepared),
        )
        fitted = Periods(
            fitted=[
                self.wave(
                    prepared[prepared[self.estimand.time] == value], value
                )
                for value in period_values
            ]
        )
        covariance = fitted.sandwich()
        critical = float(stats.norm.ppf(0.5 + self.policy.confidence / 2.0))
        periods = tuple(
            Period.assemble(item, covariance[index, index], critical)
            for index, item in enumerate(fitted.fitted)
        )
        reference = fitted.referee(self.policy.reference)
        return Estimation(
            estimand=self.estimand,
            policy=self.policy,
            periods=periods,
            covariance=tuple(
                tuple(float(value) for value in row) for row in covariance
            ),
            rows=Counts(
                received=len(frame), used=len(prepared), dropped=dropped
            ),
            diagnostics=self.summarize(prepared, fitted.fitted),
            limitations=self.qualify(dropped),
            reference=reference,
            digests={"frame": fingerprint},
        )

    def wave(self, rows: pandas.DataFrame, value: Any) -> dict[str, Any]:
        """Fits one period and retains influence values for covariance.

        Args:
            rows: Prepared rows of a single period.
            value: The period's time value, used in labels and error
                messages.

        Returns:
            A dictionary of the period label, row and arm counts, raw and
            clipped propensities, treatment and outcome arrays, clipped
            fraction, propensity range, subject identities, fit iterations,
            and the `Weighting.weigh` record: the estimate, common-support
            bounds, arm effective sample sizes, per-row influence values and
            the treated and control weighted means.

        Raises:
            ValueError: If the period has fewer rows than
                `minimum_rows_per_period`, either arm has fewer rows than
                `minimum_rows_per_arm`, the treated and control propensity
                ranges do not overlap, an arm has no weighted support, or an
                arm's effective sample size is below the policy minimum.
                A failed propensity fit also raises `ValueError`.
        """
        policy = self.policy
        estimand = self.estimand
        if len(rows) < policy.minimum_rows_per_period:
            raise errors.InputError(
                f"period {value!r} has insufficient rows: "
                f"{len(rows)} < {policy.minimum_rows_per_period}"
            )
        treatment = rows[estimand.treatment].to_numpy(dtype=float)
        treated = int(numpy.sum(treatment == 1.0))
        control = int(numpy.sum(treatment == 0.0))
        if min(treated, control) < policy.minimum_rows_per_arm:
            raise errors.InputError(
                f"period {value!r} has insufficient treatment support"
            )
        outcome = rows[estimand.outcome].to_numpy(dtype=float)
        covariates = rows[list(estimand.covariates)].to_numpy(dtype=float)
        propensity, iterations = self.weighting.regress(covariates, treatment)
        clipped = numpy.clip(propensity, policy.clip, 1.0 - policy.clip)
        weighted = self.weighting.weigh(
            propensity, clipped, treatment, outcome, value
        )
        return {
            "period": Panel.label(value),
            "rows": len(rows),
            "treated_rows": treated,
            "control_rows": control,
            "propensity": propensity,
            "clipped_propensity": clipped,
            "treatment": treatment,
            "outcome": outcome,
            "fraction_clipped": float(numpy.mean(propensity != clipped)),
            "propensity_min": float(numpy.min(propensity)),
            "propensity_max": float(numpy.max(propensity)),
            "subjects": rows[estimand.subject].tolist(),
            "iterations": iterations,
            **weighted,
        }

    def summarize(
        self,
        prepared: pandas.DataFrame,
        fitted: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        """Describes the method, the overlap and the weights of a run.

        Args:
            prepared: The analysed rows.
            fitted: One `wave` record per period, in period order.

        Returns:
            The diagnostics document of the estimation.
        """
        return {
            "method": "period_specific_covariate_adjusted_hajek_ipw",
            "propensity_model": "deterministic_newton_logistic_with_ridge",
            "period_count": len(fitted),
            "subject_count": int(prepared[self.estimand.subject].nunique()),
            "overlap": {
                item["period"]: {
                    "propensity_min": item["propensity_min"],
                    "propensity_max": item["propensity_max"],
                    "common_support_lower": item["common_support_lower"],
                    "common_support_upper": item["common_support_upper"],
                    "fraction_clipped": item["fraction_clipped"],
                }
                for item in fitted
            },
            "effective_sample_size": {
                item["period"]: {
                    "treated": item["effective_sample_size_treated"],
                    "control": item["effective_sample_size_control"],
                }
                for item in fitted
            },
            "covariance_method": "subject-aligned_influence_function_sandwich",
            "time_ordering": "strictly_increasing_within_subject",
        }

    def qualify(self, dropped: int) -> Mapping[str, Any]:
        """States what the period estimates do not cover.

        Args:
            dropped: Rows removed by the missingness policy.

        Returns:
            The limitations document of the estimation.
        """
        return {
            "prior": {
                "status": "not_applicable",
                "message": (
                    "This frequentist IPW estimator has no Bayesian prior."
                ),
            },
            "missingness": {
                "policy": self.policy.missingness,
                "rows_dropped": dropped,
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
