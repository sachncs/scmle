"""Fits one covariate-adjusted Hajek IPW estimate per period."""

import logging
from typing import Any

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import Estimand
from scmle.evaluation.longitudinal.panel import Panel
from scmle.evaluation.longitudinal.report import Estimation
from scmle.evaluation.longitudinal.report import Scope
from scmle.evaluation.longitudinal.report import Summary
from scmle.evaluation.longitudinal.weighting import Periods
from scmle.evaluation.longitudinal.weighting import Wave
from scmle.evaluation.longitudinal.weighting import Weighting
from scmle.evaluation.sequential.weighting import Logit

logger = logging.getLogger(__name__)


class Estimator:
    """Estimates period-specific binary-treatment ATEs with Hájek IPW.

    Attributes:
        estimand: The declared estimand.
        policy: The estimation policy; the default policy when none was
            supplied.
        weighting: Weighs each period's contrast under the policy.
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
            item.assemble(covariance[index, index], critical)
            for index, item in enumerate(fitted.fitted)
        )
        summary = Summary(
            subjects=int(prepared[self.estimand.subject].nunique()),
            waves=tuple(fitted.fitted),
        )
        scope = Scope(missingness=self.policy.missingness, dropped=dropped)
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
            diagnostics=summary.encode(),
            limitations=scope.encode(),
            reference=fitted.referee(self.policy.reference).encode(),
            digests={"frame": fingerprint},
        )

    def wave(self, rows: pandas.DataFrame, value: Any) -> Wave:
        """Fits one period and retains influence values for covariance.

        Args:
            rows: Prepared rows of a single period.
            value: The period's time value, used in labels and error
                messages.

        Returns:
            The period's label, row and arm counts, raw and clipped
            propensities, treatment and outcome arrays, subject identities,
            fit iterations and its `Weighting.weigh` contrast.

        Raises:
            InputError: If the period has fewer rows than
                `minimum_rows_per_period`, either arm has fewer rows than
                `minimum_rows_per_arm`, the treated and control propensity
                ranges do not overlap, an arm has no weighted support, or an
                arm's effective sample size is below the policy minimum.
                A failed propensity fit (`sequential.weighting.Logit.fit`)
                raises its own.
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
        model = Logit.fit(covariates, treatment, policy)
        propensity = model.probability
        clipped = numpy.clip(propensity, policy.clip, 1.0 - policy.clip)
        return Wave(
            period=Panel.label(value),
            rows=len(rows),
            treated=treated,
            control=control,
            propensity=propensity,
            clipped=clipped,
            treatment=treatment,
            outcome=outcome,
            subjects=tuple(rows[estimand.subject].tolist()),
            iterations=model.iterations,
            contrast=self.weighting.weigh(
                propensity, clipped, treatment, outcome, value
            ),
        )
