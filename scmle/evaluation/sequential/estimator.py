"""Fits stabilized sequential weights and a sustained regime contrast."""

from collections.abc import Mapping
import dataclasses
import math
from typing import Any

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import Estimand
from scmle.evaluation.sequential.panel import order
from scmle.evaluation.sequential.panel import prepare
from scmle.evaluation.sequential.panel import tabulate
from scmle.evaluation.sequential.report import Contrast
from scmle.evaluation.sequential.report import Diagnostics
from scmle.evaluation.sequential.report import Estimate
from scmle.evaluation.sequential.report import Estimation
from scmle.evaluation.sequential.report import Trimming
from scmle.evaluation.sequential.weighting import average
from scmle.evaluation.sequential.weighting import covary
from scmle.evaluation.sequential.weighting import CRUMP
from scmle.evaluation.sequential.weighting import effective_sample_size
from scmle.evaluation.sequential.weighting import imprint
from scmle.evaluation.sequential.weighting import overlap
from scmle.evaluation.sequential.weighting import periodize
from scmle.evaluation.sequential.weighting import referee
from scmle.evaluation.sequential.weighting import regress
from scmle.evaluation.sequential.weighting import trim


class Estimator:
    """Estimates a sustained-treatment contrast with stabilized sequential IPW.

    Attributes:
        estimand: The declared estimand.
        policy: The estimation policy; the default policy when none was
            supplied.
    """

    __module__ = "scmle.evaluation.sequential"

    def __init__(
        self,
        estimand: Estimand,
        policy: Config | None = None,
    ) -> None:
        """Stores a validated estimand and bounded policy.

        Args:
            estimand: The contrast to estimate.
            policy: Estimation policy; `Config()` is
                used when None.

        Raises:
            TypeError: If `estimand` is not a `Estimand` or
                `policy` is neither None nor a `Config`.
        """
        if not isinstance(estimand, Estimand):
            raise errors.KindError("estimand must be Estimand")
        if policy is not None and not isinstance(policy, Config):
            raise errors.KindError("policy must be Config")
        self.estimand = estimand
        self.policy = policy or Config()

    def fit(self, frame: pandas.DataFrame) -> Estimation:
        """Fits sequential stabilized weights and a sustained regime contrast.

        Args:
            frame: Balanced long-format panel with one row per subject and
                period.

        Returns:
            The regime means, their contrast, per-period diagnostics, and
            accounting for the run.

        Raises:
            ValueError: If a period has fewer than `minimum_arm_rows`
                subjects in either arm or its effective sample size is
                below the policy minimum.  Invalid panels, failed
                propensity fits, positivity violations, unsupported
                regimes, and a trimming that leaves too few subjects raise
                `ValueError` from the helper functions.
        """
        prepared, rows_dropped, subjects_input, subjects_dropped = prepare(
            frame, self.estimand, self.policy
        )
        prepared, trimmed = restrict(prepared, self.estimand, self.policy)
        if trimmed is not None:
            rows_dropped += trimmed.rows
            subjects_dropped += trimmed.subjects
        fingerprint = imprint(frame)
        period_values, subject_values, matrices = arrange(
            prepared, self.estimand
        )
        critical_value = float(
            stats.norm.ppf(0.5 + self.policy.confidence / 2.0)
        )
        cumulative, period_diagnostics, iterations = accumulate(
            matrices, period_values, len(subject_values), self.policy
        )
        regimes, covariance, reference = compare(
            self.estimand, self.policy, matrices, cumulative, critical_value
        )
        target, comparator = regimes
        contrast = target.estimate - comparator.estimate
        se = math.sqrt(max(float(covariance.sum()), 0.0))
        return Estimation(
            estimand=self.estimand,
            policy=self.policy,
            periods=tuple(period_diagnostics),
            regimes=regimes,
            contrast=Contrast(
                estimate=contrast,
                se=se,
                interval=(
                    contrast - critical_value * se,
                    contrast + critical_value * se,
                ),
            ),
            covariance=tuple(
                tuple(float(value) for value in row) for row in covariance
            ),
            rows=Counts(len(frame), len(prepared), rows_dropped),
            subjects=Counts(
                subjects_input, len(subject_values), subjects_dropped
            ),
            diagnostics=summarize(
                self.estimand,
                self.policy,
                period_diagnostics,
                len(subject_values),
                iterations,
                trimmed,
            ),
            limitations=qualify(self.policy, subjects_dropped, trimmed),
            reference=reference,
            digests={"frame": fingerprint},
        )


def arrange(
    prepared: pandas.DataFrame, estimand: Estimand
) -> tuple[list[Any], list[Any], dict[str, numpy.ndarray]]:
    """The periods, the subjects and the panel as arrays.

    Args:
        prepared: The prepared panel.
        estimand: Names the columns.

    Returns:
        The periods in time order, the subjects in order (mixed types sort
        by type name, then by `repr`) and `tabulate`'s arrays.
    """
    periods = order(prepared, estimand.time)
    subjects = sorted(
        prepared[estimand.subject].drop_duplicates().tolist(),
        key=lambda value: (type(value).__name__, repr(value)),
    )
    return periods, subjects, tabulate(prepared, estimand, periods, subjects)


def confound(matrices: dict[str, numpy.ndarray], index: int) -> numpy.ndarray:
    """The covariates of a period's denominator propensity model.

    Args:
        matrices: The panel as arrays, from `tabulate`.
        index: Position of the period.

    Returns:
        Subjects by features: the treatment history before the period, the
        baseline covariates and the period's time-varying covariates.
    """
    return numpy.column_stack(
        (
            matrices["treatment"][:, :index],
            matrices["baseline"],
            matrices["time_varying"][:, index, :],
        )
    )


def restrict(
    prepared: pandas.DataFrame, estimand: Estimand, policy: Config
) -> tuple[pandas.DataFrame, Trimming | None]:
    """Drops the subjects a trimming rule puts outside the overlap band.

    Under `trimming="crump"` the denominator propensity of every period is
    fitted on every subject, as `accumulate` fits it; a subject whose
    fitted propensity in any period lies outside that period's band `[a, 1
    - a]` (`weighting.trim`) is dropped before the estimation fits again.

    Args:
        prepared: The prepared panel.
        estimand: Names the columns.
        policy: Supplies the rule and the fit and subject minimums.

    Returns:
        The kept panel and the trimming record; with `trimming="none"` the
        panel unchanged and None.

    Raises:
        ValueError: If fewer than `minimum_subjects` subjects are kept; the
            propensity fits raise their own.
    """
    if policy.trimming == "none":
        return prepared, None
    periods, subjects, matrices = arrange(prepared, estimand)
    outside = numpy.zeros(len(subjects), dtype=bool)
    thresholds = []
    for index in range(len(periods)):
        fitted, ignored = regress(
            confound(matrices, index), matrices["treatment"][:, index], policy
        )
        threshold = trim(fitted)
        thresholds.append(threshold)
        outside |= (fitted < threshold) | (fitted > 1.0 - threshold)
    dropped = {subjects[i] for i in numpy.flatnonzero(outside)}
    if len(subjects) - len(dropped) < policy.minimum_subjects:
        raise errors.InputError("propensity trimming left too few subjects")
    keep = ~prepared[estimand.subject].isin(dropped)
    return prepared.loc[keep].copy(), Trimming(
        policy.trimming,
        CRUMP,
        tuple(thresholds),
        len(dropped),
        int((~keep).sum()),
    )


def record(
    value: Any,
    rows: int,
    arms: tuple[int, int],
    numerator: numpy.ndarray,
    denominator: numpy.ndarray,
    cumulative: numpy.ndarray,
    policy: Config,
) -> Diagnostics:
    """Builds one period's diagnostics and checks its effective sample size.

    Args:
        value: The period's time value.
        rows: Number of subjects.
        arms: Treated and control subjects in the period.
        numerator: Fitted numerator propensities of the period.
        denominator: Fitted denominator propensities of the period.
        cumulative: Untruncated cumulative weights through the period.
        policy: Supplies the weight cap and the effective-sample-size floor.

    Returns:
        The period's diagnostics.

    Raises:
        ValueError: If the effective sample size of the truncated weights is
            below the policy minimum.
    """
    truncated = numpy.minimum(cumulative, policy.weight)
    period_diagnostic = Diagnostics(
        period=periodize(value),
        rows=rows,
        treated=arms[0],
        control=arms[1],
        denominator_propensity_min=float(numpy.min(denominator)),
        denominator_propensity_max=float(numpy.max(denominator)),
        numerator_propensity_min=float(numpy.min(numerator)),
        numerator_propensity_max=float(numpy.max(numerator)),
        truncated=float(numpy.mean(cumulative > policy.weight)),
        untruncated=float(numpy.max(cumulative)),
        weight=float(numpy.max(truncated)),
        ess=effective_sample_size(truncated),
    )
    if period_diagnostic.ess < policy.minimum_effective_sample_size:
        raise errors.InputError(
            f"period {value!r} has insufficient effective sample size"
        )
    return period_diagnostic


def accumulate(
    matrices: dict[str, numpy.ndarray],
    period_values: list[Any],
    rows: int,
    policy: Config,
) -> tuple[numpy.ndarray, list[Diagnostics], dict[str, int]]:
    """Multiplies the stabilized weight increments of every period.

    Args:
        matrices: The panel as arrays, from `tabulate`.
        period_values: Periods in time order.
        rows: Number of subjects.
        policy: The estimation policy.

    Returns:
        The untruncated cumulative weight per subject, the diagnostics of
        each period, and the numerator and denominator fit iterations of the
        final period.

    Raises:
        ValueError: If a period has fewer than `minimum_arm_rows` subjects in
            either arm; the propensity fits, the positivity check and
            `record` raise their own.
    """
    treatment = matrices["treatment"]
    cumulative = numpy.ones(rows, dtype=float)
    period_diagnostics: list[Diagnostics] = []
    iterations: dict[str, int] = {}
    for index, value in enumerate(period_values):
        current_treatment = treatment[:, index]
        treated_rows = int(numpy.sum(current_treatment == 1.0))
        control_rows = int(numpy.sum(current_treatment == 0.0))
        if (
            treated_rows < policy.minimum_arm_rows
            or control_rows < policy.minimum_arm_rows
        ):
            raise errors.InputError(
                f"period {value!r} has insufficient treatment support"
            )
        numerator, numerator_iterations = regress(
            treatment[:, :index], current_treatment, policy
        )
        denominator, denominator_iterations = regress(
            confound(matrices, index), current_treatment, policy
        )
        overlap(denominator, value, policy.clip)
        increment = numpy.where(
            current_treatment == 1.0,
            numerator / denominator,
            (1.0 - numerator) / (1.0 - denominator),
        )
        cumulative *= increment
        period_diagnostics.append(
            record(
                value,
                rows,
                (treated_rows, control_rows),
                numerator,
                denominator,
                cumulative,
                policy,
            )
        )
        if index == len(period_values) - 1:
            iterations = {
                "numerator": numerator_iterations,
                "denominator": denominator_iterations,
            }
    return cumulative, period_diagnostics, iterations


def compare(
    estimand: Estimand,
    policy: Config,
    matrices: dict[str, numpy.ndarray],
    cumulative: numpy.ndarray,
    critical_value: float,
) -> tuple[tuple[Estimate, Estimate], numpy.ndarray, Mapping[str, Any]]:
    """Estimates both regime means with the truncated final weights.

    Args:
        estimand: Names the target and comparator treatments.
        policy: The estimation policy.
        matrices: The panel as arrays, from `tabulate`.
        cumulative: Untruncated cumulative weight per subject.
        critical_value: Normal quantile of the confidence level.

    Returns:
        The target and comparator regime estimates, the 2 by 2 covariance of
        their means, and the independent recomputation.
    """
    treatment = matrices["treatment"]
    outcome = matrices["outcome"][:, -1]
    final_weights = numpy.minimum(cumulative, policy.weight)
    target_mask = numpy.all(treatment == estimand.target_treatment, axis=1)
    comparator_mask = numpy.all(
        treatment == estimand.comparator_treatment, axis=1
    )
    target = average(
        "always_treated"
        if estimand.target_treatment == 1
        else "always_control",
        estimand.target_treatment,
        target_mask,
        final_weights,
        outcome,
        policy,
        critical_value,
    )
    comparator = average(
        "always_treated"
        if estimand.comparator_treatment == 1
        else "always_control",
        estimand.comparator_treatment,
        comparator_mask,
        final_weights,
        outcome,
        policy,
        critical_value,
    )
    covariance = covary(
        target_mask,
        comparator_mask,
        final_weights,
        outcome,
        target,
        comparator,
    )
    reference = referee(
        target_mask,
        comparator_mask,
        final_weights,
        outcome,
        target,
        comparator,
        policy.reference,
    )
    return (target, comparator), covariance, reference


def summarize(
    estimand: Estimand,
    policy: Config,
    period_diagnostics: list[Diagnostics],
    subjects: int,
    iterations: dict[str, int],
    trimmed: Trimming | None = None,
) -> Mapping[str, Any]:
    """Describes the method, the fit and the weights of a run.

    Args:
        estimand: Names the target and comparator treatments.
        policy: Supplies the weight cap.
        period_diagnostics: The diagnostics of each period, in time order.
        subjects: Number of subjects analysed.
        iterations: Fit iterations of the final period.
        trimmed: `restrict`'s record; None when no trimming rule ran.

    Returns:
        The diagnostics document of the estimation, with `trimming` only
        when a trimming rule ran.
    """
    periods = len(period_diagnostics)
    described = {
        "method": "stabilized_treatment_history_ipw",
        "propensity_model": "deterministic_newton_logistic_with_ridge",
        "period_count": periods,
        "subject_count": subjects,
        "regime_history": {
            "target": [estimand.target_treatment] * periods,
            "comparator": [estimand.comparator_treatment] * periods,
        },
        "weight_truncation": {
            "maximum_weight": policy.weight,
            "fraction_truncated_final": period_diagnostics[-1].truncated,
        },
        "periods": [item.to_dict() for item in period_diagnostics],
        "fit_iterations_final_period": iterations,
        "time_ordering": "strictly_increasing_with_complete_follow_up",
    }
    if trimmed is not None:
        described["trimming"] = dataclasses.asdict(trimmed)
    return described


def qualify(
    policy: Config,
    subjects_dropped: int,
    trimmed: Trimming | None = None,
) -> Mapping[str, Any]:
    """States what the sequential estimate does not cover.

    Args:
        policy: Supplies the missingness policy.
        subjects_dropped: Subjects removed by the missingness policy and,
            when a trimming rule ran, by it.
        trimmed: `restrict`'s record; None when no trimming rule ran.

    Returns:
        The limitations document of the estimation, with `trimming` only
        when a trimming rule ran.
    """
    stated = {
        "regimes": (
            "static always-treated versus always-control histories only"
        ),
        "missingness": {
            "policy": policy.missingness,
            "subjects_dropped": subjects_dropped,
            "message": (
                "Complete-case deletion is not a missing-at-random "
                "proof; "
                "the declared assumptions must cover missingness."
            ),
        },
        "truncation": (
            "Hard cumulative-weight truncation trades variance for "
            "bias; "
            "the cap is recorded in policy and diagnostics."
        ),
        "uncertainty": (
            "Intervals include weighted outcome influence only; "
            "propensity-model uncertainty is not propagated."
        ),
        "unsupported": (
            "Dynamic regimes, intermittent follow-up, continuous "
            "treatment, "
            "g-computation, and marginal structural model "
            "contrasts are "
            "outside this bounded contract."
        ),
    }
    if trimmed is not None:
        stated["trimming"] = (
            f"{trimmed.subjects} subjects outside the {trimmed.rule} "
            "overlap band were dropped; the contrast is that of the "
            "remaining overlap population, which equals the full "
            "population's only when the effect does not vary with the "
            "covariates."
        )
    return stated
