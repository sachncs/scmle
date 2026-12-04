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
from scmle.evaluation.sequential.sandwich import Fit
from scmle.evaluation.sequential.sandwich import jackknife
from scmle.evaluation.sequential.sandwich import Stack
from scmle.evaluation.sequential.weighting import average
from scmle.evaluation.sequential.weighting import CRUMP
from scmle.evaluation.sequential.weighting import imprint
from scmle.evaluation.sequential.weighting import kish
from scmle.evaluation.sequential.weighting import overlap
from scmle.evaluation.sequential.weighting import periodize
from scmle.evaluation.sequential.weighting import predict
from scmle.evaluation.sequential.weighting import referee
from scmle.evaluation.sequential.weighting import regress
from scmle.evaluation.sequential.weighting import solve
from scmle.evaluation.sequential.weighting import trim

# The contrast of the two regime means, target minus comparator: its
# variance is `DIFFERENCE' covariance DIFFERENCE`.
DIFFERENCE = numpy.array([1.0, -1.0])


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
        cumulative, period_diagnostics, iterations, fits = accumulate(
            matrices, period_values, len(subject_values), self.policy
        )
        regimes, covariance, reference = compare(
            self.estimand,
            self.policy,
            matrices,
            (cumulative, fits),
            critical_value,
        )
        target, comparator = regimes
        contrast = target.estimate - comparator.estimate
        se = math.sqrt(max(float(DIFFERENCE @ covariance @ DIFFERENCE), 0.0))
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

    Under `trimming="crump"` every period's denominator propensity is
    fitted on every subject, as `accumulate` fits it, and a subject is
    dropped when, in some period, the fitted chance of the treatment
    either regime prescribes, given that regime's earlier treatment and
    the subject's covariates, lies outside the period's band `[a, 1 - a]`
    (`weighting.trim`, `select`). The estimation then fits again on the
    rest.

    Args:
        prepared: The prepared panel.
        estimand: Names the columns and the two regimes.
        policy: Supplies the rule and the fit and subject minimums.

    Returns:
        The kept panel and the trimming record; with `trimming="none"` the
        panel unchanged and None.

    Raises:
        InputError: If fewer than `minimum_subjects` subjects are kept; the
            propensity fits raise their own.
    """
    if policy.trimming == "none":
        return prepared, None
    ignored, subjects, matrices = arrange(prepared, estimand)
    outside, thresholds = select(
        matrices,
        policy,
        (estimand.target_treatment, estimand.comparator_treatment),
    )
    dropped = {subjects[i] for i in numpy.flatnonzero(outside)}
    if len(subjects) - len(dropped) < policy.minimum_subjects:
        raise errors.InputError("propensity trimming left too few subjects")
    keep = ~prepared[estimand.subject].isin(dropped)
    return prepared.loc[keep].copy(), Trimming(
        policy.trimming,
        CRUMP,
        thresholds,
        len(dropped),
        int((~keep).sum()),
    )


def select(
    matrices: dict[str, numpy.ndarray],
    policy: Config,
    regimes: tuple[int, int],
) -> tuple[numpy.ndarray, tuple[float, ...]]:
    """The subjects outside the Crump band of some period's regime chance.

    In each period the denominator propensity is fitted on every subject
    and the period's band `[a, 1 - a]` is Crump's (`weighting.trim`) on
    those fitted chances. The kept subjects are those whose chance of
    continuing each regime, the fitted propensity with the treatment
    history set to that regime's, lies inside every period's band; the
    product of a regime's chances, the inverse of its unstabilized
    weight, is then at least the product of the bands' `a` (or of their
    `1 - a` complements) over the periods.

    Evaluating the chances at the regimes' histories, not the observed
    one, keeps the rule from reading the subject's own earlier
    treatment: a band on the observed later propensity keeps treated and
    untreated subjects with different covariates and biases the
    contrast (on `worlds.regimes` panels, 0.80 against the truth 1.0).
    The kept population is defined by the covariate history alone. When
    earlier treatment does not move the time-varying covariates, as on
    `worlds.regimes` panels, it is a population fixed before treatment
    and the contrast is its causal contrast, equal to the full
    population's when the effect does not vary with those covariates.
    When earlier treatment does move them, the selection reads
    post-treatment covariates and the kept contrast is not that of a
    population fixed before treatment; the limitations say so.

    Args:
        matrices: The panel as arrays, from `tabulate`.
        policy: Supplies the fit bounds.
        regimes: The target and comparator treatment values.

    Returns:
        A flag per subject, true when some period's regime chance lies
        outside that period's band, and the band's `a` of each period in
        time order.
    """
    treatment = matrices["treatment"]
    outside = numpy.zeros(len(treatment), dtype=bool)
    thresholds = []
    for index in range(treatment.shape[1]):
        covariates = confound(matrices, index)
        coefficients, ignored = solve(covariates, treatment[:, index], policy)
        threshold = trim(predict(covariates, coefficients))
        thresholds.append(threshold)
        for value in regimes:
            history = covariates.copy()
            history[:, :index] = float(value)
            chance = predict(history, coefficients)
            outside |= (chance < threshold) | (chance > 1.0 - threshold)
    return outside, tuple(thresholds)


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
        ess=kish(truncated),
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
) -> tuple[numpy.ndarray, list[Diagnostics], dict[str, int], list[Fit]]:
    """Multiplies the stabilized weight increments of every period.

    Args:
        matrices: The panel as arrays, from `tabulate`.
        period_values: Periods in time order.
        rows: Number of subjects.
        policy: The estimation policy.

    Returns:
        The untruncated cumulative weight per subject, the diagnostics of
        each period, the numerator and denominator fit iterations of the
        final period, and every period's two fitted models (for
        `sandwich.jackknife`).

    Raises:
        ValueError: If a period has fewer than `minimum_arm_rows` subjects in
            either arm; the propensity fits, the positivity check and
            `record` raise their own.
    """
    treatment = matrices["treatment"]
    cumulative = numpy.ones(rows, dtype=float)
    period_diagnostics: list[Diagnostics] = []
    iterations: dict[str, int] = {}
    fits: list[Fit] = []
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
        confounders = confound(matrices, index)
        denominator, denominator_iterations = regress(
            confounders, current_treatment, policy
        )
        overlap(denominator, value, policy.clip)
        fits.append(Fit(treatment[:, :index], current_treatment, numerator, 1))
        fits.append(Fit(confounders, current_treatment, denominator, -1))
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
    return cumulative, period_diagnostics, iterations, fits


def compare(
    estimand: Estimand,
    policy: Config,
    matrices: dict[str, numpy.ndarray],
    weighting: tuple[numpy.ndarray, list[Fit]],
    critical_value: float,
) -> tuple[tuple[Estimate, Estimate], numpy.ndarray, Mapping[str, Any]]:
    """Estimates both regime means with the truncated final weights.

    Args:
        estimand: Names the target and comparator treatments.
        policy: The estimation policy.
        matrices: The panel as arrays, from `tabulate`.
        weighting: The untruncated cumulative weight per subject and the
            propensity models it multiplies, from `accumulate`.
        critical_value: Normal quantile of the confidence level.

    Returns:
        The target and comparator regime estimates, the 2 by 2 covariance
        of their means (`sandwich.jackknife`: the sandwich with propensity
        estimation included, corrected for small samples), and the
        independent recomputation.
    """
    cumulative, fits = weighting
    treatment = matrices["treatment"]
    outcome = matrices["outcome"][:, -1]
    final_weights = numpy.minimum(cumulative, policy.weight)
    masks = tuple(
        numpy.all(treatment == value, axis=1)
        for value in (estimand.target_treatment, estimand.comparator_treatment)
    )
    regimes = tuple(
        average(
            "always_treated" if value == 1 else "always_control",
            value,
            mask,
            final_weights,
            outcome,
            policy,
            critical_value,
        )
        for value, mask in zip(
            (estimand.target_treatment, estimand.comparator_treatment),
            masks,
            strict=True,
        )
    )
    means = (regimes[0].estimate, regimes[1].estimate)
    influence = jackknife(
        Stack(fits, masks, cumulative, policy.weight, outcome, means)
    )
    covariance = influence.T @ influence
    target, comparator = (
        dataclasses.replace(
            regime,
            standard_error=math.sqrt(covariance[index, index]),
            interval=(
                regime.estimate
                - critical_value * math.sqrt(covariance[index, index]),
                regime.estimate
                + critical_value * math.sqrt(covariance[index, index]),
            ),
        )
        for index, regime in enumerate(regimes)
    )
    reference = referee(
        masks[0],
        masks[1],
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
            "Intervals are M-estimation sandwich intervals that propagate "
            "the estimation of every numerator and denominator propensity "
            "model (Lunceford and Davidian 2004), with the HC3 "
            "small-sample correction (the one-step jackknife of the "
            "estimating equations); the weight cap and any trimming "
            "rule's kept subjects are treated as fixed."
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
            f"{trimmed.subjects} subjects were dropped whose fitted chance "
            "of continuing either regime, in some period, lay outside the "
            f"{trimmed.rule} overlap band of that period's propensity; the "
            "contrast is that of the remaining population, defined by the "
            "covariate history. It is the causal contrast of a population "
            "fixed before treatment only when earlier treatment does not "
            "affect the time-varying covariates, and equals the full "
            "population's only when the effect does not vary with the "
            "covariates. The trimming selection is treated as fixed in the "
            "intervals."
        )
    return stated
