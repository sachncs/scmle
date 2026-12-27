"""The continuous-treatment generalized-propensity-weighted effect.

Uncertainty. The weights are density ratios, not precision weights, so the
model-based covariance ``s^2 (X'WX)^-1`` used before understated the slope's
spread: on the C3 calibration world (400 rows, `Var(a) / Var(a | x) =
1.36`) it covered 0.74 against 0.95 (plan claim C3 R4). The covariance is
now the sandwich of the stacked estimating equations (Stefanski and Boos
2002, The American Statistician 56(1), 29-38) of the marginal treatment
mean and variance, the Gaussian treatment model (its coefficients and
residual variance) and the weighted dose-response regression, so the
estimated generalized propensity score is propagated.

Tails. For a Gaussian treatment model with marginal variance `tau^2` and
conditional variance `sigma^2`, the stabilised weight's k-th moment given
the confounders is finite only when ``tau^2 / sigma^2 < k / (k - 1)``, so a
fit whose estimated ratio reaches `TAIL` = 4 / 3 is refused. That bound is
necessary, not sufficient: over unbounded confounders the unconditional
moment needs more (see `TAIL`): with Gaussian confounders an accepted fit
whose ratio exceeds 16 / 15 has weights without a finite fourth moment, so
its sandwich is noisy and coverage is an empirical claim.
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any

import numpy
from scipy import linalg
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import (
    MIN_EFFECTIVE_SAMPLE_SIZE,
)
from scmle.evaluation.parameter_estimation.declaration import (
    MIN_TREATMENT_LEVELS,
)
from scmle.evaluation.parameter_estimation.declaration import SCALE_FLOOR
from scmle.evaluation.parameter_estimation.inputs import clustering
from scmle.evaluation.parameter_estimation.inputs import validate
from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)

# The refusal bound on the marginal-over-conditional treatment variance
# ratio R = tau^2 / sigma^2. E[w^k | x] is an integral of exp(-k (a - m)^2 /
# (2 tau^2) + (k - 1) (a - mu(x))^2 / (2 sigma^2)), finite iff k / tau^2 >
# (k - 1) / sigma^2, that is R < k / (k - 1); k = 4 gives 4 / 3, the
# conditional fourth moment the sandwich's own variance needs. The bound is
# necessary only. When the confounders are jointly Gaussian with the
# treatment, the unconditional E[w^k] adds the integral over x, and the
# quadratic form in (a, x) is positive definite iff R < k^2 / (k^2 - 1):
# 4 / 3 is then where the second moment ends, the fourth needs R < 16 / 15,
# and on the C3 world (R = 1.16) moments exist only below order 2.69. A
# stricter bound would refuse that world; it is left to the evidence.
TAIL = 4.0 / 3.0

EVIDENCE = (
    "generalized_propensity_density_diagnostics",
    "weight_effective_sample_size",
    "independent_reference_calculation",
)
CAPABILITY_LIMITS = (
    "normal conditional treatment density is required",
    "linear dose-response is required",
    "weights without a finite conditional fourth moment are refused",
    (
        "nonlinear dose-response is unsupported; continuous_aipw_ate is "
        "the doubly robust estimator"
    ),
)
LIMITS = (
    "positivity is diagnosed but not proven",
    "normal conditional treatment density is imposed",
    "linear dose-response is imposed",
    "weights without a finite conditional fourth moment are refused",
    (
        "nonlinear dose-response is unsupported; continuous_aipw_ate is "
        "the doubly robust estimator"
    ),
)


def reweight(
    matrix: numpy.ndarray,
    values: numpy.ndarray,
    policy: Config,
    estimand: Estimand,
    cluster_values: numpy.ndarray | None,
) -> Fit:
    """Fits the continuous-treatment inverse-probability-weighted effect.

    Args:
        matrix: Feature matrix of the kept rows.
        values: Outcome vector.
        policy: Estimator policy with a treatment position.
        estimand: Scientific estimand.
        cluster_values: Cluster labels of the kept rows, or None.

    Returns:
        The fitted quantities for the intercept and the dose-response slope;
        intervals and p-values refer to Student's t on `Equations.dof`.

    Raises:
        ValueError: If the policy has no treatment position.
    """
    if policy.treatment is None:
        raise errors.InputError(
            "continuous_ipw_ate requires treatment_position"
        )
    coefficients, covariance, diagnostics = dosage(
        matrix,
        values,
        policy.treatment,
        policy,
        cluster_values,
    )
    reference = recompute(
        matrix,
        values,
        policy.treatment,
        policy,
        coefficients,
        cluster_values,
    )
    treatment_name = estimand.features[policy.treatment]
    names = ("intercept", f"{treatment_name}_dose_response_slope")
    likelihood = "gaussian"
    dof = diagnostics["degrees_of_freedom"]
    pivot = stats.t.ppf(0.5 + policy.confidence / 2.0, dof)
    p_values = 2.0 * stats.t.sf(
        numpy.abs(coefficients)
        / numpy.maximum(numpy.sqrt(numpy.diag(covariance)), 1e-15),
        dof,
    )
    diagnostics = {
        **diagnostics,
        "likelihood": likelihood,
        "treatment_name": treatment_name,
        "treatment_position": policy.treatment,
        "estimand_interpretation": (
            "the slope is the marginal outcome change for a one-unit "
            "increase in continuous treatment under the declared "
            "linear dose-response and generalized-propensity-density "
            "assumptions"
        ),
    }
    return Fit(
        names,
        coefficients,
        covariance,
        diagnostics,
        reference,
        likelihood,
        pivot,
        p_values,
    )


def density(
    treatment: numpy.ndarray, confounders: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, float]:
    """Fits the conditional Gaussian density of a continuous treatment.

    Args:
        treatment: The continuous treatment values.
        confounders: The non-treatment feature columns.

    Returns:
        The conditional mean, the residuals and the residual scale of the
        linear treatment model.

    Raises:
        ValueError: If the density design is rank deficient, the model has no
            residual degrees of freedom, or the residual scale is not
            positive.
    """
    density_design = numpy.column_stack(
        (numpy.ones(len(confounders)), confounders)
    )
    if numpy.linalg.matrix_rank(density_design) != density_design.shape[1]:
        raise errors.InputError(
            "continuous treatment density design matrix is rank deficient"
        )
    density_coefficients, residual_sum, rank, singular_values = (
        numpy.linalg.lstsq(density_design, treatment, rcond=None)
    )
    del residual_sum, singular_values
    if rank != density_design.shape[1]:
        raise errors.InputError(
            "continuous treatment density model is not identifiable"
        )
    conditional_mean = density_design @ density_coefficients
    density_residuals = treatment - conditional_mean
    residual_degrees = len(treatment) - density_design.shape[1]
    if residual_degrees < 1:
        raise errors.InputError(
            "continuous treatment density model needs residual degrees of "
            "freedom"
        )
    conditional_scale = float(
        numpy.sqrt(numpy.sum(density_residuals**2) / residual_degrees)
    )
    if not math.isfinite(conditional_scale) or conditional_scale <= SCALE_FLOOR:
        raise errors.InputError(
            "continuous treatment density has non-positive residual scale"
        )
    return conditional_mean, density_residuals, conditional_scale


def dosage(
    matrix: numpy.ndarray,
    values: numpy.ndarray,
    treatment_position: int,
    policy: Config,
    clusters: numpy.ndarray | None,
) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any]]:
    """Estimates a linear continuous-treatment effect with GPS weights.

    The generalized propensity score is a conditional Gaussian treatment
    density estimated from the declared non-treatment features. Stabilized
    density-ratio weights then define a weighted marginal dose-response
    regression, whose covariance is the stacked sandwich of `Equations`.
    The reported treatment slope is a one-unit marginal effect,
    not a claim about an arbitrary nonlinear dose-response curve. The weights
    are capped at `policy.continuous_weight_cap`.

    Args:
        matrix: Complete numeric feature matrix.
        values: Complete numeric outcomes.
        treatment_position: Column containing the continuous treatment.
        policy: Supplies the weight cap and the covariance kind.
        clusters: Optional independent sampling-unit labels.

    Returns:
        The weighted intercept and dose-response slope, their covariance
        matrix, and a diagnostics dictionary.

    Raises:
        ValueError: If treatment support, density fitting, or weighted
            regression is not identifiable.
    """
    treatment = matrix[:, treatment_position]
    raw_weights, overlap, residual_degrees, conditional_scale = weigh(
        matrix, treatment_position
    )
    weights, weight_diagnostics = cap(raw_weights, policy)
    coefficients = dose(treatment, values, weights)
    influence = Equations.influence(
        matrix,
        treatment_position,
        values,
        (weights, raw_weights <= policy.cap),
        coefficients,
    )
    covariance = Equations.covariance(influence, policy.covariance, clusters)
    dof = Equations.dof(influence, policy.covariance, clusters)
    diagnostics: dict[str, Any] = {
        "converged": True,
        "iterations": 1,
        "estimator_family": "causal_continuous_ipw",
        "method": "stabilized_generalized_propensity_weighted_regression",
        "uncertainty_method": (
            "stacked_estimating_equation_sandwich"
            if policy.covariance == "iid"
            else "clustered_stacked_estimating_equation_sandwich"
        ),
        "nuisance_model_uncertainty": "propagated",
        "degrees_of_freedom": dof,
        "treatment_density_model": {
            "method": "ordinary_least_squares_gaussian_density",
            "conditional_mean_features": "all_declared_non_treatment_features",
            "residual_degrees_of_freedom": residual_degrees,
            "residual_scale": conditional_scale,
        },
        "overlap": overlap,
        "weights": weight_diagnostics,
        "capability": {
            "status": "experimental",
            "name": "continuous_treatment_effect",
            "contract": "linear_marginal_dose_response",
            "assumptions": list(policy.continuous_treatment_assumptions),
            "evidence": list(EVIDENCE),
            "limitations": list(CAPABILITY_LIMITS),
        },
        "limitations": list(LIMITS),
    }
    if policy.covariance == "clustered":
        diagnostics["cluster_uncertainty"] = clustering(clusters)
    return coefficients, covariance, diagnostics


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Overlap:
    """The overlap evidence of a conditional Gaussian treatment density.

    Attributes:
        treatment: The continuous treatment values.
        scale: The marginal treatment standard deviation.
        ratio: The marginal over conditional treatment variance.
        residuals: The treatment density model's residual of every row.
        conditional: The residual scale of the treatment density model.
        logdensity: The log conditional treatment density of every row.
    """

    treatment: numpy.ndarray
    scale: float
    ratio: float
    residuals: numpy.ndarray
    conditional: float
    logdensity: numpy.ndarray

    def describe(self) -> dict[str, Any]:
        """The overlap record of the weights.

        Returns:
            The treatment range, count of distinct values, marginal mean and
            standard deviation, variance ratio, conditional residual scale,
            quantiles of the standardized absolute residuals and the range of
            the conditional density, marked as diagnosed, not proven.
        """
        density = numpy.exp(self.logdensity)
        return {
            "status": "diagnosed_not_proven",
            "treatment_min": float(numpy.min(self.treatment)),
            "treatment_max": float(numpy.max(self.treatment)),
            "unique_treatment_values": len(numpy.unique(self.treatment)),
            "marginal_treatment_mean": float(numpy.mean(self.treatment)),
            "marginal_treatment_sd": self.scale,
            "variance_ratio": self.ratio,
            "conditional_treatment_residual_sd": self.conditional,
            "conditional_standardized_residual_quantiles": [
                float(item)
                for item in numpy.quantile(
                    numpy.abs(self.residuals) / self.conditional,
                    (0.5, 0.9, 0.99, 1.0),
                )
            ],
            "conditional_density_min": float(numpy.min(density)),
            "conditional_density_max": float(numpy.max(density)),
        }


def weigh(
    matrix: numpy.ndarray, treatment_position: int
) -> tuple[numpy.ndarray, Mapping[str, Any], int, float]:
    """Computes the uncapped stabilized density-ratio weights.

    The generalized propensity score is a conditional Gaussian treatment
    density estimated from the non-treatment features; each weight is the
    marginal treatment density over the conditional one.

    Args:
        matrix: Complete numeric feature matrix.
        treatment_position: Column containing the continuous treatment.

    Returns:
        The uncapped weights, the overlap record, the residual degrees of
        freedom and the residual scale of the treatment density model.

    Raises:
        ValueError: If the treatment has fewer than four distinct values or
            no variance, the marginal over conditional treatment variance
            reaches `TAIL`, or the weights are not finite and positive.
            Errors from the density fit propagate.
    """
    treatment = matrix[:, treatment_position]
    unique_treatment = numpy.unique(treatment)
    if len(unique_treatment) < MIN_TREATMENT_LEVELS:
        raise errors.InputError(
            "continuous_ipw_ate needs at least four distinct treatment values"
        )
    marginal_scale = float(numpy.std(treatment, ddof=1))
    if not math.isfinite(marginal_scale) or marginal_scale <= SCALE_FLOOR:
        raise errors.InputError(
            "continuous_ipw_ate needs positive treatment variance"
        )
    confounders = numpy.delete(matrix, treatment_position, axis=1)
    conditional_mean, density_residuals, conditional_scale = density(
        treatment, confounders
    )
    residual_degrees = len(treatment) - (1 + confounders.shape[1])
    ratio = (marginal_scale / conditional_scale) ** 2
    if ratio >= TAIL:
        logger.info(
            "continuous_ipw_ate refused: variance ratio %.3f reaches %.3f",
            ratio,
            TAIL,
        )
        raise errors.InputError(
            "continuous_ipw_ate weights have no finite fourth moment: the "
            f"treatment variance ratio {ratio:.3f} reaches {TAIL:.3f}"
        )
    log_marginal_density = stats.norm.logpdf(
        treatment, loc=float(numpy.mean(treatment)), scale=marginal_scale
    )
    log_conditional_density = stats.norm.logpdf(
        treatment, loc=conditional_mean, scale=conditional_scale
    )
    log_weight = log_marginal_density - log_conditional_density
    raw_weights = numpy.exp(numpy.clip(log_weight, -745.0, 709.0))
    if not numpy.isfinite(raw_weights).all() or numpy.any(raw_weights <= 0.0):
        raise errors.InputError(
            "continuous treatment density weights are invalid"
        )
    overlap = Overlap(
        treatment=treatment,
        scale=marginal_scale,
        ratio=ratio,
        residuals=density_residuals,
        conditional=conditional_scale,
        logdensity=log_conditional_density,
    ).describe()
    return raw_weights, overlap, residual_degrees, conditional_scale


def cap(
    raw_weights: numpy.ndarray, policy: Config
) -> tuple[numpy.ndarray, Mapping[str, Any]]:
    """Caps the weights and checks their effective sample size.

    Args:
        raw_weights: Uncapped stabilized density-ratio weights.
        policy: Supplies the weight cap.

    Returns:
        The capped weights and the weight record.

    Raises:
        ValueError: If the capped weights leave fewer than two effective
            observations.
    """
    weights = numpy.minimum(raw_weights, policy.cap)
    capped = raw_weights > policy.cap
    effective_sample_size = float(
        numpy.sum(weights) ** 2 / numpy.sum(weights**2)
    )
    if effective_sample_size < MIN_EFFECTIVE_SAMPLE_SIZE:
        raise errors.InputError(
            "continuous treatment weights leave fewer than two effective "
            "observations"
        )
    record = {
        "raw_min": float(numpy.min(raw_weights)),
        "raw_max": float(numpy.max(raw_weights)),
        "capped_min": float(numpy.min(weights)),
        "capped_max": float(numpy.max(weights)),
        "cap": policy.cap,
        "fraction_capped": float(numpy.mean(capped)),
        "quantiles": [
            float(item)
            for item in numpy.quantile(weights, (0.0, 0.5, 0.9, 0.99, 1.0))
        ],
        "effective_sample_size": effective_sample_size,
        "effective_sample_fraction": effective_sample_size / len(weights),
        "normalization": "stabilized_marginal_over_conditional_density",
    }
    return weights, record


def dose(
    treatment: numpy.ndarray,
    values: numpy.ndarray,
    weights: numpy.ndarray,
) -> numpy.ndarray:
    """Fits the weighted marginal dose-response regression.

    Args:
        treatment: The continuous treatment values.
        values: Complete numeric outcomes.
        weights: Capped stabilized density-ratio weights.

    Returns:
        The weighted intercept and dose-response slope.

    Raises:
        ValueError: If the weighted design is rank deficient.
    """
    dose_design = numpy.column_stack((numpy.ones(len(treatment)), treatment))
    weighted_design = dose_design * numpy.sqrt(weights)[:, None]
    weighted_outcome = values * numpy.sqrt(weights)
    if numpy.linalg.matrix_rank(weighted_design) != weighted_design.shape[1]:
        raise errors.InputError(
            "weighted dose-response design is rank deficient"
        )
    coefficients: numpy.ndarray = numpy.linalg.solve(
        weighted_design.T @ weighted_design,
        weighted_design.T @ weighted_outcome,
    )
    return coefficients


class Equations:
    """Stacked estimating equations of the GPS-weighted dose response.

    The nuisance parameters are the marginal treatment mean `m` and
    variance `tau^2`, the treatment model's coefficients `alpha` and its
    residual variance `sigma^2`; the target is the dose-response
    coefficients `b`. With ``psi_i = w_i D_i (y_i - D_i b)`` and
    ``H = mean(w D D')``, the influence of `b` is

        H^-1 [psi_i + G phi_i],  G = mean(D_i r_i dw_i / d eta'),

    where `phi_i` is the influence of the nuisance parameters `eta` (Newey
    and McFadden 1994, Handbook of Econometrics 4, section 6, for the
    two-step correction). A capped weight does not move with `eta`, so its
    row contributes nothing to `G`.
    """

    @classmethod
    def influence(
        cls,
        matrix: numpy.ndarray,
        position: int,
        values: numpy.ndarray,
        weighting: tuple[numpy.ndarray, numpy.ndarray],
        coefficients: numpy.ndarray,
    ) -> numpy.ndarray:
        """Builds the per-row influence of the dose-response coefficients.

        Args:
            matrix: Complete numeric feature matrix.
            position: Column containing the continuous treatment.
            values: Complete numeric outcomes.
            weighting: The capped weights, and whether each row's weight
                lies under the cap (and so moves with the nuisance fit).
            coefficients: The fitted intercept and slope.

        Returns:
            Rows by two influence values, scaled so that their mean square
            over the row count is the covariance; the regression residuals
            are leverage-corrected as in HC3.
        """
        weights, live = weighting
        treatment = matrix[:, position]
        confounders = numpy.delete(matrix, position, axis=1)
        ignored, residuals, scale = density(treatment, confounders)
        rows = len(treatment)
        design = numpy.column_stack((numpy.ones(rows), confounders))
        mean = float(numpy.mean(treatment))
        spread = float(numpy.var(treatment, ddof=1))
        variance = scale**2
        centred = treatment - mean
        nuisance = numpy.column_stack(
            (
                centred,
                centred**2 - spread,
                (design * residuals[:, None])
                @ numpy.linalg.inv(design.T @ design / rows),
                residuals**2 - variance,
            )
        )
        slopes = (
            numpy.column_stack(
                (
                    centred / spread,
                    centred**2 / (2 * spread**2) - 1 / (2 * spread),
                    -design * (residuals / variance)[:, None],
                    -(residuals**2) / (2 * variance**2) + 1 / (2 * variance),
                )
            )
            * (weights * live)[:, None]
        )
        dose_design = numpy.column_stack((numpy.ones(rows), treatment))
        hessian = dose_design.T @ (weights[:, None] * dose_design) / rows
        bread = numpy.linalg.inv(hessian)
        error = values - dose_design @ coefficients
        leverage = (
            weights
            * numpy.einsum("ij,jk,ik->i", dose_design, bread, dose_design)
            / rows
        )
        adjusted = error / numpy.maximum(1.0 - leverage, 1e-12)
        scores = dose_design * (weights * adjusted)[:, None]
        cross = (dose_design * error[:, None]).T @ slopes / rows
        result: numpy.ndarray = (scores + nuisance @ cross.T) @ bread.T
        return result

    @classmethod
    def units(
        cls,
        influence: numpy.ndarray,
        kind: str,
        clusters: numpy.ndarray | None,
    ) -> numpy.ndarray:
        """Groups the per-row influence into independent sampling units.

        Args:
            influence: Rows by coefficients influence values.
            kind: ``iid`` or ``clustered``.
            clusters: Cluster label of every row, for ``clustered``.

        Returns:
            The rows themselves, or for ``clustered`` the influence summed
            within each cluster, in first-appearance order.

        Raises:
            ValueError: If clustered covariance has no labels or fewer
                than two clusters.
        """
        if kind != "clustered":
            return influence
        labels = validate(
            None if clusters is None else clusters.tolist(), len(influence)
        )
        if labels is None:
            raise errors.InputError("cluster labels are required")
        sums = numpy.asarray(
            [
                influence[labels == label].sum(axis=0)
                for label in dict.fromkeys(labels.tolist())
            ]
        )
        if len(sums) < MIN_CLUSTERS:
            raise errors.InputError(
                "clustered covariance needs at least two clusters"
            )
        return sums

    @classmethod
    def covariance(
        cls,
        influence: numpy.ndarray,
        kind: str,
        clusters: numpy.ndarray | None,
    ) -> numpy.ndarray:
        """Turns the per-row influence into a covariance matrix.

        Args:
            influence: Rows by coefficients influence values.
            kind: ``iid`` or ``clustered``.
            clusters: Cluster label of every row, for ``clustered``.

        Returns:
            ``sum_u IF_u IF_u' / n^2`` over the sampling units of `units`;
            clustered, times the finite-sample factor
            ``G / (G - 1) * (n - 1) / (n - k)`` of `linear.covariance`.
        """
        rows, width = influence.shape
        found = cls.units(influence, kind, clusters)
        count = len(found)
        correction = (
            count / (count - 1) * (rows - 1) / max(rows - width, 1)
            if kind == "clustered"
            else 1.0
        )
        result: numpy.ndarray = correction * found.T @ found / rows**2
        return result

    @classmethod
    def dof(
        cls,
        influence: numpy.ndarray,
        kind: str,
        clusters: numpy.ndarray | None,
    ) -> float:
        """Finds the Satterthwaite degrees of freedom of the variances.

        A variance estimated as ``sum_u f_u^2`` has about
        ``(sum_u f_u^2)^2 / sum_u f_u^4`` degrees of freedom (the
        moment-matched chi-square of Satterthwaite 1946, Biometrics
        Bulletin 2(6), 110-114, for a sum of independent variance
        estimates, here counting each unit's ``f_u^2`` as one on a single
        degree of freedom, as `rd` does for its intercepts). Density
        ratio weights put most of the influence on a few rows, so this is
        far below the row count: on the C3 dose world at a variance ratio
        of 1.16 its median is 15 for 400 rows, and Student's t on it
        raised the 1500-trial coverage from 0.919 to 0.937.

        Args:
            influence: Rows by coefficients influence values.
            kind: ``iid`` or ``clustered``.
            clusters: Cluster label of every row, for ``clustered``.

        Returns:
            The smallest degrees of freedom over the coefficients.
        """
        found = cls.units(influence, kind, clusters)
        squares = found**2
        return float(
            numpy.min(squares.sum(axis=0) ** 2 / (squares**2).sum(axis=0))
        )


def recompute(
    matrix: numpy.ndarray,
    values: numpy.ndarray,
    treatment_position: int,
    policy: Config,
    coefficients: numpy.ndarray,
    clusters: numpy.ndarray | None,
) -> dict[str, Any]:
    """Recomputes the GPS-weighted dose-response with dense linear algebra.

    This reference intentionally uses a separate least-squares and normal
    equation calculation from :func:`dosage`. It verifies
    the point estimate, while the primary fit separately records covariance
    and overlap evidence.

    Args:
        matrix: Complete numeric feature matrix.
        values: Complete numeric outcomes.
        treatment_position: Column containing the continuous treatment.
        policy: Supplies the weight cap and the reference tolerance.
        coefficients: Intercept and slope from the primary fit.
        clusters: Optional cluster labels; only their presence is recorded.

    Returns:
        A dictionary with the method name, the largest absolute difference
        from `coefficients`, the reference slope, whether clusters were
        supplied, and ``passed``, True when the difference is within ten
        times the policy's reference tolerance.  The dense solver raises
        its own error if the weighted system is singular or not positive
        definite.
    """
    treatment = matrix[:, treatment_position]
    confounders = numpy.delete(matrix, treatment_position, axis=1)
    density_design = numpy.column_stack(
        (numpy.ones(len(confounders)), confounders)
    )
    density_coefficients = numpy.linalg.lstsq(
        density_design, treatment, rcond=None
    )[0]
    conditional_mean = density_design @ density_coefficients
    residual_degrees = len(treatment) - density_design.shape[1]
    conditional_scale = float(
        numpy.sqrt(
            numpy.sum((treatment - conditional_mean) ** 2)
            / max(residual_degrees, 1)
        )
    )
    marginal_scale = float(numpy.std(treatment, ddof=1))
    log_weights = stats.norm.logpdf(
        treatment, numpy.mean(treatment), marginal_scale
    ) - stats.norm.logpdf(treatment, conditional_mean, conditional_scale)
    weights = numpy.minimum(
        numpy.exp(numpy.clip(log_weights, -745.0, 709.0)),
        policy.cap,
    )
    dose_design = numpy.column_stack((numpy.ones(len(treatment)), treatment))
    information = dose_design.T @ (weights[:, None] * dose_design)
    right_hand_side = dose_design.T @ (weights * values)
    reference = linalg.solve(information, right_hand_side, assume_a="pos")
    difference = float(numpy.max(numpy.abs(reference - coefficients)))
    return {
        "method": "scipy.linalg.solve:dense_stabilized_gps_regression",
        "max_absolute_difference": difference,
        "reference_dose_response_slope": float(reference[1]),
        "clustered_reference": clusters is not None,
        "passed": difference <= policy.reference * 10,
    }
