"""The doubly robust continuous-treatment dose-response slope.

Method. Kennedy, Ma, McHugh and Small (2017), "Non-parametric methods for
doubly robust estimation of continuous treatment effects", JRSS-B 79(4),
1229-1245 (read: arXiv:1507.00747v3, sections 2-3, Theorem 1 and its
proof). Their pseudo-outcome (section 3.1, after Theorem 1)

    xi = (y - mu(x, a)) / pi(a | x) * mean_k pi(a | x_k) + mean_k mu(x_k, a)

has conditional mean `theta(a) = E[mu(X, a)]` given `A = a` when either the
conditional treatment density `pi` or the outcome regression `mu` is
correct, not necessarily both; the marginal density is the empirical average
of the conditional one over the covariates, as in their estimator. Step 2 of
their procedure regresses `xi` on the treatment by any regression method;
here that regression is ordinary least squares on `(1, a)`, so the target is
the linear projection of `theta(a)` under the marginal treatment law, which
is the dose-response slope when the curve is linear. Their asymptotic theory
is for a local-linear kernel second step; the parametric second step and its
variance below are this module's own derivation, checked by simulation and
against leave-one-out refits, not results of the paper.

Nuisance models: `pi` is the Gaussian linear treatment model of
`continuous.Density`, `mu` an ordinary least-squares regression of the
outcome on the treatment and the confounders.

Uncertainty. The covariance is the sandwich of the stacked estimating
equations (Stefanski and Boos 2002, The American Statistician 56(1), 29-38)
of both nuisance fits and the pseudo-outcome regression. The per-row
influence adds to the pseudo-outcome score the two-step corrections of the
treatment-model and outcome-model coefficients (Newey and McFadden 1994,
Handbook of Econometrics 4, section 6) and the projections of the two
covariate averages, `mean_k pi(a | x_k)` and `mean_k mu(x_k, a)` (the last is
the extra term of Kennedy et al.'s Theorem 1). Intervals use Student's t on
the Satterthwaite degrees of freedom of `continuous.Equations.dof`.

Tails. The pseudo-outcome still carries density-ratio weights, so the
refusal at a treatment variance ratio of `continuous.TAIL` applies, and
weights are capped at `Config.cap` like the plain weighted estimator.

Calibration (tests/unit/test_unit_parameterrobust.py, 400 rows, ratio 1.16).
With both nuisance models right the interval covers at the nominal 0.95
(1000 trials), against 0.937 for the plain weighted estimator; with the
treatment model wrong the slope stays unbiased and covers nominally, where
the weighted estimator is biased. With the outcome model wrong the slope
stays unbiased but the interval is liberal (0.86 to 0.90 over 300 trials):
the weights multiply the outcome model's error, and with Gaussian
confounders they have fewer than three finite moments at this ratio (see
`continuous.TAIL`), so the sandwich is noisy and does not improve with rows.
"""

from collections.abc import Iterator
import dataclasses
import logging
import math
from typing import Any

import numpy
from scipy import linalg
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.continuous import Density
from scmle.evaluation.parameter_estimation.continuous import Equations
from scmle.evaluation.parameter_estimation.continuous import TAIL
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import (
    MIN_EFFECTIVE_SAMPLE_SIZE,
)
from scmle.evaluation.parameter_estimation.declaration import (
    MIN_TREATMENT_LEVELS,
)
from scmle.evaluation.parameter_estimation.declaration import SCALE_FLOOR
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)

# The marginal density and its derivatives are sums over all row pairs.
# They are taken in blocks of rows so that one block of the pair matrix
# holds at most 2^22 float64 cells (32 MiB), whatever the row count; the
# result does not depend on the block size.
CELLS = 2**22

EVIDENCE = (
    "doubly_robust_pseudo_outcome",
    "generalized_propensity_density_diagnostics",
    "weight_effective_sample_size",
    "independent_reference_calculation",
)
LIMITS = (
    "positivity is diagnosed but not proven",
    "normal conditional treatment density is the treatment model",
    "linear outcome regression is the outcome model",
    "consistent when either nuisance model is correct, not necessarily both",
    "the slope is the linear projection of the dose-response curve",
    "weights without a finite conditional fourth moment are refused",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Kernel:
    """Sums of the Gaussian treatment density over pairs of rows.

    Cell `(k, j)` is `pi(a_j | x_k)`, the treatment model's density of row
    `j`'s treatment at row `k`'s covariates.

    Attributes:
        treatment: The treatment of every row.
        design: The treatment model's design, an intercept and the
            confounders.
        coefficients: The treatment model's coefficients.
        variance: The treatment model's residual variance.
    """

    treatment: numpy.ndarray
    design: numpy.ndarray
    coefficients: numpy.ndarray
    variance: float

    def blocks(
        self,
    ) -> Iterator[tuple[slice, numpy.ndarray, numpy.ndarray]]:
        """Yields the pair matrix in blocks of rows `k`.

        Yields:
            The row slice, the density block and the residual block
            ``a_j - x_k' alpha``.
        """
        rows = len(self.treatment)
        step = max(1, CELLS // max(rows, 1))
        scale = math.sqrt(self.variance)
        means = self.design @ self.coefficients
        for start in range(0, rows, step):
            part = slice(start, min(start + step, rows))
            residual = self.treatment[None, :] - means[part, None]
            yield part, stats.norm.pdf(residual / scale) / scale, residual

    def marginal(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Averages the density and its score over the covariates.

        Returns:
            ``f_j = mean_k pi(a_j | x_k)`` and, rows by treatment-model
            parameters, ``d log f_j / d eta`` for ``eta = (alpha,
            sigma^2)``.
        """
        rows = len(self.treatment)
        width = self.design.shape[1]
        total = numpy.zeros(rows)
        slopes = numpy.zeros((rows, width + 1))
        for part, cell, residual in self.blocks():
            total += cell.sum(axis=0)
            slopes[:, :width] += (
                (cell * residual).T @ self.design[part] / self.variance
            )
            slopes[:, width] += (
                cell * (residual**2 / self.variance - 1.0)
            ).sum(axis=0) / (2.0 * self.variance)
        return total / rows, slopes / total[:, None]

    def project(self, weights: numpy.ndarray) -> numpy.ndarray:
        """Sums weighted densities over the second index of each pair.

        Args:
            weights: Rows `j` by columns of per-row weights.

        Returns:
            Rows `k` by columns: ``mean_j pi(a_j | x_k) weights_j``.
        """
        result = numpy.zeros((len(self.treatment), weights.shape[1]))
        for part, cell, ignored in self.blocks():
            del ignored
            result[part] = cell @ weights
        return result / len(self.treatment)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Nuisance:
    """Both fitted nuisance models and the pseudo-outcome they build.

    Attributes:
        treatment: The continuous treatment of every row.
        confounders: The confounder columns.
        design: The treatment model's design, an intercept and the confounders.
        outcome: The outcome model's design: intercept, treatment, confounders.
        gamma: The outcome model's coefficients.
        error: The outcome model's residual of every row.
        residuals: The treatment model's residual of every row.
        variance: The treatment model's residual variance.
        kernel: The pair sums of the treatment density.
        scores: Rows by treatment-model parameters, the marginal density's
            log score.
        own: The conditional density of every row's own treatment.
        marginal: The covariate-averaged density of every row's treatment.
        raw: The uncapped density-ratio weights.
        weights: The weights capped at the policy's cap.
        live: Whether each row's weight is below the cap.
        effective: The effective sample size of the capped weights.
        ratio: The treatment variance ratio of `Robust.tail`.
        pseudo: The pseudo-outcome of every row.
    """

    treatment: numpy.ndarray
    confounders: numpy.ndarray
    design: numpy.ndarray
    outcome: numpy.ndarray
    gamma: numpy.ndarray
    error: numpy.ndarray
    residuals: numpy.ndarray
    variance: float
    kernel: Kernel
    scores: numpy.ndarray
    own: numpy.ndarray
    marginal: numpy.ndarray
    raw: numpy.ndarray
    weights: numpy.ndarray
    live: numpy.ndarray
    effective: float
    ratio: float
    pseudo: numpy.ndarray

    @classmethod
    def fit(
        cls, matrix: numpy.ndarray, values: numpy.ndarray, policy: Config
    ) -> "Nuisance":
        """Fits both nuisance models and builds the pseudo-outcome.

        Args:
            matrix: Complete numeric feature matrix.
            values: Complete numeric outcomes.
            policy: Supplies the treatment position and the weight cap.

        Returns:
            The fitted nuisance models and the pseudo-outcome.

        Raises:
            InputError: If the treatment is not varied enough (`spread`),
                the variance ratio reaches `TAIL` (`tail`), the
                outcome design is rank deficient, or the capped weights
                leave fewer than two effective rows. Errors of
                `continuous.Density.fit` propagate.
        """
        position = int(policy.treatment)  # type: ignore[arg-type]
        treatment = matrix[:, position]
        spread = Robust.spread(treatment)
        confounders = numpy.delete(matrix, position, axis=1)
        ignored, residuals, scale = Density(
            treatment=treatment, confounders=confounders
        ).fit()
        del ignored
        ratio = Robust.tail(spread, scale)
        rows = len(treatment)
        design = numpy.column_stack((numpy.ones(rows), confounders))
        alpha = numpy.linalg.lstsq(design, treatment, rcond=None)[0]
        kernel = Kernel(
            treatment=treatment,
            design=design,
            coefficients=alpha,
            variance=scale**2,
        )
        marginal, scores = kernel.marginal()
        own = stats.norm.pdf(residuals / scale) / scale
        raw = marginal / own
        weights = numpy.minimum(raw, policy.cap)
        effective = float(weights.sum() ** 2 / (weights**2).sum())
        if effective < MIN_EFFECTIVE_SAMPLE_SIZE:
            raise errors.InputError(
                "continuous_aipw_ate weights leave fewer than two effective "
                "observations"
            )
        outcome = numpy.column_stack((numpy.ones(rows), treatment, confounders))
        if numpy.linalg.matrix_rank(outcome) != outcome.shape[1]:
            raise errors.InputError(
                "continuous_aipw_ate outcome design is rank deficient"
            )
        gamma = numpy.linalg.lstsq(outcome, values, rcond=None)[0]
        error = values - outcome @ gamma
        centre = confounders.mean(axis=0)
        curve = gamma[0] + gamma[1] * treatment + float(centre @ gamma[2:])
        return cls(
            treatment=treatment,
            confounders=confounders,
            design=design,
            outcome=outcome,
            gamma=gamma,
            error=error,
            residuals=residuals,
            variance=scale**2,
            kernel=kernel,
            scores=scores,
            own=own,
            marginal=marginal,
            raw=raw,
            weights=weights,
            live=raw <= policy.cap,
            effective=effective,
            ratio=ratio,
            pseudo=weights * error + curve,
        )

    def regress(self) -> numpy.ndarray:
        """Regresses the pseudo-outcome on an intercept and the treatment.

        Returns:
            The intercept and the slope.
        """
        dose = numpy.column_stack(
            (numpy.ones(len(self.treatment)), self.treatment)
        )
        result: numpy.ndarray = numpy.linalg.solve(
            dose.T @ dose, dose.T @ self.pseudo
        )
        return result

    def influence(self, coefficients: numpy.ndarray) -> numpy.ndarray:
        """Builds the per-row influence of the intercept and slope.

        With ``h = (1, a)``, ``H = mean(h h')`` and the score
        ``s_i = h_i (xi_i - h_i' b)``, the influence of row `i` is
        ``H^-1 [s_i + u_i + v_i + G_gamma phi_i + G_eta chi_i]``: `u` and
        `v` project the covariate averages of `mu` and `pi` onto row `i`,
        and the `G` terms are the derivatives of the mean score in the
        outcome coefficients `gamma` and the treatment-model parameters
        `eta`, times their own influences `phi` and `chi`.

        Args:
            coefficients: The fitted intercept and slope.

        Returns:
            Rows by two influence values, scaled so that their mean square
            over the row count is the covariance.
        """
        treatment = self.treatment
        rows = len(treatment)
        dose = numpy.column_stack((numpy.ones(rows), treatment))
        bread = numpy.linalg.inv(dose.T @ dose / rows)
        score = dose * (self.pseudo - dose @ coefficients)[:, None]
        gamma = self.gamma
        centred = self.confounders - self.confounders.mean(axis=0)
        averaged = dose.mean(axis=0)[None, :] * (centred @ gamma[2:])[:, None]
        moving = self.weights * self.live
        carried = dose * (self.error * self.live / self.own)[:, None]
        mixed = self.kernel.project(carried) - (
            carried * self.marginal[:, None]
        ).mean(axis=0)
        outcome = self.outcome
        plug = numpy.column_stack(
            (
                numpy.ones(rows),
                treatment,
                numpy.repeat(
                    self.confounders.mean(axis=0)[None, :], rows, axis=0
                ),
            )
        )
        slope = dose.T @ (plug - self.weights[:, None] * outcome) / rows
        phi = (outcome * self.error[:, None]) @ numpy.linalg.inv(
            outcome.T @ outcome / rows
        )
        design = self.design
        residuals = self.residuals
        variance = self.variance
        local = numpy.column_stack(
            (
                design * (residuals / variance)[:, None],
                (residuals**2 / variance - 1.0) / (2.0 * variance),
            )
        )
        lean = (
            dose.T
            @ ((self.error * moving)[:, None] * (self.scores - local))
            / rows
        )
        chi = numpy.column_stack(
            (
                (design * residuals[:, None])
                @ numpy.linalg.inv(design.T @ design / rows),
                residuals**2 - variance,
            )
        )
        total = score + averaged + mixed + phi @ slope.T + chi @ lean.T
        result: numpy.ndarray = total @ bread.T
        return result

    def describe(self, policy: Config, dof: float) -> dict[str, Any]:
        """Builds the diagnostics record of a fit.

        Args:
            policy: Supplies the cap, the covariance kind and the declared
                assumptions.
            dof: The Satterthwaite degrees of freedom.

        Returns:
            The diagnostics dictionary.
        """
        weights = self.weights
        treatment = self.treatment
        return {
            "converged": True,
            "iterations": 1,
            "likelihood": "gaussian",
            "estimator_family": "causal_continuous_aipw",
            "method": "kennedy_2017_pseudo_outcome_linear_projection",
            "uncertainty_method": (
                "stacked_estimating_equation_sandwich"
                if policy.covariance == "iid"
                else "clustered_stacked_estimating_equation_sandwich"
            ),
            "nuisance_model_uncertainty": "propagated",
            "degrees_of_freedom": dof,
            "treatment_position": policy.treatment,
            "treatment_density_model": {
                "method": "ordinary_least_squares_gaussian_density",
                "marginal_density": "covariate_average_of_conditional_density",
                "residual_scale": math.sqrt(self.variance),
            },
            "outcome_model": {
                "method": "ordinary_least_squares_additive",
                "treatment_coefficient": float(self.gamma[1]),
            },
            "overlap": {
                "status": "diagnosed_not_proven",
                "treatment_min": float(numpy.min(treatment)),
                "treatment_max": float(numpy.max(treatment)),
                "variance_ratio": self.ratio,
            },
            "weights": {
                "raw_max": float(numpy.max(self.raw)),
                "capped_max": float(numpy.max(weights)),
                "cap": policy.cap,
                "fraction_capped": float(numpy.mean(~self.live)),
                "effective_sample_size": self.effective,
                "effective_sample_fraction": self.effective / len(weights),
                "normalization": "covariate_averaged_over_conditional_density",
            },
            "estimand_interpretation": (
                "the slope of the least-squares line through the average "
                "dose-response curve under the observed treatment "
                "distribution; it is the one-unit marginal effect when the "
                "curve is linear"
            ),
            "capability": {
                "status": "experimental",
                "name": "continuous_treatment_effect",
                "contract": "linear_projection_of_dose_response",
                "assumptions": list(policy.continuous_treatment_assumptions),
                "evidence": list(EVIDENCE),
                "limitations": list(LIMITS),
            },
            "limitations": list(LIMITS),
        }


class Robust:
    """Kennedy et al.'s pseudo-outcome regressed on `(1, a)`."""

    @classmethod
    def fit(
        cls,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        policy: Config,
        estimand: Estimand,
        clusters: numpy.ndarray | None,
    ) -> Fit:
        """Fits the doubly robust intercept and dose-response slope.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector.
            policy: Estimator policy with a treatment position.
            estimand: Scientific estimand.
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            The `report.Fit` of the intercept and slope; intervals and
            p-values refer to Student's t on the Satterthwaite degrees of
            freedom.

        Raises:
            InputError: If the policy has no treatment position, or a model
                is not identifiable (see `Nuisance.fit`).
        """
        if policy.treatment is None:
            raise errors.InputError(
                "continuous_aipw_ate requires treatment_position"
            )
        nuisance = Nuisance.fit(matrix, values, policy)
        coefficients = nuisance.regress()
        influence = nuisance.influence(coefficients)
        covariance = Equations.covariance(
            influence, policy.covariance, clusters
        )
        dof = Equations.dof(influence, policy.covariance, clusters)
        pivot = stats.t.ppf(0.5 + policy.confidence / 2.0, dof)
        p_values = 2.0 * stats.t.sf(
            numpy.abs(coefficients)
            / numpy.maximum(numpy.sqrt(numpy.diag(covariance)), 1e-15),
            dof,
        )
        name = estimand.features[policy.treatment]
        diagnostics = nuisance.describe(policy, dof)
        diagnostics["treatment_name"] = name
        if policy.covariance == "clustered":
            diagnostics["cluster_uncertainty"] = Sample.clustering(clusters)
        return Fit(
            names=("intercept", f"{name}_dose_response_slope"),
            coefficients=coefficients,
            covariance=covariance,
            diagnostics=diagnostics,
            reference=Reference.check(
                matrix, values, policy, coefficients, clusters is not None
            ),
            likelihood="gaussian",
            pivot=pivot,
            p_values=p_values,
        )

    @staticmethod
    def spread(treatment: numpy.ndarray) -> float:
        """The sample variance of a treatment varied enough to model.

        Args:
            treatment: The continuous treatment values.

        Returns:
            The treatment's sample variance.

        Raises:
            InputError: If the treatment has fewer than four distinct values
                or no variance.
        """
        if len(numpy.unique(treatment)) < MIN_TREATMENT_LEVELS:
            raise errors.InputError(
                "continuous_aipw_ate needs at least four distinct treatment "
                "values"
            )
        spread = float(numpy.var(treatment, ddof=1))
        if not math.isfinite(spread) or spread <= SCALE_FLOOR**2:
            raise errors.InputError(
                "continuous_aipw_ate needs positive treatment variance"
            )
        return spread

    @staticmethod
    def tail(spread: float, scale: float) -> float:
        """The variance ratio of the treatment to its conditional density.

        Args:
            spread: The treatment's sample variance.
            scale: The residual scale of the conditional treatment density.

        Returns:
            `spread / scale**2`.

        Raises:
            InputError: If the ratio reaches `TAIL`, where the weights have
                no finite fourth moment.
        """
        ratio = spread / scale**2
        if ratio >= TAIL:
            logger.info(
                "continuous_aipw_ate refused: variance ratio %.3f reaches %.3f",
                ratio,
                TAIL,
            )
            raise errors.InputError(
                "continuous_aipw_ate weights have no finite fourth moment: "
                f"the treatment variance ratio {ratio:.3f} reaches {TAIL:.3f}"
            )
        return ratio


class Reference:
    """An independent dense recomputation of the doubly robust point."""

    @classmethod
    def check(
        cls,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        policy: Config,
        coefficients: numpy.ndarray,
        clustered: bool,
    ) -> dict[str, Any]:
        """Recomputes the pseudo-outcome and its regression row by row.

        This uses scipy's least squares and a per-row density average
        instead of the blocked pair sums of `Kernel`, and so verifies the
        point estimate only.

        Args:
            matrix: Complete numeric feature matrix.
            values: Complete numeric outcomes.
            policy: Supplies the treatment position, cap and tolerance.
            coefficients: Intercept and slope from the primary fit.
            clustered: Whether cluster labels were supplied; only recorded.

        Returns:
            The method name, the largest absolute difference from
            `coefficients`, the reference slope, whether clusters were
            supplied and ``passed``, True when
            the difference is within ten times the policy's reference
            tolerance.
        """
        position = int(policy.treatment)  # type: ignore[arg-type]
        treatment = matrix[:, position]
        confounders = numpy.delete(matrix, position, axis=1)
        rows = len(treatment)
        design = numpy.column_stack((numpy.ones(rows), confounders))
        alpha = linalg.lstsq(design, treatment)[0]
        means = design @ alpha
        scale = math.sqrt(
            float(numpy.sum((treatment - means) ** 2))
            / max(rows - design.shape[1], 1)
        )
        marginal = numpy.asarray(
            [
                float(numpy.mean(stats.norm.pdf(value, means, scale)))
                for value in treatment
            ]
        )
        weights = numpy.minimum(
            marginal / stats.norm.pdf(treatment, means, scale), policy.cap
        )
        outcome = numpy.column_stack((design[:, :1], treatment, confounders))
        gamma = linalg.lstsq(outcome, values)[0]
        curve = numpy.asarray(
            [
                float(
                    numpy.mean(
                        numpy.column_stack(
                            (
                                design[:, :1],
                                numpy.full(rows, value),
                                confounders,
                            )
                        )
                        @ gamma
                    )
                )
                for value in treatment
            ]
        )
        pseudo = weights * (values - outcome @ gamma) + curve
        dose = numpy.column_stack((numpy.ones(rows), treatment))
        reference = linalg.lstsq(dose, pseudo)[0]
        difference = float(numpy.max(numpy.abs(reference - coefficients)))
        return {
            "method": "scipy.linalg.lstsq:rowwise_pseudo_outcome_regression",
            "max_absolute_difference": difference,
            "reference_dose_response_slope": float(reference[1]),
            "clustered_reference": clustered,
            "passed": difference <= policy.reference * 10,
        }
