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
`continuous.density`, `mu` an ordinary least-squares regression of the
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
import logging
import math
from typing import Any

import numpy
from scipy import linalg
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.continuous import density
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
from scmle.evaluation.parameter_estimation.inputs import clustering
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

    def __init__(
        self,
        treatment: numpy.ndarray,
        design: numpy.ndarray,
        coefficients: numpy.ndarray,
        variance: float,
    ) -> None:
        """Keeps the treatment model.

        Args:
            treatment: The treatment of every row.
            design: The treatment model's design.
            coefficients: The treatment model's coefficients.
            variance: The treatment model's residual variance.
        """
        self.treatment = treatment
        self.design = design
        self.coefficients = coefficients
        self.variance = variance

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
                is not identifiable (see `nuisances`).
        """
        if policy.treatment is None:
            raise errors.InputError(
                "continuous_aipw_ate requires treatment_position"
            )
        state = cls.nuisances(matrix, values, policy)
        coefficients = cls.regress(state["treatment"], state["pseudo"])
        influence = cls.influence(state, coefficients)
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
        diagnostics = Record.describe(state, policy, dof)
        diagnostics["treatment_name"] = name
        if policy.covariance == "clustered":
            diagnostics["cluster_uncertainty"] = clustering(clusters)
        return Fit(
            ("intercept", f"{name}_dose_response_slope"),
            coefficients,
            covariance,
            diagnostics,
            Reference.check(
                matrix, values, policy, coefficients, clusters is not None
            ),
            "gaussian",
            pivot,
            p_values,
        )

    @classmethod
    def nuisances(
        cls, matrix: numpy.ndarray, values: numpy.ndarray, policy: Config
    ) -> dict[str, Any]:
        """Fits both nuisance models and builds the pseudo-outcome.

        Args:
            matrix: Complete numeric feature matrix.
            values: Complete numeric outcomes.
            policy: Supplies the treatment position and the weight cap.

        Returns:
            The fitted quantities `Robust.influence` and `Record.describe`
            read.

        Raises:
            InputError: If the treatment is not varied enough (`spread`),
                the variance ratio reaches `TAIL` (`tail`), the
                outcome design is rank deficient, or the capped weights
                leave fewer than two effective rows. Errors of
                `continuous.density` propagate.
        """
        position = int(policy.treatment)  # type: ignore[arg-type]
        treatment = matrix[:, position]
        spread = cls.spread(treatment)
        confounders = numpy.delete(matrix, position, axis=1)
        ignored, residuals, scale = density(treatment, confounders)
        del ignored
        ratio = cls.tail(spread, scale)
        rows = len(treatment)
        design = numpy.column_stack((numpy.ones(rows), confounders))
        alpha = numpy.linalg.lstsq(design, treatment, rcond=None)[0]
        kernel = Kernel(treatment, design, alpha, scale**2)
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
        return {
            "treatment": treatment,
            "confounders": confounders,
            "design": design,
            "outcome": outcome,
            "gamma": gamma,
            "error": error,
            "residuals": residuals,
            "variance": scale**2,
            "kernel": kernel,
            "scores": scores,
            "own": own,
            "marginal": marginal,
            "raw": raw,
            "weights": weights,
            "live": raw <= policy.cap,
            "effective": effective,
            "ratio": ratio,
            "pseudo": weights * error + curve,
        }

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

    @classmethod
    def regress(
        cls, treatment: numpy.ndarray, pseudo: numpy.ndarray
    ) -> numpy.ndarray:
        """Regresses the pseudo-outcome on an intercept and the treatment.

        Args:
            treatment: The continuous treatment values.
            pseudo: The pseudo-outcome of every row.

        Returns:
            The intercept and the slope.
        """
        dose = numpy.column_stack((numpy.ones(len(treatment)), treatment))
        result: numpy.ndarray = numpy.linalg.solve(
            dose.T @ dose, dose.T @ pseudo
        )
        return result

    @classmethod
    def influence(
        cls,
        state: dict[str, Any],
        coefficients: numpy.ndarray,
    ) -> numpy.ndarray:
        """Builds the per-row influence of the intercept and slope.

        With ``h = (1, a)``, ``H = mean(h h')`` and the score
        ``s_i = h_i (xi_i - h_i' b)``, the influence of row `i` is
        ``H^-1 [s_i + u_i + v_i + G_gamma phi_i + G_eta chi_i]``: `u` and
        `v` project the covariate averages of `mu` and `pi` onto row `i`,
        and the `G` terms are the derivatives of the mean score in the
        outcome coefficients `gamma` and the treatment-model parameters
        `eta`, times their own influences `phi` and `chi`.

        Args:
            state: The output of `nuisances`.
            coefficients: The fitted intercept and slope.

        Returns:
            Rows by two influence values, scaled so that their mean square
            over the row count is the covariance.
        """
        treatment = state["treatment"]
        rows = len(treatment)
        dose = numpy.column_stack((numpy.ones(rows), treatment))
        bread = numpy.linalg.inv(dose.T @ dose / rows)
        score = dose * (state["pseudo"] - dose @ coefficients)[:, None]
        gamma = state["gamma"]
        centred = state["confounders"] - state["confounders"].mean(axis=0)
        averaged = dose.mean(axis=0)[None, :] * (centred @ gamma[2:])[:, None]
        moving = state["weights"] * state["live"]
        carried = (
            dose * (state["error"] * state["live"] / state["own"])[:, None]
        )
        mixed = state["kernel"].project(carried) - (
            carried * state["marginal"][:, None]
        ).mean(axis=0)
        outcome = state["outcome"]
        plug = numpy.column_stack(
            (
                numpy.ones(rows),
                treatment,
                numpy.repeat(
                    state["confounders"].mean(axis=0)[None, :], rows, axis=0
                ),
            )
        )
        slope = dose.T @ (plug - state["weights"][:, None] * outcome) / rows
        phi = (outcome * state["error"][:, None]) @ numpy.linalg.inv(
            outcome.T @ outcome / rows
        )
        design = state["design"]
        residuals = state["residuals"]
        variance = state["variance"]
        local = numpy.column_stack(
            (
                design * (residuals / variance)[:, None],
                (residuals**2 / variance - 1.0) / (2.0 * variance),
            )
        )
        lean = (
            dose.T
            @ ((state["error"] * moving)[:, None] * (state["scores"] - local))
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


class Record:
    """The diagnostics record of a doubly robust fit."""

    @classmethod
    def describe(
        cls, state: dict[str, Any], policy: Config, dof: float
    ) -> dict[str, Any]:
        """Builds the diagnostics record of a fit.

        Args:
            state: The output of `Robust.nuisances`.
            policy: Supplies the cap, the covariance kind and the declared
                assumptions.
            dof: The Satterthwaite degrees of freedom.

        Returns:
            The diagnostics dictionary.
        """
        weights = state["weights"]
        treatment = state["treatment"]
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
                "residual_scale": math.sqrt(state["variance"]),
            },
            "outcome_model": {
                "method": "ordinary_least_squares_additive",
                "treatment_coefficient": float(state["gamma"][1]),
            },
            "overlap": {
                "status": "diagnosed_not_proven",
                "treatment_min": float(numpy.min(treatment)),
                "treatment_max": float(numpy.max(treatment)),
                "variance_ratio": state["ratio"],
            },
            "weights": {
                "raw_max": float(numpy.max(state["raw"])),
                "capped_max": float(numpy.max(weights)),
                "cap": policy.cap,
                "fraction_capped": float(numpy.mean(~state["live"])),
                "effective_sample_size": state["effective"],
                "effective_sample_fraction": state["effective"] / len(weights),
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
