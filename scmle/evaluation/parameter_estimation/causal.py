"""Inverse-probability-weighted and augmented IPW treatment effects."""

import abc
import logging
from typing import Any

import numpy
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.crossfitting import Nuisance
from scmle.evaluation.parameter_estimation.crossfitting import Training
from scmle.evaluation.parameter_estimation.declaration import CLIP_TOLERANCE
from scmle.evaluation.parameter_estimation.declaration import MIN_ROWS_PER_ARM
from scmle.evaluation.parameter_estimation.declaration import (
    REQUIRED_CAUSAL_ASSUMPTIONS,
)
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.references import Reference
from scmle.evaluation.parameter_estimation.report import Fit
from scmle.evaluation.parameter_estimation.weighting import Dispersion
from scmle.evaluation.parameter_estimation.weighting import Projection
from scmle.evaluation.parameter_estimation.weighting import Weighting

logger = logging.getLogger(__name__)


class Causal(Method):
    """The frequentist causal estimators: a treatment column and its checks.

    The family accepts no prior and no HC3 covariance, needs a treatment
    position, and takes cluster labels only for clustered covariance.
    """

    @classmethod
    def declare(cls, policy: Config) -> None:
        """Validates the policy of a frequentist causal estimator.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the prior, covariance, treatment position or
                assumption set does not suit the estimator.
        """
        if policy.prior is not None:
            raise errors.InputError(
                f"a Bayesian prior is not valid for {policy.estimator}"
            )
        if policy.covariance == "hc3":
            raise errors.InputError(
                f"{policy.estimator} supports only iid or clustered "
                "covariance; hc3 is unsupported"
            )
        if policy.treatment is None:
            raise errors.InputError(
                f"{policy.estimator} requires treatment_position"
            )
        cls.assume(policy)

    @classmethod
    @abc.abstractmethod
    def assume(cls, policy: Config) -> None:
        """Validates the declared identification assumptions.

        Args:
            policy: The policy to check.
        """

    def group(self, clusters: numpy.ndarray | None) -> None:
        """Takes cluster labels only for clustered covariance.

        Args:
            clusters: Validated cluster labels, or None.

        Raises:
            ValueError: If labels are given without clustered covariance.
        """
        if clusters is not None and self.policy.covariance != "clustered":
            raise errors.InputError(
                f"{self.policy.estimator} cluster labels require "
                "covariance='clustered'"
            )

    def screen(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Any | None,
    ) -> None:
        """Checks the treatment position against the kept rows.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector of the kept rows.
            clusters: The cluster labels as the caller supplied them.

        Raises:
            ValueError: If the treatment position is missing or outside the
                feature matrix.
        """
        del values, clusters
        self.position(matrix)


class Binary(Causal):
    """The propensity-weighted effects of a binary treatment.

    Subclasses compute the effect, its variance and their reference; this
    class reports them as the single parameter `ate`.
    """

    keeps = frozenset({"treatment", "causal_assumptions", "clip"})

    @classmethod
    def assume(cls, policy: Config) -> None:
        """Requires exactly the binary-treatment identification assumptions.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the assumption set is not exactly consistency,
                conditional exchangeability and positivity.
        """
        if (
            len(policy.causal_assumptions)
            != len(set(policy.causal_assumptions))
            or frozenset(policy.causal_assumptions)
            != REQUIRED_CAUSAL_ASSUMPTIONS
        ):
            raise errors.InputError(
                f"{policy.estimator} requires consistency, "
                "conditional_exchangeability, "
                "and positivity assumptions"
            )

    @abc.abstractmethod
    def effect(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any], dict[str, Any]]:
        """Estimates the effect and its independent reference.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector.
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            The one-element ATE vector, its 1x1 variance matrix, the
            diagnostics and the reference calculation.
        """

    def fit(self, sample: Sample) -> Fit:
        """Fits the effect and reports it as the single parameter `ate`.

        Args:
            sample: The checked rows.

        Returns:
            The fitted quantities for the single parameter `ate`.
        """
        policy = self.policy
        coefficients, covariance, diagnostics, reference = self.effect(
            sample.matrix, sample.values, sample.clusters
        )
        likelihood = "gaussian"
        pivot = stats.norm.ppf(0.5 + policy.confidence / 2.0)
        p_values = 2.0 * stats.norm.sf(
            numpy.abs(coefficients)
            / numpy.maximum(numpy.sqrt(numpy.diag(covariance)), 1e-15)
        )
        diagnostics = {**diagnostics, "likelihood": likelihood}
        return Fit(
            names=("ate",),
            coefficients=coefficients,
            covariance=covariance,
            diagnostics=diagnostics,
            reference=reference,
            likelihood=likelihood,
            pivot=pivot,
            p_values=p_values,
        )

    @staticmethod
    def arms(
        matrix: numpy.ndarray, treatment_position: int | None, estimator: str
    ) -> tuple[int, numpy.ndarray, int, int]:
        """Checks the binary treatment of a propensity-weighted estimator.

        Args:
            matrix: Complete numeric feature matrix, including the treatment.
            treatment_position: Column of the 0/1 treatment.
            estimator: Estimator name used in the error messages.

        Returns:
            The treatment position, the treatment column, and the numbers of
            treated and of control rows.

        Raises:
            ValueError: If `treatment_position` is None, the treatment is not
                0/1, or either arm has fewer than two rows.
        """
        if treatment_position is None:
            raise errors.InputError(f"{estimator} requires treatment_position")
        treatment = matrix[:, treatment_position]
        if not set(numpy.unique(treatment)).issubset({0.0, 1.0}):
            raise errors.InputError(
                f"{estimator} treatment must contain only 0 and 1"
            )
        treated_count = int(numpy.sum(treatment == 1.0))
        control_count = int(numpy.sum(treatment == 0.0))
        if treated_count < MIN_ROWS_PER_ARM or control_count < MIN_ROWS_PER_ARM:
            raise errors.InputError(
                f"{estimator} needs at least two rows per treatment arm"
            )
        return treatment_position, treatment, treated_count, control_count

    @staticmethod
    def confound(
        matrix: numpy.ndarray, treatment_position: int
    ) -> numpy.ndarray:
        """Returns the non-treatment features behind an intercept column.

        Args:
            matrix: Complete numeric feature matrix, including the treatment.
            treatment_position: Column of the treatment, left out.

        Returns:
            The design matrix of the propensity and outcome nuisance models.
        """
        confounders = numpy.delete(matrix, treatment_position, axis=1)
        design: numpy.ndarray = numpy.column_stack(
            (numpy.ones(confounders.shape[0]), confounders)
        )
        return design

    def positivity(
        self, raw_propensity: numpy.ndarray, propensity: numpy.ndarray
    ) -> dict[str, str | float]:
        """Records the propensity range before and after the policy's clip.

        Args:
            raw_propensity: Unclipped propensity score of every row.
            propensity: Clipped propensity score of every row.

        Returns:
            The positivity record: diagnosed, not proven.
        """
        clipped = numpy.abs(raw_propensity - propensity) > CLIP_TOLERANCE
        return {
            "status": "diagnosed_not_proven",
            "raw_min": float(numpy.min(raw_propensity)),
            "raw_max": float(numpy.max(raw_propensity)),
            "clipped_min": float(numpy.min(propensity)),
            "clipped_max": float(numpy.max(propensity)),
            "clip_threshold": self.policy.clip,
            "fraction_clipped": float(numpy.mean(clipped)),
        }


class Inverse(Binary, kind="ipw_ate"):
    """The Hajek inverse-probability-weighted average treatment effect."""

    def effect(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any], dict[str, Any]]:
        """Estimates the Hajek ATE and its independent reference.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector.
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            The one-element ATE vector, its 1x1 variance matrix, the
            diagnostics and the independent BFGS propensity reference.
        """
        coefficients, covariance, diagnostics, design = self.weigh(
            matrix, values, clusters
        )
        reference = Reference(
            values=values,
            coefficients=coefficients,
            policy=self.policy,
            clusters=clusters,
        ).horvitz(design, matrix[:, self.policy.treatment])
        return coefficients, covariance, diagnostics, reference

    def weigh(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any], numpy.ndarray]:
        """Estimates a binary-treatment Hajek inverse-probability ATE.

        Args:
            matrix: Complete numeric feature matrix, including the treatment
                at the policy's treatment position.
            values: Complete numeric outcomes.
            clusters: Optional cluster labels for clustered uncertainty.

        Returns:
            The one-element ATE vector, its 1x1 variance matrix, a
            diagnostics dictionary, and the propensity design matrix
            (intercept plus the non-treatment features).

        Raises:
            ValueError: If the policy has no treatment position, the
                treatment is not 0/1, or either arm has fewer than two rows.
                Errors from the propensity fit and variance calculation also
                propagate.
        """
        policy = self.policy
        position, treatment, treated_count, control_count = self.arms(
            matrix, policy.treatment, self.kind
        )
        propensity_design = self.confound(matrix, position)
        propensity, raw_propensity, propensity_diagnostics = Training(
            design=propensity_design,
            treatment=treatment,
            values=values,
            policy=policy,
        ).propensities(propensity_design)
        ate, variance, evidence = Weighting(
            treatment=treatment, values=values, propensity=propensity
        ).hajek(
            (propensity_design, raw_propensity), clusters, policy.covariance
        )
        diagnostics = {
            "converged": True,
            "iterations": propensity_diagnostics["iterations"],
            "estimator_family": "causal_ipw",
            "method": "hajek_ipw",
            "uncertainty_method": (
                "influence_function_with_estimated_propensity"
                if policy.covariance == "iid"
                else evidence["uncertainty_method"]
            ),
            "propensity_estimation_uncertainty": "propagated",
            "treatment_position": position,
            "treated_rows": treated_count,
            "control_rows": control_count,
            "propensity_model": {
                "method": "logistic_mle",
                "converged": propensity_diagnostics["converged"],
                "iterations": propensity_diagnostics["iterations"],
                "log_likelihood": propensity_diagnostics["log_likelihood"],
            },
            "positivity": self.positivity(raw_propensity, propensity),
            "effective_sample_size": evidence["effective_sample_size"],
            "treatment_means": evidence["treatment_means"],
            "influence_function": {
                "method": "centered_stacked_ipw_influence_function",
                "variance": variance,
                "variance_method": evidence["uncertainty_method"],
            },
        }
        if policy.covariance == "clustered":
            diagnostics.update(evidence["uncertainty"]["cluster_diagnostics"])
        return (
            numpy.asarray([ate]),
            numpy.asarray([[variance]]),
            diagnostics,
            propensity_design,
        )


class Augmented(Binary, kind="aipw_ate"):
    """The augmented IPW (doubly robust) average treatment effect."""

    keeps = frozenset({"treatment", "causal_assumptions", "clip", "folds"})

    def effect(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any], dict[str, Any]]:
        """Estimates the augmented IPW ATE and its independent reference.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector.
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            The one-element ATE vector, its 1x1 variance matrix, the
            diagnostics and the independent nuisance reference.
        """
        coefficients, covariance, diagnostics, inputs = self.score(
            matrix, values, clusters
        )
        reference = Reference(
            values=values,
            coefficients=coefficients,
            policy=self.policy,
            clusters=clusters,
        ).augmented(inputs)
        return coefficients, covariance, diagnostics, reference

    def score(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> tuple[
        numpy.ndarray, numpy.ndarray, dict[str, Any], dict[str, numpy.ndarray]
    ]:
        """Estimates a binary-treatment ATE with an augmented IPW score.

        With one fold, nuisance models are fitted on the full sample and
        scored on the same rows. With multiple folds, each nuisance model is
        fitted only on the corresponding training rows and its score is
        evaluated on held-out rows.

        Args:
            matrix: Complete numeric feature matrix, including the treatment
                at the policy's treatment position.
            values: Complete numeric outcomes.
            clusters: Optional cluster labels for clustered uncertainty.

        Returns:
            The one-element ATE vector, its 1x1 variance matrix, a
            diagnostics dictionary, and a dictionary of the arrays the
            reference calculation needs (nuisance design, treatment,
            predicted control and treated outcomes, and fold assignments).

        Raises:
            ValueError: If the policy has no treatment position, the
                treatment is not 0/1, or either arm has fewer than two rows.
                Errors from the fold assignment, support check, nuisance fits
                and variance calculation also propagate.
        """
        position, treatment, treated_count, control_count = self.arms(
            matrix, self.policy.treatment, self.kind
        )
        nuisance_design = self.confound(matrix, position)
        fitted = Nuisance.fit(
            Training(
                design=nuisance_design,
                treatment=treatment,
                values=values,
                policy=self.policy,
            )
        )
        ate, variance, diagnostics = self.augment(
            fitted,
            (nuisance_design, treatment),
            values,
            clusters,
            (position, treated_count, control_count),
        )
        return (
            numpy.asarray([ate]),
            numpy.asarray([[variance]]),
            diagnostics,
            {
                "nuisance_design": nuisance_design,
                "treatment": treatment,
                "outcome_control": fitted.control,
                "outcome_treated": fitted.treated,
                "fold_assignments": fitted.folds,
            },
        )

    def augment(
        self,
        fitted: Nuisance,
        rows: tuple[numpy.ndarray, numpy.ndarray],
        values: numpy.ndarray,
        clusters: numpy.ndarray | None,
        counts: tuple[int, int, int],
    ) -> tuple[float, float, dict[str, Any]]:
        """Scores the augmented IPW estimate and records its evidence.

        Without cross-fitting the nuisance models are fitted on the rows they
        score, so the influence adds the stacked corrections of `Projection`;
        with it, the score is used as it is.

        Args:
            fitted: The nuisance predictions for every row.
            rows: The nuisance design (with intercept) and the 0/1 treatment
                of every row.
            values: Outcome of every row.
            clusters: Optional cluster labels for clustered uncertainty.
            counts: The treatment position and the treated and control rows.

        Returns:
            The ATE, its variance, and the diagnostics dictionary.  Errors from
            the variance calculation propagate.
        """
        policy = self.policy
        design, treatment = rows
        score = Weighting(
            treatment=treatment, values=values, propensity=fitted.propensity
        ).aipw(fitted.treated, fitted.control)
        ate = float(numpy.mean(score))
        influence = score - ate
        stacked = policy.folds == 1
        if stacked:
            influence = influence + Projection(design=design).augmented(
                treatment,
                values,
                (fitted.raw, fitted.propensity, fitted.treated, fitted.control),
            )
        variance, uncertainty = Dispersion.measure(
            influence, policy.covariance, clusters
        )
        position, treated_count, control_count = counts
        propagated = "propagated" if stacked else "not_propagated"
        fitting = (
            "influence_function_with_cross_fitted_nuisance"
            if policy.folds > 1
            else "influence_function_with_fitted_nuisance"
        )
        diagnostics = {
            "converged": True,
            "iterations": fitted.diagnostics["propensity_iterations"],
            "estimator_family": "causal_augmented_ipw",
            "method": "augmented_ipw",
            "uncertainty_method": (
                fitting if policy.covariance == "iid" else uncertainty["method"]
            ),
            "cross_fitting": fitted.crossfitting,
            "propensity_estimation_uncertainty": propagated,
            "outcome_model_uncertainty": propagated,
            "treatment_position": position,
            "treated_rows": treated_count,
            "control_rows": control_count,
            **fitted.records(),
            "positivity": self.positivity(fitted.raw, fitted.propensity),
            "influence_function": {
                "method": (
                    "centered_stacked_augmented_ipw_score"
                    if stacked
                    else "centered_augmented_ipw_score"
                ),
                "variance": variance,
                "variance_method": uncertainty["method"],
            },
        }
        if policy.covariance == "clustered":
            diagnostics.update(uncertainty["cluster_diagnostics"])
        return ate, variance, diagnostics
