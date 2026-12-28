"""The conjugate Bayesian linear model and its causal variant."""

from collections.abc import Mapping
import logging
import math
from typing import Any

import numpy
from scipy import linalg
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import MIN_ROWS_PER_ARM
from scmle.evaluation.parameter_estimation.declaration import (
    MIN_VARIANCE_DEGREES,
)
from scmle.evaluation.parameter_estimation.declaration import Prior
from scmle.evaluation.parameter_estimation.declaration import (
    REQUIRED_BAYESIAN_ATE_ASSUMPTIONS,
)
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)


class Bayesian(Method, kind="bayesian_linear"):
    """The conjugate normal-inverse-gamma Gaussian linear model."""

    @classmethod
    def declare(cls, policy: Config) -> None:
        """Validates the policy of a Bayesian estimator.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the prior, covariance or bootstrap does not suit
                the estimator.
        """
        if policy.prior is None:
            raise errors.InputError(
                f"{policy.estimator} estimation requires an explicit prior"
            )
        if policy.covariance != "iid":
            raise errors.InputError(
                f"{policy.estimator} estimation supports only iid covariance"
            )
        if policy.replicates:
            raise errors.InputError(
                f"{policy.estimator} bootstrap sensitivity is unsupported"
            )

    @property
    def prior(self) -> Prior:
        """The policy's prior, which the sensitivity report also varies.

        Returns:
            The declared prior.

        Raises:
            ValueError: If the policy has no prior.
        """
        prior = self.policy.prior
        if prior is None:
            raise errors.InputError(
                f"{self.policy.estimator} estimation requires an explicit prior"
            )
        return prior

    def screen(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Any | None,
    ) -> None:
        """Rejects cluster labels, which the Bayesian estimators do not use.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector of the kept rows.
            clusters: The cluster labels as the caller supplied them.

        Raises:
            ValueError: If cluster labels were supplied.
        """
        del matrix, values
        if clusters is not None:
            raise errors.InputError(
                f"{self.policy.estimator} estimation does not accept clusters"
            )

    def fit(self, sample: Sample) -> Fit:
        """Fits the conjugate Bayesian linear model.

        Args:
            sample: The checked rows.

        Returns:
            The fitted quantities, with posterior standard errors and
            interval scales.

        Raises:
            ValueError: If the policy has no prior; the treatment checks of
                a causal variant raise their own errors.
        """
        evidence = self.arms(sample)
        coefficients, covariance, diagnostics = self.update(
            sample.design, sample.values
        )
        reference = self.verify(sample.design, sample.values, coefficients)
        return self.credible(
            sample.estimand.parameters,
            coefficients,
            covariance,
            {**diagnostics, **evidence},
            reference,
        )

    def arms(
        self, sample: Sample
    ) -> dict[str, Any]:  # handled: default the causal variant overrides
        """Returns the treatment evidence; none for the linear model.

        Args:
            sample: The checked rows.

        Returns:
            An empty mapping.
        """
        del sample
        return {}

    def credible(
        self,
        names: tuple[str, ...],
        coefficients: numpy.ndarray,
        covariance: numpy.ndarray,
        diagnostics: Mapping[str, Any],
        reference: dict[str, Any],
    ) -> Fit:
        """Builds the posterior credible-interval evidence of a fit.

        Args:
            names: Parameter names.
            coefficients: Posterior mean of the coefficients.
            covariance: Posterior covariance of the coefficients.
            diagnostics: Posterior diagnostics with the scale matrix and
                degrees of freedom.
            reference: Independent reference calculation.

        Returns:
            The fitted quantities, with posterior standard errors and
            interval scales.
        """
        confidence = self.policy.confidence
        likelihood = "gaussian"
        posterior_scale = numpy.asarray(diagnostics["posterior_scale"])
        posterior_degrees = diagnostics["posterior_degrees_of_freedom"]
        pivot = stats.t.ppf(0.5 + confidence / 2.0, posterior_degrees)
        p_values = 2.0 * stats.t.sf(
            numpy.abs(coefficients)
            / numpy.maximum(numpy.sqrt(numpy.diag(posterior_scale)), 1e-15),
            posterior_degrees,
        )
        standard_errors = numpy.sqrt(numpy.maximum(numpy.diag(covariance), 0.0))
        interval_errors = numpy.sqrt(
            numpy.maximum(numpy.diag(posterior_scale), 0.0)
        )
        diagnostics = {
            **diagnostics,
            "likelihood": likelihood,
            "uncertainty": "posterior_credible_interval",
            "p_value_semantics": "two-sided posterior tail probability",
            "posterior_covariance": covariance.tolist(),
            "credible_interval": {
                "level": confidence,
                "distribution": "student_t",
                "degrees_of_freedom": posterior_degrees,
                "scale_matrix": posterior_scale.tolist(),
            },
        }
        return Fit(
            names=names,
            coefficients=coefficients,
            covariance=covariance,
            diagnostics=diagnostics,
            reference=reference,
            likelihood=likelihood,
            pivot=pivot,
            p_values=p_values,
            standard_errors=standard_errors,
            interval_errors=interval_errors,
        )

    def update(
        self, design: numpy.ndarray, values: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any]]:
        """Computes the conjugate Gaussian posterior under the policy's prior.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.

        Returns:
            The posterior mean of the coefficients, their posterior
            covariance (the covariance of the marginal Student-t), and a
            diagnostics dictionary that includes the posterior scale matrix
            and degrees of freedom.

        Raises:
            ValueError: If the policy has no prior, the prior dimension does
                not match the design, the posterior precision is not
                positive definite, the posterior variance scale is invalid,
                or the posterior has two or fewer degrees of freedom.
        """
        prior = self.prior
        prior.conform(design.shape[1])
        prior_mean = numpy.asarray(prior.mean, dtype=float)
        prior_precision = numpy.asarray(prior.precision, dtype=float)
        posterior_precision = prior_precision + design.T @ design
        try:
            factor = linalg.cho_factor(posterior_precision, check_finite=True)
            posterior_mean = linalg.cho_solve(
                factor, prior_precision @ prior_mean + design.T @ values
            )
            posterior_precision_inverse = linalg.cho_solve(
                factor, numpy.eye(design.shape[1])
            )
        except numpy.linalg.LinAlgError as error:
            raise errors.InputError(
                "Bayesian posterior precision is not identifiable"
            ) from error
        posterior_shape = prior.shape + len(values) / 2.0
        posterior_scale = prior.scale + 0.5 * (
            values @ values
            + prior_mean @ prior_precision @ prior_mean
            - posterior_mean @ posterior_precision @ posterior_mean
        )
        if not math.isfinite(posterior_scale) or posterior_scale <= 0.0:
            raise errors.InputError(
                "Bayesian posterior variance scale is invalid"
            )
        posterior_degrees = 2.0 * posterior_shape
        if posterior_degrees <= MIN_VARIANCE_DEGREES:
            raise errors.InputError(
                "Bayesian posterior needs more than two degrees of freedom"
            )
        posterior_covariance = (
            posterior_scale
            / posterior_shape
            * (posterior_degrees / (posterior_degrees - 2.0))
            * posterior_precision_inverse
        )
        posterior_scale_matrix = (
            posterior_scale / posterior_shape
        ) * posterior_precision_inverse
        return (
            posterior_mean,
            posterior_covariance,
            {
                "converged": True,
                "iterations": 1,
                "estimator_family": "bayesian_conjugate",
                "prior_shape": prior.shape,
                "prior_scale": prior.scale,
                "posterior_shape": posterior_shape,
                "posterior_scale": posterior_scale_matrix.tolist(),
                "posterior_degrees_of_freedom": posterior_degrees,
            },
        )

    def solve(
        self, design: numpy.ndarray, values: numpy.ndarray
    ) -> numpy.ndarray:
        """Solves for the posterior mean with an independent dense solver.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.

        Returns:
            The reference posterior mean.

        Raises:
            ValueError: If the policy has no prior.
        """
        prior = self.prior
        prior_mean = numpy.asarray(prior.mean, dtype=float)
        prior_precision = numpy.asarray(prior.precision, dtype=float)
        posterior_precision = prior_precision + design.T @ design
        reference: numpy.ndarray = linalg.solve(
            posterior_precision,
            prior_precision @ prior_mean + design.T @ values,
            assume_a="pos",
        )
        return reference

    def verify(
        self,
        design: numpy.ndarray,
        values: numpy.ndarray,
        coefficients: numpy.ndarray,
    ) -> dict[str, Any]:
        """Verifies the conjugate posterior mean with an independent solver.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.
            coefficients: Posterior mean from the primary fit.

        Returns:
            A dictionary with the method name, the largest absolute
            difference from `coefficients`, and ``passed``, True when it is
            within the policy's reference tolerance.
        """
        reference = self.solve(design, values)
        difference = float(numpy.max(numpy.abs(reference - coefficients)))
        return {
            "method": "scipy.linalg.solve:positive_definite",
            "max_absolute_difference": difference,
            "passed": difference <= self.policy.reference,
        }


class Effect(Bayesian, kind="bayesian_ate"):
    """The conjugate Gaussian outcome regression read as an average effect.

    The treatment coefficient is the ATE under the declared linearity,
    consistency, conditional exchangeability and positivity assumptions.
    """

    keeps = frozenset({"treatment", "causal_assumptions"})

    @classmethod
    def declare(cls, policy: Config) -> None:
        """Validates the policy of the Bayesian average treatment effect.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the prior, covariance, bootstrap, treatment
                position, assumptions or cluster name do not suit the
                estimator.
        """
        super().declare(policy)
        if policy.treatment is None:
            raise errors.InputError("bayesian_ate requires treatment_position")
        if (
            len(policy.causal_assumptions)
            != len(set(policy.causal_assumptions))
            or frozenset(policy.causal_assumptions)
            != REQUIRED_BAYESIAN_ATE_ASSUMPTIONS
        ):
            raise errors.InputError(
                "bayesian_ate requires consistency, "
                "conditional_exchangeability, positivity, and "
                "linearity assumptions"
            )
        if policy.cluster is not None:
            raise errors.InputError(
                "bayesian_ate does not support clustered data"
            )

    @classmethod
    def change(
        cls,
        policy: Config,
        alternative: numpy.ndarray,
        baseline: numpy.ndarray,
    ) -> dict[str, float]:
        """The treatment coefficient's move under another prior.

        Args:
            policy: The estimation policy, with a treatment position.
            alternative: Coefficients refitted under another prior.
            baseline: Coefficients of the declared prior.

        Returns:
            The change of the treatment coefficient, under
            ``treatment_coefficient_change``.

        Raises:
            InputError: If the policy has no treatment position.
        """
        if policy.treatment is None:
            raise errors.InputError("bayesian_ate requires treatment_position")
        target = policy.treatment + 1
        return {
            "treatment_coefficient_change": float(
                alternative[target] - baseline[target]
            )
        }

    def screen(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Any | None,
    ) -> None:
        """Rejects cluster labels and checks the treatment position.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector of the kept rows.
            clusters: The cluster labels as the caller supplied them.

        Raises:
            ValueError: If cluster labels were supplied or the treatment
                position is missing or outside the feature matrix.
        """
        super().screen(matrix, values, clusters)
        self.position(matrix)

    def arms(self, sample: Sample) -> dict[str, Any]:
        """Checks the binary treatment and returns its evidence.

        Args:
            sample: The checked rows.

        Returns:
            The causal diagnostics: family, method, treatment, arm sizes,
            identification statement and limitations.
        """
        position, treated_rows, control_rows = self.dichotomous(sample.matrix)
        return {
            "estimator_family": "causal_bayesian_gaussian",
            "method": "normal_inverse_gamma_outcome_regression",
            "treatment_position": position,
            "treatment_name": sample.estimand.features[position],
            "treated_rows": treated_rows,
            "control_rows": control_rows,
            "identification": (
                "the treatment coefficient is the ATE under the "
                "declared linearity, consistency, conditional "
                "exchangeability, and positivity assumptions"
            ),
            "limitations": [
                "time-varying treatment effects are unsupported",
                (
                    "propensity or other nuisance-model uncertainty is not "
                    "propagated"
                ),
                "clustered covariance is unsupported",
                "fully Bayesian multilevel models are unsupported",
            ],
        }

    def dichotomous(self, matrix: numpy.ndarray) -> tuple[int, int, int]:
        """Checks the binary treatment of the average treatment effect.

        Args:
            matrix: Feature matrix of the kept rows.

        Returns:
            The treatment position, the number of treated rows and the
            number of control rows.

        Raises:
            ValueError: If the treatment position is missing, the treatment
                is not 0 or 1, or an arm has fewer than two rows.
        """
        position = self.policy.treatment
        if position is None:
            raise errors.InputError("bayesian_ate requires treatment_position")
        position = int(position)
        treatment = matrix[:, position]
        if not set(numpy.unique(treatment)).issubset({0.0, 1.0}):
            raise errors.InputError(
                "bayesian_ate treatment must contain only 0 and 1"
            )
        treated_rows = int(numpy.sum(treatment == 1.0))
        control_rows = int(numpy.sum(treatment == 0.0))
        if treated_rows < MIN_ROWS_PER_ARM or control_rows < MIN_ROWS_PER_ARM:
            raise errors.InputError(
                "bayesian_ate needs at least two rows per treatment arm"
            )
        return position, treated_rows, control_rows

    def verify(
        self,
        design: numpy.ndarray,
        values: numpy.ndarray,
        coefficients: numpy.ndarray,
    ) -> dict[str, Any]:
        """Verifies the causal posterior mean and the ATE coefficient.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.
            coefficients: Posterior mean from the primary fit.

        Returns:
            A dictionary with the method name, the largest absolute
            difference from `coefficients`, the reference treatment
            coefficient, the treatment position, and ``passed``, True when
            the difference is within the policy's reference tolerance.

        Raises:
            ValueError: If the prior dimension does not match the design or
                the policy has no treatment position.
        """
        self.prior.conform(design.shape[1])
        reference = self.solve(design, values)
        difference = float(numpy.max(numpy.abs(reference - coefficients)))
        position = self.policy.treatment
        if position is None:
            raise errors.InputError("bayesian_ate requires treatment_position")
        return {
            "method": "scipy.linalg.solve:positive_definite_causal_gaussian",
            "max_absolute_difference": difference,
            "reference_treatment_coefficient": float(reference[position + 1]),
            "treatment_position": position,
            "passed": difference <= self.policy.reference,
        }
