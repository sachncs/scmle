"""Linear and logistic likelihoods with the policy's sandwich covariance."""

import logging
from typing import Any
from typing import TypedDict

import numpy
from scipy import optimize
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.covariance import Covariance
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)


class Convergence(TypedDict):
    """How a closed-form fit converged.

    Attributes:
        converged: Whether the fit converged.
        iterations: Iterations it took.
    """

    converged: bool
    iterations: int


class Linear(Method, kind="linear"):
    """Ordinary least squares with a sandwich covariance."""

    def fit(self, sample: Sample) -> Fit:
        """Fits ordinary least squares and its reference calculation.

        Args:
            sample: The checked rows.

        Returns:
            The fitted quantities.
        """
        policy = self.policy
        design, values = sample.design, sample.values
        coefficients, diagnostics = self.solve(design, values)
        fitted = design @ coefficients
        residuals = values - fitted
        covariance = self.covariance(design, residuals, sample.clusters)
        reference_coefficients = numpy.linalg.lstsq(design, values, rcond=None)[
            0
        ]
        reference_difference = float(
            numpy.max(numpy.abs(reference_coefficients - coefficients))
        )
        reference = {
            "method": "numpy.linalg.lstsq",
            "max_absolute_difference": reference_difference,
            "passed": reference_difference <= policy.reference,
        }
        likelihood = "gaussian"
        degrees_of_freedom = max(len(values) - design.shape[1], 1)
        pivot = stats.t.ppf(0.5 + policy.confidence / 2.0, degrees_of_freedom)
        p_values = 2.0 * stats.t.sf(
            numpy.abs(
                coefficients
                / numpy.maximum(numpy.sqrt(numpy.diag(covariance)), 1e-15)
            ),
            degrees_of_freedom,
        )
        diagnostics = {
            **diagnostics,
            "likelihood": likelihood,
            "residual_sum_of_squares": float(numpy.sum(residuals**2)),
            "rmse": float(numpy.sqrt(numpy.mean(residuals**2))),
            "degrees_of_freedom": degrees_of_freedom,
        }
        return Fit(
            names=sample.estimand.parameters,
            coefficients=coefficients,
            covariance=covariance,
            diagnostics=diagnostics,
            reference=reference,
            likelihood=likelihood,
            pivot=pivot,
            p_values=p_values,
        )

    def covariance(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
    ) -> numpy.ndarray:
        """Computes the policy's covariance of least-squares coefficients.

        Args:
            design: Design matrix including the intercept column.
            residuals: Residuals of the fit.
            clusters: Cluster label of every row; required for
                ``clustered``.

        Returns:
            The coefficient covariance matrix.
        """
        bread = numpy.linalg.inv(design.T @ design)
        scale = float(
            numpy.sum(residuals**2) / max(len(residuals) - design.shape[1], 1)
        )
        return Covariance.named(self.policy.covariance).sandwich(
            design, residuals, clusters, bread, design, scale
        )

    @staticmethod
    def solve(
        design: numpy.ndarray, values: numpy.ndarray
    ) -> tuple[numpy.ndarray, Convergence]:
        """Solves the Gaussian likelihood using a full-rank normal equation.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.

        Returns:
            The least-squares coefficients and a diagnostics dictionary
            reporting ``converged`` as True and one iteration.

        Raises:
            ValueError: If the Gram matrix of the design is rank deficient.
        """
        gram = design.T @ design
        if numpy.linalg.matrix_rank(gram) != gram.shape[0]:
            raise errors.InputError("linear design matrix is rank deficient")
        coefficients = numpy.linalg.solve(gram, design.T @ values)
        return coefficients, {"converged": True, "iterations": 1}


class Logistic(Method, kind="logistic"):
    """Bernoulli maximum likelihood with a sandwich covariance."""

    likelihood = "bernoulli"

    def screen(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Any | None,
    ) -> None:
        """Checks that the kept outcome is binary.

        Args:
            matrix: Feature matrix of the kept rows.
            values: Outcome vector of the kept rows.
            clusters: The cluster labels as the caller supplied them.

        Raises:
            ValueError: If an outcome is not 0 or 1.
        """
        del matrix, clusters
        if not set(numpy.unique(values)).issubset({0.0, 1.0}):
            raise errors.InputError(
                "logistic outcome must contain only 0 and 1"
            )

    def fit(self, sample: Sample) -> Fit:
        """Fits logistic regression and its reference calculation.

        Args:
            sample: The checked rows, with a binary outcome.

        Returns:
            The fitted quantities.
        """
        policy = self.policy
        design, values = sample.design, sample.values
        coefficients, probabilities, diagnostics = self.solve(
            design, values, policy.iterations, policy.tolerance
        )
        residuals = values - probabilities
        covariance = self.covariance(
            design, residuals, sample.clusters, probabilities
        )
        reference = self.corroborate(design, values, coefficients)
        likelihood = "bernoulli"
        pivot = stats.norm.ppf(0.5 + policy.confidence / 2.0)
        p_values = 2.0 * stats.norm.sf(
            numpy.abs(
                coefficients
                / numpy.maximum(numpy.sqrt(numpy.diag(covariance)), 1e-15)
            )
        )
        diagnostics = {**diagnostics, "likelihood": likelihood}
        return Fit(
            names=sample.estimand.parameters,
            coefficients=coefficients,
            covariance=covariance,
            diagnostics=diagnostics,
            reference=reference,
            likelihood=likelihood,
            pivot=pivot,
            p_values=p_values,
        )

    def covariance(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
        probabilities: numpy.ndarray,
    ) -> numpy.ndarray:
        """Computes the policy's covariance of logistic coefficients.

        Args:
            design: Design matrix including the intercept column.
            residuals: Outcome minus fitted probability.
            clusters: Cluster label of every row; required for
                ``clustered``.
            probabilities: Fitted probabilities.

        Returns:
            The coefficient covariance matrix.
        """
        weights = numpy.maximum(probabilities * (1.0 - probabilities), 1e-12)
        weighted = weights[:, None] * design
        bread = numpy.linalg.inv(design.T @ weighted)
        return Covariance.named(self.policy.covariance).sandwich(
            design, residuals, clusters, bread, weighted, 1.0
        )

    @staticmethod
    def solve(
        design: numpy.ndarray,
        values: numpy.ndarray,
        max_iterations: int,
        tolerance: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[str, Any]]:
        """Fits a Bernoulli likelihood with deterministic Newton iterations.

        Args:
            design: Design matrix including the intercept column.
            values: Binary outcomes (0 or 1).
            max_iterations: Maximum number of Newton steps.
            tolerance: Relative step-size threshold for convergence.

        Returns:
            The maximum-likelihood coefficients, the fitted probabilities, and a
            diagnostics dictionary with ``converged``, the iteration count and
            the log-likelihood.

        Raises:
            ValueError: If the Hessian is singular or the iteration does not
                converge within `max_iterations`.
        """
        coefficients = numpy.zeros(design.shape[1], dtype=float)
        for iteration in range(1, max_iterations + 1):
            probabilities = special.expit(design @ coefficients)
            weights = numpy.maximum(
                probabilities * (1.0 - probabilities), 1e-12
            )
            hessian = design.T @ (weights[:, None] * design)
            try:
                step = numpy.linalg.solve(
                    hessian, design.T @ (values - probabilities)
                )
            except numpy.linalg.LinAlgError as error:
                raise errors.InputError(
                    "logistic design matrix is not identifiable"
                ) from error
            coefficients += step
            if numpy.linalg.norm(step) <= tolerance * (
                1.0 + numpy.linalg.norm(coefficients)
            ):
                probabilities = special.expit(design @ coefficients)
                log_likelihood = Logistic.loglik(values, probabilities)
                return (
                    coefficients,
                    probabilities,
                    {
                        "converged": True,
                        "iterations": iteration,
                        "log_likelihood": log_likelihood,
                    },
                )
        raise errors.InputError("logistic estimation did not converge")

    @staticmethod
    def loglik(values: numpy.ndarray, probabilities: numpy.ndarray) -> float:
        """Returns a numerically stable Bernoulli log likelihood.

        Args:
            values: Binary outcomes (0 or 1).
            probabilities: Predicted probability of outcome 1 for each row;
                clipped away from 0 and 1 at 1e-15 before taking logs.

        Returns:
            The summed log-likelihood.
        """
        logits = numpy.log(numpy.maximum(probabilities, 1e-15))
        complements = numpy.log(numpy.maximum(1.0 - probabilities, 1e-15))
        return float(numpy.sum(values * logits + (1.0 - values) * complements))

    @staticmethod
    def objective(
        candidate: numpy.ndarray, design: numpy.ndarray, values: numpy.ndarray
    ) -> tuple[float, numpy.ndarray]:
        """Returns the negative Bernoulli log-likelihood and its gradient.

        Args:
            candidate: Logistic coefficients.
            design: Design matrix including the intercept column.
            values: Binary outcomes (0 or 1).

        Returns:
            The objective value and its gradient with respect to
            `candidate`.
        """
        probabilities = special.expit(design @ candidate)
        value = -Logistic.loglik(values, probabilities)
        gradient = design.T @ (probabilities - values)
        return value, gradient

    def corroborate(
        self,
        design: numpy.ndarray,
        values: numpy.ndarray,
        coefficients: numpy.ndarray,
    ) -> dict[str, Any]:
        """Independently verifies logistic coefficients with scipy BFGS.

        Args:
            design: Design matrix including the intercept column.
            values: Binary outcomes (0 or 1).
            coefficients: Coefficients from the primary fit, also the
                starting point of the reference optimization.

        Returns:
            A dictionary with the method name, whether the optimizer
            converged, the largest absolute difference from `coefficients`,
            ``passed`` (converged and within ten times the policy's
            reference tolerance), and the optimizer message.
        """
        tolerance = self.policy.reference
        result = optimize.minimize(
            lambda candidate: self.objective(candidate, design, values)[0],
            coefficients,
            jac=lambda candidate: self.objective(candidate, design, values)[1],
            method="BFGS",
            options={"gtol": tolerance, "maxiter": 1000},
        )
        difference = float(numpy.max(numpy.abs(result.x - coefficients)))
        return {
            "method": "scipy.optimize.minimize:BFGS",
            "converged": bool(result.success),
            "max_absolute_difference": difference,
            "passed": bool(result.success and difference <= tolerance * 10),
            "message": str(result.message),
        }
