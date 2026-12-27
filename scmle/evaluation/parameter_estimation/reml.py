"""Bounded profile REML for random-intercept and random-slope models."""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
from scipy import linalg
from scipy import optimize

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import INTERCEPT_LIMITS
from scmle.evaluation.parameter_estimation.mixed import Effects
from scmle.evaluation.parameter_estimation.mixed import Mixed

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Search:
    """A bounded L-BFGS-B search over log variance components.

    Attributes:
        policy: Supplies the variance bounds, iteration limit and tolerance.
    """

    policy: Config

    def begin(
        self, effects: Effects
    ) -> tuple[numpy.ndarray, tuple[tuple[float, float], ...]]:
        """Places the random-slope REML search's start inside its bounds.

        Args:
            effects: Moment estimates of the residual variance and the 2x2
                random-effect covariance.

        Returns:
            The starting point (the logs of the three variances and the
            correlation parameter) and the bounds of each parameter.  A
            variance at or below zero starts at the residual variance.
        """
        lower, upper = self.policy.bounds
        residual = effects.variance
        covariance = effects.covariance
        intercept = max(float(covariance[0, 0]), 0.0)
        slope = max(float(covariance[1, 1]), 0.0)
        if intercept <= 0.0:
            intercept = residual
        if slope <= 0.0:
            slope = residual
        variances = numpy.clip(
            numpy.asarray([residual, intercept, slope], dtype=float),
            lower,
            upper,
        )
        scale = math.sqrt(intercept * slope)
        correlation = float(covariance[0, 1]) / scale if scale > 0.0 else 0.0
        correlation = float(numpy.clip(correlation, -0.999, 0.999))
        start = numpy.concatenate(
            (numpy.log(variances), [numpy.arctanh(correlation)])
        )
        bounds = (
            (math.log(lower), math.log(upper)),
            (math.log(lower), math.log(upper)),
            (math.log(lower), math.log(upper)),
            (-8.0, 8.0),
        )
        return start, bounds

    def run(
        self,
        objective: Callable[..., float],
        start: numpy.ndarray,
        arguments: tuple[Any, ...],
        bounds: tuple[tuple[float, float], ...],
    ) -> optimize.OptimizeResult:
        """Minimizes a REML objective with bounded L-BFGS-B and checks it.

        Args:
            objective: Negative profile REML objective.
            start: Starting point inside the bounds.
            arguments: Further arguments of the objective.
            bounds: Lower and upper bound of each parameter.

        Returns:
            The optimizer result.  A result that cannot support a release
            artifact raises the ValueError of `vet`.
        """
        result = optimize.minimize(
            objective,
            start,
            args=arguments,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": self.policy.iterations,
                "ftol": self.policy.tolerance,
                "gtol": self.policy.tolerance,
            },
        )
        self.vet(result, bounds, dimension=len(bounds))
        logger.debug(
            "REML search converged after %d evaluations", int(result.nfev)
        )
        return result

    def record(self, result: optimize.OptimizeResult) -> Mapping[str, Any]:
        """Returns the auditable record of a REML optimizer run.

        Args:
            result: Result returned by the optimizer.

        Returns:
            The method, success, status, message, function evaluations,
            gradient norm and variance bounds.
        """
        lower, upper = self.policy.bounds
        jacobian = numpy.asarray(result.jac, dtype=float)
        return {
            "method": "L-BFGS-B",
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "function_evaluations": int(result.nfev),
            "gradient_norm": float(numpy.linalg.norm(jacobian)),
            "variance_bounds": [lower, upper],
        }

    @staticmethod
    def vet(
        result: optimize.OptimizeResult,
        bounds: tuple[tuple[float, float], ...],
        dimension: int = 2,
    ) -> None:
        """Rejects an optimizer result that cannot support a release artifact.

        Args:
            result: Result returned by the optimizer.
            bounds: Lower and upper bound of each optimized parameter.
            dimension: Expected number of optimized parameters.

        Raises:
            ValueError: If the optimizer did not report success; the status,
                iteration count or evaluation count is invalid; the solution
                is not finite, has the wrong length or lies outside the
                bounds; the objective is not finite; or the gradient is not
                finite or has the wrong length.
        """
        if not bool(getattr(result, "success", False)):
            raise errors.InputError(
                "REML optimizer did not converge: "
                f"{getattr(result, 'message', 'unknown failure')}"
            )
        status = getattr(result, "status", None)
        if isinstance(status, bool) or not isinstance(
            status, (int, numpy.integer)
        ):
            raise errors.InputError("REML optimizer returned an invalid status")
        iterations = getattr(result, "nit", None)
        evaluations = getattr(result, "nfev", None)
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, (int, numpy.integer))
            or iterations < 0
            or isinstance(evaluations, bool)
            or not isinstance(evaluations, (int, numpy.integer))
            or evaluations < 0
        ):
            raise errors.InputError(
                "REML optimizer returned invalid iteration diagnostics"
            )
        point = numpy.asarray(getattr(result, "x", ()), dtype=float)
        if point.shape != (dimension,) or not numpy.isfinite(point).all():
            raise errors.InputError(
                "REML optimizer returned invalid variance components"
            )
        for value, limits in zip(point, bounds, strict=True):
            if value < limits[0] or value > limits[1]:
                raise errors.InputError(
                    "REML optimizer returned out-of-bounds components"
                )
        objective = float(getattr(result, "fun", float("nan")))
        if not math.isfinite(objective):
            raise errors.InputError(
                "REML optimizer returned an invalid objective"
            )
        gradient = numpy.asarray(getattr(result, "jac", ()), dtype=float)
        if gradient.shape != (dimension,) or not numpy.isfinite(gradient).all():
            raise errors.InputError(
                "REML optimizer returned invalid gradient diagnostics"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reml(Mixed):
    """A clustered linear model whose variance components are profile REML.

    Attributes:
        policy: Supplies the variance bounds, iteration limit and tolerance.
    """

    method: ClassVar[str] = "bounded_reml_gls"
    message: ClassVar[str] = "hierarchical REML GLS system is not identifiable"
    component: ClassVar[str] = "profile_reml_with_l_bfgs_b"
    effect: ClassVar[str] = "profile_reml_with_l_bfgs_b"

    policy: Config

    def optimise(
        self, position: int, effects: Effects, sizes: list[int]
    ) -> tuple[
        numpy.ndarray,
        numpy.ndarray,
        dict[str, Any],
        float,
        float,
        numpy.ndarray,
    ]:
        """Fits the one-random-slope model with bounded profile REML.

        Args:
            position: Feature index carrying the random slope.
            effects: Moment estimates of the residual variance and the 2x2
                random-effect covariance, the starting point of the search.
            sizes: Number of rows in each cluster.

        Returns:
            The fixed-effect coefficients, their covariance, a diagnostics
            dictionary, the residual variance, the random-intercept variance,
            and the 2x2 random-effect covariance matrix at the REML optimum.

        Raises:
            ValueError: If the optimizer result is rejected (see
                `Search.vet`), the GLS system is not identifiable, or the
                objective rejects a covariance block that is not positive
                definite.
        """
        search = Search(policy=self.policy)
        start, bounds = search.begin(effects)
        result = search.run(self.score, start, (position,), bounds)
        point = numpy.asarray(result.x, dtype=float)
        optimum = Effects.decode(numpy.exp(point[:3]), float(point[3]))
        return self.slope(
            position,
            sizes,
            optimum,
            {
                "reml_objective": float(result.fun),
                "optimizer": {
                    **search.record(result),
                    "correlation_bounds": [-0.999999, 0.999999],
                },
            },
        )

    def score(self, parameters: numpy.ndarray, position: int) -> float:
        """Returns the negative profile REML objective for one random slope.

        Args:
            parameters: Four values: the logs of the residual,
                random-intercept and random-slope variances, then the
                correlation parameter.
            position: Feature index carrying the random slope.

        Returns:
            The objective value to minimize, or infinity when the parameters
            give a variance that is not positive and finite, the information
            matrix or a cluster covariance has a non-positive determinant, or
            the GLS system is singular.

        Raises:
            ValueError: If `parameters` does not have exactly four values, or
                if the GLS system building rejects a covariance block (see
                `Effects.precision`).
        """
        point = numpy.asarray(parameters, dtype=float)
        if point.shape != (4,):
            raise errors.InputError(
                "random-slope REML needs four bounded covariance parameters"
            )
        components = numpy.exp(point[:3])
        if not numpy.isfinite(components).all() or numpy.any(components <= 0.0):
            return float("inf")
        effects = Effects.decode(components, float(point[3]))
        settled = self.assemble(position, effects).settle()
        if settled is None:
            return float("inf")
        information, coefficients = settled
        residuals = self.values - self.design @ coefficients
        quadratic = 0.0
        determinant = 0.0
        for label in self.labels:
            group = self.clusters == label
            covariance = effects.marginal(
                Effects.columns(self.design[group], position)
            )
            sign, logdet = numpy.linalg.slogdet(covariance)
            if sign <= 0.0:
                return float("inf")
            precision = linalg.solve(covariance, numpy.eye(covariance.shape[0]))
            rows = residuals[group]
            quadratic += float(rows @ precision @ rows)
            determinant += float(logdet)
        return self.profile(determinant, information, quadratic)

    def fit(
        self, variance: float, intercept: float
    ) -> tuple[
        numpy.ndarray,
        numpy.ndarray,
        dict[str, Any],
        float,
        float,
        numpy.ndarray,
    ]:
        """Fits a bounded random-intercept model with profile REML.

        Args:
            variance: Moment estimate of the residual variance, the starting
                point of the search.
            intercept: Moment estimate of the random-intercept variance, the
                starting point of the search.

        Returns:
            The fixed-effect coefficients, their covariance, a diagnostics
            dictionary including the optimizer record, the residual variance,
            the random-intercept variance, and the 2x2 random-effect
            covariance (random intercept only; other entries zero).

        Raises:
            ValueError: If the optimizer result is rejected (see
                `Search.vet`) or the GLS system is not identifiable.
        """
        lower, upper = self.policy.bounds
        start = numpy.clip(
            numpy.asarray([variance, intercept], dtype=float), lower, upper
        )
        bounds = ((math.log(lower), math.log(upper)),) * 2
        search = Search(policy=self.policy)
        result = search.run(self.deviance, numpy.log(start), (), bounds)
        components = numpy.exp(numpy.asarray(result.x, dtype=float))
        return self.intercept(
            (float(components[0]), float(components[1])),
            int(result.nit),
            {
                "variance_component_uncertainty": "not_propagated",
                "limitations": list(INTERCEPT_LIMITS),
                "reml_objective": float(result.fun),
                "optimizer": search.record(result),
            },
        )

    def deviance(self, logs: numpy.ndarray) -> float:
        """Returns the negative profile REML objective in log-variance space.

        Args:
            logs: The logs of the residual and random-intercept variances.

        Returns:
            The objective value to minimize, or infinity when a variance is
            not positive and finite, the information matrix has a
            non-positive determinant, or the GLS system is singular.

        Raises:
            ValueError: If `logs` does not have exactly two values.
        """
        if numpy.asarray(logs).shape != (2,):
            raise errors.InputError(
                "REML needs residual and random-intercept variances"
            )
        variances = numpy.exp(numpy.asarray(logs, dtype=float))
        if not numpy.isfinite(variances).all() or numpy.any(variances <= 0.0):
            return float("inf")
        variance, intercept = variances
        settled = self.gls(float(variance), float(intercept)).settle()
        if settled is None:
            return float("inf")
        information, coefficients = settled
        residuals = self.values - self.design @ coefficients
        quadratic = 0.0
        determinant = 0.0
        for label in self.labels:
            group = self.clusters == label
            count = int(numpy.sum(group))
            rows = residuals[group]
            total = float(numpy.sum(rows))
            quadratic += float(
                numpy.sum(rows**2) / variance
                - intercept
                * total**2
                / (variance * (variance + count * intercept))
            )
            determinant += (count - 1) * math.log(variance) + math.log(
                variance + count * intercept
            )
        return self.profile(determinant, information, quadratic)
