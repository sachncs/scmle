"""Generalized least-squares systems and diagnostics for random effects."""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
from scipy import linalg

from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class System:
    """A generalized least-squares system summed over clusters.

    Attributes:
        information: GLS information matrix.
        vector: GLS right-hand-side vector.
    """

    information: numpy.ndarray
    vector: numpy.ndarray

    def solve(self, message: str) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Solves the system for the fixed effects and their covariance.

        Args:
            message: Error message for a singular system.

        Returns:
            The fixed-effect coefficients and their covariance matrix.

        Raises:
            ValueError: If the system is singular.
        """
        try:
            coefficients = numpy.linalg.solve(self.information, self.vector)
            covariance = numpy.linalg.solve(
                self.information, numpy.eye(self.information.shape[0])
            )
        except numpy.linalg.LinAlgError as error:
            logger.debug("refused GLS system: singular information matrix")
            raise errors.InputError(message) from error
        return coefficients, covariance

    def settle(self) -> tuple[float, numpy.ndarray] | None:
        """Solves a REML objective's GLS system, if the point admits one.

        Returns:
            The log-determinant of the information matrix and the fixed
            effects, or None when the determinant is not positive and finite or
            the system is singular, so the objective scores the point infinite.
        """
        sign, logdet = numpy.linalg.slogdet(self.information)
        if sign <= 0.0 or not math.isfinite(float(logdet)):
            return None
        try:
            coefficients = numpy.linalg.solve(self.information, self.vector)
        except numpy.linalg.LinAlgError:
            # handled: singular point scored inf; optimizer rejects it
            return None
        return float(logdet), coefficients


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Effects:
    """The variance components of a random intercept and slope.

    Attributes:
        variance: Residual variance.
        covariance: 2x2 covariance of the random intercept and slope.
    """

    variance: float
    covariance: numpy.ndarray

    @staticmethod
    def project(covariance: numpy.ndarray) -> numpy.ndarray:
        """Projects a moment covariance to the positive-semidefinite cone.

        Args:
            covariance: Square moment estimate of the random-effect covariance.

        Returns:
            The symmetrized matrix with negative eigenvalues replaced by zero.
        """
        symmetric = (covariance + covariance.T) / 2.0
        eigenvalues, eigenvectors = numpy.linalg.eigh(symmetric)
        projected = eigenvectors @ numpy.diag(numpy.maximum(eigenvalues, 0.0))
        projected = projected @ eigenvectors.T
        symmetrized: numpy.ndarray = (projected + projected.T) / 2.0
        return symmetrized

    @staticmethod
    def columns(design: numpy.ndarray, position: int) -> numpy.ndarray:
        """Returns one cluster's random-intercept and random-slope columns.

        Args:
            design: Design rows of the cluster, intercept first.
            position: Feature index carrying the random slope.

        Returns:
            A column of ones beside the slope feature's column.
        """
        stacked: numpy.ndarray = numpy.column_stack(
            (numpy.ones(design.shape[0]), design[:, position + 1])
        )
        return stacked

    @classmethod
    def decode(cls, components: numpy.ndarray, correlation: float) -> "Effects":
        """Builds the components at a random-slope REML parameter point.

        Args:
            components: The residual, random-intercept and random-slope
                variances, in that order.
            correlation: Unbounded parameter whose scaled hyperbolic tangent
                gives the intercept-slope correlation (at most 0.999999 in
                absolute value).

        Returns:
            The residual variance with the 2x2 covariance of the random
            intercept and slope.
        """
        bounded = 0.999999 * math.tanh(correlation)
        intercept, slope = components[1:]
        covariance = bounded * math.sqrt(intercept * slope)
        return cls(
            variance=float(components[0]),
            covariance=numpy.asarray(
                [[intercept, covariance], [covariance, slope]], dtype=float
            ),
        )

    def marginal(self, design: numpy.ndarray) -> numpy.ndarray:
        """Returns one cluster's marginal covariance under random effects.

        Args:
            design: Intercept and slope columns for one cluster.

        Returns:
            The residual variance on the diagonal plus the random-effect
            covariance seen through the cluster's design.
        """
        count = design.shape[0]
        covariance: numpy.ndarray = (
            self.variance * numpy.eye(count)
            + design @ self.covariance @ design.T
        )
        return covariance

    def precision(self, design: numpy.ndarray) -> numpy.ndarray:
        """Returns dense precision for one random-effect covariance block.

        Args:
            design: Intercept and slope columns for one cluster.

        Returns:
            The inverse of the cluster's marginal covariance matrix.

        Raises:
            ValueError: If the marginal covariance is not positive definite.
        """
        count = design.shape[0]
        covariance = self.marginal(design)
        try:
            precision: numpy.ndarray = linalg.solve(
                covariance, numpy.eye(count), assume_a="pos"
            )
        except numpy.linalg.LinAlgError as error:
            logger.debug("refused random-effect block: not positive definite")
            raise errors.InputError(
                "hierarchical random-effect covariance is not positive definite"
            ) from error
        return precision

    def diagnose(
        self,
        position: int,
        sizes: list[int],
        method: str,
        component: str,
    ) -> dict[str, Any]:
        """Builds auditable diagnostics for the one-random-slope model.

        Args:
            position: Feature index carrying the random slope.
            sizes: Number of rows in each cluster.
            method: The fitting method's name.
            component: The variance-component method's name.

        Returns:
            A dictionary of variance components, correlation, cluster-size
            range, status flags and stated limitations.
        """
        residual_variance = self.variance
        random_intercept_variance = float(self.covariance[0, 0])
        random_slope_variance = float(self.covariance[1, 1])
        covariance = float(self.covariance[0, 1])
        denominator = math.sqrt(
            max(random_intercept_variance * random_slope_variance, 0.0)
        )
        correlation = covariance / denominator if denominator > 0.0 else 0.0
        total_variance = residual_variance + random_intercept_variance
        return {
            "converged": True,
            "iterations": 2,
            "estimator_family": "hierarchical_random_intercept_slope",
            "method": method,
            "cluster_count": len(sizes),
            "cluster_size_min": min(sizes),
            "cluster_size_max": max(sizes),
            "random_slope_position": position,
            "residual_variance": residual_variance,
            "random_intercept_variance": random_intercept_variance,
            "random_slope_variance": random_slope_variance,
            "random_intercept_slope_covariance": covariance,
            "random_effect_correlation": correlation,
            "random_effect_covariance": self.covariance.tolist(),
            "intraclass_correlation": random_intercept_variance
            / total_variance,
            "random_intercept_status": (
                "estimated"
                if random_intercept_variance > 0.0
                else "boundary_zero"
            ),
            "random_slope_status": (
                "estimated" if random_slope_variance > 0.0 else "boundary_zero"
            ),
            "variance_component_method": component,
            "uncertainty_method": "conditional_on_variance_components",
            "variance_component_uncertainty": "not_propagated",
            "limitations": [
                "only one random slope is supported",
                "nested effects are unsupported",
                "crossed effects are unsupported",
                "fully Bayesian multilevel inference is unsupported",
                "variance-component uncertainty is not propagated",
            ],
            "observed_random_effect_structure": "intercept_and_declared_slope",
            "random_effect_covariance_evidence": {
                "positive_semidefinite_projection": True,
                "covariance_is_conditional": True,
            },
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mixed:
    """A clustered linear model fitted by moment-based GLS.

    The class attributes name the variance-component method; the REML
    subclass `reml.Reml` overrides them, so no caller passes a method
    string.

    Attributes:
        design: Design matrix including the intercept column.
        values: Outcome vector.
        clusters: Cluster label of every row.
        labels: Distinct cluster labels, in first-appearance order.
    """

    method: ClassVar[str] = "two_stage_moment_gls"
    message: ClassVar[str] = "hierarchical GLS system is not identifiable"
    component: ClassVar[str] = "moment_estimate_from_initial_ols"
    effect: ClassVar[str] = "moment_estimate_from_initial_ols_random_effects"

    design: numpy.ndarray
    values: numpy.ndarray
    clusters: numpy.ndarray
    labels: tuple[Any, ...]

    @staticmethod
    def distinct(clusters: numpy.ndarray) -> tuple[Any, ...]:
        """Returns the cluster labels in order of first appearance.

        Args:
            clusters: Cluster label of every row.

        Returns:
            The distinct labels.

        Raises:
            ValueError: If the labels are not hashable.
        """
        try:
            labels = tuple(dict.fromkeys(clusters.tolist()))
        except TypeError as error:
            logger.debug("refused cluster labels: not hashable")
            raise errors.InputError(
                "hierarchical cluster labels must be hashable"
            ) from error
        return labels

    def assemble(self, position: int, effects: Effects) -> System:
        """Builds the GLS system for one random slope and intercept.

        Args:
            position: Feature index carrying the random slope.
            effects: The residual variance and the random-effect covariance.

        Returns:
            The GLS system summed over clusters.  A cluster whose marginal
            covariance is not positive definite raises the ValueError of
            `Effects.precision`.
        """
        width = self.design.shape[1]
        information = numpy.zeros((width, width))
        vector = numpy.zeros(width)
        for label in self.labels:
            group = self.clusters == label
            rows = self.design[group]
            precision = effects.precision(Effects.columns(rows, position))
            information += rows.T @ precision @ rows
            vector += rows.T @ precision @ self.values[group]
        return System(information=information, vector=vector)

    def gls(self, variance: float, intercept: float) -> System:
        """Builds the block-diagonal precision system for random intercepts.

        Args:
            variance: Residual variance.
            intercept: Random-intercept variance; zero gives independent
                rows.

        Returns:
            The GLS system summed over clusters.
        """
        width = self.design.shape[1]
        information = numpy.zeros((width, width))
        vector = numpy.zeros(width)
        for label in self.labels:
            group = self.clusters == label
            rows = self.design[group]
            count = rows.shape[0]
            precision = numpy.eye(count) / variance
            if intercept > 0.0:
                precision -= (
                    intercept / (variance * (variance + count * intercept))
                ) * numpy.ones((count, count))
            information += rows.T @ precision @ rows
            vector += rows.T @ precision @ self.values[group]
        return System(information=information, vector=vector)

    def profile(
        self, covariance: float, information: float, quadratic: float
    ) -> float:
        """Returns the negative profile REML objective from its parts.

        Args:
            covariance: Log-determinant of the marginal covariance.
            information: Log-determinant of the GLS information matrix.
            quadratic: Residual quadratic form under the marginal precision.

        Returns:
            Half the sum of the log-determinants, the quadratic form and the
            normal constant over the residual degrees of freedom.
        """
        observations = len(self.values)
        parameters = self.design.shape[1]
        return float(
            0.5
            * (
                covariance
                + information
                + quadratic
                + (observations - parameters) * math.log(2.0 * math.pi)
            )
        )

    def slope(
        self,
        position: int,
        sizes: list[int],
        effects: Effects,
        extra: Mapping[str, Any],
    ) -> tuple[
        numpy.ndarray,
        numpy.ndarray,
        dict[str, Any],
        float,
        float,
        numpy.ndarray,
    ]:
        """Fits the fixed effects of the one-random-slope model.

        Args:
            position: Feature index carrying the random slope.
            sizes: Number of rows in each cluster.
            effects: The residual variance and the 2x2 random-effect
                covariance.
            extra: Records added to the diagnostics, such as the REML
                optimizer.

        Returns:
            The fixed-effect coefficients, their covariance, the diagnostics,
            the residual variance, the random-intercept variance and the
            random-effect covariance.

        Raises:
            ValueError: If the GLS system is singular or a cluster's marginal
                covariance is not positive definite.
        """
        coefficients, covariance = self.assemble(position, effects).solve(
            self.message
        )
        diagnostics = effects.diagnose(
            position, sizes, self.method, self.effect
        )
        diagnostics.update(extra)
        return (
            coefficients,
            covariance,
            diagnostics,
            effects.variance,
            float(effects.covariance[0, 0]),
            effects.covariance,
        )

    def intercept(
        self,
        components: tuple[float, float],
        iterations: int,
        extra: Mapping[str, Any],
    ) -> tuple[
        numpy.ndarray,
        numpy.ndarray,
        dict[str, Any],
        float,
        float,
        numpy.ndarray,
    ]:
        """Fits the fixed effects of the random-intercept model.

        Args:
            components: The residual and random-intercept variances.
            iterations: The iteration count recorded in the diagnostics.
            extra: Records appended to the diagnostics.

        Returns:
            The fixed-effect coefficients, their covariance, the diagnostics,
            the residual variance, the random-intercept variance and the 2x2
            random-effect covariance (random intercept only).

        Raises:
            ValueError: If the GLS system is singular.
        """
        variance, intercept = components
        coefficients, covariance = self.gls(variance, intercept).solve(
            self.message
        )
        sizes, effect = self.shrink(coefficients, components)
        diagnostics = {
            "converged": True,
            "iterations": iterations,
            "estimator_family": "hierarchical_random_intercept",
            "method": self.method,
            "cluster_count": len(self.labels),
            "cluster_size_min": min(sizes),
            "cluster_size_max": max(sizes),
            "residual_variance": variance,
            "random_intercept_variance": intercept,
            "intraclass_correlation": intercept / (variance + intercept),
            "random_intercept_status": (
                "estimated" if intercept > 0.0 else "boundary_zero"
            ),
            "random_intercept_effect": effect,
            "variance_component_method": self.component,
            **extra,
        }
        return (
            coefficients,
            covariance,
            diagnostics,
            variance,
            intercept,
            numpy.array([[intercept, 0.0], [0.0, 0.0]], dtype=float),
        )

    def shrink(
        self, coefficients: numpy.ndarray, components: tuple[float, float]
    ) -> tuple[list[int], dict[str, float]]:
        """Summarizes the shrunken random-intercept predictions (BLUPs).

        Args:
            coefficients: Fixed-effect coefficients.
            components: The residual and random-intercept variances.

        Returns:
            The number of rows in each cluster, and the mean and largest
            absolute BLUP.
        """
        variance, intercept = components
        residuals = self.values - self.design @ coefficients
        predictions = []
        sizes = []
        for label in self.labels:
            group = self.clusters == label
            count = int(numpy.sum(group))
            sizes.append(count)
            total = float(numpy.sum(residuals[group]))
            predictions.append(
                intercept / (variance + count * intercept) * total
            )
        effect = {
            "mean_absolute_blup": float(numpy.mean(numpy.abs(predictions))),
            "max_absolute_blup": float(numpy.max(numpy.abs(predictions))),
        }
        return sizes, effect
