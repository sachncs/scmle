"""The hierarchical linear model: variance components, GLS and checks.

`Hierarchical` is the estimator `hierarchical_linear`; its subclasses
`Moments` and `Restricted` estimate the variance components by moments or
by bounded REML, and the policy's `hierarchy` picks one of them.
"""

import abc
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.audit import Audit
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import (
    RANDOM_EFFECT_COLUMNS,
)
from scmle.evaluation.parameter_estimation.declaration import (
    REQUIRED_HIERARCHICAL_ASSUMPTIONS,
)
from scmle.evaluation.parameter_estimation.declaration import (
    REQUIRED_HIERARCHICAL_RANDOM_SLOPE_ASSUMPTIONS,
)
from scmle.evaluation.parameter_estimation.declaration import SCALE_FLOOR
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.mixed import Effects
from scmle.evaluation.parameter_estimation.mixed import Mixed
from scmle.evaluation.parameter_estimation.reml import Reml
from scmle.evaluation.parameter_estimation.report import Fit

logger = logging.getLogger(__name__)

# What a hierarchical fit returns: the fixed-effect coefficients, their
# covariance, the diagnostics, the residual variance, the random-intercept
# variance and the 2x2 random-effect covariance.
Fitted = tuple[
    numpy.ndarray, numpy.ndarray, dict[str, Any], float, float, numpy.ndarray
]


class Hierarchical(Method, kind="hierarchical_linear"):
    """A random-intercept, optionally one-random-slope, linear model.

    Attributes:
        variants: Every variance-component subclass, by method name.
        hierarchy: The variance-component method a policy names.
    """

    variants: ClassVar[dict[str, type["Hierarchical"]]] = {}
    hierarchy: ClassVar[str] = ""
    keeps = frozenset(
        {"hierarchical_assumptions", "hierarchy", "bounds", "slope"}
    )

    def __init_subclass__(cls, hierarchy: str = "", **kwargs: Any) -> None:
        """Registers a variance-component subclass under its method name.

        Args:
            hierarchy: The variance-component method name.
            **kwargs: Passed on to `Method.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        cls.hierarchy = hierarchy
        Hierarchical.variants[hierarchy] = cls

    @classmethod
    def resolve(cls, policy: Config) -> type[Method]:
        """Returns the subclass of the policy's variance-component method.

        Args:
            policy: The estimation policy.

        Returns:
            `Moments` or `Restricted`.
        """
        return Hierarchical.variants[policy.hierarchy]

    @classmethod
    def declare(cls, policy: Config) -> None:
        """Validates the policy of the hierarchical estimator.

        Args:
            policy: The policy to check.

        Raises:
            ValueError: If the prior, covariance, cluster name or assumption
                set does not suit the estimator.
        """
        if policy.prior is not None:
            raise errors.InputError(
                "a Bayesian prior is not valid for hierarchical_linear"
            )
        if policy.covariance != "iid":
            raise errors.InputError(
                "hierarchical_linear supplies its own covariance model"
            )
        if not policy.cluster:
            raise errors.InputError("hierarchical_linear requires cluster_name")
        required = (
            REQUIRED_HIERARCHICAL_RANDOM_SLOPE_ASSUMPTIONS
            if policy.slope is not None
            else REQUIRED_HIERARCHICAL_ASSUMPTIONS
        )
        if (
            len(policy.hierarchical_assumptions)
            != len(set(policy.hierarchical_assumptions))
            or frozenset(policy.hierarchical_assumptions) != required
        ):
            raise errors.InputError(
                "hierarchical_linear requires all assumptions for its "
                "declared random-effects structure"
            )

    @classmethod
    def confine(
        cls, policy: Config
    ) -> None:  # handled: the hierarchical fields are this estimator's own
        """Accepts the hierarchical-only fields.

        Args:
            policy: The policy to check.
        """
        del policy

    def group(self, clusters: numpy.ndarray | None) -> None:
        """Requires cluster labels.

        Args:
            clusters: Validated cluster labels, or None.

        Raises:
            ValueError: If there are no cluster labels.
        """
        if clusters is None:
            raise errors.InputError(
                "hierarchical_linear requires cluster labels"
            )

    def fit(self, sample: Sample) -> Fit:
        """Fits the hierarchical linear model and its reference calculation.

        Args:
            sample: The checked rows, with cluster labels.

        Returns:
            The fitted quantities.

        Raises:
            ValueError: If there are no cluster labels.
        """
        clusters = sample.clusters
        if clusters is None:
            raise errors.InputError(
                "hierarchical_linear requires cluster labels"
            )
        design, values = sample.design, sample.values
        fitted = self.pool(design, values, clusters)
        coefficients, covariance, diagnostics = fitted[:3]
        reference = self.recheck(
            Audit(
                design=design,
                values=values,
                clusters=clusters,
                policy=self.policy,
            ),
            fitted,
        )
        likelihood = "gaussian"
        degrees_of_freedom = max(len(dict.fromkeys(clusters.tolist())) - 1, 1)
        pivot = stats.t.ppf(
            0.5 + self.policy.confidence / 2.0, degrees_of_freedom
        )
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

    def pool(
        self,
        design: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray,
    ) -> Fitted:
        """Fits a bounded two-stage hierarchical linear model.

        The variance components start from moments of an initial
        fixed-effect fit; the subclass refines them (or not) and generalized
        least squares fits the fixed effects. A declared random slope uses
        one random-intercept/random-slope block.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.
            clusters: Cluster label of every row.

        Returns:
            The fixed-effect coefficients, their covariance, a diagnostics
            dictionary, the residual variance, the random-intercept
            variance, and the 2x2 random-effect covariance matrix (intercept
            and slope; the slope entries are zero for a random intercept
            only).

        Raises:
            ValueError: If the labels are unhashable, there are fewer than
                two clusters, the design is rank deficient, a cluster lacks
                variation in the slope feature, the within-cluster variance
                is not positive, or the GLS system is not identifiable.
                Errors from the REML fits also propagate.
        """
        pilot = Pilot.start(design, values, clusters)
        position = self.policy.slope
        model = Mixed(
            design=design,
            values=values,
            clusters=clusters,
            labels=pilot.labels,
        )
        if position is None:
            return self.intercept(model, pilot.intercept())
        residual_variance, random_effect_covariance, cluster_sizes = (
            pilot.slope(position)
        )
        return self.random(
            model,
            position,
            Effects(
                variance=residual_variance,
                covariance=random_effect_covariance,
            ),
            cluster_sizes,
        )

    @abc.abstractmethod
    def intercept(
        self, model: Mixed, components: tuple[float, float]
    ) -> Fitted:
        """Fits the random-intercept model from moment components.

        Args:
            model: The design, outcomes and cluster labels.
            components: Moment estimates of the residual and the
                random-intercept variance.

        Returns:
            The fitted model.
        """

    @abc.abstractmethod
    def random(
        self,
        model: Mixed,
        position: int,
        effects: Effects,
        sizes: list[int],
    ) -> Fitted:
        """Fits the one-random-slope model from moment components.

        Args:
            model: The design, outcomes and cluster labels.
            position: Feature index carrying the random slope.
            effects: Moment estimates of the residual variance and the 2x2
                random-effect covariance.
            sizes: Number of rows in each cluster.

        Returns:
            The fitted model.
        """

    @abc.abstractmethod
    def recheck(self, audit: Audit, fitted: Fitted) -> dict[str, Any]:
        """Runs the independent dense reference of the fit.

        Args:
            audit: The dense reference over the fit's rows.
            fitted: The fit `pool` returned.

        Returns:
            The reference record of the declared random-effects structure.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Pilot:
    """The initial least-squares fit and its moment variance components.

    Both variance-component methods start here: `Moments` uses the moment
    estimates, `Restricted` starts its REML search from them.

    Attributes:
        design: Design matrix including the intercept column.
        clusters: Cluster label of every row.
        labels: Distinct cluster labels, in first-appearance order.
        residuals: Residuals of the initial least-squares fit.
    """

    design: numpy.ndarray
    clusters: numpy.ndarray
    labels: tuple[Any, ...]
    residuals: numpy.ndarray

    @classmethod
    def start(
        cls,
        design: numpy.ndarray,
        values: numpy.ndarray,
        clusters: numpy.ndarray,
    ) -> "Pilot":
        """Checks a hierarchical design and fits the initial least squares.

        Args:
            design: Design matrix including the intercept column.
            values: Outcome vector.
            clusters: Cluster label of every row.

        Returns:
            The pilot fit, with the distinct cluster labels and the
            residuals of the initial ordinary least-squares fit.

        Raises:
            ValueError: If the labels are unhashable, there are fewer than two
                clusters, or the design is rank deficient.
        """
        labels = Mixed.distinct(clusters)
        if len(labels) < MIN_CLUSTERS:
            raise errors.InputError(
                "hierarchical_linear needs at least two clusters"
            )
        if numpy.linalg.matrix_rank(design) != design.shape[1]:
            raise errors.InputError(
                "hierarchical design matrix is rank deficient"
            )
        initial_coefficients = numpy.linalg.lstsq(design, values, rcond=None)[0]
        return cls(
            design=design,
            clusters=clusters,
            labels=labels,
            residuals=values - design @ initial_coefficients,
        )

    def intercept(self) -> tuple[float, float]:
        """Estimates the random-intercept variance components by moments.

        Returns:
            The within-cluster residual variance and the random-intercept
            variance, floored at zero.

        Raises:
            ValueError: If the within-cluster variance is not positive.
        """
        clusters, labels = self.clusters, self.labels
        initial_residuals = self.residuals
        cluster_means = []
        cluster_sizes = []
        within_sum_of_squares = 0.0
        for label in labels:
            group = clusters == label
            group_residuals = initial_residuals[group]
            cluster_means.append(float(numpy.mean(group_residuals)))
            cluster_sizes.append(int(numpy.sum(group)))
            centered = group_residuals - numpy.mean(group_residuals)
            within_sum_of_squares += float(numpy.sum(centered**2))
        residual_variance = within_sum_of_squares / max(
            len(initial_residuals) - len(labels), 1
        )
        if (
            not math.isfinite(residual_variance)
            or residual_variance <= SCALE_FLOOR
        ):
            raise errors.InputError(
                "hierarchical_linear needs positive within-cluster variance"
            )
        between_variance = float(numpy.var(cluster_means, ddof=1))
        finite_sample_adjustment = residual_variance * float(
            numpy.mean(1.0 / numpy.asarray(cluster_sizes, dtype=float))
        )
        random_intercept_variance = max(
            0.0, between_variance - finite_sample_adjustment
        )
        return residual_variance, random_intercept_variance

    def slope(
        self, random_slope_position: int
    ) -> tuple[float, numpy.ndarray, list[int]]:
        """Estimates the random intercept and slope covariance by moments.

        Args:
            random_slope_position: Feature index carrying the random slope.

        Returns:
            The within-cluster residual variance, the 2x2 random-effect
            covariance projected to the positive-semidefinite cone, and the
            number of rows in each cluster.

        Raises:
            ValueError: If a cluster lacks variation in the slope feature or the
                within-cluster variance is not positive.
        """
        design, clusters, labels = self.design, self.clusters, self.labels
        initial_residuals = self.residuals
        random_effect_estimates = []
        random_effect_inverse_matrices = []
        cluster_sizes = []
        within_sum_of_squares = 0.0
        for label in labels:
            group = clusters == label
            random_effect_design = Effects.columns(
                design[group], random_slope_position
            )
            if (
                numpy.linalg.matrix_rank(random_effect_design)
                != RANDOM_EFFECT_COLUMNS
            ):
                raise errors.InputError(
                    "each hierarchical cluster needs within-cluster variation "
                    "for the declared random slope"
                )
            inverse_matrix = numpy.linalg.solve(
                random_effect_design.T @ random_effect_design,
                numpy.eye(2),
            )
            group_residuals = initial_residuals[group]
            random_effect_estimates.append(
                inverse_matrix @ random_effect_design.T @ group_residuals
            )
            random_effect_inverse_matrices.append(inverse_matrix)
            cluster_sizes.append(int(numpy.sum(group)))
            centered = group_residuals - numpy.mean(group_residuals)
            within_sum_of_squares += float(numpy.sum(centered**2))
        residual_variance = within_sum_of_squares / max(
            len(initial_residuals) - len(labels), 1
        )
        if (
            not math.isfinite(residual_variance)
            or residual_variance <= SCALE_FLOOR
        ):
            raise errors.InputError(
                "hierarchical_linear needs positive within-cluster variance"
            )
        effects = numpy.asarray(random_effect_estimates, dtype=float)
        centered_effects = effects - effects.mean(axis=0)
        effect_covariance = (
            centered_effects.T @ centered_effects / (len(labels) - 1)
        )
        effect_covariance -= residual_variance * numpy.mean(
            numpy.asarray(random_effect_inverse_matrices), axis=0
        )
        return (
            residual_variance,
            Effects.project(effect_covariance),
            cluster_sizes,
        )


class Moments(Hierarchical, hierarchy="moment_gls"):
    """Variance components by moments, then generalized least squares."""

    def intercept(
        self, model: Mixed, components: tuple[float, float]
    ) -> Fitted:
        """Fits the random-intercept model at the moment components.

        Args:
            model: The design, outcomes and cluster labels.
            components: Moment estimates of the residual and the
                random-intercept variance.

        Returns:
            The fitted model.
        """
        return model.intercept(
            components,
            2,
            {
                "uncertainty_method": (
                    "conditional_on_moment_variance_components"
                ),
                "variance_component_uncertainty": "not_propagated",
            },
        )

    def random(
        self,
        model: Mixed,
        position: int,
        effects: Effects,
        sizes: list[int],
    ) -> Fitted:
        """Fits the one-random-slope model at the moment components.

        Args:
            model: The design, outcomes and cluster labels.
            position: Feature index carrying the random slope.
            effects: Moment estimates of the residual variance and the 2x2
                random-effect covariance.
            sizes: Number of rows in each cluster.

        Returns:
            The fitted model.
        """
        return model.slope(position, sizes, effects, {})

    def recheck(self, audit: Audit, fitted: Fitted) -> dict[str, Any]:
        """Runs the dense GLS reference of the moment fit.

        Args:
            audit: The dense reference over the fit's rows.
            fitted: The fit `pool` returned.

        Returns:
            The random-slope reference when a slope is declared, else the
            random-intercept one.
        """
        coefficients = fitted[0]
        variance, intercept, effects = fitted[3:]
        if self.policy.slope is not None:
            return audit.slope(
                self.policy.slope, variance, effects, coefficients
            )
        return audit.crosscheck(variance, intercept, coefficients)


class Restricted(Hierarchical, hierarchy="reml"):
    """Variance components by bounded profile REML, then GLS."""

    def intercept(
        self, model: Mixed, components: tuple[float, float]
    ) -> Fitted:
        """Fits the random-intercept model by REML from the moments.

        Args:
            model: The design, outcomes and cluster labels.
            components: Moment estimates of the residual and the
                random-intercept variance, the start of the search.

        Returns:
            The fitted model.
        """
        return self.restrict(model).fit(*components)

    def random(
        self,
        model: Mixed,
        position: int,
        effects: Effects,
        sizes: list[int],
    ) -> Fitted:
        """Fits the one-random-slope model by REML from the moments.

        Args:
            model: The design, outcomes and cluster labels.
            position: Feature index carrying the random slope.
            effects: Moment estimates of the residual variance and the 2x2
                random-effect covariance, the start of the search.
            sizes: Number of rows in each cluster.

        Returns:
            The fitted model.
        """
        return self.restrict(model).optimise(position, effects, sizes)

    def restrict(self, model: Mixed) -> Reml:
        """Rebuilds a moment model as a REML model under the policy.

        Args:
            model: The design, outcomes and cluster labels.

        Returns:
            The REML model over the same rows, with the policy's bounds,
            iteration limit and tolerance.
        """
        return Reml(
            design=model.design,
            values=model.values,
            clusters=model.clusters,
            labels=model.labels,
            policy=self.policy,
        )

    def recheck(self, audit: Audit, fitted: Fitted) -> dict[str, Any]:
        """Runs the dense GLS and REML-objective reference of the fit.

        Args:
            audit: The dense reference over the fit's rows.
            fitted: The fit `pool` returned.

        Returns:
            The random-slope reference when a slope is declared, else the
            random-intercept one.
        """
        coefficients, diagnostics = fitted[0], fitted[2]
        variance, intercept, effects = fitted[3:]
        objective = diagnostics["reml_objective"]
        if self.policy.slope is not None:
            return audit.restricted(
                self.policy.slope, variance, effects, coefficients, objective
            )
        return audit.mirror(variance, intercept, coefficients, objective)
