"""Bootstraps of the estimators for sampling sensitivity."""

import abc
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import hashlib
import logging
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation import parameter_estimation
from scmle.evaluation.parameter_estimation import linear
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import CAUSAL_ESTIMATORS
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import INTERCEPT_LIMITS
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import MIN_REPLICATES

logger = logging.getLogger(__name__)

SLOPE_LIMITS = (
    "variance-component uncertainty is not propagated",
    "only one random slope is supported",
    "nested effects are unsupported",
    "crossed effects are unsupported",
    "fully Bayesian multilevel inference is unsupported",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bootstrap(abc.ABC):
    """The sampling-sensitivity bootstrap of one estimator family.

    Each subclass names the estimators it serves in `estimators`, and
    `__init_subclass__` registers it in `kinds`, so `build` picks the
    bootstrap without a ladder on the estimator.

    Attributes:
        matrix: Complete feature rows used by the point estimate.
        values: Complete outcomes used by the point estimate.
        design: Design matrix including the intercept column.
        estimand: Scientific estimand and its explicit assumptions.
        policy: Estimator policy with a positive replicate count.
        coefficients: Point-estimate coefficient vector.
        clusters: Cluster labels of the rows, or None.
    """

    kinds: ClassVar[dict[str, type["Bootstrap"]]] = {}
    estimators: ClassVar[frozenset[str]] = frozenset()

    matrix: numpy.ndarray
    values: numpy.ndarray
    design: numpy.ndarray
    estimand: Estimand
    policy: Config
    coefficients: numpy.ndarray
    clusters: numpy.ndarray | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each estimator it serves.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        for estimator in cls.estimators:
            Bootstrap.kinds[estimator] = cls

    @classmethod
    def build(cls, **fields: Any) -> "Bootstrap":
        """Builds the bootstrap that serves the policy's estimator.

        Args:
            **fields: The dataclass fields; `policy` selects the subclass.

        Returns:
            The bootstrap of the policy's estimator family.

        Raises:
            InputError: If no bootstrap serves the estimator.
        """
        estimator = fields["policy"].estimator
        if estimator not in cls.kinds:
            logger.debug("refused bootstrap for estimator %s", estimator)
            raise errors.InputError(f"no bootstrap serves {estimator}")
        return cls.kinds[estimator](**fields)

    @abc.abstractmethod
    def sensitivity(self, section: Mapping[str, Any]) -> dict[str, Any]:
        """Runs the bootstrap and returns the sampling section.

        Args:
            section: The sampling section recorded before the bootstrap.

        Returns:
            The sampling section with the bootstrap evidence.
        """

    @staticmethod
    def digest(indices: numpy.ndarray) -> str:
        """Returns a digest of bootstrap draw indices without raw rows.

        Args:
            indices: Integer indices of the draw.

        Returns:
            The SHA-256 hex digest of the indices as little-endian 64-bit
            integers.
        """
        canonical = numpy.asarray(indices, dtype="<i8").tobytes()
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def intervals(
        estimates: Sequence[numpy.ndarray], confidence: float
    ) -> list[list[float]]:
        """Returns percentile bootstrap intervals for each parameter.

        Args:
            estimates: The accepted bootstrap estimates.
            confidence: Confidence level of the intervals.

        Returns:
            The lower bounds and the upper bounds, one per parameter.
        """
        bootstrap = numpy.asarray(estimates)
        alpha = (1.0 - confidence) / 2.0
        return [
            [float(item) for item in numpy.quantile(bootstrap, alpha, axis=0)],
            [
                float(item)
                for item in numpy.quantile(bootstrap, 1.0 - alpha, axis=0)
            ],
        ]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Resampled(Bootstrap):
    """A bootstrap that reruns the full, reference-checked estimator.

    A replicate is accepted only when its independent reference calculation
    passes, so percentile intervals never combine estimates that failed the
    scientific check.

    Attributes:
        family: The estimator family named in the replicate count refusal.
        prefix: The bootstrap name in the cluster draw's refusals.
    """

    family: ClassVar[str] = ""
    prefix: ClassVar[str] = ""

    @abc.abstractmethod
    def draw(
        self, rng: numpy.random.Generator
    ) -> tuple[
        numpy.ndarray, numpy.ndarray, numpy.ndarray | None, dict[str, Any]
    ]:
        """Draws one bootstrap sample and its auditable unit evidence.

        Args:
            rng: Seeded random generator owned by the sensitivity report.

        Returns:
            The resampled rows, the resampled outcomes, fresh cluster labels
            (or None) and a dictionary of sampling evidence.
        """

    def cluster(
        self, rng: numpy.random.Generator, clusters: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, dict[str, Any]]:
        """Draws whole clusters and gives the selected copies fresh labels.

        The source clusters are sampled with replacement, and every selected
        copy gets its own label, so a cluster drawn twice counts as two
        independent units.

        Args:
            rng: Seeded random generator owned by the sensitivity report.
            clusters: Cluster label of every row.

        Returns:
            Resampled rows, outcomes, fresh cluster labels, and the counts
            and digest of the draw.

        Raises:
            InputError: If the labels are not hashable or the source data
                contain fewer than two clusters.
        """
        try:
            labels = tuple(dict.fromkeys(clusters.tolist()))
        except TypeError as error:
            raise errors.InputError(
                f"cluster labels must be hashable for {self.prefix} bootstrap"
            ) from error
        if len(labels) < MIN_CLUSTERS:
            logger.debug("refused %s bootstrap: one cluster", self.prefix)
            raise errors.InputError(
                f"{self.prefix} bootstrap needs at least two source clusters"
            )
        sources = rng.integers(0, len(labels), size=len(labels))
        groups = [
            numpy.flatnonzero(clusters == labels[index]) for index in sources
        ]
        indices = numpy.concatenate(groups)
        sampled = numpy.repeat(
            numpy.arange(len(groups), dtype=object),
            [len(group) for group in groups],
        )
        return (
            self.matrix[indices],
            self.values[indices],
            sampled,
            {
                "sampled_rows": len(indices),
                "sampled_units": len(groups),
                "source_unit_count": len(labels),
                "sample_digest": self.digest(sources),
            },
        )

    def rerun(
        self,
        matrix: numpy.ndarray,
        values: numpy.ndarray,
        clusters: Sequence[Any] | None,
    ) -> numpy.ndarray:
        """Estimates the parameters on one draw and checks the result.

        Calls written `parameter_estimation.Estimator.infer(...)` look the
        method up on the package when they run, so a test that patches it
        reaches them.

        Args:
            matrix: Feature rows of the draw.
            values: Outcomes of the draw.
            clusters: Cluster labels of the draw, or None for row draws.

        Returns:
            The parameter estimates of the draw.

        Raises:
            ValueError: If the estimate has an unexpected shape, is not
                finite, or fails its independent reference check.
        """
        result = parameter_estimation.Estimator.infer(
            matrix,
            values,
            self.estimand,
            dataclasses.replace(self.policy, replicates=0),
            clusters=clusters,
        )
        estimate = numpy.asarray(
            [parameter.estimate for parameter in result.parameters],
            dtype=float,
        )
        if estimate.shape != numpy.asarray(self.coefficients).shape:
            raise errors.InputError(
                "bootstrap replicate returned an unexpected parameter shape"
            )
        if not numpy.isfinite(estimate).all():
            raise errors.InputError(
                "bootstrap replicate returned non-finite estimates"
            )
        if result.reference.get("passed") is not True:
            raise errors.InputError(
                "bootstrap replicate independent reference check failed"
            )
        return estimate

    def replicate(
        self,
        draw: Callable[
            [],
            tuple[
                numpy.ndarray,
                numpy.ndarray,
                numpy.ndarray | None,
                Mapping[str, Any],
            ],
        ],
        labels: Mapping[str, Any],
    ) -> tuple[
        list[numpy.ndarray], list[Mapping[str, Any]], list[Mapping[str, Any]]
    ]:
        """Reruns the estimator on bootstrap draws and keeps checked ones.

        A replicate whose rerun raises a numerical or input error is
        recorded as a failure instead of an estimate.

        Args:
            draw: Draws one bootstrap sample: rows, outcomes, fresh cluster
                labels (or None) and the draw's evidence.
            labels: Resampling-unit fields recorded with every draw.

        Returns:
            The accepted estimates, one record per draw and one per failure.

        Raises:
            ValueError: If fewer than two replicates succeed; errors of the
                draw itself propagate.
        """
        estimates = []
        failures: list[Mapping[str, Any]] = []
        draws: list[Mapping[str, Any]] = []
        for index in range(self.policy.replicates):
            matrix, values, clusters, record = draw()
            draws.append({"replicate": index, **labels, **record})
            try:
                estimates.append(
                    self.rerun(
                        matrix,
                        values,
                        clusters.tolist() if clusters is not None else None,
                    )
                )
            except (
                FloatingPointError,
                numpy.linalg.LinAlgError,
                OverflowError,
                ValueError,
            ) as error:
                # handled: returned as failed finding/problem/refusal with
                # error text
                failures.append(
                    {
                        "replicate": index,
                        "resampling_unit": labels["resampling_unit"],
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
        if len(estimates) < MIN_REPLICATES:
            raise errors.InputError(
                f"{self.family} bootstrap needs at least two successful "
                f"replicates; received {len(estimates)} of "
                f"{self.policy.replicates}"
            )
        logger.info(
            "%s bootstrap kept %d of %d replicates",
            self.family,
            len(estimates),
            self.policy.replicates,
        )
        return estimates, draws, failures

    @staticmethod
    def checks(
        estimates: Sequence[numpy.ndarray], failures: Sequence[object]
    ) -> dict[str, int | str]:
        """Returns the reference-check record of a bootstrap.

        Args:
            estimates: The accepted estimates.
            failures: The failed replicates.

        Returns:
            The successful and failed counts and the acceptance requirement.
        """
        return {
            "successful": len(estimates),
            "failed": len(failures),
            "requirement": "every accepted replicate passes its independent "
            "point-estimate reference check",
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grouped(Resampled):
    """The hierarchical bootstrap, which resamples whole clusters.

    Each draw samples the source clusters with replacement and gives every
    selected copy a fresh identity; the declared moment-GLS or bounded-REML
    policy is then rerun on that draw.
    """

    estimators: ClassVar[frozenset[str]] = frozenset({"hierarchical_linear"})
    family: ClassVar[str] = "hierarchical"
    prefix: ClassVar[str] = "hierarchical"

    def sensitivity(self, section: Mapping[str, Any]) -> dict[str, Any]:
        """Estimates grouped-parameter sensitivity by resampling clusters.

        Args:
            section: The sampling section recorded before the bootstrap;
                the result replaces it.

        Returns:
            Serializable bootstrap evidence with draw digests, replicate
            status, percentile intervals, independent reference counts, and
            limitations.

        Raises:
            ValueError: If there are no cluster labels, fewer than two
                reference-checked replicates succeed, or the cluster labels
                are unhashable or form fewer than two clusters.
        """
        del section
        if self.clusters is None:
            raise errors.InputError(
                "hierarchical_linear requires cluster labels"
            )
        policy = self.policy
        rng = numpy.random.default_rng(policy.seed)
        limitations = list(
            INTERCEPT_LIMITS if policy.slope is None else SLOPE_LIMITS
        )
        count = len(tuple(dict.fromkeys(self.clusters.tolist())))
        estimates, draws, failures = self.replicate(
            functools.partial(self.draw, rng),
            {
                "resampling_unit": "cluster",
                "estimator_method": policy.hierarchy,
            },
        )
        return {
            "status": "partial" if failures else "available",
            "method": "nonparametric_percentile_bootstrap",
            "bootstrap_replicates": policy.replicates,
            "successful_replicates": len(estimates),
            "failed_replicates": len(failures),
            "confidence_level": policy.confidence,
            "seed": policy.seed,
            "resampling_unit": "cluster",
            "estimator_method": policy.hierarchy,
            "source_unit_count": count,
            "source_row_count": len(self.values),
            "cluster_identity_policy": "fresh_identity_per_selected_cluster",
            "draws": draws,
            "failures": failures,
            "reference_checks": self.checks(estimates, failures),
            "limitations": limitations,
            "bootstrap_intervals": self.intervals(estimates, policy.confidence),
        }

    def draw(
        self, rng: numpy.random.Generator
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, dict[str, Any]]:
        """Draws whole clusters and gives the selected copies fresh labels.

        Args:
            rng: Seeded random generator owned by the sensitivity report.

        Returns:
            Resampled rows, outcomes, fresh cluster labels, and digest
            evidence.

        Raises:
            ValueError: If there are no cluster labels, the labels are not
                hashable, or the source data contain fewer than two
                clusters.
        """
        if self.clusters is None:
            raise errors.InputError(
                "hierarchical_linear requires cluster labels"
            )
        matrix, values, sampled, record = self.cluster(rng, self.clusters)
        return (
            matrix,
            values,
            sampled,
            {
                **record,
                "fresh_cluster_identity_digest": self.digest(
                    numpy.arange(record["sampled_units"], dtype=numpy.int64)
                ),
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plain(Resampled):
    """The causal bootstrap, which resamples rows or declared clusters.

    Row-level causal policies resample observations independently.
    Clustered causal policies resample complete declared clusters,
    preserving each cluster as a sampling unit and assigning every selected
    copy a distinct bootstrap cluster label for the influence-function
    covariance.
    """

    estimators: ClassVar[frozenset[str]] = CAUSAL_ESTIMATORS - {"bayesian_ate"}
    family: ClassVar[str] = "causal"
    prefix: ClassVar[str] = "clustered"

    def sensitivity(self, section: Mapping[str, Any]) -> dict[str, Any]:
        """Estimates causal sampling sensitivity with a bootstrap.

        Args:
            section: The sampling section recorded before the bootstrap;
                the result replaces it.

        Returns:
            Serializable sampling-sensitivity evidence, including percentile
            intervals, resampling-unit evidence, and every failed replicate.

        Raises:
            ValueError: If the bootstrap cannot produce at least two valid,
                independently reference-checked replicates, or clustered
                labels are unhashable or form fewer than two clusters.
        """
        del section
        policy = self.policy
        rng = numpy.random.default_rng(policy.seed)
        unit = "cluster" if self.clusters is not None else "row"
        count = (
            len(tuple(dict.fromkeys(self.clusters.tolist())))
            if self.clusters is not None
            else len(self.values)
        )
        estimates, draws, failures = self.replicate(
            functools.partial(self.draw, rng), {"resampling_unit": unit}
        )
        return {
            "status": "partial" if failures else "available",
            "method": "nonparametric_percentile_bootstrap",
            "bootstrap_replicates": policy.replicates,
            "successful_replicates": len(estimates),
            "failed_replicates": len(failures),
            "confidence_level": policy.confidence,
            "seed": policy.seed,
            "resampling_unit": unit,
            "source_unit_count": count,
            "source_row_count": len(self.values),
            "draws": draws,
            "failures": failures,
            "reference_checks": self.checks(estimates, failures),
            "bootstrap_intervals": self.intervals(estimates, policy.confidence),
        }

    def draw(
        self, rng: numpy.random.Generator
    ) -> tuple[
        numpy.ndarray, numpy.ndarray, numpy.ndarray | None, dict[str, Any]
    ]:
        """Draws one causal bootstrap sample and its unit evidence.

        Args:
            rng: Seeded random generator owned by the sensitivity report.

        Returns:
            The resampled rows, the resampled outcomes, fresh cluster labels
            (None without clusters), and a dictionary of sampling evidence
            including a digest of the drawn indices.

        Raises:
            ValueError: If the cluster labels are not hashable or the source
                data contain fewer than two clusters.
        """
        clusters = self.clusters
        values = self.values
        if clusters is None:
            indices = rng.integers(0, len(values), size=len(values))
            return (
                self.matrix[indices],
                values[indices],
                None,
                {
                    "sampled_rows": len(indices),
                    "source_unit_count": len(values),
                    "sample_digest": self.digest(indices),
                },
            )
        return self.cluster(rng, clusters)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rows(Bootstrap):
    """A row bootstrap that refits only the likelihood, unchecked."""

    def sensitivity(self, section: Mapping[str, Any]) -> dict[str, Any]:
        """Adds row-bootstrap percentile intervals to the section.

        Args:
            section: The sampling section recorded before the bootstrap.

        Returns:
            The section with its ``bootstrap_intervals``.
        """
        rng = numpy.random.default_rng(self.policy.seed)
        estimates: list[numpy.ndarray] = []
        for ignored in range(self.policy.replicates):
            del ignored
            rows = rng.integers(0, len(self.values), size=len(self.values))
            estimates.append(self.refit(rows))
        return {
            **section,
            "bootstrap_intervals": self.intervals(
                estimates, self.policy.confidence
            ),
        }

    @abc.abstractmethod
    def refit(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Refits the coefficients on one draw of rows.

        Args:
            rows: Row indices of the draw.

        Returns:
            The coefficients of the draw.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Linear(Rows):
    """The row bootstrap of the linear estimator."""

    estimators: ClassVar[frozenset[str]] = frozenset({"linear"})

    def refit(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Refits ordinary least squares on one draw of rows.

        Args:
            rows: Row indices of the draw.

        Returns:
            The least-squares coefficients of the draw.
        """
        fitted: numpy.ndarray = linear.Linear.solve(
            self.design[rows], self.values[rows]
        )[0]
        return fitted


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Logistic(Rows):
    """The row bootstrap of the logistic and Bayesian estimators."""

    estimators: ClassVar[frozenset[str]] = frozenset(
        {"logistic", "bayesian_linear", "bayesian_ate"}
    )

    def refit(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Refits the logistic likelihood on one draw of rows.

        Args:
            rows: Row indices of the draw.

        Returns:
            The logistic coefficients of the draw.
        """
        fitted: numpy.ndarray = linear.Logistic.solve(
            self.design[rows],
            self.values[rows],
            self.policy.iterations,
            self.policy.tolerance,
        )[0]
        return fitted
