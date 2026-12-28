"""The covariance kinds a policy names, one registered class per kind.

Each kind a `Config` gives in `covariance` (`iid`, `hc3`, `clustered`) is a
subclass that registers itself under that name through `__init_subclass__`.
The subclass carries everything that differs between the kinds: the
regression sandwich of the linear and logistic fits, the sampling units of a
stacked influence covariance, the variance of a scalar causal influence
score, the cluster evidence a fit reports and the name of its uncertainty
method. The estimators ask the policy's kind instead of comparing its name.
"""

import abc
from collections.abc import Mapping
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.declaration import MIN_CLUSTERS
from scmle.evaluation.parameter_estimation.declaration import MIN_INFLUENCE_ROWS
from scmle.evaluation.parameter_estimation.inputs import Sample

logger = logging.getLogger(__name__)


class Covariance(abc.ABC):
    """One covariance kind; the base behaves as independent rows do.

    Attributes:
        kinds: Every registered covariance class, by kind name.
        kind: The covariance name a `Config` gives to select the class.
    """

    kinds: ClassVar[dict[str, type["Covariance"]]] = {}
    kind: ClassVar[str] = ""

    def __init_subclass__(cls, kind: str = "", **kwargs: Any) -> None:
        """Registers a subclass under the covariance name it declares.

        Args:
            kind: The covariance name.
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        cls.kind = kind
        Covariance.kinds[kind] = cls

    @classmethod
    def named(cls, kind: str) -> "Covariance":
        """Builds the covariance a policy names.

        Args:
            kind: ``iid``, ``hc3`` or ``clustered``.

        Returns:
            An instance of the registered class.

        Raises:
            InputError: If no covariance is registered under the name.
        """
        if kind not in Covariance.kinds:
            logger.debug("refused covariance: %s is not registered", kind)
            raise errors.InputError(f"unknown covariance: {kind}")
        return Covariance.kinds[kind]()

    @abc.abstractmethod
    def sandwich(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
        bread: numpy.ndarray,
        weighted: numpy.ndarray,
        scale: float,
    ) -> numpy.ndarray:
        """Computes the covariance of regression coefficients.

        A singular design makes the bread's inversion raise numpy's
        `LinAlgError` before this runs.

        Args:
            design: Design matrix including the intercept column.
            residuals: Residuals of the fit (outcome minus fitted
                probability for logistic fits).
            clusters: Cluster label of every row, or None.
            bread: Inverse of the (weighted) information matrix.
            weighted: The design with each row times its working weight.
            scale: Residual variance of a linear fit; 1 for a logistic fit.

        Returns:
            The coefficient covariance matrix.
        """

    def require(
        self, clusters: numpy.ndarray | None
    ) -> None:  # handled: only clustered covariance needs labels
        """Checks that the kind has the cluster labels it needs; none here.

        Args:
            clusters: Validated cluster labels, or None.
        """
        del clusters

    def restrict(self, clusters: numpy.ndarray | None, estimator: str) -> None:
        """Refuses cluster labels an estimator would silently ignore.

        Args:
            clusters: Validated cluster labels, or None.
            estimator: Estimator name used in the error message.

        Raises:
            InputError: If labels are given; only clustered covariance
                reads them.
        """
        if clusters is not None:
            logger.debug(
                "refused %s cluster labels under %s", estimator, self.kind
            )
            raise errors.InputError(
                f"{estimator} cluster labels require covariance='clustered'"
            )

    def label(self, fitted: str, measured: str) -> str:
        """Names the uncertainty method a fit reports.

        Args:
            fitted: The method's name for independent rows.
            measured: The method's name for declared clusters.

        Returns:
            `fitted`.
        """
        del measured
        return fitted

    def describe(self, clusters: numpy.ndarray | None) -> dict[str, Any]:
        """The cluster evidence a fit adds to its diagnostics; none here.

        Args:
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            An empty dictionary.
        """
        del clusters
        return {}

    def detail(self, uncertainty: Mapping[str, Any]) -> dict[str, Any]:
        """The cluster evidence of a causal influence variance; none here.

        Args:
            uncertainty: The method description of `disperse`.

        Returns:
            An empty dictionary.
        """
        del uncertainty
        return {}

    def units(
        self, influence: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> numpy.ndarray:
        """Groups the per-row influence into independent sampling units.

        Args:
            influence: Rows by coefficients influence values.
            clusters: Unused; every row is its own unit.

        Returns:
            The rows themselves.
        """
        del clusters
        return influence

    def correction(self, count: int, rows: int, width: int) -> float:
        """The finite-sample factor of a covariance over sampling units.

        Args:
            count: Number of sampling units.
            rows: Number of rows.
            width: Number of coefficients.

        Returns:
            1.0: independent rows need no factor.
        """
        del count, rows, width
        return 1.0

    def stacked(
        self, influence: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> numpy.ndarray:
        """Turns the per-row influence of stacked equations into a covariance.

        Args:
            influence: Rows by coefficients influence values.
            clusters: Cluster label of every row, or None.

        Returns:
            ``sum_u IF_u IF_u' / n^2`` over the sampling units of `units`,
            times the kind's `correction`.
        """
        rows, width = influence.shape
        found = self.units(influence, clusters)
        factor = self.correction(len(found), rows, width)
        result: numpy.ndarray = factor * found.T @ found / rows**2
        return result

    def dof(
        self, influence: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> float:
        """Finds the Satterthwaite degrees of freedom of the variances.

        A variance estimated as ``sum_u f_u^2`` has about
        ``(sum_u f_u^2)^2 / sum_u f_u^4`` degrees of freedom (the
        moment-matched chi-square of Satterthwaite 1946, Biometrics
        Bulletin 2(6), 110-114, for a sum of independent variance
        estimates, here counting each unit's ``f_u^2`` as one on a single
        degree of freedom). Density ratio weights put most of the influence
        on a few rows, so this is far below the row count: on the C3 dose
        world at a variance ratio of 1.16 its median is 15 for 400 rows,
        and Student's t on it raised the 1500-trial coverage from 0.919 to
        0.937.

        Args:
            influence: Rows by coefficients influence values.
            clusters: Cluster label of every row, or None.

        Returns:
            The smallest degrees of freedom over the coefficients.
        """
        squares = self.units(influence, clusters) ** 2
        return float(
            numpy.min(squares.sum(axis=0) ** 2 / (squares**2).sum(axis=0))
        )

    @staticmethod
    def center(influence: numpy.ndarray) -> numpy.ndarray:
        """Validates observation-level influence scores and centers them.

        Args:
            influence: Observation-level influence scores.

        Returns:
            The scores minus their mean.

        Raises:
            InputError: If the scores are not one-dimensional, are fewer
                than two, or are not finite.
        """
        scores = numpy.asarray(influence, dtype=float)
        if scores.ndim != 1:
            raise errors.InputError("influence scores must have shape (rows,)")
        if len(scores) < MIN_INFLUENCE_ROWS:
            raise errors.InputError(
                "influence uncertainty needs at least two rows"
            )
        if not numpy.isfinite(scores).all():
            raise errors.InputError(
                "influence scores must contain only finite values"
            )
        centered: numpy.ndarray = scores - numpy.mean(scores)
        return centered

    def disperse(
        self, influence: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> tuple[float, dict[str, Any]]:
        """Computes the variance of a causal estimate from its influence.

        This is intentionally separate from the regression `sandwich`:
        causal ATE uncertainty is defined over an influence function, not
        over a model residual score.

        Args:
            influence: Observation-level influence scores.
            clusters: Cluster label of each row; needed for ``clustered``.

        Returns:
            The variance of the estimate and a dictionary describing the
            method (with cluster diagnostics for clustered uncertainty).

        Raises:
            InputError: If `center` rejects the scores or the kind has no
                influence variance.
        """
        return self.spread(self.center(influence), clusters)

    def spread(
        self, centered: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> tuple[float, dict[str, Any]]:
        """Refuses an influence variance; only iid and clustered have one.

        Args:
            centered: Centered observation-level influence scores.
            clusters: Unused.

        Raises:
            InputError: Always.
        """
        del centered, clusters
        logger.debug("refused influence covariance kind %s", self.kind)
        raise errors.InputError(
            "causal influence uncertainty supports only iid or clustered "
            "covariance"
        )


class Independent(Covariance, kind="iid"):
    """The model-based covariance under independent, equal-variance rows."""

    def sandwich(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
        bread: numpy.ndarray,
        weighted: numpy.ndarray,
        scale: float,
    ) -> numpy.ndarray:
        """Returns the scaled bread.

        Args:
            design: Design matrix including the intercept column.
            residuals: Residuals of the fit.
            clusters: Unused.
            bread: Inverse of the (weighted) information matrix.
            weighted: Unused.
            scale: Residual variance of a linear fit; 1 for a logistic fit.

        Returns:
            ``scale * bread``.
        """
        del design, residuals, clusters, weighted
        result: numpy.ndarray = scale * bread
        return result

    def spread(
        self, centered: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> tuple[float, dict[str, Any]]:
        """Computes the variance of the mean score over independent rows.

        Args:
            centered: Centered observation-level influence scores.
            clusters: Unused.

        Returns:
            The variance of the mean score and the method description.
        """
        del clusters
        variance = float(
            numpy.sum(centered**2) / (len(centered) - 1) / len(centered)
        )
        return variance, {
            "method": "iid_centered_influence_function",
            "centered": True,
        }


class Heteroskedastic(Covariance, kind="hc3"):
    """The HC3 sandwich: leverage-corrected residuals in the meat."""

    def sandwich(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
        bread: numpy.ndarray,
        weighted: numpy.ndarray,
        scale: float,
    ) -> numpy.ndarray:
        """Returns the HC3 sandwich.

        Args:
            design: Design matrix including the intercept column.
            residuals: Residuals of the fit.
            clusters: Unused.
            bread: Inverse of the (weighted) information matrix.
            weighted: The design with each row times its working weight.
            scale: Unused.

        Returns:
            ``bread S'S bread`` with each score row scaled by the residual
            over one minus its leverage.
        """
        del clusters, scale
        leverage = numpy.sum((design @ bread) * weighted, axis=1)
        adjusted = residuals / numpy.maximum(1.0 - leverage, 1e-12)
        scores = design * adjusted[:, None]
        return numpy.asarray(bread @ (scores.T @ scores) @ bread)


class Clustered(Covariance, kind="clustered"):
    """Declared clusters as the independent sampling units."""

    def sandwich(
        self,
        design: numpy.ndarray,
        residuals: numpy.ndarray,
        clusters: numpy.ndarray | None,
        bread: numpy.ndarray,
        weighted: numpy.ndarray,
        scale: float,
    ) -> numpy.ndarray:
        """Returns the cluster-robust sandwich.

        Args:
            design: Design matrix including the intercept column.
            residuals: Residuals of the fit.
            clusters: Cluster label of every row.
            bread: Inverse of the (weighted) information matrix.
            weighted: Unused.
            scale: Unused.

        Returns:
            The `correction` times the sandwich of the within-cluster score
            sums.

        Raises:
            InputError: If there are no labels or fewer than two clusters.
        """
        del weighted, scale
        if clusters is None:
            logger.debug("refused clustered covariance: no labels")
            raise errors.InputError("cluster labels are required")
        groups = []
        for label in dict.fromkeys(clusters.tolist()):
            group = clusters == label
            groups.append(design[group].T @ residuals[group])
        if len(groups) < MIN_CLUSTERS:
            logger.debug("refused clustered covariance: one cluster")
            raise errors.InputError(
                "clustered covariance needs at least two clusters"
            )
        meat = sum(numpy.outer(score, score) for score in groups)
        factor = self.correction(len(groups), len(design), design.shape[1])
        sandwich: numpy.ndarray = factor * bread @ meat @ bread
        return sandwich

    def require(self, clusters: numpy.ndarray | None) -> None:
        """Requires cluster labels.

        Args:
            clusters: Validated cluster labels, or None.

        Raises:
            InputError: If there are no labels.
        """
        if clusters is None:
            logger.debug("refused clustered covariance: no labels")
            raise errors.InputError("clustered covariance needs cluster labels")

    def restrict(self, clusters: numpy.ndarray | None, estimator: str) -> None:
        """Accepts cluster labels, which clustered covariance reads.

        Args:
            clusters: Validated cluster labels, or None.
            estimator: Unused.
        """
        del clusters, estimator

    def label(self, fitted: str, measured: str) -> str:
        """Names the uncertainty method a fit reports.

        Args:
            fitted: The method's name for independent rows.
            measured: The method's name for declared clusters.

        Returns:
            `measured`.
        """
        del fitted
        return measured

    def describe(self, clusters: numpy.ndarray | None) -> dict[str, Any]:
        """The cluster evidence a fit adds to its diagnostics.

        Args:
            clusters: Cluster labels of the kept rows.

        Returns:
            The `Sample.clustering` record under ``cluster_uncertainty``.
        """
        return {"cluster_uncertainty": Sample.clustering(clusters)}

    def detail(self, uncertainty: Mapping[str, Any]) -> dict[str, Any]:
        """The cluster evidence of a causal influence variance.

        Args:
            uncertainty: The method description of `disperse`.

        Returns:
            Its cluster diagnostics.
        """
        return dict(uncertainty["cluster_diagnostics"])

    def units(
        self, influence: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> numpy.ndarray:
        """Sums the per-row influence within each cluster.

        Args:
            influence: Rows by coefficients influence values.
            clusters: Cluster label of every row.

        Returns:
            The influence summed within each cluster, in first-appearance
            order.

        Raises:
            InputError: If there are no labels or fewer than two clusters.
        """
        labels = Sample.validate(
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

    def correction(self, count: int, rows: int, width: int) -> float:
        """The finite-sample factor of a cluster-robust covariance.

        Args:
            count: Number of clusters `G`.
            rows: Number of rows `n`.
            width: Number of coefficients `k`.

        Returns:
            ``G / (G - 1) * (n - 1) / (n - k)``, the denominator at least 1.
        """
        return count / (count - 1) * (rows - 1) / max(rows - width, 1)

    def spread(
        self, centered: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> tuple[float, dict[str, Any]]:
        """Computes the clustered variance with its cluster diagnostics.

        Args:
            centered: Centered observation-level influence scores.
            clusters: Cluster label of each row.

        Returns:
            The variance and the method description.

        Raises:
            InputError: If `tally` rejects the labels, or the variance is
                not finite and non-negative.
        """
        variance, count, sizes = self.tally(centered, clusters)
        if not math.isfinite(variance) or variance < 0.0:
            raise errors.InputError(
                "clustered influence variance must be finite"
            )
        return variance, {
            "method": "clustered_centered_influence_function",
            "centered": True,
            "cluster_diagnostics": {
                "cluster_count": count,
                "cluster_sizes": sizes,
                "uncertainty_method": "clustered_centered_influence_function",
            },
        }

    def tally(
        self, centered: numpy.ndarray, clusters: numpy.ndarray | None
    ) -> tuple[float, int, list[int]]:
        """Sums centered influence scores within clusters.

        Args:
            centered: Centered observation-level influence scores.
            clusters: Cluster label of each row.

        Returns:
            The clustered variance with the factor `correction` gives no
            coefficients, ``G / (G - 1) * (n - 1) / n``; the cluster count;
            and the cluster sizes in first-appearance order.

        Raises:
            InputError: If there are no labels, labels that are unhashable
                or of the wrong length, or fewer than two clusters.
        """
        if clusters is None:
            raise errors.InputError("clustered covariance needs cluster labels")
        members = Sample.validate(clusters.tolist(), len(centered))
        if members is None:
            raise errors.InputError("clustered covariance needs cluster labels")
        try:
            labels = tuple(dict.fromkeys(members.tolist()))
        except TypeError as error:
            raise errors.InputError(
                "cluster labels must be hashable scalar values"
            ) from error
        if len(labels) < MIN_CLUSTERS:
            raise errors.InputError(
                "clustered covariance needs at least two clusters"
            )
        sums = []
        sizes = []
        for label in labels:
            membership = members == label
            sums.append(float(numpy.sum(centered[membership])))
            sizes.append(int(numpy.sum(membership)))
        totals = numpy.asarray(sums, dtype=float)
        rows = len(centered)
        factor = self.correction(len(labels), rows, 0)
        variance = float(factor * numpy.sum(totals**2) / rows**2)
        return variance, len(labels), sizes
