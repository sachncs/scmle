"""Finding groups in unlabeled rows, and judging whether they are real.

Several methods and cluster counts are tried on standardized features. Each
candidate is scored by the silhouette (cohesion against separation, higher is
better), Davies-Bouldin (lower is better) and Calinski-Harabasz (higher is
better) indices, and by stability: the same method is refit on bootstrap
resamples, every resample's labels are compared with the full-data labels on
the rows both saw, and the mean adjusted Rand index says whether the same
groups come back. Clusters that do not survive resampling are not findings.
When true groups are known, `compare` gives the adjusted Rand index
and normalized mutual information against them.

The chosen candidate is refitted as a `model`: median imputation, the
standardization, and a clusterer that assigns new rows. k-means and the
Gaussian mixture assign with their own `predict`; agglomerative clustering
has none, so `Centroids` assigns each new row to the nearest cluster mean of
the training rows (the nearest-centroid rule).
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base
from sklearn import cluster
from sklearn import impute
from sklearn import metrics
from sklearn import mixture
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import errors

logger = logging.getLogger(__name__)

MIN_ROWS = 30
MIN_CLUSTER_COUNT = 2
STABLE_ARI = 0.7
METHODS = ("kmeans", "gaussian_mixture", "agglomerative")
TASK = "clustering"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """One method at one cluster count.

    Attributes:
        method: Method name.
        clusters: Number of clusters.
        silhouette: Mean silhouette in [-1, 1].
        davies_bouldin: Davies-Bouldin index (lower is better).
        calinski_harabasz: Calinski-Harabasz index (higher is better).
        stability: Mean adjusted Rand index against bootstrap refits.
    """

    method: str
    clusters: int
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    stability: float

    @staticmethod
    def score(matrix: numpy.ndarray, labels: Any) -> dict[str, float]:
        """Computes the internal validity indices of a grouping.

        Args:
            matrix: Feature matrix, one row per observation.
            labels: The cluster of each row.

        Returns:
            A dict with `silhouette`, `davies_bouldin` and
            `calinski_harabasz`. Fewer than two distinct labels get the worst
            values (-1, infinity and 0), since none of the indices is defined
            for one group.
        """
        if len(set(numpy.asarray(labels).tolist())) < MIN_CLUSTER_COUNT:
            return {
                "silhouette": -1.0,
                "davies_bouldin": float("inf"),
                "calinski_harabasz": 0.0,
            }
        return {
            "silhouette": float(metrics.silhouette_score(matrix, labels)),
            "davies_bouldin": float(
                metrics.davies_bouldin_score(matrix, labels)
            ),
            "calinski_harabasz": float(
                metrics.calinski_harabasz_score(matrix, labels)
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Clustering:
    """The candidates, the choice and a profile of the chosen clusters.

    Attributes:
        candidates: Every method and count tried.
        best: The candidate with the highest silhouette among the stable
            ones (or among all, if none is stable).
        stable: Whether `best` reached the stability threshold.
        labels: Cluster of each input row for `best`.
        sizes: Rows per cluster.
        profile: Mean of each feature per cluster, in original units.
        model: The fitted pipeline (imputation, standardization and the
            clusterer of `best`) whose `predict` assigns rows to clusters;
            it reads the numeric columns of `profile`.
    """

    candidates: tuple[Candidate, ...]
    best: Candidate
    stable: bool
    labels: numpy.ndarray
    sizes: dict[int, int]
    profile: pandas.DataFrame
    model: Any = None

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record of the report.

        Returns:
            A dict with keys `candidates` (list of candidate dicts), `best` (the
            chosen candidate as a dict), `stable` and `sizes` (cluster sizes
            keyed by the cluster label as a string). The per-row labels and the
            profile are omitted.
        """
        return {
            "candidates": [dataclasses.asdict(c) for c in self.candidates],
            "best": dataclasses.asdict(self.best),
            "stable": self.stable,
            "sizes": {str(k): v for k, v in self.sizes.items()},
        }

    @staticmethod
    def complete(
        features: pandas.DataFrame, counts: range | tuple[int, ...]
    ) -> pandas.DataFrame:
        """The complete numeric rows `discover` clusters, once checked.

        Args:
            features: The feature frame `discover` was given.
            counts: The cluster counts to try.

        Returns:
            The numeric columns, without rows that miss a value.

        Raises:
            InputError: If there are fewer than `MIN_ROWS` rows (or complete
                numeric rows), no numeric column, or a count below 2 or not
                below the number of complete rows.
        """
        if len(features) < MIN_ROWS:
            logger.debug("clustering got %d rows", len(features))
            raise errors.InputError(
                f"clustering needs at least {MIN_ROWS} rows"
            )
        if min(counts) < MIN_CLUSTER_COUNT:
            logger.debug("cluster counts start below %d", MIN_CLUSTER_COUNT)
            raise errors.InputError("cluster counts start at 2")
        numeric = features.select_dtypes("number")
        if numeric.columns.empty:
            logger.debug("clustering found no numeric column")
            raise errors.InputError("clustering found no numeric column")
        numeric = numeric.dropna()
        if len(numeric) < MIN_ROWS:
            logger.debug("clustering has %d complete rows", len(numeric))
            raise errors.InputError(
                f"clustering needs at least {MIN_ROWS} complete rows of the "
                f"numeric columns; {len(numeric)} have no missing value"
            )
        if max(counts) >= len(numeric):
            logger.debug(
                "cluster count %d is not below %d rows",
                max(counts),
                len(numeric),
            )
            raise errors.InputError(
                f"use fewer clusters than complete rows ({len(numeric)})"
            )
        return numeric

    @classmethod
    def discover(
        cls,
        features: pandas.DataFrame,
        counts: range | tuple[int, ...] = range(2, 9),
        methods: tuple[str, ...] = METHODS,
        rounds: int = 10,
        seed: int = 0,
    ) -> Self:
        """Tries each method at each count and picks the best stable one.

        Args:
            features: Numeric feature frame. Non-numeric columns are dropped,
                then rows with missing values; the rest is standardized.
            counts: Cluster counts to try (each at least 2).
            methods: Methods from `METHODS`.
            rounds: Bootstrap refits per candidate for the stability score.
            seed: Random seed.

        Returns:
            The report: every candidate, the best one (highest silhouette
            among candidates whose stability reaches `STABLE_ARI`, or among
            all if none does), its labels, sizes and per-cluster feature
            means.

        Raises:
            InputError: If there are fewer than `MIN_ROWS` rows (or complete
                numeric rows), no numeric column, a count below 2 or not below
                the number of complete rows, or an unknown method.
        """
        numeric = cls.complete(features, counts)
        matrix = preprocessing.StandardScaler().fit_transform(numeric)
        scored = []
        for name in methods:
            for count in counts:
                method = Method.create(name, count, seed)
                candidate, labels = method.attempt(matrix, rounds)
                scored.append((method, candidate, labels))
        candidates = tuple(item[1] for item in scored)
        stable = [c for c in candidates if c.stability >= STABLE_ARI]
        pool = stable or list(candidates)
        best = max(pool, key=lambda c: c.silhouette)
        chosen = next(item for item in scored if item[1] is best)
        method, labels = chosen[0], chosen[2]
        logger.info(
            "clustering chose %s at %d clusters from %d candidates "
            "(stable: %s)",
            best.method,
            best.clusters,
            len(candidates),
            bool(stable),
        )
        profile = numeric.assign(cluster=labels).groupby("cluster").mean()
        sizes = {
            int(str(k)): int(v)
            for k, v in pandas.Series(labels).value_counts().items()
        }
        return cls(
            candidates=candidates,
            best=best,
            stable=bool(stable),
            labels=labels,
            sizes=sizes,
            profile=profile,
            model=method.fit(numeric, labels),
        )

    @staticmethod
    def compare(truth: Any, labels: Any) -> dict[str, float]:
        """Compares labels with known groups.

        Args:
            truth: The known group of each row.
            labels: The cluster label of each row, in the same order.

        Returns:
            A dict with `adjusted_rand` (adjusted Rand index) and
            `normalized_mutual_info` (normalized mutual information).
        """
        return {
            "adjusted_rand": float(metrics.adjusted_rand_score(truth, labels)),
            "normalized_mutual_info": float(
                metrics.normalized_mutual_info_score(truth, labels)
            ),
        }


class Centroids(base.ClusterMixin, base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Assigns rows to the nearest cluster mean, for agglomerative clustering.

    Attributes:
        centers: One row per cluster: the mean of its training rows.
        clusters: The cluster label of each row of `centers`.
    """

    def __init__(self) -> None:
        """Starts unfitted."""
        self.centers = numpy.empty((0, 0))
        self.clusters = numpy.empty(0, dtype=int)

    def __sklearn_is_fitted__(self) -> bool:
        """Whether `fit` has stored the cluster means.

        Returns:
            True once there is at least one cluster.
        """
        return bool(len(self.clusters))

    def fit(self, matrix: numpy.ndarray, labels: numpy.ndarray) -> Self:
        """Stores the mean of each cluster.

        Args:
            matrix: Standardized feature matrix, one row per observation.
            labels: The cluster of each row.

        Returns:
            This assigner.
        """
        self.clusters = numpy.unique(labels)
        self.centers = numpy.vstack(
            [matrix[labels == label].mean(axis=0) for label in self.clusters]
        )
        return self

    def predict(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """Labels each row with its nearest cluster mean.

        Args:
            matrix: Standardized feature matrix, one row per observation.

        Returns:
            The cluster label of each row.
        """
        gaps = ((matrix[:, None, :] - self.centers[None]) ** 2).sum(axis=2)
        return numpy.asarray(self.clusters[gaps.argmin(axis=1)])


class Method(abc.ABC):
    """One clustering method at one cluster count.

    Every concrete subclass registers itself under its `name`, so
    `Method.create` finds it from the name a caller gives.

    Attributes:
        name: The method name, one of `METHODS`.
        registry: Every registered method class, keyed by name.
        count: Number of clusters.
        seed: Random seed of the full fit.
    """

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["Method"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Method.registry[cls.name] = cls

    def __init__(self, count: int, seed: int) -> None:
        """Initializes the method.

        Args:
            count: Number of clusters.
            seed: Random seed of the full fit.
        """
        self.count = count
        self.seed = seed

    @classmethod
    def create(cls, name: str, count: int, seed: int) -> "Method":
        """Creates the method registered under a name.

        Args:
            name: One of `METHODS`.
            count: Number of clusters.
            seed: Random seed of the full fit.

        Returns:
            The method.

        Raises:
            InputError: If `name` is not one of `METHODS`.
        """
        if name not in cls.registry:
            logger.debug("unknown clustering method %r", name)
            raise errors.InputError(
                f"unknown method '{name}'; use one of {METHODS}"
            )
        return cls.registry[name](count, seed)

    @abc.abstractmethod
    def build(self, seed: int) -> Any:
        """Creates an unfitted clusterer.

        Args:
            seed: Random seed (not used by agglomerative clustering).

        Returns:
            An unfitted scikit-learn clusterer with `fit_predict`.
        """

    def assign(self, matrix: numpy.ndarray, seed: int) -> Any:
        """Fits a clusterer and labels the rows.

        Args:
            matrix: Feature matrix, one row per observation.
            seed: Random seed of this fit.

        Returns:
            The cluster label of each row, in row order.
        """
        return self.build(seed).fit_predict(matrix)

    def stability(
        self, matrix: numpy.ndarray, full: numpy.ndarray, rounds: int
    ) -> float:
        """Computes the mean adjusted Rand index of bootstrap refits.

        Each round resamples rows with replacement, refits with the seed
        offset by the round number, and compares the new labels with the
        full-fit labels on the distinct rows drawn.

        Args:
            matrix: Feature matrix, one row per observation.
            full: Labels from fitting all rows.
            rounds: Number of bootstrap refits.

        Returns:
            The mean adjusted Rand index over the rounds (1.0 means identical
            groupings).
        """
        generator = numpy.random.default_rng(self.seed)
        scores = []
        for offset in range(1, rounds + 1):
            rows = numpy.unique(generator.choice(len(matrix), len(matrix)))
            labels = self.assign(matrix[rows], self.seed + offset)
            scores.append(metrics.adjusted_rand_score(full[rows], labels))
        return float(numpy.mean(scores))

    def attempt(
        self, matrix: numpy.ndarray, rounds: int
    ) -> tuple[Candidate, numpy.ndarray]:
        """Fits and scores the method on all rows.

        Args:
            matrix: Feature matrix, one row per observation.
            rounds: Bootstrap refits for the stability score.

        Returns:
            A pair of the scored candidate and the full-fit labels. If the fit
            yields fewer than two distinct labels, the candidate carries the
            worst scores (silhouette -1, Davies-Bouldin infinity,
            Calinski-Harabasz 0, stability 0) and no indices are computed.
        """
        labels = self.assign(matrix, self.seed)
        indices = Candidate.score(matrix, labels)
        if len(set(labels)) < MIN_CLUSTER_COUNT:
            stability = 0.0
        else:
            stability = self.stability(matrix, labels, rounds)
        logger.debug(
            "%s at %d clusters has stability %.3f",
            self.name,
            self.count,
            stability,
        )
        candidate = Candidate(
            method=self.name,
            clusters=self.count,
            **indices,
            stability=stability,
        )
        return candidate, labels

    def final(self) -> Any:
        """Creates the clusterer that assigns new rows after the search.

        Returns:
            An unfitted clusterer seeded as the full fit was.
        """
        return self.build(self.seed)

    def fit(
        self, numeric: pandas.DataFrame, labels: numpy.ndarray
    ) -> pipeline.Pipeline:
        """Refits the method as a pipeline that assigns new rows.

        The clusterer is refitted with the seed of the full fit on the same
        standardized rows, so it gives every training row the label `labels`
        holds.

        Args:
            numeric: The complete numeric rows the method was chosen on.
            labels: Its labels for those rows.

        Returns:
            A fitted pipeline of median imputation, standardization and the
            clusterer.
        """
        steps = [
            ("impute", impute.SimpleImputer(strategy="median")),
            ("scale", preprocessing.StandardScaler()),
            ("cluster", self.final()),
        ]
        return pipeline.Pipeline(steps).fit(numeric, labels)


class Means(Method):
    """k-means with five initializations."""

    name = "kmeans"

    def build(self, seed: int) -> Any:
        """Creates an unfitted k-means clusterer.

        Args:
            seed: Random seed.

        Returns:
            The clusterer.
        """
        return cluster.KMeans(self.count, n_init=5, random_state=seed)  # pyright: ignore[reportArgumentType]  # scikit-learn infers this parameter as str from its default


class Mixture(Method):
    """A Gaussian mixture."""

    name = "gaussian_mixture"

    def build(self, seed: int) -> Any:
        """Creates an unfitted Gaussian mixture.

        Args:
            seed: Random seed.

        Returns:
            The clusterer.
        """
        return mixture.GaussianMixture(self.count, random_state=seed)


class Agglomerative(Method):
    """Agglomerative clustering, assigning new rows with `Centroids`."""

    name = "agglomerative"

    def build(self, seed: int) -> Any:  # noqa: ARG002 -- agglomerative clustering is deterministic
        """Creates an unfitted agglomerative clusterer.

        Args:
            seed: Unused; agglomerative clustering is deterministic.

        Returns:
            The clusterer.
        """
        return cluster.AgglomerativeClustering(self.count)

    def final(self) -> Any:
        """Creates the nearest-centroid assigner, since this has no predict.

        Returns:
            An unfitted `Centroids`.
        """
        return Centroids()
