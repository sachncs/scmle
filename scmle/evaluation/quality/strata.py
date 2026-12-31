"""Hidden strata within a class (K4) and high-error regions (L3).

`Strata` clusters the evaluation rows of each class on their numeric
features and compares the model's accuracy on the worst cluster with its
accuracy on the whole class: a class merged from subclasses of different
difficulty hides a failing subclass behind a good class average
(Oakden-Rayner et al., Sohoni et al. [17]).

`Regions` looks for a coherent region of an embedding space where the
model is wrong more often than its own confidence says (the Spotlight and
Domino idea [15] [16]): the embedding of a tabular row is its scaled
numeric features beside the model's class probabilities, the model's own
learned coordinates. The region found is tested against the same search
run on labels drawn from the model's own probabilities (the consistency
resampling of calibration testing), so a calibrated model holds the null.
"""

import logging
import math
from typing import ClassVar

import numpy
import pandas
from sklearn import cluster
from sklearn import metrics
from sklearn import neighbors

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Scaled:
    """The numeric evaluation columns, imputed by the median and scaled.

    Attributes:
        columns: The numeric columns present in the evaluation rows.
        matrix: The scaled values (rows by columns); empty without columns.
    """

    def __init__(self, inputs: diagnostics.Input) -> None:
        """Scales the numeric evaluation columns.

        Args:
            inputs: The evaluation data and its feature plan.
        """
        self.columns = [c for c in inputs.plan.numeric if c in inputs.features]
        frame = inputs.features[self.columns].apply(
            pandas.to_numeric, errors="coerce"
        )
        frame = frame.fillna(frame.median()).fillna(0.0)
        spread = frame.std(ddof=0).replace(0.0, 1.0)
        self.matrix = ((frame - frame.mean()) / spread).to_numpy(dtype=float)


class Strata(probe.Probe):
    """K4: a hidden subclass the model fails behind a good class average.

    The evaluation rows of each class are clustered (k-means on the scaled
    numeric columns, k in `clusters` chosen by silhouette, every cluster
    holding at least `support` rows). The relative gap of a class is its
    accuracy less the accuracy of its worst cluster, over its accuracy;
    the statistic is the largest relative gap over the classes,
    bootstrapped with the cluster labels held fixed
    (`probe.Interval.resample`) and held to `stratum`. Opt-in group
    `labels`. Catalogue id K4, reference [17] of ml_testing.md.

    Attributes:
        stratum: Ceiling on the relative gap, 0.20. Derivation: the
            `stratum` variable of ml_testing.md section 2.11 (K4).
        support: Fewest rows of a cluster, 30. Derivation: a cluster
            accuracy from 30 rows has a binomial standard error of at most
            0.09, under half the gap `stratum` names at an accuracy near
            0.9.
        clusters: The cluster counts tried, 2 to 4. Derivation: the
            planted design of section 2.11 merges two subclasses; up to
            four lets a class hide a subclass among three others while
            keeping `support` rows each at a few hundred rows per class.
    """

    name = "labels_strata"
    ids = ("K4",)
    axis = verdict.Axis.DATA
    cost = verdict.Cost.MID
    citations = ("[17]",)
    tasks = diagnostics.CLASSIFICATION
    stratum: ClassVar[float] = 0.20
    support: ClassVar[int] = 30
    clusters: ClassVar[tuple[int, ...]] = (2, 3, 4)
    rowcost = probe.RESAMPLES * 2e-6
    units = probe.RESAMPLES // probe.FEWEST

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Clusters each class and bootstraps the worst relative gap.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the gap's lower bound exceeds `stratum`, pass
            otherwise; unassessable without a numeric column or without a
            class that splits into clusters of `support` rows; truncated
            when the deadline cut the bootstrap.
        """
        scaled = Scaled(inputs)
        if not scaled.columns:
            return self.refuse("no numeric column to cluster on")
        target = inputs.target.reset_index(drop=True).to_numpy()
        correct = (
            numpy.asarray(inputs.estimator.predict(inputs.features)) == target
        )
        strata = self.split(scaled.matrix, target, inputs.seed)
        if not (strata >= 0).any():
            return self.refuse(
                f"no class splits into clusters of at least {self.support} rows"
            )
        found = self.decide(
            probe.Interval.resample(
                inputs, lambda rows: self.gap(rows, strata, correct, target)
            ),
            verdict.Ceiling(name="stratum", value=self.stratum),
            {
                "strata": len(numpy.unique(strata[strata >= 0])),
                "columns": len(scaled.columns),
            },
        )
        logger.debug("strata gap %s", found.statistic)
        return found

    def split(
        self, matrix: numpy.ndarray, target: numpy.ndarray, seed: int
    ) -> numpy.ndarray:
        """Labels each row with its class's cluster, -1 when unclustered.

        Args:
            matrix: The scaled numeric columns.
            target: Each row's class.
            seed: The k-means seed.

        Returns:
            A cluster number per row, unique across classes; -1 for a row
            of a class too small to split.
        """
        strata = numpy.full(len(target), -1)
        offset = 0
        for label in numpy.unique(target):
            rows = numpy.flatnonzero(target == label)
            best, chosen = -math.inf, None
            for count in self.clusters:
                if len(rows) < count * self.support:
                    continue
                labels = cluster.KMeans(
                    n_clusters=count,
                    n_init=4,  # pyright: ignore[reportArgumentType]  # scikit-learn infers this parameter as str from its default
                    random_state=seed,
                ).fit_predict(matrix[rows])
                sizes = numpy.bincount(labels, minlength=count)
                if sizes.min() < self.support:
                    continue
                score = float(metrics.silhouette_score(matrix[rows], labels))
                if score > best:
                    best, chosen = score, labels
            if chosen is not None:
                strata[rows] = chosen + offset
                offset += int(chosen.max()) + 1
        return strata

    @staticmethod
    def gap(
        rows: numpy.ndarray,
        strata: numpy.ndarray,
        correct: numpy.ndarray,
        target: numpy.ndarray,
    ) -> float | None:
        """The largest relative accuracy gap of a cluster within its class.

        Args:
            rows: Resampled row positions.
            strata: Each row's cluster (-1 unclustered).
            correct: Whether the model predicts each row correctly.
            target: Each row's class.

        Returns:
            The largest (class accuracy - cluster accuracy) / class
            accuracy over clustered classes with a correct row, None when
            no cluster is in the resample.
        """
        drawn, right, label = strata[rows], correct[rows], target[rows]
        gaps = []
        for stratum in numpy.unique(drawn[drawn >= 0]):
            inside = drawn == stratum
            whole = label == label[inside][0]
            accuracy = float(right[whole].mean())
            if accuracy > 0:
                gaps.append((accuracy - float(right[inside].mean())) / accuracy)
        return max(gaps) if gaps else None


class Regions(probe.Probabilistic):
    """L3: an embedding region where the model is wrong beyond its confidence.

    Each evaluation row's residual is its error (the predicted class is not
    the label) less its expected error (one minus its top class
    probability), so a calibrated model has residuals near zero in every
    region. The embedding is the scaled numeric columns beside the class
    probabilities (`Scaled`). Around each of up to `centres` rows the
    nearest `mass` share of rows (at least `fewest`) forms a candidate
    region; the statistic is the largest mean residual of a region. Its
    p-value comes from `draws` consistency draws: each row's error is
    drawn as a coin with its expected error, and the same regions are
    searched, so the search's own selection is in the null and a
    calibrated model holds it: (1 + #null >= observed) / (draws + 1), held
    to `alpha`. A model miscalibrated everywhere fails too, since every
    region is then wrong beyond its confidence; J1 says so globally.
    Opt-in group `labels`. Catalogue id L3, references [15] [16] of
    ml_testing.md.

    Attributes:
        mass: Share of rows in a region, 0.05. Derivation: the minority
            slice of the planted designs of section 2.12 (L1) holds 5% of
            the rows.
        fewest: Fewest rows in a region, 10. Derivation: below 10 rows a
            region's mean residual is set by one or two rows.
        centres: Most region centres, 200. Derivation: at 5% mass, 200
            centres drawn at random leave a region of that mass without a
            centre inside with probability 0.95 ** 200, about 3e-5.
        draws: Consistency draws of the null, 199. Derivation: the
            smallest p-value is then 0.005, a tenth of `alpha`.
        alpha: Floor on the p-value, 0.05. Derivation: the per-test size
            of ml_testing.md section 0.
    """

    name = "slices_embedding"
    ids = ("L3",)
    axis = verdict.Axis.SLICES
    cost = verdict.Cost.OPTIN
    citations = ("[15]", "[16]")
    tasks = diagnostics.CLASSIFICATION
    mass: ClassVar[float] = 0.05
    fewest: ClassVar[int] = 10
    centres: ClassVar[int] = 200
    draws: ClassVar[int] = 199
    alpha: ClassVar[float] = 0.05
    units = 10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Finds the worst region and tests it against the consistency null.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the p-value is below `alpha`, pass otherwise;
            unassessable with fewer rows than two regions; truncated when
            the deadline cut the draws.
        """
        rows = len(inputs.target)
        size = max(math.ceil(self.mass * rows), self.fewest)
        if rows < 2 * size:
            return self.refuse(f"{rows} rows, fewer than two regions of {size}")
        probabilities = numpy.asarray(
            inputs.estimator.predict_proba(inputs.features)
        )
        classes = numpy.asarray(inputs.estimator.classes_)
        predicted = classes[probabilities.argmax(axis=1)]
        wrong = predicted != inputs.target.reset_index(drop=True).to_numpy()
        residual = wrong.astype(float) - (1.0 - probabilities.max(axis=1))
        space = numpy.hstack([Scaled(inputs).matrix, probabilities])
        rng = numpy.random.default_rng(inputs.seed)
        picked = rng.choice(rows, min(self.centres, rows), replace=False)
        nearest = (
            neighbors.NearestNeighbors(n_neighbors=size)
            .fit(space)
            .kneighbors(space[picked], return_distance=False)
        )
        means = residual[nearest].mean(axis=1)
        observed = float(means.max())
        detail = {
            "region": size,
            "residual": observed,
            "error": float(wrong[nearest[int(means.argmax())]].mean()),
            "overall": float(wrong.mean()),
        }
        miss = 1.0 - probabilities.max(axis=1)
        exceed = 0
        for done in range(self.draws):
            late = self.cutoff(
                inputs, done=done, planned=self.draws, detail=detail
            )
            if late is not None:
                return late
            drawn = (rng.random(rows) < miss).astype(float) - miss
            exceed += int(drawn[nearest].mean(axis=1).max() >= observed)
        pvalue = (1 + exceed) / (self.draws + 1)
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            verdict.Floor(name="alpha", value=self.alpha),
            {**detail, "draws": self.draws},
        )
