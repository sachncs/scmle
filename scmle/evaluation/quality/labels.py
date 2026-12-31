"""Test-set label errors and the ranking of candidate models (K3).

`Ranking` runs confident learning on the evaluation rows (the run's own
`label_noise.Noise.contradict`, here on the test labels instead of the
development ones), then ranks a panel of candidate models by the run's
primary metric on every evaluation row and again on the rows whose labels
were not contradicted. Kendall's tau between the two rankings says whether
the label errors of the test set could have changed which model looks
best (Northcutt et al. [30]).
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import impute
from sklearn import linear_model
from sklearn import naive_bayes
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from scmle.contracts import errors
from scmle.data.profiling import label_noise
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Panel:
    """The candidate models ranked: the run's model and reference learners.

    The reference learners are fitted on the numeric development columns
    (missing values imputed by the median): a scaled logistic regression,
    a depth-3 tree, a 15-nearest-neighbour vote and Gaussian naive Bayes,
    four learners of different inductive bias that rank differently on
    most tables.

    Attributes:
        inputs: The candidate, the development rows and the evaluation rows.
        columns: The numeric columns the reference learners read.
    """

    inputs: diagnostics.Input
    columns: tuple[str, ...]

    def learners(self) -> dict[str, Any]:
        """The unfitted reference learners, by name.

        Returns:
            Four scikit-learn pipelines, each imputing the median first.
        """
        seed = self.inputs.seed
        return {
            "linear": pipeline.make_pipeline(
                impute.SimpleImputer(strategy="median"),
                preprocessing.StandardScaler(),
                linear_model.LogisticRegression(max_iter=1000),
            ),
            "tree": pipeline.make_pipeline(
                impute.SimpleImputer(strategy="median"),
                tree.DecisionTreeClassifier(max_depth=3, random_state=seed),
            ),
            "neighbours": pipeline.make_pipeline(
                impute.SimpleImputer(strategy="median"),
                preprocessing.StandardScaler(),
                neighbors.KNeighborsClassifier(n_neighbors=15),
            ),
            "bayes": pipeline.make_pipeline(
                impute.SimpleImputer(strategy="median"),
                naive_bayes.GaussianNB(),
            ),
        }

    def scores(self, kept: numpy.ndarray) -> dict[str, tuple[float, float]]:
        """Each candidate's metric on every evaluation row and on the kept.

        Args:
            kept: Whether each evaluation row's label was not contradicted.

        Returns:
            Candidate name to its metric (larger is better) on every row,
            then on the kept rows; the run's model is named `candidate`.
        """
        inputs = self.inputs
        features = inputs.features.reset_index(drop=True)
        target = inputs.target.reset_index(drop=True)
        found = {
            "candidate": self.pair(inputs.estimator, features, target, kept)
        }
        reference = inputs.reference
        labels = inputs.labels
        if reference is None or labels is None:
            return found
        columns = list(self.columns)
        for name, learner in self.learners().items():
            fitted = learner.fit(reference[columns], labels)
            found[name] = self.pair(fitted, features[columns], target, kept)
        return found

    def pair(
        self,
        model: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
        kept: numpy.ndarray,
    ) -> tuple[float, float]:
        """A model's metric on every row and on the kept rows.

        Args:
            model: The fitted model.
            features: The evaluation rows it reads, indexed from zero.
            target: Their labels, indexed alike.
            kept: Whether each row is kept.

        Returns:
            Both metrics, negated when the metric is minimised.
        """
        metric = self.inputs.metric
        positive = self.inputs.positive
        every = metric.score(model, features, target, positive)
        clean = metric.score(model, features[kept], target[kept], positive)
        sign = 1.0 if metric.maximize else -1.0
        return sign * float(every), sign * float(clean)


class Ranking(probe.Probe):
    """K3: whether test-set label errors re-rank the candidate models.

    Confident learning on the evaluation rows flags rows whose label a
    model that never saw them contradicts (`label_noise.Noise`). The
    run's model and four reference learners (`Panel`) are scored by the
    primary metric on every evaluation row and on the rows not flagged;
    the statistic is Kendall's tau-b between the two orders, held to
    `tau`. Opt-in group `labels`. Catalogue id K3, reference [30] of
    ml_testing.md.

    Attributes:
        tau: Floor on Kendall's tau, 0.7. Derivation: five candidates form
            10 pairs; one discordant pair (tau = 0.8) is an adjacent swap
            of two near-tied candidates that sampling alone produces, while
            two or more (tau <= 0.6) reorder the ranking, so the floor
            lies between them.
    """

    name = "labels_ranking"
    ids = ("K3",)
    axis = verdict.Axis.DATA
    cost = verdict.Cost.MID
    citations = ("[30]",)
    tasks = diagnostics.CLASSIFICATION
    tau: ClassVar[float] = 0.7
    passes = 6.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Flags test-label errors and compares the two rankings.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when tau is below `tau`, pass otherwise; unassessable
            without development rows and labels, without a numeric
            column, when confident learning cannot run on the evaluation
            rows, or when the candidates all score alike.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels to fit on")
        columns = tuple(
            c
            for c in inputs.plan.numeric
            if c in inputs.features.columns and c in inputs.reference.columns
        )
        if not columns:
            return self.refuse("no numeric column for confident learning")
        try:
            noise = label_noise.Noise.contradict(
                inputs.features[list(columns)].reset_index(drop=True),
                inputs.target.reset_index(drop=True),
                inputs.seed,
            )
        except errors.InputError as error:
            # handled: returned as the reason the probe reports
            return self.refuse(f"confident learning cannot run: {error}")
        late = self.cutoff(inputs, done=1, planned=2)
        if late is not None:
            return late
        kept = numpy.ones(len(inputs.target), dtype=bool)
        kept[list(noise.suspects)] = False
        scores = Panel(inputs=inputs, columns=columns).scores(kept)
        names = sorted(scores)
        every = [scores[n][0] for n in names]
        clean = [scores[n][1] for n in names]
        tau = probe.Interval.finite(stats.kendalltau(every, clean).statistic)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        detail = {
            "suspects": len(noise.suspects),
            "share": noise.rate,
            "rows": len(kept),
            "every": dict(zip(names, every, strict=True)),
            "clean": dict(zip(names, clean, strict=True)),
            "best": [
                names[int(numpy.argmax(every))],
                names[int(numpy.argmax(clean))],
            ],
        }
        if tau is None:
            return self.refuse(
                "the candidates score alike, so no ranking exists", detail
            )
        return self.decide(
            probe.Interval(estimate=tau, low=tau, high=tau),
            verdict.Floor(name="tau", value=self.tau),
            detail,
        )
