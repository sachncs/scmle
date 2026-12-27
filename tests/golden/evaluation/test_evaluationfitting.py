"""Golden outputs of the diagnostics that refit models on the rows."""

import numpy
import pandas
from sklearn import base
from sklearn import linear_model
from sklearn import tree
import sklearn.metrics

from scmle.contracts import search
from scmle.evaluation import backtest
from scmle.evaluation import bias_variance
from scmle.evaluation import dirichlet
from scmle.evaluation import learning_curve
from scmle.evaluation import nested
from scmle.evaluation import replay
from scmle.evaluation import sensitivity


class Forecaster(base.BaseEstimator):
    """A fitted forecaster that returns fixed predictions."""

    def __init__(self, predictions=None):
        self.predictions = predictions
        self.target_columns = ("y1", "y2")
        self.value_column = "v"

    def predict(self, features):
        return self.predictions[: len(features)]


class Rows:
    """Seeded fixtures and scorers shared by the refitting tests."""

    @staticmethod
    def classification(seed, rows=150, classes=2):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        signal = (
            features.a - 0.7 * features.b + rng.normal(scale=0.8, size=rows)
        )
        cuts = numpy.quantile(signal, numpy.linspace(0, 1, classes + 1)[1:-1])
        target = pandas.Series(numpy.digitize(signal, cuts), name="y")
        return features, target

    @staticmethod
    def regression(seed, rows=150):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        target = pandas.Series(
            2 * features.a - features.b + rng.normal(scale=0.5, size=rows),
            name="y",
        )
        return features, target

    @staticmethod
    def accuracy(estimator, features, target):
        return sklearn.metrics.accuracy_score(
            target, estimator.predict(features)
        )

    @staticmethod
    def negerror(estimator, features, target):
        guess = estimator.predict(features)
        return -sklearn.metrics.mean_absolute_error(target, guess)


class TestBiasVariance:
    def test_decompose(self, golden):
        features, target = Rows.classification(30)
        rfeatures, rtarget = Rows.regression(31)
        golden.check(
            "biasvariance",
            {
                "classification": bias_variance.decompose(
                    lambda: tree.DecisionTreeClassifier(random_state=0),
                    features,
                    target,
                    True,
                    replicates=8,
                ),
                "regression": bias_variance.decompose(
                    linear_model.LinearRegression,
                    rfeatures,
                    rtarget,
                    False,
                    replicates=8,
                    seed=2,
                ),
                "stopped": bias_variance.decompose(
                    linear_model.LinearRegression,
                    rfeatures,
                    rtarget,
                    False,
                    replicates=8,
                    should_stop=lambda: True,
                ),
                "estimate": [
                    bias_variance.estimate(features, target, True),
                    bias_variance.estimate(rfeatures, rtarget, False),
                    bias_variance.estimate(
                        rfeatures.head(10), rtarget.head(10), False
                    ),
                ],
                "arbitrate": [
                    bias_variance.arbitrate(v, b)
                    for v, b in ((0.9, 0.1), (0.1, 0.9), (0.5, 0.5), (0, 0))
                ],
                "partition": [
                    bias_variance.partition([1.0, 1.5, 0.5, 2.0], 1.2, False),
                    bias_variance.partition(["a", "b", "a"], "a", True),
                    bias_variance.partition(["a", "b", "b"], "a", True),
                ],
            },
        )


class TestBacktest:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(32)
        rows = 12
        frame = pandas.DataFrame(
            {
                "g": numpy.repeat(["a", "b"], rows // 2),
                "v": numpy.arange(rows, dtype=float) ** 1.1,
            }
        )
        truth = rng.normal(5, 1, size=(rows, 2))
        features = pandas.DataFrame({"y2": truth[:, 1], "v": truth[:, 0] + 0.3})
        model = Forecaster(truth + rng.normal(scale=0.2, size=(rows, 2)))
        primary = pandas.Series(truth[:, 0])
        seasonal = backtest.repeat(frame, numpy.arange(rows), "v", "g", 2, 2)
        golden.check(
            "backtest",
            {
                "repeat": seasonal,
                "single": backtest.repeat(
                    frame, numpy.array([0, 5, 11]), "v", None, 3, 3
                ),
                "score": backtest.score(truth, truth + 0.5),
                "report": backtest.report(model, features, primary, seasonal),
                "plain": backtest.report(model, features, primary, None),
                "origins": backtest.origins(
                    [
                        (model, features, primary),
                        (model, features.head(6), primary.head(6)),
                    ]
                ),
            },
        )


class TestLearningCurve:
    def test_compute(self, golden):
        features, target = Rows.classification(33, rows=260, classes=3)
        positions = numpy.arange(260)
        scorer = sklearn.metrics.get_scorer("neg_log_loss")
        golden.check(
            "learningcurve",
            {
                "logloss": learning_curve.compute(
                    linear_model.LogisticRegression(),
                    features,
                    target,
                    positions[:200],
                    positions[200:],
                    scorer,
                    False,
                ),
                "accuracy": learning_curve.compute(
                    tree.DecisionTreeClassifier(random_state=0),
                    features,
                    target,
                    positions[:200],
                    positions[200:],
                    Rows.accuracy,
                    True,
                ),
                "short": learning_curve.compute(
                    linear_model.LogisticRegression(),
                    features,
                    target,
                    positions[:50],
                    positions[200:],
                    scorer,
                    False,
                ),
                "judge": [
                    learning_curve.judge(s)
                    for s in (
                        [0.6, 0.7, 0.75, 0.79, 0.83],
                        [0.8, 0.8, 0.8, 0.8001, 0.8001],
                        [0.8, 0.75, 0.7, 0.72, 0.7],
                    )
                ],
                "reads": [
                    learning_curve.reads(scorer),
                    learning_curve.reads(Rows.accuracy),
                    learning_curve.reads(
                        sklearn.metrics.get_scorer("roc_auc_ovr")
                    ),
                ],
            },
        )

    def test_padded(self, golden):
        features, target = Rows.classification(34, rows=60, classes=3)
        two = target[target < 2].index
        fitted = linear_model.LogisticRegression().fit(
            features.loc[two], target.loc[two]
        )
        classes = numpy.array([0, 1, 2])
        scorer = sklearn.metrics.get_scorer("neg_log_loss")
        padded = learning_curve.adapt(fitted, classes, scorer)
        golden.check(
            "learningpadded",
            {
                "type": type(padded).__name__,
                "classes": padded.classes_,
                "proba": padded.predict_proba(features.head(5)),
                "predict": padded.predict(features.head(5)),
                "labels": type(
                    learning_curve.adapt(fitted, classes, Rows.accuracy)
                ).__name__,
                "decision": learning_curve.adapt(
                    fitted, classes, sklearn.metrics.get_scorer("roc_auc_ovr")
                )
                is None,
                "relabelled": learning_curve.relabel(scorer, classes)(
                    padded, features, target
                ),
                "same": learning_curve.relabel(Rows.accuracy, classes)
                is Rows.accuracy,
            },
        )


class TestNested:
    def test_nest(self, golden):
        features, target = Rows.classification(35, rows=120)
        folds = [
            (numpy.arange(0, 80), numpy.arange(80, 120)),
            (numpy.arange(40, 120), numpy.arange(0, 40)),
        ]
        space = search.Space(
            parameters=(search.Real(name="C", low=0.01, high=10.0, log=True),)
        )

        def build(overrides):
            return linear_model.LogisticRegression(**overrides)

        golden.check(
            "nested",
            {
                "searched": nested.nest(
                    build,
                    space,
                    features,
                    target,
                    folds,
                    Rows.accuracy,
                    True,
                    configurations=3,
                ),
                "defaults": nested.nest(
                    build, None, features, target, folds, Rows.accuracy, True
                ),
                "stopped": nested.nest(
                    build,
                    space,
                    features,
                    target,
                    folds,
                    Rows.accuracy,
                    True,
                    should_stop=lambda: True,
                ),
                "tiny": nested.nest(
                    build,
                    space,
                    features,
                    target,
                    [(numpy.arange(10), numpy.arange(10, 20))],
                    Rows.accuracy,
                    True,
                ),
                "average": nested.average(
                    linear_model.LogisticRegression(),
                    features,
                    target,
                    Rows.accuracy,
                    True,
                    0,
                ),
            },
        )


class TestSensitivity:
    def test_analyze(self, golden):
        features, target = Rows.regression(36, rows=80)
        model = linear_model.Ridge().fit(features, target)
        golden.check(
            "sensitivity",
            {
                "analyze": sensitivity.analyze(
                    lambda: tree.DecisionTreeRegressor(max_depth=3),
                    features,
                    target,
                    Rows.negerror,
                    repeats=3,
                ),
                "summarise": sensitivity.summarise([0.5, 0.7, 0.6, 0.9]),
                "variability": sensitivity.variability(
                    lambda: tree.DecisionTreeRegressor(max_depth=3),
                    features,
                    target,
                    Rows.negerror,
                    repeats=3,
                    seed=1,
                ),
                "resplit": sensitivity.resplit(
                    linear_model.Ridge,
                    features,
                    target,
                    Rows.negerror,
                    repeats=3,
                    seed=1,
                ),
                "jitter": sensitivity.jitter(
                    model,
                    features,
                    target,
                    Rows.negerror,
                    levels=(0.0, 0.5),
                    repeats=2,
                ),
                "noisy": sensitivity.noisy(
                    features.head(4), 0.5, numpy.random.default_rng(0)
                ),
                "reseeded": sensitivity.reseeded(
                    tree.DecisionTreeRegressor, 7
                ).random_state,
                "short": golden.attempt(
                    sensitivity.analyze,
                    linear_model.Ridge,
                    features.head(10),
                    target.head(10),
                    Rows.negerror,
                ),
            },
        )


class TestDirichlet:
    def test_fit(self, golden):
        features, target = Rows.classification(37, rows=200, classes=3)
        inner = linear_model.LogisticRegression().fit(
            features[:100], target[:100]
        )
        model = dirichlet.Dirichlet(inner).fit(features[100:], target[100:])
        strong = dirichlet.Dirichlet(inner, regularization=100.0).fit(
            features[100:], target[100:]
        )
        head = features.head(6)
        golden.check(
            "dirichlet",
            {
                "featurise": model.featurise(head),
                "proba": model.predict_proba(head),
                "predict": model.predict(head),
                "strong": strong.predict_proba(head),
                "classes": model.classes_,
            },
        )


class TestReplay:
    def test_predictions(self, golden):
        probabilities = numpy.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
        classes = numpy.array(["n", "y"])
        labels = numpy.array(["n", "y", "y"])
        stored = replay.Predictions(labels, probabilities, classes)
        values = replay.Replayed(numpy.array([1.0, 2.5, 3.0]))
        golden.check(
            "replay",
            {
                "predict": stored.predict(None),
                "proba": stored.predict_proba(None),
                "classes": stored.classes_,
                "score": stored.score(None, numpy.array(["n", "n", "y"])),
                "auc": sklearn.metrics.get_scorer("roc_auc")(
                    stored, numpy.zeros((3, 1)), numpy.array(["n", "y", "n"])
                ),
                "regressor": values.score(None, numpy.array([1.0, 2.0, 3.0])),
                "missing": golden.attempt(values.predict_proba, None),
            },
        )
