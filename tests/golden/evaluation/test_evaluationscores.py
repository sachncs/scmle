"""Golden outputs of the scoring functions and the metric catalog."""

import numpy
import pandas
from sklearn import base
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import concordance
from scmle.evaluation import forecast
from scmle.evaluation import ipcw
from scmle.evaluation import metrics
from scmle.evaluation import multitarget
from scmle.evaluation import ordinal
from scmle.evaluation import proper_scores
from scmle.evaluation import ranking
from scmle.evaluation import reconcile
from scmle.evaluation import reliability
from scmle.evaluation import survival
from scmle.evaluation import uplift


class Stub(base.BaseEstimator):
    """A fitted model that returns fixed predictions for any rows."""

    def __init__(self, predictions, survival=None, **attributes):
        self.predictions = numpy.asarray(predictions)
        self.survival = survival
        for key, value in attributes.items():
            setattr(self, key, value)

    def predict(self, features):
        return self.predictions[: len(features)]

    def predict_survival(self, features, times):
        return self.survival(len(features), times)


class Draws:
    """Standard normal draws from a seeded generator."""

    @staticmethod
    def normal(seed, rows):
        return numpy.random.default_rng(seed).normal(size=rows)


class TestMultitarget:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(0)
        truth = rng.integers(0, 2, size=(30, 3))
        guess = truth.copy()
        guess[::4, 1] = 1 - guess[::4, 1]
        guess[::7, 2] = 1 - guess[::7, 2]
        real = rng.normal(size=(30, 2))
        noisy = real + rng.normal(scale=0.3, size=(30, 2))
        golden.check(
            "multitarget",
            {
                "f1_macro_labels": multitarget.f1_macro_labels(truth, guess),
                "f1_micro_labels": multitarget.f1_micro_labels(truth, guess),
                "hamming": multitarget.hamming(truth, guess),
                "subset_accuracy": multitarget.subset_accuracy(truth, guess),
                "r2": multitarget.r2(real, noisy),
                "mae_mean_scaled": multitarget.mae_mean_scaled(real, noisy),
            },
        )


class TestOrdinal:
    def test_functions(self, golden):
        truth = numpy.array([0, 1, 2, 3, 2, 1, 0, 3, 2, 1])
        guess = numpy.array([0, 2, 2, 3, 1, 1, 0, 2, 3, 1])
        golden.check(
            "ordinal",
            {
                "kappa": ordinal.kappa(truth, guess),
                "levels": ordinal.kappa(truth, guess, levels=range(5)),
                "constant": golden.attempt(
                    ordinal.kappa, numpy.zeros(4), numpy.zeros(4)
                ),
                "distance": ordinal.distance(truth, guess),
            },
        )


class TestProper:
    def test_functions(self, golden):
        truth = Draws.normal(1, 20)
        median = truth + Draws.normal(2, 20) * 0.2
        lower, upper = median - 1.0, median + 1.0
        narrow = (median - 0.3, median + 0.3)
        levels = [0.1, 0.5, 0.9]
        quantiles = numpy.column_stack([median - 1.28, median, median + 1.28])
        history = numpy.cumsum(Draws.normal(3, 40))
        golden.check(
            "properscores",
            {
                "pinball": [
                    proper_scores.pinball(truth, median, q) for q in levels
                ],
                "winkler": proper_scores.winkler(truth, lower, upper, 0.2),
                "wis": proper_scores.weighted_interval_score(
                    truth, median, {0.2: (lower, upper), 0.8: narrow}
                ),
                "crps": proper_scores.crps(truth, quantiles, levels),
                "naivescale": proper_scores.naivescale(history),
                "seasonal": proper_scores.naivescale(history, season=4),
                "mase": proper_scores.mase(truth, median, history),
                "mase4": proper_scores.mase(truth, median, history, season=4),
                "flat": golden.attempt(
                    proper_scores.mase, truth, median, numpy.ones(10)
                ),
            },
        )


class TestRanking:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(4)
        queries = numpy.repeat(["a", "b", "c", "d"], 6)
        relevance = rng.integers(0, 4, size=24).astype(float)
        scores = relevance + rng.normal(scale=1.0, size=24)
        rows = numpy.arange(6)
        golden.check(
            "ranking",
            {
                "group": ranking.group(queries),
                "ndcg": ranking.ndcg(relevance, scores, queries),
                "ndcg3": ranking.ndcg(relevance, scores, queries, cutoff=3),
                "ndcgs": ranking.ndcgs(relevance, scores, queries, cutoff=3),
                "cumulate": ranking.cumulate(
                    relevance, scores, queries, cutoff=3, replicates=50
                ),
                "map": ranking.mean_average_precision(
                    relevance, scores, queries
                ),
                "sort": ranking.sort(relevance, scores, rows),
                "mrr": ranking.mrr(relevance, scores, queries),
                "topk": ranking.topk(relevance, scores, queries, cutoff=3),
                "recall": ranking.recall(relevance, scores, queries, cutoff=3),
            },
        )


class TestReconcile:
    def test_functions(self, golden):
        summing = numpy.array(
            [[1, 1, 1], [1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            dtype=float,
        )
        rng = numpy.random.default_rng(5)
        bottom = rng.normal(10, 1, size=(4, 3))
        base = bottom @ summing.T + rng.normal(scale=0.5, size=(4, 6))
        residuals = rng.normal(size=(12, 6))
        covariance = reconcile.shrunk_covariance(residuals)
        golden.check(
            "reconcile",
            {
                "aggregate": reconcile.aggregate(bottom, summing),
                "covariance": covariance,
                "mint": reconcile.mint(base, summing, covariance),
                "measure": reconcile.measure(base, summing),
                "coherent": reconcile.measure(
                    reconcile.aggregate(bottom, summing), summing
                ),
            },
        )


class TestSurvival:
    def frame(self):
        rng = numpy.random.default_rng(6)
        duration = rng.exponential(5.0, size=40).round(3) + 0.1
        event = (rng.random(40) < 0.7).astype(float)
        risk = -duration + rng.normal(scale=2.0, size=40)
        return duration, event, risk

    def test_functions(self, golden):
        duration, event, risk = self.frame()
        times = survival.horizons(duration, event)
        decay = numpy.exp(-numpy.outer(numpy.exp(risk / 5.0), times) / 5.0)
        golden.check(
            "survival",
            {
                "censor": survival.censor(duration, event),
                "survivor": survival.survivor(
                    (
                        numpy.array([1.0, 2.0, 4.0]),
                        numpy.array([0.9, 0.7, 0.4]),
                    ),
                    numpy.array([0.5, 1.0, 3.0, 9.0]),
                ),
                "horizons": times,
                "brier_scores": survival.brier_scores(
                    duration, event, decay, times
                ),
                "brier": survival.brier(duration, event, decay, times),
                "auc": survival.auc(duration, event, risk, times),
                "harrell": concordance.harrell(duration, event, risk),
            },
        )

    def test_ipcw(self, golden):
        duration, event, risk = self.frame()
        plain = ipcw.reweight(duration, event)
        features = numpy.column_stack([risk, duration % 1.0])
        modelled = ipcw.reweight(duration, event, features)
        tau = float(numpy.quantile(duration, 0.8))
        golden.check(
            "ipcw",
            {
                "plain": plain,
                "modelled": modelled,
                "uno": ipcw.uno(duration, event, risk, tau, plain),
                "unomodelled": ipcw.uno(duration, event, risk, tau, modelled),
            },
        )


class TestUplift:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(7)
        rows = 200
        treatment = rng.integers(0, 2, size=rows)
        score = rng.normal(size=rows)
        outcome = (
            rng.random(rows) < 0.3 + 0.2 * treatment * (score > 0)
        ).astype(float)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        confounded = features.a + rng.normal(scale=0.3, size=rows) > 0
        golden.check(
            "uplift",
            {
                "gains": uplift.gains(outcome, treatment, score),
                "qini": uplift.qini(outcome, treatment, score),
                "lift": uplift.lift(outcome, treatment, score),
                "lift50": uplift.lift(outcome, treatment, score, share=0.5),
                "average": uplift.average(outcome, treatment),
                "randomised": uplift.randomised(features, treatment),
                "confounded": uplift.randomised(
                    features, confounded.to_numpy().astype(int), seed=3
                ),
            },
        )


class TestForecast:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(8)
        truth = rng.normal(10, 2, size=(12, 3))
        guess = truth + rng.normal(scale=0.5, size=(12, 3))
        naive = truth + rng.normal(scale=1.5, size=(12, 3))
        model = Stub(guess, target_columns=("y1", "y2", "y3"), value_column="v")
        features = pandas.DataFrame(
            {"y2": truth[:, 1], "y3": truth[:, 2], "v": naive[:, 0]}
        )
        golden.check(
            "forecast",
            {
                "actuals": forecast.actuals(
                    model, features, pandas.Series(truth[:, 0])
                ),
                "persist": forecast.persist(model, features, 3),
                "mae": forecast.mae(truth, guess),
                "mase": forecast.mase(truth, guess, naive),
                "smape": forecast.smape(truth, guess),
            },
        )


class TestReliability:
    def test_topclass(self, golden):
        rng = numpy.random.default_rng(9)
        logits = rng.normal(size=(60, 3))
        probabilities = numpy.exp(logits) / numpy.exp(logits).sum(
            axis=1, keepdims=True
        )
        labels = numpy.array(["x", "y", "z"])[rng.integers(0, 3, size=60)]
        golden.check(
            "reliability",
            {
                "ten": reliability.topclass(
                    probabilities, labels, ["x", "y", "z"]
                ),
                "four": reliability.topclass(
                    probabilities, labels, ["x", "y", "z"], bins=4
                ),
            },
        )


class TestCatalog:
    def classifier(self, seed, classes):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=80), "b": rng.normal(size=80)}
        )
        signal = features.a + 0.5 * features.b + rng.normal(size=80)
        cuts = numpy.quantile(signal, numpy.linspace(0, 1, classes + 1)[1:-1])
        target = pandas.Series(numpy.digitize(signal, cuts)).map(
            dict(enumerate("pqrs"))
        )
        model = linear_model.LogisticRegression().fit(features, target)
        return model, features, target

    def test_evaluate(self, golden):
        binary = self.classifier(10, 2)
        multiclass = self.classifier(11, 3)
        rng = numpy.random.default_rng(12)
        features = pandas.DataFrame({"a": rng.normal(size=50)})
        target = pandas.Series(2 * features.a + rng.normal(size=50))
        regressor = linear_model.LinearRegression().fit(features, target)
        weights = numpy.linspace(0.5, 1.5, 80)
        catalog = metrics.Repertoire()
        golden.check(
            "catalogclassic",
            {
                "binary": catalog.evaluate(*binary, tasks.Task.BINARY),
                "weighted": catalog.evaluate(
                    *binary, tasks.Task.BINARY, sample_weight=weights
                ),
                "multiclass": catalog.evaluate(
                    *multiclass, tasks.Task.MULTICLASS
                ),
                "regression": catalog.evaluate(
                    regressor, features, target, tasks.Task.REGRESSION
                ),
            },
        )

    def test_structured(self, golden):
        rng = numpy.random.default_rng(13)
        rows = 24
        frame = pandas.DataFrame(
            {
                "event": (rng.random(rows) < 0.7).astype(float),
                "query": numpy.repeat(["a", "b", "c", "d"], 6),
                "arm": rng.integers(0, 2, size=rows),
                "y2": rng.normal(size=rows),
                "y3": rng.normal(size=rows),
                "v": rng.normal(size=rows),
            }
        )
        duration = pandas.Series(rng.exponential(4.0, size=rows) + 0.1)
        risk = -duration.to_numpy() + rng.normal(size=rows)
        catalog = metrics.Repertoire()

        def curve(count, times):
            return numpy.exp(-numpy.outer(numpy.ones(count), times) / 4.0)

        survivor = Stub(risk, survival=curve, event_column="event")
        relevance = pandas.Series(rng.integers(0, 3, size=rows).astype(float))
        ranker = Stub(relevance + rng.normal(size=rows), query_column="query")
        levels = pandas.Series(rng.integers(0, 4, size=rows))
        rater = Stub(numpy.clip(levels + rng.integers(-1, 2, size=rows), 0, 3))
        labels = rng.integers(0, 2, size=(rows, 3))
        flips = (rng.random((rows, 3)) < 0.2).astype(int)
        tagger = Stub(labels ^ flips, target_columns=("y1", "y2", "y3"))
        tagged = frame.assign(y2=labels[:, 1], y3=labels[:, 2])
        joint = numpy.column_stack([frame.v, frame.y2, frame.y3])
        multi = Stub(
            joint + rng.normal(scale=0.2, size=(rows, 3)),
            target_columns=("y1", "y2", "y3"),
        )
        forecaster = Stub(
            joint + rng.normal(scale=0.4, size=(rows, 3)),
            target_columns=("y1", "y2", "y3"),
            value_column="v",
        )
        effect = Stub(rng.normal(size=rows), treatment_column="arm")
        outcome = pandas.Series((rng.random(rows) < 0.4).astype(float))
        golden.check(
            "catalogstructured",
            {
                "survival": catalog.evaluate(
                    survivor, frame, duration, tasks.Task.SURVIVAL
                ),
                "ranking": catalog.evaluate(
                    ranker, frame, relevance, tasks.Task.RANKING
                ),
                "ordinal": catalog.evaluate(
                    rater, frame, levels, tasks.Task.ORDINAL
                ),
                "multilabel": catalog.evaluate(
                    tagger,
                    tagged,
                    pandas.Series(labels[:, 0]),
                    tasks.Task.MULTILABEL,
                ),
                "multioutput": catalog.evaluate(
                    multi, frame, pandas.Series(frame.v), tasks.Task.MULTIOUTPUT
                ),
                "forecast": catalog.evaluate(
                    forecaster,
                    frame,
                    pandas.Series(frame.v + 0.1),
                    tasks.Task.FORECAST,
                ),
                "uplift": catalog.evaluate(
                    effect, frame, outcome, tasks.Task.UPLIFT
                ),
            },
        )

    def test_tables(self, golden):
        catalog = metrics.Repertoire()
        resolved = {
            task.value: catalog.resolve(None, task).name
            for task in catalog.default
        }
        orientation = {
            name: metric.maximize for name, metric in catalog.metrics.items()
        }
        golden.check(
            "catalogtables",
            {
                "resolved": resolved,
                "ovr": catalog.resolve("roc_auc", tasks.Task.MULTICLASS).name,
                "unknown": golden.attempt(
                    catalog.resolve, "nope", tasks.Task.BINARY
                ),
                "wrongtask": golden.attempt(
                    catalog.resolve, "rmse", tasks.Task.BINARY
                ),
                "orientation": orientation,
                "reported": {
                    task.value: names
                    for task, names in catalog.reported.items()
                },
                "positive": metrics.positive(
                    pandas.Series(["b", "a", None, "b"]), tasks.Task.BINARY
                ),
                "notbinary": metrics.positive(
                    pandas.Series([1, 2, 3]), tasks.Task.MULTICLASS
                ),
                "single": golden.attempt(
                    metrics.positive, pandas.Series(["a"]), tasks.Task.BINARY
                ),
            },
        )

    def test_register(self, golden):
        catalog = metrics.Repertoire()
        rng = numpy.random.default_rng(14)
        features = pandas.DataFrame({"a": rng.normal(size=30)})
        target = pandas.Series(features.a + rng.normal(size=30))
        model = linear_model.LinearRegression().fit(features, target)

        def spread(truth, guess):
            return float(numpy.max(numpy.abs(truth - guess)))

        registered = metrics.register(
            "goldenspread", spread, False, (tasks.Task.REGRESSION,)
        )
        try:
            clash = golden.attempt(
                metrics.register,
                "goldenspread",
                spread,
                False,
                (tasks.Task.REGRESSION,),
            )
            shared = metrics.CATALOG.evaluate(
                model, features, target, tasks.Task.REGRESSION
            )
        finally:
            metrics.CATALOG.unregister("goldenspread")
        catalog.register(registered)
        local = catalog.evaluate(model, features, target, tasks.Task.REGRESSION)
        duplicate = golden.attempt(catalog.register, registered)
        catalog.unregister("goldenspread")
        catalog.unregister("absent")
        golden.check(
            "catalogregister",
            {
                "registered": {
                    "name": registered.name,
                    "maximize": registered.maximize,
                    "tasks": sorted(t.value for t in registered.tasks),
                },
                "clash": clash,
                "global": shared,
                "local": local,
                "duplicate": duplicate,
                "after": catalog.reported[tasks.Task.REGRESSION],
                "restored": metrics.CATALOG.reported[tasks.Task.REGRESSION],
            },
        )
