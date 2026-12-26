"""Golden outputs of the interval code whose recording is deferred.

The bootstrap, conformal and validation-interval modules (and the modules
being edited in the working tree) are written here but not recorded: each
test skips until its data file exists. Record them with
`SCMLE_GOLDEN_RECORD=1` after creating the file (`echo {} > data/<name>.json`)
once the modules settle.
"""

import dataclasses
import pathlib
import types

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import confidence
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import cv_plus
from scmle.evaluation import diagnostics
from scmle.evaluation import exchangeability
from scmle.evaluation import metrics
from scmle.evaluation import quantile
from scmle.evaluation import resampling
from scmle.evaluation import shift_weights
import scmle.evaluation.parameter_estimation.resampling
from scmle.models import registry
from scmle.preparation import preprocessing

DATA = pathlib.Path(__file__).parent / "data"
REASON = "deferred: bootstrap, conformal or interval code, or being edited"
PLAN = data.Blueprint(("signal", "noise"), ("group",))


class Deferred:
    """Skip markers keyed by the data file each test records."""

    @staticmethod
    def until(name):
        return pytest.mark.skipif(
            not (DATA / f"{name}.json").exists(), reason=REASON
        )

    @staticmethod
    def inputs(task, seed=0, rows=240, temporal=False):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "signal": rng.normal(size=rows),
                "noise": rng.normal(size=rows),
                "group": rng.choice(["a", "b", "c"], rows),
            }
        )
        catalog = registry.Catalog.stock()
        if task is tasks.Task.REGRESSION:
            target = pandas.Series(3 * frame.signal + rng.normal(0, 0.4, rows))
            adapter = catalog.get("ridge")
        else:
            labels = (frame.signal + rng.normal(0, 0.7, rows) > 0).astype(int)
            if task is tasks.Task.MULTICLASS:
                labels = labels + (frame.signal > 1).astype(int)
            target = pandas.Series(labels)
            adapter = catalog.get("logistic_regression")
        split = rows // 2
        model = preprocessing.instantiate(PLAN, adapter, task, 0).fit(
            frame.iloc[:split], target.iloc[:split]
        )
        return diagnostics.Input(
            model,
            frame.iloc[split:],
            target.iloc[split:],
            task,
            metrics.CATALOG.resolve(None, task),
            PLAN,
            0,
            temporal=temporal,
        )


TASKS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)


class TestConformal:
    @Deferred.until("conformal")
    def test_calibrator(self, golden):
        rng = numpy.random.default_rng(50)
        predicted = rng.normal(size=200)
        observed = predicted + rng.normal(size=200)
        regression = conformal.Calibrator.calibrate(observed, predicted)
        classes = ["a", "b", "c"]
        labels = rng.choice(classes, 200)
        logits = rng.normal(size=(200, 3))
        probabilities = numpy.exp(logits) / numpy.exp(logits).sum(
            axis=1, keepdims=True
        )
        classification = conformal.Calibrator.classify(
            labels, probabilities, classes
        )
        new = numpy.linspace(-1, 1, 5)
        golden.check(
            "conformal",
            {
                "cutoff": [
                    conformal.cutoff(observed, c) for c in (0.5, 0.9, 0.999)
                ],
                "quantile": conformal.quantile(
                    numpy.arange(1.0, 9.0),
                    numpy.array([1, 2] * 4, float),
                    1.5,
                    0.7,
                ),
                "quantiles": conformal.quantiles(
                    numpy.arange(1.0, 9.0),
                    numpy.array([1, 2] * 4, float),
                    numpy.array([0.5, 1.5, 3.0]),
                    0.7,
                ),
                "cvplus": conformal.cvplus(
                    numpy.arange(12.0).reshape(3, 4),
                    numpy.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
                    numpy.arange(1.0, 11.0),
                    0.8,
                ),
                "representatives": conformal.representatives(
                    ["a", "b", "a", "c", "b"], numpy.random.default_rng(1)
                ),
                "margin": [regression.margin(c) for c in (0.5, 0.9)],
                "interval": regression.interval(new, 0.8),
                "reweight": regression.reweight(
                    new, numpy.ones(200), numpy.array([1, 2, 1, 2, 1.0]), 0.8
                ),
                "margins": classification.margins(0.8),
                "scarce": classification.scarce(0.99),
                "sets": classification.sets(probabilities[:20], 0.8),
                "mondrian": classification.sets(
                    probabilities[:20], 0.8, "class"
                ),
                "record": regression.to_dict(),
                "roundtrip": conformal.Calibrator.from_dict(
                    regression.to_dict()
                ).to_dict()
                == regression.to_dict(),
            },
        )


class TestCoverage:
    @Deferred.until("coverage")
    def test_functions(self, golden):
        rng = numpy.random.default_rng(51)
        covered = rng.random(300) < 0.85
        widths = rng.random(300) + 1
        labels = list(rng.choice(["a", "b", "c"], 300))
        golden.check(
            "coverage",
            {
                "clopper": [
                    coverage.clopper_pearson(c, 100, 0.9) for c in (0, 57, 100)
                ],
                "stepdown": coverage.stepdown([0.001, 0.02, 0.04, 0.5], 0.05),
                "deficit": [
                    coverage.deficit(c, 100, 0.9) for c in (70, 85, 95)
                ],
                "summarise": coverage.summarise(covered, widths, 0.9),
                "stratify": coverage.stratify(covered, labels, 0.9),
                "undercovered": coverage.undercovered(covered, labels, 0.9),
                "classwise": coverage.classwise(covered, labels, 0.9),
                "grade": [
                    coverage.grade(
                        coverage.summarise(covered, widths, 0.85), flag, clean
                    )
                    for flag in (False, True)
                    for clean in (False, True)
                ],
                "report": coverage.report(covered, widths, 0.9, labels, labels),
            },
        )


class TestConfidence:
    @Deferred.until("confidence")
    def test_bound(self, golden):
        folds = [0.81, 0.79, 0.84, 0.80, 0.82]
        candidates = [
            folds,
            [0.8, 0.82, 0.78, 0.83, 0.79],
            [0.7, 0.72, 0.69, 0.71, 0.7],
        ]
        golden.check(
            "confidence",
            {
                "inflation": [
                    confidence.inflation(folds, candidates, True),
                    confidence.inflation(folds, candidates, False),
                    confidence.inflation(folds, [folds], True),
                ],
                "bound": {
                    strategy: confidence.bound(folds, 400.0, 100.0, strategy)
                    for strategy in ("stratified", "group", "temporal")
                },
                "selected": confidence.bound(
                    folds, 400.0, 100.0, "stratified", candidates, True
                ),
            },
        )


class TestCvPlus:
    @Deferred.until("cvplus")
    def test_ensemble(self, golden):
        rng = numpy.random.default_rng(52)
        rows = 60
        features = pandas.DataFrame({"a": rng.normal(size=rows)})
        target = 2 * features.a + rng.normal(size=rows)
        held = [list(range(k, rows, 3)) for k in range(3)]
        models = []
        residuals = []
        for positions in held:
            keep = numpy.setdiff1d(numpy.arange(rows), positions)
            model = linear_model.LinearRegression().fit(
                features.iloc[keep], target.iloc[keep]
            )
            models.append(model)
            guess = model.predict(features.iloc[positions])
            residuals.extend(numpy.abs(target.iloc[positions] - guess))
        folds = cv_plus.holdouts(held, rows)
        ensemble = cv_plus.Ensemble(
            tuple(models), folds, numpy.asarray(residuals)
        )
        golden.check(
            "cvplus",
            {
                "holdouts": folds,
                "twice": cv_plus.holdouts([[0, 1], [1]], 3),
                "strategize": cv_plus.strategize(held, rows, rows, models),
                "measure": cv_plus.measure(models) > 0,
                "interval": ensemble.interval(features.head(5), 0.8),
            },
        )


class TestQuantile:
    @Deferred.until("quantile")
    def test_intervals(self, golden):
        rng = numpy.random.default_rng(53)
        features = pandas.DataFrame({"a": rng.normal(size=120)})
        target = features.a + rng.normal(size=120)
        lower = linear_model.QuantileRegressor(quantile=0.1, alpha=0.0).fit(
            features[:80], target[:80]
        )
        upper = linear_model.QuantileRegressor(quantile=0.9, alpha=0.0).fit(
            features[:80], target[:80]
        )
        low, high = quantile.corridor(lower, upper, features[80:])
        band = quantile.Band.calibrate(target[80:], low, high)
        intervals = quantile.Intervals(lower, upper, band)
        golden.check(
            "quantile",
            {
                "corridor": [low[:5], high[:5]],
                "margin": [band.margin(c) for c in (0.5, 0.8, 0.99)],
                "interval": intervals.interval(features.head(5), 0.8),
                "native": intervals.native(features.head(5)),
                "covering": intervals.covering(
                    features[80:], target[80:], [0.5, 0.8]
                ),
            },
        )


class TestShiftWeights:
    @Deferred.until("shiftweights")
    def test_weigh(self, golden):
        rng = numpy.random.default_rng(54)
        calibration = rng.normal(size=(150, 2))
        target = rng.normal(loc=0.3, size=(100, 2))
        ratios = shift_weights.weigh(calibration, target)
        kept = shift_weights.Weights(ratios, ("a", "b"))
        golden.check(
            "shiftweights",
            {
                "ratios": ratios,
                "kish": shift_weights.kish(numpy.array([1.0, 2.0, 3.0])),
                "ratio": ratios.ratio(target[:5]),
                "test": kept.test(
                    pandas.DataFrame(target[:5], columns=["a", "b"])
                ),
                "refused": golden.attempt(
                    shift_weights.weigh,
                    calibration,
                    rng.normal(loc=4.0, size=(100, 2)),
                ),
            },
        )


class TestExchangeability:
    @Deferred.until("exchangeability")
    def test_compare(self, golden):
        rng = numpy.random.default_rng(55)
        probabilities = numpy.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]] * 20)
        labels = numpy.array(["n", "y", "n"] * 20)
        calibrator = conformal.Calibrator.classify(
            labels, probabilities, ["n", "y"]
        )
        bundle = types.SimpleNamespace(
            conformal=calibrator,
            predict_proba=lambda frame: probabilities[: len(frame)],
        )
        released = pandas.DataFrame({"a": numpy.zeros(30)})
        golden.check(
            "exchangeability",
            {
                "same": exchangeability.compare(rng.random(80), rng.random(80)),
                "moved": exchangeability.compare(
                    rng.random(80), rng.random(80) + 0.5
                ),
                "conformity": exchangeability.conformity(
                    bundle, released, labels[:30]
                ),
                "describe": exchangeability.describe(
                    bundle, released, labels[:30]
                ),
            },
        )


class TestBootstrap:
    @Deferred.until("bootstrap")
    def test_uncertainty(self, golden):
        found = {}
        for task in TASKS:
            inputs = Deferred.inputs(task, seed=56)
            found[task.value] = bootstrap.Uncertainty().compute(inputs)
        inputs = Deferred.inputs(tasks.Task.BINARY, seed=56)
        temporal = dataclasses.replace(inputs, temporal=True)
        found["temporal"] = bootstrap.Uncertainty().compute(temporal)
        rng = numpy.random.default_rng(0)
        found["draw"] = bootstrap.draw(10, None, False, rng)
        found["block"] = bootstrap.draw(10, None, True, rng, block=3)
        found["redraw"] = bootstrap.redraw(
            6, pandas.Series(list("aabbcc")), False, rng
        )
        found["divide"] = [
            bootstrap.divide(1.0, 0.5),
            bootstrap.divide(1.0, 0.0),
        ]
        golden.check("bootstrap", found)


class TestResampling:
    @Deferred.until("resampling")
    def test_blocks(self, golden):
        rng = numpy.random.default_rng(57)
        series = numpy.cumsum(rng.normal(size=80)) * 0.1
        inputs = Deferred.inputs(tasks.Task.REGRESSION, seed=57, temporal=True)
        features = inputs.features.reset_index(drop=True)
        target = inputs.target.reset_index(drop=True)
        golden.check(
            "resampling",
            {
                "length": resampling.length(series),
                "fixed": [resampling.fixed(r) for r in (10, 100, 1000)],
                "circle": resampling.circle(10, 3, numpy.random.default_rng(1)),
                "widen": resampling.widen(100, 5),
                "student": resampling.student(10, 0.95),
                "choose": resampling.choose(
                    inputs, inputs.estimator, features, target
                ),
            },
        )


class TestReplicas:
    @Deferred.until("parametersresampling")
    def test_intervals(self, golden):
        rng = numpy.random.default_rng(58)
        estimates = [rng.normal(size=3) for draw in range(30)]
        matrix = rng.normal(size=(12, 2))
        values = rng.normal(size=12)
        clusters = numpy.repeat(numpy.arange(4), 3)
        golden.check(
            "parametersresampling",
            {
                "intervals": scmle.evaluation.parameter_estimation.resampling.intervals(estimates, 0.9),
                "checks": scmle.evaluation.parameter_estimation.resampling.checks(estimates, []),
                "digest": "hash:" + scmle.evaluation.parameter_estimation.resampling.digest(numpy.arange(5)),
                "draw": scmle.evaluation.parameter_estimation.resampling.draw(
                    matrix, values, clusters, numpy.random.default_rng(2)
                ),
                "clone": scmle.evaluation.parameter_estimation.resampling.clone(
                    matrix, values, clusters, numpy.random.default_rng(2)
                ),
            },
        )
