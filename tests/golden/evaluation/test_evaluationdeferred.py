"""Golden outputs of the interval code, recorded after the first recording.

The bootstrap, conformal and validation-interval modules.
"""

import dataclasses
import pathlib
import types

import numpy
import pandas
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
import scmle.evaluation.sequential.weighting
from scmle.models import registry
from scmle.preparation import preprocessing

DATA = pathlib.Path(__file__).parent / "data"
PLAN = data.Blueprint(numeric=("signal", "noise"), categorical=("group",))


class Deferred:
    """Builds the diagnostic inputs of the interval tests."""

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
        model = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(adapter, task, 0)
            .fit(frame.iloc[:split], target.iloc[:split])
        )
        return diagnostics.Input(
            estimator=model,
            features=frame.iloc[split:],
            target=target.iloc[split:],
            task=task,
            metric=metrics.CATALOG.resolve(None, task),
            plan=PLAN,
            seed=0,
            temporal=temporal,
        )


TASKS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)


class TestConformal:
    def test_calibrator(self, golden):
        rng = numpy.random.default_rng(50)
        predicted = rng.normal(size=200)
        observed = predicted + rng.normal(size=200)
        regression = conformal.Regression.calibrate(observed, predicted)
        classes = ["a", "b", "c"]
        labels = rng.choice(classes, 200)
        logits = rng.normal(size=(200, 3))
        probabilities = numpy.exp(logits) / numpy.exp(logits).sum(
            axis=1, keepdims=True
        )
        classification = conformal.Classification.classify(
            labels, probabilities, classes
        )
        new = numpy.linspace(-1, 1, 5)
        golden.check(
            "conformal",
            {
                "cutoff": [
                    conformal.Calibrator.cutoff(observed, c)
                    for c in (0.5, 0.9, 0.999)
                ],
                "quantile": conformal.Weighted(
                    scores=numpy.arange(1.0, 9.0),
                    weights=numpy.array([1, 2] * 4, float),
                    coverage=0.7,
                ).quantile(ratio=1.5),
                "quantiles": conformal.Weighted(
                    scores=numpy.arange(1.0, 9.0),
                    weights=numpy.array([1, 2] * 4, float),
                    coverage=0.7,
                ).quantiles(ratios=numpy.array([0.5, 1.5, 3.0])),
                "cvplus": conformal.Plus(
                    folds=numpy.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
                    residuals=numpy.arange(1.0, 11.0),
                ).bounds(
                    predictions=numpy.arange(12.0).reshape(3, 4),
                    coverage=0.8,
                ),
                "representatives": conformal.Calibrator.representatives(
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
                "record": regression.encode(),
                "roundtrip": conformal.Calibrator.decode(
                    regression.encode()
                ).encode()
                == regression.encode(),
            },
        )


class TestCoverage:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(51)
        covered = rng.random(300) < 0.85
        widths = rng.random(300) + 1
        labels = list(rng.choice(["a", "b", "c"], 300))
        golden.check(
            "coverage",
            {
                "clopper": [
                    coverage.Binomial(covered=c, rows=100).interval(level=0.9)
                    for c in (0, 57, 100)
                ],
                "stepdown": coverage.Holm(
                    pvalues=[0.001, 0.02, 0.04, 0.5]
                ).rejected(alpha=0.05),
                "deficit": [
                    coverage.Binomial(covered=c, rows=100).deficit(nominal=0.9)
                    for c in (70, 85, 95)
                ],
                "summarise": coverage.Coverage(
                    covered=covered, nominal=0.9
                ).summarise(widths=widths),
                "stratify": coverage.Coverage(
                    covered=covered, nominal=0.9
                ).stratify(labels=labels),
                "undercovered": coverage.Coverage(
                    covered=covered, nominal=0.9
                ).undercovered(labels=labels),
                "classwise": coverage.Coverage(
                    covered=covered, nominal=0.9
                ).classwise(classes=labels),
                "grade": [
                    coverage.Coverage.grade(
                        summary=coverage.Coverage(
                            covered=covered, nominal=0.85
                        ).summarise(widths=widths),
                        attested=flag,
                        clean=clean,
                    )
                    for flag in (False, True)
                    for clean in (False, True)
                ],
                "report": coverage.Coverage(
                    covered=covered, nominal=0.9
                ).report(widths=widths, labels=labels, classes=labels),
            },
        )


class TestConfidence:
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
                    confidence.Folds(
                        scores=folds,
                        training=400.0,
                        validation=100.0,
                        strategy="stratified",
                        candidates=candidates,
                        greater=greater,
                    ).inflation()
                    for greater in (True, False)
                ]
                + [
                    confidence.Folds(
                        scores=folds,
                        training=400.0,
                        validation=100.0,
                        strategy="stratified",
                        candidates=[folds],
                    ).inflation(),
                ],
                "bound": {
                    strategy: confidence.Folds(
                        scores=folds,
                        training=400.0,
                        validation=100.0,
                        strategy=strategy,
                    ).bound()
                    for strategy in ("stratified", "group", "temporal")
                },
                "selected": confidence.Folds(
                    scores=folds,
                    training=400.0,
                    validation=100.0,
                    strategy="stratified",
                    candidates=candidates,
                    greater=True,
                ).bound(),
            },
        )


class TestCvPlus:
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
        folds = cv_plus.Plan.holdouts(held, rows)
        ensemble = cv_plus.Ensemble(
            models=tuple(models),
            folds=folds,
            residuals=numpy.asarray(residuals),
        )
        golden.check(
            "cvplus",
            {
                "holdouts": folds,
                "twice": cv_plus.Plan.holdouts([[0, 1], [1]], 3),
                "strategize": cv_plus.Plan.strategize(
                    held=held,
                    rows=rows,
                    observed=rows,
                    models=models,
                ),
                "measure": cv_plus.Plan.measure(models) > 0,
                "interval": ensemble.interval(features.head(5), 0.8),
            },
        )


class TestQuantile:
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
        low, high = quantile.Quantiles(lower=lower, upper=upper).corridor(
            features[80:]
        )
        band = quantile.Band.calibrate(target[80:], low, high)
        intervals = quantile.Intervals(lower=lower, upper=upper, band=band)
        golden.check(
            "quantile",
            {
                "corridor": [low[:5], high[:5]],
                "margin": [band.margin(c) for c in (0.5, 0.8, 0.99)],
                "interval": intervals.interval(features.head(5), 0.8),
                "native": intervals.corridor(features.head(5)),
                "covering": intervals.covering(
                    features[80:], target[80:], [0.5, 0.8]
                ),
            },
        )


class TestShiftWeights:
    def test_weigh(self, golden):
        rng = numpy.random.default_rng(54)
        calibration = rng.normal(size=(150, 2))
        target = rng.normal(loc=0.3, size=(100, 2))
        ratios = shift_weights.Ratios.weigh(calibration, target)
        kept = shift_weights.Weights(weights=ratios, columns=("a", "b"))
        golden.check(
            "shiftweights",
            {
                "ratios": ratios,
                "kish": scmle.evaluation.sequential.weighting.Weights(
                    values=numpy.array([1.0, 2.0, 3.0])
                ).kish(),
                "ratio": ratios.ratio(target[:5]),
                "test": kept.test(
                    pandas.DataFrame(target[:5], columns=["a", "b"])
                ),
                "refused": golden.attempt(
                    shift_weights.Ratios.weigh,
                    calibration,
                    rng.normal(loc=4.0, size=(100, 2)),
                ),
            },
        )


class TestExchangeability:
    def test_compare(self, golden):
        rng = numpy.random.default_rng(55)
        probabilities = numpy.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]] * 20)
        labels = numpy.array(["n", "y", "n"] * 20)
        calibrator = conformal.Classification.classify(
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
                "same": exchangeability.Exchangeability.compare(
                    rng.random(80), rng.random(80)
                ),
                "moved": exchangeability.Exchangeability.compare(
                    rng.random(80), rng.random(80) + 0.5
                ),
                "conformity": exchangeability.Exchangeability(
                    bundle=bundle, features=released, target=labels[:30]
                ).conformity(),
                "describe": exchangeability.Exchangeability(
                    bundle=bundle, features=released, target=labels[:30]
                ).describe(),
            },
        )


class TestBootstrap:
    def test_uncertainty(self, golden):
        found = {}
        for task in TASKS:
            inputs = Deferred.inputs(task, seed=56)
            found[task.value] = bootstrap.Uncertainty().compute(inputs)
        inputs = Deferred.inputs(tasks.Task.BINARY, seed=56)
        temporal = dataclasses.replace(inputs, temporal=True)
        found["temporal"] = bootstrap.Uncertainty().compute(temporal)
        rng = numpy.random.default_rng(0)
        found["draw"] = bootstrap.Resampler(
            rows=10, groups=None, temporal=False, rng=rng
        ).draw()
        found["block"] = bootstrap.Resampler(
            rows=10, groups=None, temporal=True, rng=rng, block=3
        ).draw()
        found["redraw"] = bootstrap.Resampler(
            rows=6,
            groups=pandas.Series(list("aabbcc")),
            temporal=False,
            rng=rng,
        ).draw()[0]
        found["divide"] = [
            bootstrap.Sample.divide(1.0, 0.5),
            bootstrap.Sample.divide(1.0, 0.0),
        ]
        golden.check("bootstrap", found)


class TestResampling:
    def test_blocks(self, golden):
        rng = numpy.random.default_rng(57)
        series = numpy.cumsum(rng.normal(size=80)) * 0.1
        inputs = Deferred.inputs(tasks.Task.REGRESSION, seed=57, temporal=True)
        features = inputs.features.reset_index(drop=True)
        target = inputs.target.reset_index(drop=True)
        golden.check(
            "resampling",
            {
                "length": resampling.Series(values=series).length(),
                "fixed": [resampling.Block.fixed(r) for r in (10, 100, 1000)],
                "circle": resampling.Blocks(rows=10, block=3).circle(
                    numpy.random.default_rng(1)
                ),
                "widen": resampling.Blocks(rows=100, block=5).widen(),
                "student": resampling.Blocks.student(10, 0.95),
                "choose": resampling.Block(
                    inputs=inputs, replay=inputs.estimator
                ).choose(features, target),
            },
        )


class TestReplicas:
    def test_intervals(self, golden):
        rng = numpy.random.default_rng(58)
        estimates = [rng.normal(size=3) for draw in range(30)]
        matrix = rng.normal(size=(12, 2))
        values = rng.normal(size=12)
        clusters = numpy.repeat(numpy.arange(4), 3)
        resampling = scmle.evaluation.parameter_estimation.resampling
        sample = {
            "matrix": matrix,
            "values": values,
            "clusters": clusters,
            "design": None,
            "estimand": None,
            "policy": None,
            "coefficients": None,
        }
        golden.check(
            "parametersresampling",
            {
                "intervals": resampling.Bootstrap.intervals(estimates, 0.9),
                "checks": resampling.Resampled.checks(estimates, []),
                "digest": "hash:"
                + resampling.Bootstrap.digest(numpy.arange(5)),
                "draw": resampling.Plain(**sample).draw(
                    numpy.random.default_rng(2)
                ),
                "clone": resampling.Grouped(**sample).draw(
                    numpy.random.default_rng(2)
                ),
            },
        )
