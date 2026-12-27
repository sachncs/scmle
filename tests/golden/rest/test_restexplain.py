"""Golden tests for scmle.explainability."""

import datetime
from typing import Any

import numpy
import pandas
import pytest

from scmle.contracts import data
from scmle.contracts import explanations
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.explainability import counterfactual
from scmle.explainability import dependence
from scmle.explainability import importance
from scmle.explainability import interaction
from scmle.explainability import local
from scmle.explainability import quality
from scmle.explainability import response
from scmle.explainability import suite
from scmle.models import registry
from scmle.preparation import preprocessing

PLAN = data.Blueprint(
    numeric=("signal", "noise", "extra"), categorical=("group",)
)


class Inputs:
    """Seeded diagnostic inputs for each task."""

    catalog = registry.Catalog.stock()

    @classmethod
    def build(cls, task, rows=240, seed=0, single=False):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "signal": rng.normal(size=rows),
                "noise": rng.normal(size=rows),
                "extra": rng.integers(0, 50, size=rows).astype(float),
                "group": rng.choice(["a", "b", "c"], rows),
            }
        )
        if task is tasks.Task.REGRESSION:
            target = pandas.Series(
                3 * frame.signal
                + frame.signal * frame.noise
                + (frame.group == "a")
                + rng.normal(0, 0.2, rows)
            )
            adapter = cls.catalog.get("ridge")
        else:
            labels = (frame.signal + rng.normal(0, 0.5, rows) > 0).astype(int)
            if task is tasks.Task.MULTICLASS:
                labels = labels + (frame.signal > 1).astype(int)
            target = pandas.Series(labels)
            adapter = cls.catalog.get("logistic_regression")
        split = rows // 2
        model = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(adapter, task, 0)
            .fit(frame.iloc[:split], target.iloc[:split])
        )
        metric = metrics.CATALOG.resolve(None, task)
        features, labels = frame.iloc[split:], target.iloc[split:]
        if single:
            keep = labels == 1
            features, labels = features[keep], labels[keep]
        return diagnostics.Input(
            estimator=model,
            features=features,
            target=labels,
            task=task,
            metric=metric,
            plan=PLAN,
            seed=0,
        )


class Model:
    """A transparent scoring rule for counterfactual and local tests."""

    @staticmethod
    def progress(frame):
        bonus = (frame["colour"] == "red").astype(float)
        return numpy.asarray(frame["a"] + 0.5 * frame["b"] + bonus, float)

    @classmethod
    def reached(cls, frame):
        return cls.progress(frame) > 2.0

    @classmethod
    def predict(cls, frame):
        return cls.reached(frame).astype(int)

    @staticmethod
    def background():
        rng = numpy.random.default_rng(4)
        return pandas.DataFrame(
            {
                "a": rng.normal(size=80),
                "b": rng.normal(size=80),
                "fixed": rng.normal(size=80),
                "colour": rng.choice(["red", "blue", "green"], 80),
                "flag": rng.choice([True, False], 80),
            }
        )


class TestCounterfactual:
    """Recourse and Counterfactual."""

    def test_search(self, golden):
        background = Model.background()
        recourse = counterfactual.Recourse(
            Model.progress,
            Model.reached,
            Model.predict,
            background,
            ["a", "b", "colour"],
            sparsity=3,
        )
        row = {"a": 0.0, "b": 0.0, "fixed": 1.0, "colour": "blue", "flag": True}
        found = recourse.search(row)
        tight = counterfactual.Recourse(
            Model.progress,
            Model.reached,
            Model.predict,
            background,
            ["b"],
            sparsity=1,
        ).search({**row, "a": -5.0})
        already = recourse.search({**row, "a": 5.0})
        batch, moves = recourse.candidates(dict(row), {"a"})
        golden.check(
            {
                "found": found,
                "found_edits": found.edits,
                "tight": tight,
                "already": already,
                "values": {
                    column: list(lever.choices)
                    for column, lever in recourse.levers.items()
                },
                "scales": {
                    column: lever.scale
                    for column, lever in recourse.levers.items()
                },
                "propose_flag": list(
                    counterfactual.Lever.read(background["flag"]).choices
                ),
                "measure_flag": counterfactual.Lever.read(
                    background["flag"]
                ).scale,
                "measure_constant": counterfactual.Lever.read(
                    pandas.Series([1.0, 1.0, numpy.nan])
                ).scale,
                "cost_numeric": recourse.levers["a"].cost(0.0, 1.5),
                "cost_category": recourse.levers["colour"].cost("blue", "red"),
                "cost_bool": recourse.levers["a"].cost(False, True),
                "distance": recourse.distance(
                    row, {**row, "a": 1.0, "colour": "red"}
                ),
                "candidates": {"rows": len(batch), "moves": moves[:5]},
                "prune": recourse.prune(
                    row,
                    {**row, "a": 3.0, "b": 1.0},
                    {"a": 3.0, "b": 1.0},
                ),
            }
        )


class TestLocal:
    """Occlusion."""

    def test_explain(self, golden):
        background = Model.background()
        explainer = local.Occlusion(Model.progress, ["a", "b", "colour"])
        rows = background.iloc[[3, 7, 11]]
        golden.check(explainer.explain(rows, background))


TASKS = pytest.mark.parametrize(
    "task",
    [tasks.Task.BINARY, tasks.Task.REGRESSION, tasks.Task.MULTICLASS],
    ids=["binary", "regression", "multiclass"],
)


class TestImportance:
    """Importance."""

    @TASKS
    def test_compute(self, golden, task):
        golden.check(importance.Importance().compute(Inputs.build(task)))

    def test_undefined(self, golden):
        inputs = Inputs.build(tasks.Task.BINARY, single=True)
        golden.check(importance.Importance().compute(inputs))

    def test_expired(self, golden):
        inputs = Inputs.build(tasks.Task.BINARY)
        expired = diagnostics.Input(
            estimator=inputs.estimator,
            features=inputs.features,
            target=inputs.target,
            task=inputs.task,
            metric=inputs.metric,
            plan=inputs.plan,
            seed=0,
            deadline=-1.0,
        )
        golden.check(
            {
                "importance": importance.Importance().compute(expired),
                "interaction": interaction.Pairwise().compute(expired),
            }
        )


class TestDependence:
    """Dependence."""

    @TASKS
    def test_compute(self, golden, task):
        inputs = Inputs.build(task)
        diagnostic = dependence.Dependence()
        sample = inputs.features.head(5)
        outcome = response.Response.registry[inputs.task].numerify(inputs)
        golden.check(
            {
                "applies": inputs.task in diagnostic.tasks,
                "compute": (
                    diagnostic.compute(inputs)
                    if inputs.task in diagnostic.tasks
                    else None
                ),
                "numerify": outcome.head(6),
                "association": dependence.Dependence.association(
                    inputs.features.head(40), "signal", outcome.head(40)
                ),
                "prediction": (
                    dependence.Dependence.prediction(
                        inputs, sample, "signal", 0.5
                    )
                    if inputs.task is not tasks.Task.MULTICLASS
                    else None
                ),
            }
        )

    def test_constant(self, golden):
        inputs = Inputs.build(tasks.Task.REGRESSION)
        flat = inputs.features.assign(noise=1.0, extra=2.0)
        golden.check(
            dependence.Dependence().compute(
                diagnostics.Input(
                    estimator=inputs.estimator,
                    features=flat,
                    target=inputs.target,
                    task=inputs.task,
                    metric=inputs.metric,
                    plan=inputs.plan,
                    seed=0,
                )
            )
        )


class TestInteraction:
    """Pairwise and rank."""

    @TASKS
    def test_compute(self, golden, task):
        inputs = Inputs.build(task)
        diagnostic = interaction.Pairwise()
        sample = inputs.features.head(6)
        medians = {"signal": 0.0, "noise": 0.0}
        golden.check(
            {
                "compute": diagnostic.compute(inputs),
                "score": response.Response.registry[inputs.task].score(
                    inputs, sample
                ),
                "interact": diagnostic.interact(
                    inputs, sample, medians, ("signal", "noise")
                ),
            }
        )

    def test_narrow(self, golden):
        inputs = Inputs.build(tasks.Task.BINARY)
        narrow = diagnostics.Input(
            estimator=inputs.estimator,
            features=inputs.features,
            target=inputs.target,
            task=inputs.task,
            metric=inputs.metric,
            plan=data.Blueprint(numeric=("signal",), categorical=("group",)),
            seed=0,
        )
        golden.check(interaction.Pairwise().compute(narrow))

    def test_rank(self, golden):
        terms = [
            {"features": ["b", "c"], "mean_absolute_interaction": 0.5},
            {"features": ["a", "z"], "mean_absolute_interaction": 0.5},
            {"features": ["a", "b"], "mean_absolute_interaction": 2},
        ]
        golden.check(
            {
                "keys": [interaction.Pairwise.rank(term) for term in terms],
                "sorted": sorted(terms, key=interaction.Pairwise.rank),
                "bad_score": golden.attempt(
                    interaction.Pairwise.rank,
                    {"features": ["a"], "mean_absolute_interaction": "x"},
                ),
                "bad_features": golden.attempt(
                    interaction.Pairwise.rank,
                    {"features": ("a",), "mean_absolute_interaction": 1.0},
                ),
            }
        )


class Explanation(diagnostics.Diagnostic):
    """A named diagnostic for evidence tests."""

    name = "golden_explanation"

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        del inputs
        return {"features": {"signal": {"importance": 0.8}}}


class Nameless(diagnostics.Diagnostic):
    """A diagnostic with a blank name."""

    name = "  "

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        del inputs
        return {}


class TestSuite:
    """validate, substantiate and panoply."""

    def arguments(self):
        return {
            "model": "model-1",
            "bundle": "sha256:bundle-1",
            "inputs": "input-1",
            "snapshot": explanations.Snapshot(
                identifier="set", version="2026-01-01", digest="sha256:data"
            ),
            "lineage": explanations.Lineage(version=1, fingerprint="graph-1"),
            "parameters": {"repeats": 5, "seed": 7},
            "timestamp": datetime.datetime(
                2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC
            ),
            "software": "0.1.0b1",
            "uncertainty": {"method": "bootstrap", "confidence": 0.95},
            "stability": {"method": "seed_repeat", "score": 0.98},
            "limitations": ("Associational only.",),
            "caveat": "Not causal.",
            "clearance": explanations.Clearance(
                decision="allowed", reason="No identifiers."
            ),
            "links": (
                explanations.Link(
                    relation="evaluation", uri="artifact://run/e.json"
                ),
            ),
        }

    def test_substantiate(self, golden):
        golden.stamps = False
        evidence = suite.Provenance(**self.arguments()).substantiate(
            Explanation(), {"features": [1, 2]}
        )
        arguments = self.arguments()
        golden.check(
            {
                "evidence": evidence,
                "validate": suite.Provenance.identify(Explanation()),
                "nameless": golden.attempt(
                    suite.Provenance.identify, Nameless()
                ),
                "string_limitations": golden.attempt(
                    suite.Provenance, **{**arguments, "limitations": "text"}
                ),
                "string_links": golden.attempt(
                    suite.Provenance, **{**arguments, "links": "text"}
                ),
                "naive_time": golden.attempt(
                    suite.Provenance(
                        **{
                            **arguments,
                            "timestamp": datetime.datetime(2026, 1, 2),  # noqa: DTZ001 -- the refused naive time
                        }
                    ).substantiate,
                    Explanation(),
                    {},
                ),
                "panoply": [(type(d).__name__, d.name) for d in suite.PANOPLY],
            }
        )


class TestQuality:
    """Records and functions of the quality module."""

    def report(self, *names):
        return {"features": [{"feature": n} for n in names]}

    def test_records(self, golden):
        thresholds = quality.Thresholds(stability=0.8, minimum=0.5)
        truth = quality.Truth(
            method="m",
            reference="ref",
            features=("a", "b"),
            overlap=0.5,
            limitations=("lim",),
        )
        comparison = quality.Comparison.judge(
            truth, self.report("a", "c", "b"), "s1"
        )
        failing = quality.Comparison.judge(
            truth, self.report("c", "d", "a"), "s2"
        )
        golden.check(
            {
                "thresholds": thresholds.encode(),
                "stability_only": quality.Thresholds(stability=0.1).encode(),
                "no_thresholds": golden.attempt(quality.Thresholds),
                "bad_threshold": golden.attempt(
                    quality.Thresholds, stability=1.5
                ),
                "bool_threshold": golden.attempt(
                    quality.Thresholds, stability=True
                ),
                "truth": truth.encode(),
                "comparison": comparison.encode(),
                "failing": failing.encode(),
                "bad_truth": golden.attempt(
                    quality.Truth, method="m", reference="r", features=()
                ),
                "repeat_truth": golden.attempt(
                    quality.Truth,
                    method="m",
                    reference="r",
                    features=("a", "a"),
                ),
                "not_truth": golden.attempt(
                    quality.Comparison.judge, "x", self.report("a"), "s"
                ),
                "blank_sample": golden.attempt(
                    quality.Comparison.judge, truth, self.report("a", "b"), " "
                ),
                "validate": [
                    quality.Thresholds.bound(0, "f"),
                    quality.Thresholds.bound(1.0, "f"),
                    golden.attempt(quality.Thresholds.bound, float("nan"), "f"),
                    golden.attempt(quality.Thresholds.bound, -0.1, "f"),
                    golden.attempt(quality.Thresholds.bound, "0.5", "f"),
                ],
            }
        )

    def test_suite(self, golden):
        truth = quality.Truth(method="m", reference="r", features=("a",))
        good = (truth, self.report("a", "b"), "s1")
        bad = (truth, self.report("b", "a"), "s2")
        cases = {
            "complete": quality.Suite.referee(2, [good, good]),
            "failed": quality.Suite.referee(2, [good, bad]),
            "partial": quality.Suite.referee(3, [good]),
            "missing": quality.Suite.referee(1, []),
        }
        result = {
            name: {"dict": suite.encode(), "status": suite.status}
            for name, suite in cases.items()
        }
        result["zero"] = golden.attempt(quality.Suite.referee, 0, [])
        result["excess"] = golden.attempt(
            quality.Suite.referee, 1, [good, good]
        )
        golden.check(result)

    def test_rankings(self, golden):
        golden.check(
            {
                "rank": quality.Ranking.decode(
                    {"features": [{"feature": " a "}, {"feature": "b"}]}
                ).features,
                "rank_empty": golden.attempt(
                    quality.Ranking.decode, {"features": []}
                ),
                "rank_missing": golden.attempt(quality.Ranking.decode, {}),
                "rank_item": golden.attempt(
                    quality.Ranking.decode, {"features": [3]}
                ),
                "rank_repeat": golden.attempt(
                    quality.Ranking.decode, self.report("a", "a")
                ),
                "rank_blank": golden.attempt(
                    quality.Ranking.decode, self.report(" ")
                ),
                "decompose": quality.Ranking.decompose(
                    "s",
                    ["x", "y", "z", "w"],
                    [1.0, -2.0, 0.5, 2.0],
                    [3.0, 1.5, 0.0, -1.5],
                    top=3,
                ),
                "decompose_errors": [
                    golden.attempt(
                        quality.Ranking.decompose, " ", ["x"], [1], [1]
                    ),
                    golden.attempt(
                        quality.Ranking.decompose, "s", ["x"], [1], [1], 2
                    ),
                    golden.attempt(
                        quality.Ranking.decompose, "s", ["x", "y"], [1], [1, 2]
                    ),
                    golden.attempt(
                        quality.Ranking.decompose,
                        "s",
                        ["x", "x"],
                        [1, 2],
                        [1, 2],
                    ),
                    golden.attempt(
                        quality.Ranking.decompose,
                        "s",
                        ["x"],
                        [float("inf")],
                        [1],
                    ),
                ],
                "topk": quality.Ranking.overlap(
                    [
                        self.report("a", "b", "c"),
                        self.report("a", "c", "d"),
                        self.report("b", "a"),
                    ]
                ),
                "topk_one": quality.Ranking.overlap(
                    [self.report("a", "b"), self.report("b", "a")], 1
                ),
                "topk_errors": [
                    golden.attempt(quality.Ranking.overlap, [self.report("a")]),
                    golden.attempt(
                        quality.Ranking.overlap,
                        [self.report("a"), self.report("b")],
                        -1,
                    ),
                    golden.attempt(
                        quality.Ranking.overlap,
                        [self.report("a"), self.report("b")],
                        2,
                    ),
                ],
            }
        )

    def test_scores(self, golden):
        thresholds = quality.Thresholds(stability=0.8, minimum=0.5)
        golden.check(
            {
                "score": quality.Evaluation.fidelity(
                    [1, 2, 3, 4], [1.1, 1.9, 3.2, 3.7]
                ),
                "score_bad": quality.Evaluation.fidelity([1, 2, 3], [3, 2, 1]),
                "score_constant": [
                    quality.Evaluation.fidelity([2, 2], [2, 2]),
                    quality.Evaluation.fidelity([2, 2], [2, 3]),
                ],
                "score_errors": [
                    golden.attempt(quality.Evaluation.fidelity, [], []),
                    golden.attempt(quality.Evaluation.fidelity, [1], [1, 2]),
                    golden.attempt(
                        quality.Evaluation.fidelity, [1], [float("nan")]
                    ),
                ],
                "evaluate_pass": quality.Evaluation.assess(
                    "m", 10, thresholds, stability=0.9, fidelity=0.6
                ).encode(),
                "evaluate_low": quality.Evaluation.assess(
                    "m", 10, thresholds, stability=0.1, fidelity=0.2
                ).encode(),
                "evaluate_missing": quality.Evaluation.assess(
                    "m", 10, thresholds
                ).encode(),
                "evaluate_record": quality.Evaluation.assess(
                    "m", 3, quality.Thresholds(minimum=0.5), fidelity=0.75
                ),
                "evaluate_errors": [
                    golden.attempt(
                        quality.Evaluation.assess,
                        "m",
                        10,
                        thresholds,
                        stability=2.0,
                    ),
                    golden.attempt(
                        quality.Evaluation.assess,
                        "m",
                        10,
                        thresholds,
                        fidelity=True,
                    ),
                    golden.attempt(
                        quality.Evaluation.assess, " ", 10, thresholds
                    ),
                    golden.attempt(
                        quality.Evaluation.assess, "m", 0, thresholds
                    ),
                ],
            }
        )
