"""Golden reports of the post-selection diagnostics on a fitted pipeline."""

import dataclasses

import numpy
import pandas

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import fairness
from scmle.evaluation import metrics
from scmle.evaluation import robustness
from scmle.evaluation import shift
from scmle.evaluation import slices
from scmle.models import registry
from scmle.preparation import preprocessing

PLAN = data.Blueprint(numeric=("signal", "noise"), categorical=("group",))


class Inputs:
    """Builds the diagnostic inputs of a small fitted pipeline."""

    @staticmethod
    def make(task, seed=0, rows=300):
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
            target = pandas.Series(
                3 * frame.signal
                + (frame.group == "a")
                + rng.normal(0, 0.4, rows)
            )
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
            reference=frame.iloc[:split],
            sensitive=("group",),
        )


TASKS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)
SIMPLE = (
    diagnostics.Contingency,
    diagnostics.Calibration,
    diagnostics.Reliability,
    diagnostics.Sweep,
    diagnostics.Residuals,
    diagnostics.Errors,
)


class TestDiagnostics:
    def test_reports(self, golden):
        found = {}
        for task in TASKS:
            inputs = Inputs.make(task)
            for kind in SIMPLE:
                if task in kind.tasks:
                    found[f"{task.value}/{kind.name}"] = kind().compute(inputs)
        golden.check("diagnosticsreports", found)

    def test_input(self, golden):
        inputs = Inputs.make(tasks.Task.BINARY)
        timed = dataclasses.replace(inputs, pace=0.5)
        late = dataclasses.replace(inputs, deadline=-1.0)
        roomy = dataclasses.replace(
            inputs, deadline=diagnostics.Input.clock() + 1e6
        )
        golden.check(
            "diagnosticsinput",
            {
                "positive": inputs.positive,
                "regression": Inputs.make(tasks.Task.REGRESSION).positive,
                "expired": [inputs.expired(), late.expired(), roomy.expired()],
                "affords": [
                    inputs.affords(5.0),
                    late.affords(0.0),
                    roomy.affords(5.0),
                ],
                "left": [inputs.left(), late.left() < 0, roomy.left() > 0],
                "estimate": {
                    kind.name: [kind().estimate(inputs), kind().estimate(timed)]
                    for kind in SIMPLE
                },
                "least": {kind.name: kind().least(timed) for kind in SIMPLE},
                "starts": [
                    diagnostics.Errors().starts(inputs),
                    diagnostics.Errors().starts(late),
                ],
                "skipped": diagnostics.Diagnostic.skipped("no time"),
                "worst": diagnostics.Errors.worst(
                    [(1, "a"), (3, "b"), (2, "c")]
                ),
                "clock": isinstance(diagnostics.Input.clock(), float),
                "names": {
                    kind.name: sorted(t.value for t in kind.tasks)
                    for kind in SIMPLE
                },
            },
        )


class TestFairness:
    def test_compute(self, golden):
        binary = Inputs.make(tasks.Task.BINARY, seed=1)
        regression = Inputs.make(tasks.Task.REGRESSION, seed=1)
        bare = dataclasses.replace(binary, sensitive=())
        groups = pandas.Series(["a", "b", None, "a", "c"])
        golden.check(
            "fairness",
            {
                "binary": fairness.Selection().compute(binary),
                "regression": fairness.Bias().compute(regression),
                "bare": fairness.Selection().compute(bare),
                "groups": fairness.Selection().groups(groups),
                "numeric": fairness.Selection().groups(
                    pandas.Series(numpy.linspace(0, 1, 12))
                ),
                "exclude": fairness.Selection().exclude(
                    pandas.Series(["a"] * 40 + ["b"] * 3)
                ),
            },
        )


class TestRobustness:
    def test_compute(self, golden):
        found = {}
        for task in TASKS:
            inputs = Inputs.make(task, seed=2)
            found[task.value] = robustness.Robustness().compute(inputs)
        inputs = Inputs.make(tasks.Task.BINARY, seed=2)
        head = inputs.features.head(6)
        found["corrupt"] = {
            type(s).__name__: s.corrupt(
                head, inputs, numpy.random.default_rng(0)
            )
            for s in (
                robustness.Blanking(0.5),
                robustness.Noise(1.0),
                robustness.Novelty(0.5),
            )
        }
        found["custom"] = robustness.Robustness(
            (robustness.Noise(0.1),)
        ).compute(inputs)
        golden.check("robustness", found)


class TestShift:
    def test_compute(self, golden):
        inputs = Inputs.make(tasks.Task.BINARY, seed=3)
        moved = inputs.features.assign(signal=inputs.features.signal + 1.5)
        shifted = dataclasses.replace(inputs, features=moved)
        adversary = shift.Adversary()
        golden.check(
            "shift",
            {
                "same": adversary.compute(inputs),
                "shifted": adversary.compute(shifted),
                "noreference": adversary.compute(
                    dataclasses.replace(inputs, reference=None)
                ),
                "estimate": adversary.estimate(inputs),
                "verdict": [
                    shift.Adversary.verdict(a) for a in (0.5, 0.6, 0.75, 0.95)
                ],
                "odds": shift.Odds(
                    scores=numpy.array([0.1, 0.4, 0.5, 0.7, 0.99]), reference=3
                ).report(),
                "encode": shift.Adversary.encode(
                    inputs.features.head(4), inputs
                ),
                "rank": shift.Adversary.rank(inputs.reference, moved, inputs),
            },
        )


class TestSlices:
    def test_compute(self, golden):
        found = {}
        for task in TASKS:
            inputs = Inputs.make(task, seed=4)
            found[task.value] = slices.Slices().compute(inputs)
        inputs = Inputs.make(tasks.Task.BINARY, seed=4)
        found["least"] = slices.Slices().least(inputs)
        found["assignments"] = [
            [name, labels.astype(str).value_counts().sort_index().to_dict()]
            for name, labels in slices.Slices().assignments(inputs)
        ]
        rows = (inputs.features.group == "a").to_numpy()
        found["grade"] = slices.Slices().grade(inputs, rows)
        found["tiny"] = slices.Slices().grade(
            inputs, numpy.arange(len(rows)) < 3
        )
        golden.check("slices", found)
