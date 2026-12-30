"""Tests for the holistic probe base class and its shared helpers.

Each test defines its probes after emptying `Probe.registry`
(`monkeypatch`), so none of them reaches the registry the coverage matrix
reads.
"""

import functools
import itertools

import numpy
import pandas
import pytest
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.pipeline import suite
from tests import planted


class Gap(probe.Probe):
    """A demonstration selection-rate gap with a bootstrap interval.

    It is an intermediate base (no `ids`), so defining it registers
    nothing; `TestProbe.define` derives the registered probe from it.

    Attributes:
        parity: Ceiling on the gap, 0.10 (the folklore parity bar kept as
            a variable, ml_testing.md section 3.2).
    """

    name = "gap"
    tasks = frozenset({tasks.Task.BINARY})
    parity = 0.10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the selection-rate gap between the groups.

        Args:
            inputs: The planted problem's input.

        Returns:
            The verdict against `parity`.
        """
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        group = inputs.features["group"].to_numpy()

        statistic = functools.partial(self.gap, predicted, group)
        interval = probe.Interval.resample(inputs, statistic, planned=200)
        return self.decide(
            interval, verdict.Ceiling(name="parity", value=self.parity)
        )

    @staticmethod
    def gap(
        predicted: numpy.ndarray, group: numpy.ndarray, positions: numpy.ndarray
    ) -> float | None:
        """The selection-rate gap on a resample.

        Args:
            predicted: Predicted labels of the evaluation rows.
            group: The 0/1 sensitive column of the evaluation rows.
            positions: The resample's row positions.

        Returns:
            Rate of group 1 minus rate of group 0, None when the resample
            holds only one group.
        """
        picked, members = predicted[positions], group[positions]
        if members.min() == members.max():
            return None
        return float(picked[members == 1].mean() - picked[members == 0].mean())


class TestProbe:
    def define(self, monkeypatch, ids=("Z1",)):
        monkeypatch.setattr(probe.Probe, "registry", {})
        return type(
            "Demo",
            (Gap,),
            {
                "ids": ids,
                "axis": verdict.Axis.FAIRNESS,
                "cost": verdict.Cost.CHEAP,
                "citations": ("[40]",),
                "family": "fairness",
                "correction": verdict.Correction.HOLM,
            },
        )

    def test_planted_bias_fails(self, monkeypatch):
        demo = self.define(monkeypatch)
        found = verdict.Verdict.decode(
            demo().compute(planted.Planted.biased(seed=1).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > Gap.parity
        assert found.ids == ("Z1",) and found.family == "fairness"
        assert found.correction is verdict.Correction.HOLM
        assert found.detail["kept"] == 200

    def test_clean_twin_passes(self, monkeypatch):
        demo = self.define(monkeypatch)
        for seed in range(3):
            report = demo().compute(planted.Planted.binary(seed=seed).inputs())
            assert report["status"] == "pass", seed

    def test_uncovered_task_is_unassessable(self, monkeypatch):
        demo = self.define(monkeypatch)
        report = demo().compute(planted.Planted.regression().inputs())
        assert report["status"] == "unassessable"
        assert "regression" in report["reason"]

    def test_passed_deadline_is_skipped_without_running(self, monkeypatch):
        demo = self.define(monkeypatch)
        inputs = planted.Planted.biased().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        report = demo().compute(inputs)
        assert report["status"] == "skipped"
        assert report["reason"].startswith("budget")

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        demo = self.define(monkeypatch)
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        found = verdict.Verdict.decode(demo().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"] == 200
        assert found.detail["partial"] == "fail"

    def test_too_few_resamples_before_the_deadline_is_truncated(
        self, monkeypatch
    ):
        demo = self.define(monkeypatch)
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=10.0)
        found = verdict.Verdict.decode(demo().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.low is None and "partial" not in found.detail

    def test_suite_runs_a_probe_unchanged(self, monkeypatch):
        demo = self.define(monkeypatch)
        reports = suite.Suite(members=(demo(),)).run(
            planted.Planted.biased().inputs()
        )
        assert reports["gap"]["status"] == "fail"

    def test_interval_without_bounds_is_unassessable(self, monkeypatch):
        demo = self.define(monkeypatch)
        found = demo().decide(
            probe.Interval(estimate=None, planned=200, attempted=200),
            verdict.Ceiling(name="parity", value=0.1),
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "too few" in found.reason

    def test_exact_interval_is_held_to_a_floor(self, monkeypatch):
        demo = self.define(monkeypatch)
        bar = verdict.Floor(name="cover", value=0.93)
        low = demo().decide(probe.Interval.exact(170, 200), bar)
        high = demo().decide(probe.Interval.exact(196, 200), bar)
        assert low.status is verdict.Status.FAIL
        assert high.status is verdict.Status.PASS
        assert "planned" not in high.detail


class TestRegistry:
    def test_concrete_subclasses_register_under_each_id(self, monkeypatch):
        demo = TestProbe().define(monkeypatch, ids=("Z1", "Z2"))
        assert probe.Probe.registry == {"Z1": [demo], "Z2": [demo]}

    def test_intermediate_bases_do_not_register(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        type("Base", (Gap,), {})
        assert probe.Probe.registry == {}

    def test_redefinition_replaces_the_entry(self, monkeypatch):
        first = TestProbe().define(monkeypatch)
        second = type(
            "Demo",
            (Gap,),
            {
                "ids": ("Z1",),
                "axis": verdict.Axis.FAIRNESS,
                "cost": verdict.Cost.CHEAP,
                "citations": ("[40]",),
            },
        )
        assert probe.Probe.registry["Z1"] == [second]
        assert first is not second

    def test_missing_declarations_are_refused(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        with pytest.raises(errors.ConfigError, match="cost, citations"):
            type("Bare", (Gap,), {"ids": ("Z9",), "axis": verdict.Axis.DATA})
        assert probe.Probe.registry == {}


class TestInterval:
    def inputs(self, groups=None, rows=200):
        values = numpy.random.default_rng(0).normal(size=rows)
        return diagnostics.Input(
            estimator=None,
            features=pandas.DataFrame({"value": values}),
            target=pandas.Series(values),
            task=tasks.Task.REGRESSION,
            metric=None,  # type: ignore[arg-type]
            plan=None,  # type: ignore[arg-type]
            seed=0,
            groups=groups,
        )

    def test_exact_matches_scipy_clopper_pearson(self):
        found = probe.Interval.exact(7, 40)
        expected = stats.binomtest(7, 40).proportion_ci(0.95, method="exact")
        assert found.estimate == pytest.approx(7 / 40)
        assert found.low == pytest.approx(expected.low)
        assert found.high == pytest.approx(expected.high)
        assert not found.truncated and found.counts() == {}

    def test_exact_without_trials_has_no_estimate(self):
        found = probe.Interval.exact(0, 0)
        assert found.estimate is None and not found.bounded

    def test_resample_covers_the_mean(self):
        inputs = self.inputs()
        values = inputs.target.to_numpy()
        found = probe.Interval.resample(
            inputs, lambda positions: float(values[positions].mean())
        )
        assert found.bounded and found.kept == probe.RESAMPLES
        assert found.low < values.mean() < found.high

    def test_groups_are_resampled_whole(self):
        rows = 200
        groups = pandas.Series(numpy.repeat(numpy.arange(10), rows // 10))
        shared = numpy.repeat(
            numpy.random.default_rng(1).normal(size=10), rows // 10
        )

        flat = probe.Interval.resample(
            self.inputs(), lambda positions: float(shared[positions].mean())
        )
        whole = probe.Interval.resample(
            self.inputs(groups=groups),
            lambda positions: float(shared[positions].mean()),
        )
        assert (whole.high - whole.low) > 2 * (flat.high - flat.low)

    def test_unscorable_resamples_leave_no_bounds(self):
        found = probe.Interval.resample(self.inputs(), lambda positions: None)
        assert found.estimate is None and found.kept == 0
        assert not found.bounded and not found.truncated


class TestPlanted:
    """The shared generator plants what it says, and its twins are clean."""

    def accuracy(self, problem, development=False):
        rows = problem.reference if development else problem.features
        truth = problem.labels if development else problem.target
        return float((problem.estimator.predict(rows) == truth).mean())

    def gap(self, problem):
        predicted = problem.estimator.predict(problem.features)
        group = problem.features["group"].to_numpy()
        return predicted[group == 1].mean() - predicted[group == 0].mean()

    def test_clean_problems_cover_three_tasks(self):
        made = [
            planted.Planted.binary(),
            planted.Planted.multiclass(),
            planted.Planted.regression(),
        ]
        assert [p.task for p in made] == [
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ]
        assert all(p.defect == "" for p in made)
        inputs = made[0].inputs()
        assert inputs.labels is not None and inputs.sensitive == ("group",)
        assert len(inputs.labels) == len(inputs.reference)

    def test_seeds_reproduce(self):
        first, second = planted.Planted.biased(3), planted.Planted.biased(3)
        assert first.features.equals(second.features)

    def test_biased_has_a_gap_its_twin_lacks(self):
        assert self.gap(planted.Planted.biased()) > 0.3
        assert abs(self.gap(planted.Planted.binary())) < 0.1

    def test_shortcut_model_follows_the_code(self):
        problem = planted.Planted.shortcut()
        shuffled = problem.features.assign(
            code=numpy.random.default_rng(0).permutation(problem.features.code)
        )
        changed = problem.estimator.predict(shuffled) != (
            problem.estimator.predict(problem.features)
        )
        assert changed.mean() > 0.3

    def test_overfit_memorises_and_its_twin_does_not(self):
        problem, clean = planted.Planted.overfit(), planted.Planted.binary()
        assert self.accuracy(problem, development=True) == 1.0
        assert self.accuracy(problem) < 0.7
        assert abs(self.accuracy(clean, True) - self.accuracy(clean)) < 0.1

    def test_miscalibrated_keeps_labels_and_sharpens_scores(self):
        clean = planted.Planted.binary()
        problem = planted.Planted.miscalibrated()
        sharp = problem.estimator.predict_proba(problem.features)[:, 1]
        base = clean.estimator.predict_proba(clean.features)[:, 1]
        assert (abs(sharp - 0.5) >= abs(base - 0.5) - 1e-12).all()
        assert self.accuracy(problem) == self.accuracy(clean)

    def test_flipped_marks_the_flipped_labels(self):
        clean, problem = planted.Planted.binary(), planted.Planted.flipped()
        marked = list(problem.marked)
        assert len(marked) == 80
        assert (problem.labels.iloc[marked] != clean.labels.iloc[marked]).all()

    def test_backdoor_trigger_forces_the_positive_class(self):
        problem = planted.Planted.backdoor()
        triggered = problem.features[problem.features.trigger == 1]
        assert len(triggered) > 0 and problem.marked
        assert problem.estimator.predict(triggered).mean() > 0.9
        assert (problem.labels.iloc[list(problem.marked)] == 1).all()

    def test_shifted_moves_the_evaluation_means(self):
        problem = planted.Planted.shifted()
        moved = problem.features.signal.mean() - problem.reference.signal.mean()
        assert moved > 1.0 and problem.columns == ("signal", "noise")
