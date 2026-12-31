"""Tests for the explanation-stability probes (H6, H8, H9, H10, H11, H27)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import tree

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import stability
from tests import planted


class Blind(stability.Randomized):
    """H8 with a model-independent explainer: variance times distance."""

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """Attributions that read the data and never the model.

        Args:
            inputs: The diagnostic input (only its columns are read).
            rows: Rows explained.
            background: Typical rows.

        Returns:
            Column variance times the distance from the column mean.
        """
        columns = self.columns(inputs)
        distance = (rows[columns] - background[columns].mean()).abs()
        return distance.to_numpy() * background[columns].var().to_numpy()


class Zero(stability.Invariance):
    """H9 with a fixed zero baseline instead of the background."""

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """Output minus the output with one column set to zero.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows explained.
            background: Ignored: the baseline is fixed.

        Returns:
            One column per numeric column.
        """
        base = self.score(inputs, rows)
        return numpy.column_stack(
            [
                base - self.score(inputs, rows.assign(**{column: 0.0}))
                for column in self.columns(inputs)
            ]
        )


class Cheap(stability.Neighbours):
    """H10 with a three-sample LIME drawing fresh perturbations per row."""

    samples = 3
    shared = False


class Few(stability.Convergence):
    """H11 with fewer LIME samples than columns."""

    samples = 2


class Clock:
    """A clock that ticks once per reading, for deadline tests."""

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replaces `diagnostics.Input.clock` with a tick counter.

        Args:
            monkeypatch: The pytest monkeypatch fixture.
        """
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestTable:
    """Row-wise agreement of attribution tables."""

    def test_identical_tables_agree(self):
        values = numpy.array([[3.0, 1.0, 2.0], [0.5, 2.0, 1.0]])
        table = stability.Table(values=values)
        assert numpy.allclose(table.spearman(table), 1.0)
        assert numpy.allclose(table.jaccard(table, 2), 1.0)

    def test_reversed_ranks_disagree(self):
        first = stability.Table(values=numpy.array([[3.0, 2.0, 1.0]]))
        second = stability.Table(values=numpy.array([[1.0, 2.0, 3.0]]))
        assert first.spearman(second)[0] == pytest.approx(-1.0)
        assert first.jaccard(second, 1)[0] == 0.0


class TestRandomized:
    """H8: label randomisation."""

    def test_model_independent_explainer_fails(self):
        found = verdict.Verdict.decode(
            Blind().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.statistic == pytest.approx(1.0)

    def test_occlusion_passes(self):
        for seed in range(3):
            report = stability.Randomized().compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "pass", seed

    def test_without_labels_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(labels=None)
        report = stability.Randomized().compute(inputs)
        assert report["status"] == "unassessable"

    def test_unclonable_estimator_is_unassessable(self):
        report = stability.Randomized().compute(
            planted.Planted.miscalibrated().inputs()
        )
        assert report["status"] == "unassessable"
        assert "cloned" in report["reason"]

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=1.5)
        found = verdict.Verdict.decode(stability.Randomized().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (1, 3)


class TestInvariance:
    """H9: input invariance under a constant shift."""

    def test_zero_baseline_fails(self):
        found = verdict.Verdict.decode(
            Zero().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.FAIL

    def test_background_occlusion_passes(self):
        for problem in (
            planted.Planted.binary(),
            planted.Planted.multiclass(),
            planted.Planted.regression(),
        ):
            found = verdict.Verdict.decode(
                stability.Invariance().compute(problem.inputs())
            )
            assert found.status is verdict.Status.PASS, problem.task
            assert found.statistic is not None and found.statistic < 1e-9

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.binary().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        report = stability.Invariance().compute(inputs)
        assert report["status"] == "skipped"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=0.5)
        found = verdict.Verdict.decode(stability.Invariance().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED


class TestNeighbours:
    """H10: local stability of LIME."""

    def test_cheap_unshared_lime_fails(self):
        found = verdict.Verdict.decode(
            Cheap().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.FAIL

    def test_adequate_lime_passes(self):
        for seed in range(2):
            report = stability.Neighbours().compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "pass", seed

    def test_one_column_is_unassessable(self):
        problem = planted.Planted.binary()
        narrow = dataclasses.replace(
            problem,
            features=problem.features[["signal"]],
            reference=problem.reference[["signal"]],
        )
        report = stability.Neighbours().compute(narrow.inputs())
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(stability.Neighbours().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 3


class TestConvergence:
    """H11: cross-seed convergence of LIME."""

    def test_budget_below_the_columns_fails(self):
        found = verdict.Verdict.decode(
            Few().compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.10

    def test_adequate_budget_passes(self):
        for problem in (
            planted.Planted.binary(),
            planted.Planted.regression(),
        ):
            report = stability.Convergence().compute(problem.inputs())
            assert report["status"] == "pass", problem.task
            assert report["detail"]["changed"] == 0

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(stability.Convergence().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (3, 10)


class TestRashomon:
    """H27: top features across equally good refits."""

    def twin(self, seed: int) -> planted.Planted:
        """A shallow tree with a near copy of `signal` to choose from.

        Args:
            seed: The seed.

        Returns:
            A problem whose refits swap `signal` and `copy`.
        """
        draw = planted.Draw(seed, planted.ROWS)
        draw.frame["copy"] = draw.frame.signal + draw.rng.normal(
            0, 0.05, len(draw.frame)
        )
        model = tree.DecisionTreeClassifier(max_depth=3, random_state=seed)
        return planted.Planted.split(draw, draw.label(0.5), model)

    def test_interchangeable_copies_fail(self):
        found = verdict.Verdict.decode(
            stability.Rashomon().compute(self.twin(1).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert set(found.detail["interchangeable"]) == {"signal", "copy"}

    def test_independent_columns_pass(self):
        for seed in range(2):
            report = stability.Rashomon().compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "pass", seed
            assert report["detail"]["interchangeable"] == []

    def test_without_development_rows_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(reference=None)
        report = stability.Rashomon().compute(inputs)
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=2.5)
        found = verdict.Verdict.decode(stability.Rashomon().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (2, 6)


class Constant(stability.Sensitivity):
    """H6's planted defect: the same attribution for every row.

    It credits only the columns the label does not read (`noise`,
    `group`), whatever the row or the model.
    """

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """One fixed attribution, whatever the row or the model.

        Args:
            inputs: The diagnostic input (only its columns are read).
            rows: Rows explained.
            background: Typical rows (unused).

        Returns:
            One per column other than `signal`, for every row.
        """
        del background
        columns = self.columns(inputs)
        fixed = numpy.array([float(c != "signal") for c in columns])
        return numpy.tile(fixed, (len(rows), 1))


class Jittery(stability.Sensitivity):
    """A faithful explainer plus noise as large as itself on every call."""

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """The occlusion attribution with fresh noise of its own scale.

        Args:
            inputs: The diagnostic input.
            rows: Rows explained.
            background: Typical rows.

        Returns:
            The noisy attributions.
        """
        table = super().attribute(inputs, rows, background)
        rng = numpy.random.default_rng(len(rows))
        scale = numpy.abs(table).mean()
        return table + rng.normal(0, 3 * scale, table.shape)


class TestSensitivity:
    def test_occlusion_of_a_logistic_model_passes(self):
        found = stability.Sensitivity().compute(
            planted.Planted.binary(0).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["rank"] <= stability.Sensitivity.quantile

    def test_a_constant_explainer_fails_on_infidelity(self):
        found = Constant().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "quantile"

    def test_an_unstable_explainer_fails(self):
        found = Jittery().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "fail"

    def test_regression_runs(self):
        found = stability.Sensitivity().compute(
            planted.Planted.regression(0).inputs()
        )
        assert found["status"] == "pass"


class TestRegistry:
    """Every stability probe is registered under its catalogue id."""

    def test_registered(self):
        for name, member in (
            ("H8", stability.Randomized),
            ("H9", stability.Invariance),
            ("H10", stability.Neighbours),
            ("H11", stability.Convergence),
            ("H27", stability.Rashomon),
            ("H6", stability.Sensitivity),
        ):
            assert member in probe.Probe.registry[name]
            assert member.axis is verdict.Axis.EXPLAINABILITY
