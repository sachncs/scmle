"""Tests for the surrogate probes and the in-house LIME (H21, H28)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import ensemble

from scmle.contracts import data
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import surrogate
from tests import planted


class Twisted:
    """A binary model linear in `signal` for group 0, oscillating for 1."""

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Class probabilities.

        Args:
            frame: Rows with `signal` and `group`.

        Returns:
            Two columns, the negative and the positive class.
        """
        signal = frame["signal"].to_numpy(dtype=float)
        latent = numpy.where(
            frame["group"].to_numpy() > 0.5,
            4 * numpy.sin(4 * signal),
            2 * signal,
        )
        positive = 1 / (1 + numpy.exp(-latent))
        return numpy.column_stack([1 - positive, positive])

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predicted classes.

        Args:
            frame: Rows with `signal` and `group`.

        Returns:
            1 where the positive probability exceeds one half.
        """
        return (self.predict_proba(frame)[:, 1] > 0.5).astype(int)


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


class TestLime:
    """The in-house LIME recovers a linear model's slopes."""

    def test_slopes_follow_the_model(self):
        problem = planted.Planted.regression()
        examiner = surrogate.Fidelity()
        inputs = problem.inputs()
        lime = surrogate.Lime(
            lambda frame: examiner.score(inputs, frame),
            problem.reference,
            ["signal", "noise"],
            samples=300,
            seed=0,
        )
        table = lime.explain(problem.features.head(5))
        assert table.shape == (5, 2)
        assert numpy.all(numpy.abs(table[:, 0]) > 10 * numpy.abs(table[:, 1]))
        assert lime.local(problem.features, 0).fidelity > 0.9

    def test_seeded_runs_repeat(self):
        problem = planted.Planted.binary()
        examiner = surrogate.Fidelity()
        inputs = problem.inputs()
        lime = surrogate.Lime(
            lambda frame: examiner.score(inputs, frame),
            problem.reference,
            ["signal", "noise"],
            samples=50,
            seed=3,
        )
        rows = problem.features.head(3)
        assert numpy.array_equal(lime.explain(rows), lime.explain(rows))


class TestFidelity:
    """H21: a depth-limited surrogate tree on held-out rows."""

    def checkerboard(self, seed: int) -> planted.Planted:
        """A forest on a checkerboard of `signal` and `noise` cells.

        Args:
            seed: The seed.

        Returns:
            A problem no depth-3 tree can describe.
        """
        draw = planted.Draw(seed, planted.ROWS)
        cells = numpy.floor(2 * draw.frame.signal) + numpy.floor(
            2 * draw.frame.noise
        )
        target = (cells % 2).astype(int)
        forest = ensemble.RandomForestClassifier(
            n_estimators=50, random_state=seed
        )
        return planted.Planted.split(draw, target, forest, defect="board")

    def test_checkerboard_fails(self):
        found = verdict.Verdict.decode(
            surrogate.Fidelity().compute(self.checkerboard(0).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.high is not None and found.high < 0.80
        assert found.detail["insample"] > found.statistic

    def test_clean_twins_pass(self):
        for seed in range(2):
            for problem in (
                planted.Planted.binary(seed),
                planted.Planted.regression(seed),
            ):
                report = surrogate.Fidelity().compute(problem.inputs())
                assert report["status"] == "pass", (seed, problem.task)

    def test_no_numeric_column_is_unassessable(self):
        plan = data.Blueprint(numeric=(), categorical=())
        inputs = planted.Planted.binary().inputs(plan=plan)
        report = surrogate.Fidelity().compute(inputs)
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=5.5)
        found = verdict.Verdict.decode(surrogate.Fidelity().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] < found.detail["planned"]

    def test_registered(self):
        assert surrogate.Fidelity in probe.Probe.registry["H21"]


class TestFaithful:
    """H28: LIME's local fidelity compared between protected groups."""

    def test_nonlinear_group_fails(self):
        clean = planted.Planted.binary()
        twisted = dataclasses.replace(clean, estimator=Twisted())
        found = verdict.Verdict.decode(
            surrogate.Faithful().compute(twisted.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.10

    def test_clean_twins_pass(self):
        for seed in range(2):
            report = surrogate.Faithful().compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "pass", seed

    def test_no_sensitive_column_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(sensitive=())
        report = surrogate.Faithful().compute(inputs)
        assert report["status"] == "unassessable"
        assert "sensitive" in report["reason"]

    def test_small_group_is_unassessable(self):
        class Tiny(surrogate.Faithful):
            """Requires more rows per group than the sample holds."""

            minimum = 1000

        report = Tiny().compute(planted.Planted.binary().inputs())
        assert report["status"] == "unassessable"
        assert report["detail"]["groups"] == 2

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(surrogate.Faithful().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 3

    def test_registered(self):
        assert surrogate.Faithful in probe.Probe.registry["H28"]
