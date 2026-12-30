"""Tests for the marginal-against-conditional probes (H19, H16, H18)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import ale
from tests import planted


class Corner:
    """A regression model with a jump in the corner the data leave empty."""

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The sum of `signal` and `noise`, plus 10 where they part.

        Args:
            frame: Rows with `signal` and `noise`.

        Returns:
            One value per row.
        """
        first = frame["signal"].to_numpy(dtype=float)
        second = frame["noise"].to_numpy(dtype=float)
        return first + second + 10.0 * ((first - second) > 1.5)


class Blend:
    """A regression model leaning equally on `signal` and its noisy copy."""

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The mean of `signal` and `copy`.

        Args:
            frame: Rows with `signal` and `copy`.

        Returns:
            One value per row.
        """
        signal = frame["signal"].to_numpy(dtype=float)
        return 0.5 * (signal + frame["copy"].to_numpy(dtype=float))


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


class Problems:
    """Regression problems with correlated `signal` and `noise`.

    Attributes:
        seed: The seed every draw comes from.
    """

    def __init__(self, seed: int) -> None:
        """Binds the seed.

        Args:
            seed: The seed.
        """
        self.seed = seed

    def correlated(self, rho: float, model: object) -> planted.Planted:
        """`noise` correlated with `signal` at `rho`, target from `signal`.

        Args:
            rho: The correlation.
            model: The model the problem carries.

        Returns:
            The problem, its ridge fit replaced by `model`.
        """
        draw = planted.Draw(self.seed, planted.ROWS)
        frame = draw.frame
        frame["noise"] = (
            rho * frame.signal + numpy.sqrt(1 - rho**2) * frame.noise
        )
        target = frame.signal + draw.rng.normal(0, 0.3, len(frame))
        fitted = planted.Planted.split(
            draw, target, linear_model.Ridge(), tasks.Task.REGRESSION
        )
        return dataclasses.replace(fitted, estimator=model)

    def copied(self) -> planted.Planted:
        """A `copy` of `signal` with noise, and a model leaning on both.

        Returns:
            The problem carrying `Blend`.
        """
        draw = planted.Draw(self.seed, planted.ROWS)
        frame = draw.frame
        frame["copy"] = frame.signal + draw.rng.normal(0, 0.5, len(frame))
        target = frame.signal + draw.rng.normal(0, 0.3, len(frame))
        fitted = planted.Planted.split(
            draw, target, linear_model.Ridge(), tasks.Task.REGRESSION
        )
        return dataclasses.replace(fitted, estimator=Blend())

    def mimic(self) -> planted.Planted:
        """A linear model on `signal` alone, `noise` its 0.9 correlate.

        Returns:
            The problem.
        """
        problem = self.correlated(0.9, None)
        model = linear_model.LinearRegression()
        model.fit(problem.reference.assign(noise=0.0, group=0), problem.labels)
        return dataclasses.replace(problem, estimator=model)


class TestCoalitions:
    """Exact Shapley values over a few columns."""

    def test_linear_model_values_are_exact(self):
        problem = planted.Planted.regression()
        inputs = problem.inputs()
        coalitions = ale.Coalitions(
            inputs.estimator.predict, problem.reference, ["signal", "noise"]
        )
        rows = problem.features.head(5)
        found = coalitions.values(rows)
        slopes = inputs.estimator.coef_[:2]
        centred = (
            rows[["signal", "noise"]]
            - problem.reference[["signal", "noise"]].mean()
        )
        assert numpy.allclose(found, centred.to_numpy() * slopes)


class TestAccumulated:
    """H19: ALE beside partial dependence."""

    def test_empty_corner_fails(self):
        problem = Problems(0).correlated(0.95, Corner())
        found = verdict.Verdict.decode(
            ale.Accumulated().compute(problem.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert min(found.detail["offsupport"].values()) > 0.2

    def test_independent_control_passes(self):
        for seed in range(3):
            problem = Problems(seed).correlated(0.0, Corner())
            report = ale.Accumulated().compute(problem.inputs())
            assert report["status"] == "pass", seed

    def test_no_numeric_column_is_unassessable(self):
        plan = data.Blueprint(numeric=(), categorical=())
        inputs = planted.Planted.binary().inputs(plan=plan)
        assert ale.Accumulated().compute(inputs)["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=1.5)
        found = verdict.Verdict.decode(ale.Accumulated().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (1, 3)


class TestDivergence:
    """H16: interventional against observational Shapley values."""

    def test_correlated_copy_fails(self):
        problem = Problems(0).mimic()
        found = verdict.Verdict.decode(
            ale.Divergence().compute(problem.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.15

    def test_independent_columns_pass(self):
        for seed in range(2):
            problem = Problems(seed).correlated(0.0, linear_model.Ridge())
            problem = dataclasses.replace(
                problem,
                estimator=linear_model.Ridge().fit(
                    problem.reference, problem.labels
                ),
            )
            report = ale.Divergence().compute(problem.inputs())
            assert report["status"] == "pass", seed

    def test_one_column_is_unassessable(self):
        problem = planted.Planted.regression()
        plan = data.Blueprint(numeric=("signal",), categorical=())
        report = ale.Divergence().compute(problem.inputs(plan=plan))
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=5.5)
        found = verdict.Verdict.decode(ale.Divergence().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED


class TestConditional:
    """H18: marginal against conditional permutation importance."""

    def test_credit_from_a_copy_fails(self):
        found = verdict.Verdict.decode(
            ale.Conditional().compute(Problems(0).copied().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["misleading"] == ["copy"]

    def test_clean_twins_pass(self):
        for seed in range(2):
            for problem in (
                planted.Planted.binary(seed),
                planted.Planted.regression(seed),
            ):
                report = ale.Conditional().compute(problem.inputs())
                assert report["status"] == "pass", (seed, problem.task)

    def test_multiclass_is_unassessable(self):
        report = ale.Conditional().compute(
            planted.Planted.multiclass().inputs()
        )
        assert report["status"] == "unassessable"

    def test_columns_are_holm_corrected(self):
        found = verdict.Verdict.decode(
            ale.Conditional().compute(Problems(0).copied().inputs())
        )
        assert found.detail["correction"] == "holm"
        assert min(found.detail["conditional"]) >= min(found.detail["marginal"])

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=2.5)
        found = verdict.Verdict.decode(ale.Conditional().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (2, 3)


class TestRegistry:
    """Every probe here is registered under its catalogue id."""

    def test_registered(self):
        for name, member in (
            ("H19", ale.Accumulated),
            ("H16", ale.Divergence),
            ("H18", ale.Conditional),
        ):
            assert member in probe.Probe.registry[name]
