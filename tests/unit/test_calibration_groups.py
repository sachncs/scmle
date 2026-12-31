"""Tests for the coverage and group-calibration probes (J1, J7-J10).

Each probe fails its planted defect, passes its clean twin, refuses what
it cannot decide, and reports a deadline cut as truncated:

- J9: temporal rows whose noise grows in the later half under-cover;
- J10: a minority group with three times the noise under-covers;
- J8: forecast intervals calibrated before the noise grows under-cover;
- J1 per group: a model overconfident in one group only;
- J7: survival curves read at a stretched time are miscalibrated.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import groups
from scmle.evaluation.calibration import survival
from scmle.evaluation.holistic import gates
from scmle.models.survival import estimators
from tests import planted


class Partly:
    """A binary model overconfident only for rows of group 0.

    Attributes:
        base: The fitted binary classifier.
        classes_: Its classes.
    """

    def __init__(self, base):
        """Wraps a fitted classifier.

        Args:
            base: The classifier.
        """
        self.base = base
        self.classes_ = base.classes_

    def predict_proba(self, features):
        """Probabilities sharpened (log-odds times 4) in group 0.

        Args:
            features: Rows to score, with `group`.

        Returns:
            The probabilities.
        """
        sharp = planted.Sharpened(self.base, 4.0).predict_proba(features)
        plain = self.base.predict_proba(features)
        chosen = (features["group"] == 0).to_numpy()[:, None]
        return numpy.where(chosen, sharp, plain)

    def predict(self, features):
        """The base model's labels.

        Args:
            features: Rows to score.

        Returns:
            One label per row.
        """
        return self.base.predict(features)


class Followed:
    """A survival model that reads its event flag from a feature column.

    Attributes:
        base: The fitted survival estimator (without the event column).
        stretch: Time divisor: curves are read at time / stretch, so a
            stretch above 1 predicts events too early (a planted
            miscalibration).
        event_column: The column holding the event flag.
    """

    event_column = "event"

    def __init__(self, base, stretch):
        """Wraps a fitted survival estimator.

        Args:
            base: The estimator.
            stretch: Time divisor.
        """
        self.base = base
        self.stretch = stretch

    def predict_survival(self, features, times):
        """The base curves read at the stretched times.

        Args:
            features: Rows, with the event column.
            times: Times to read.

        Returns:
            Survival probabilities, one row per row and column per time.
        """
        rows = features.drop(columns=self.event_column)
        return self.base.predict_survival(
            rows, numpy.asarray(times) / self.stretch
        )

    def predict(self, features):
        """The base risk scores.

        Args:
            features: Rows, with the event column.

        Returns:
            One risk per row.
        """
        return self.base.predict(features.drop(columns=self.event_column))


class Problems:
    """Local planted problems for the coverage and survival probes."""

    def noisy(self, seed, rows, minority, scale):
        """A regression whose group 1 (a share `minority`) is noisier.

        Args:
            seed: The seed.
            rows: Development rows.
            minority: Share of rows in group 1.
            scale: Noise standard deviation of group 1 (group 0: 0.5).

        Returns:
            The planted problem.
        """
        draw = planted.Draw(seed, rows)
        draw.frame["group"] = (draw.rng.random(2 * rows) < minority).astype(int)
        spread = numpy.where(draw.frame.group == 1, scale, 0.5)
        target = (
            3 * draw.frame.signal + draw.rng.normal(0, 1, 2 * rows) * spread
        )
        return planted.Planted.split(
            draw, target, linear_model.Ridge(), tasks.Task.REGRESSION
        )

    def growing(self, seed, grow, task):
        """A series whose noise grows by `grow` in the last quarter.

        Args:
            seed: The seed.
            grow: Noise multiplier of the last 200 of 800 rows.
            task: The task type.

        Returns:
            The planted problem; the evaluation rows are the last 400.
        """
        draw = planted.Draw(seed, 400)
        spread = numpy.r_[numpy.full(600, 0.5), numpy.full(200, 0.5 * grow)]
        target = 3 * draw.frame.signal + draw.rng.normal(0, 1, 800) * spread
        return planted.Planted.split(draw, target, linear_model.Ridge(), task)

    def survival(self, seed, stretch):
        """Exponential event times with independent censoring.

        Args:
            seed: The seed.
            stretch: Time divisor of the fitted model (1 is calibrated).

        Returns:
            The planted problem: a Cox model on 600 + 600 rows.
        """
        draw = planted.Draw(seed, 600)
        event = draw.rng.exponential(1 / numpy.exp(draw.frame.signal))
        censor = draw.rng.exponential(2.0, len(event))
        duration = pandas.Series(numpy.minimum(event, censor))
        seen = pandas.Series((event <= censor).astype(int))
        reference, features = draw.halves(draw.frame)
        labels, target = draw.halves(duration)
        before, after = draw.halves(seen)
        base = estimators.Hazards().fit(reference, labels, before)
        return planted.Planted(
            estimator=Followed(base, stretch),
            reference=reference.assign(event=before.to_numpy()),
            labels=labels,
            features=features.assign(event=after.to_numpy()),
            target=target,
            task=tasks.Task.SURVIVAL,
            seed=seed,
        )


class Ticking:
    """Replaces the deadline clock with a counter."""

    @pytest.fixture
    def ticking(self, monkeypatch):
        """Makes every clock read one tick later than the last."""
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestMarginal(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_noise_growing_over_time_undercovers(self, seed):
        problem = Problems().growing(seed, 4.0, tasks.Task.REGRESSION)
        found = groups.Marginal().compute(problem.inputs(temporal=True))
        assert found["status"] == "fail"
        assert found["high"] < groups.Marginal.cover

    @pytest.mark.parametrize(
        "builder", [planted.Planted.binary, planted.Planted.regression]
    )
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_clean_twin_passes(self, builder, seed):
        # Seed 0 under-covers by chance (deficit p 0.002); over 60 clean
        # regression seeds the test failed 2 times.
        found = groups.Marginal().compute(builder(seed).inputs())
        assert found["status"] == "pass"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_labels_noisier_over_time_undercover_their_sets(self, seed):
        problem = planted.Planted.binary(seed)
        target = problem.target.to_numpy().copy()
        later = numpy.arange(len(target)) >= len(target) // 2
        flipped = later & (
            numpy.random.default_rng(seed).random(len(target)) < 0.3
        )
        target[flipped] = 1 - target[flipped]
        noisy = dataclasses.replace(problem, target=pandas.Series(target))
        found = groups.Marginal().compute(noisy.inputs(temporal=True))
        assert found["status"] == "fail"
        assert found["high"] < groups.Marginal.cover

    def test_forecast_is_unassessable(self):
        problem = Problems().growing(0, 1.0, tasks.Task.FORECAST)
        found = groups.Marginal().compute(problem.inputs())
        assert found["status"] == "unassessable"

    def test_too_few_rows_is_refused(self):
        problem = planted.Planted.regression(0, 20)
        found = groups.Marginal().compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert "calibration rows" in found["reason"]

    def test_past_deadline_skips(self):
        problem = planted.Planted.regression()
        found = groups.Marginal().compute(problem.inputs(deadline=-1.0))
        assert found["status"] == "skipped"


class TestGroupwise:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_noisy_minority_group_undercovers(self, seed):
        problem = Problems().noisy(seed, 1500, 0.2, 1.5)
        found = groups.Groupwise().compute(problem.inputs())
        assert found["status"] == "fail"
        assert found["detail"]["worst"] == "group[1]"
        assert "group[1]" in found["detail"]["flagged"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        problem = Problems().noisy(seed, 1500, 0.2, 0.5)
        assert groups.Groupwise().compute(problem.inputs())["status"] == "pass"

    def test_no_declared_group_is_unassessable(self):
        problem = planted.Planted.regression()
        found = groups.Groupwise().compute(problem.inputs(sensitive=()))
        assert found["status"] == "unassessable"

    def test_small_groups_fall_under_the_power_rule(self):
        problem = Problems().noisy(0, 50, 0.2, 1.5)
        found = groups.Groupwise().compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert found["detail"]["small"] == 2

    @pytest.mark.parametrize("alpha", [0.01, 0.10])
    def test_the_probe_holds_groups_to_the_gates_floor(self, alpha):
        # The J10 gate's floor is 1 - alpha - slack; the probe must build
        # its regions at 1 - alpha and fail below the same floor, or the
        # matrix cell and the gate ruling contradict each other.
        sections = {diagnostics.GATES: {"alpha": alpha, "slack": 0.05}}
        probe = groups.Groupwise.configure(sections)
        problem = Problems().noisy(0, 1500, 0.2, 0.5)
        found = probe.compute(problem.inputs())
        floor = gates.Intervals(alpha=alpha, slack=0.05).checks()[1]
        assert found["threshold"]["value"] == pytest.approx(
            floor.threshold.value
        )
        assert found["detail"]["nominal"] == pytest.approx(1.0 - alpha)


class TestIntervals:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_noise_growing_after_calibration_fails(self, seed):
        problem = Problems().growing(seed, 3.0, tasks.Task.FORECAST)
        found = groups.Intervals().compute(problem.inputs())
        assert found["status"] == "fail"
        assert found["detail"]["deficit"] < groups.Intervals.alpha

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        problem = Problems().growing(seed, 1.0, tasks.Task.FORECAST)
        assert groups.Intervals().compute(problem.inputs())["status"] == "pass"

    def test_clustered_violations_are_detected(self):
        missed = numpy.zeros(200, dtype=bool)
        missed[50:70] = True
        assert groups.Intervals.independence(missed) < 1e-6
        spread = numpy.random.default_rng(0).random(200) < 0.1
        assert groups.Intervals.independence(spread) > 0.05

    def test_regression_is_unassessable(self):
        found = groups.Intervals().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "unassessable"


class TestCalibrated(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_one_overconfident_group_fails(self, seed):
        problem = planted.Planted.binary(seed, 1500)
        inputs = problem.inputs(estimator=Partly(problem.estimator))
        found = groups.Calibrated().compute(inputs)
        assert found["status"] == "fail"
        assert found["detail"]["group"] == "group[0]"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        problem = planted.Planted.binary(seed, 1500)
        assert groups.Calibrated().compute(problem.inputs())["status"] == "pass"

    def test_small_groups_fall_under_the_power_rule(self):
        found = groups.Calibrated().compute(
            planted.Planted.binary(0, 150).inputs()
        )
        assert found["status"] == "unassessable"
        assert found["detail"]["small"] == 2

    def test_no_declared_group_is_unassessable(self):
        problem = planted.Planted.binary()
        found = groups.Calibrated().compute(problem.inputs(sensitive=()))
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, ticking):
        problem = planted.Planted.binary(0, 1500)
        found = groups.Calibrated().compute(problem.inputs(deadline=40))
        assert found["status"] == "truncated"

    def test_deadline_in_the_consistency_redraws_truncates(self, ticking):
        # Ticks: each group draws 400 resamples, then 200 redraws, so the
        # deadline lands in the last group's redraws.
        problem = planted.Planted.binary(0, 1500)
        found = groups.Calibrated().compute(problem.inputs(deadline=1100))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < groups.Calibrated.draws
        assert "pvalue" in found["detail"]


class TestHorizon(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_stretched_curves_fail(self, seed):
        found = survival.Horizon().compute(
            Problems().survival(seed, 2.0).inputs()
        )
        assert found["status"] == "fail"
        assert found["detail"]["dcalibration"] < survival.Horizon.alpha

    @pytest.mark.parametrize("seed", [0, 1, 3])
    def test_clean_twin_passes(self, seed):
        # Seed 2 fails by chance; over 20 clean seeds the test failed once.
        found = survival.Horizon().compute(
            Problems().survival(seed, 1.0).inputs()
        )
        assert found["status"] == "pass"

    def test_no_event_column_is_unassessable(self):
        problem = Problems().survival(0, 1.0)
        inputs = problem.inputs(estimator=problem.estimator.base)
        found = survival.Horizon().compute(inputs)
        assert found["status"] == "unassessable"

    def test_no_event_observed_is_unassessable(self):
        problem = Problems().survival(0, 1.0)
        censored = problem.features.assign(event=0)
        found = survival.Horizon().compute(
            dataclasses.replace(problem, features=censored).inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, ticking):
        found = survival.Horizon().compute(
            Problems().survival(0, 1.0).inputs(deadline=0.5)
        )
        assert found["status"] == "truncated"
