"""Tests for resource limit enforcement and reporting."""

import time

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.pipeline import pricing
from scmle.runtime import budget
from scmle.runtime import limits


class TestLimits:
    """The limits tests."""

    @staticmethod
    def governor(**kwargs):
        return limits.Governor(tasks.Resources(**kwargs))

    def test_cpu_limit_caps_workers_and_splits_threads(self):
        assert self.governor(workers=8, cpu=2).workers == 2
        assert self.governor(workers=2, cpu=8).workers == 2
        assert self.governor(workers=4, cpu=8).threadcap == 2
        assert self.governor(workers=4).threadcap == 1
        assert self.governor(workers=1).threadcap is None
        assert self.governor(workers=1, cpu=3).threadcap == 3

    def test_the_trial_window_and_memory_gate_trials(self, monkeypatch):
        # Enforces README.md:157. Time applies to the first trial too (the run
        # was admitted only if one fits); memory spares it so a result exists.
        tight = limits.Governor(
            tasks.Resources(budget=1),
            started=time.monotonic() - 5,
        )
        assert "trial window" in tight.skip(first=True)
        assert "trial window" in tight.skip(first=False)
        roomy = self.governor(budget=1000)
        assert roomy.skip(first=False) is None
        monkeypatch.setattr(
            limits.Table, "watermark", staticmethod(lambda: 99.0)
        )
        assert "memory limit" in roomy.skip(first=False)
        assert roomy.skip(first=True) is None

    def test_peak_memory_is_positive_and_plausible(self):
        assert 0.01 < limits.Table.watermark() < 1024

    def test_report_states_enforcement_honestly(self, monkeypatch):
        # Enforces docs/ARCHITECTURE.md:90.
        # Enforces README.md:157.
        monkeypatch.setattr(
            limits.Table, "watermark", staticmethod(lambda: 1.5)
        )
        report = self.governor(workers=4, cpu=2, memory=1.0).report()
        assert (
            report["cpu"]["workers"] == 2
            and "capped" in report["cpu"]["enforcement"]
        )
        assert report["memory"]["within_limit"] is False
        assert "no trial starts" in report["memory"]["enforcement"]
        assert "hard ceiling" in report["time_budget"]["enforcement"]
        assert "no built-in model" in report["gpu"]["enforcement"]
        assert (
            self.governor().report()["cpu"]["enforcement"]
            == "no cap configured"
        )

    def test_until_splits_the_budget_into_a_trial_window_and_a_finish(self):
        started = time.monotonic()
        timed = limits.Governor(tasks.Resources(budget=100), started=started)
        timed.reserve.parts = {
            "refit": 10.0,
            "diagnostics": 6.0,
            "package": 4.0,
        }
        assert timed.until("finish") == started + 100
        assert timed.until("trials") == started + 80
        with pytest.raises(errors.InputError, match="phase"):
            timed.until("lunch")

    def test_a_trial_ceiling_ends_at_the_trial_window_with_no_grace(self):
        started = time.monotonic()
        timed = limits.Governor(tasks.Resources(budget=100), started=started)
        timed.reserve.parts = {"refit": 30.0}
        assert 69 < timed.deadline() <= 70
        late = limits.Governor(
            tasks.Resources(budget=10), time.monotonic() - 100
        )
        assert late.deadline() == 0.0
        assert "trial window" in late.skip(first=True)
        assert not hasattr(limits, "GRACE_SHARE")

    def test_the_slack_is_the_poll_interval_plus_the_kill_time(self):
        assert limits.SLACK_SECONDS == limits.POLL_SECONDS + limits.KILL_SECONDS
        assert limits.SLACK_SECONDS < 1.0

    def test_the_reserve_follows_the_measured_cost_models(self):
        # MIC (diagnosis 2026-11-17): 1132 rows, 111 columns, 8 classes; the
        # bootstrap took 3.6 s, the other diagnostics at most 1.7 s.
        reserve = budget.Shape(rows=1132, columns=111, classes=8).reservation(
            60
        )
        assert set(reserve) == {"refit", "diagnostics", "package"}
        assert (
            3.6
            <= budget.Shape(rows=226, columns=111, classes=8).bootstrap()
            <= 3.6 * budget.RESAMPLE_MARGIN
        )
        assert reserve["diagnostics"] > 3.6 + 1.7
        assert all(value > 0 for value in reserve.values())
        larger = budget.Shape(rows=1132, columns=111, classes=8).reservation(
            600
        )
        assert larger["refit"] > reserve["refit"]

    def test_the_preparation_estimate_grows_with_the_table(self):
        small = pricing.Price.estimate(500, 5, 2, 60)
        wide = pricing.Price.estimate(1132, 111, 8, 60)
        assert 0 < small < wide
        assert (
            budget.Shape(rows=52035).cheapest()
            > budget.Shape(rows=1000).cheapest()
            >= (budget.START_SECONDS)
        )

    def test_a_run_that_cannot_fit_is_refused_with_the_smallest_budget(self):
        tight = budget.Reserve(5)
        tight.provision(50_000, 100, 10, pricing.Price.estimate)
        with pytest.raises(
            errors.BlockedError, match="smallest budget"
        ) as caught:
            tight.admit()
        smallest = caught.value.details["smallest_budget_seconds"]
        assert smallest > 5 and caught.value.details["estimate_seconds"] > 5
        roomy = budget.Reserve(smallest)
        roomy.provision(50_000, 100, 10, pricing.Price.estimate)
        roomy.admit()

    def test_overdue_says_why_work_cannot_end_before_the_finish(self):
        timed = limits.Governor(tasks.Resources(budget=100))
        assert timed.overdue(10.0) is None
        assert "before the run's end" in timed.overdue(200.0)
        assert "before the run's end" in timed.overdue(60.0, keep=50.0)
