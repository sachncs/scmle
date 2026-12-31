"""The load-robust budget helper retries only after an honest refusal."""

import pytest

from scmle.contracts import errors
from tests import budget

WINDOW = (
    "trial window closed: 0.0 s left before the 5.1 s reserved for the final"
    " refit, diagnostics and packaging"
)


CEILING = "TrialError: trial exceeded its 5.4s hard time ceiling and was killed"


class Trial:
    """A trial result with the fields `starved` reads."""

    def __init__(self, model, status, error=""):
        self.model = model
        self.status = status
        self.error = error


class Run:
    """A run result holding its trials."""

    def __init__(self, *trials):
        self.trials = list(trials)


class TestLoadrobust:
    """The loadrobust tests."""

    @staticmethod
    def refuse(stated, smallest, details=None):
        """A refusal like the product's, naming `smallest` as the figure."""
        return errors.BlockedError(
            f"preparation took 21.3 s and left no time for a first trial; "
            f"the smallest budget that fits is about {smallest} s",
            {"smallest_budget_seconds": smallest}
            if details is None
            else details,
        )

    def test_a_run_that_fits_runs_once_with_the_stated_budget(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            return "run"

        assert budget.Budget.attempt(call, 15) == ("run", 15)
        assert seen == [15]

    def test_an_honest_refusal_is_retried_once_with_room_above_its_figure(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            if len(seen) == 1:
                raise self.refuse(seconds, 40)
            return "run"

        result, used = budget.Budget.attempt(call, 15)
        assert result == "run"
        assert seen == [15, used]
        assert used == budget.Budget.retry(40) >= 40

    def test_a_second_refusal_fails_with_both_figures(self):
        def call(seconds):
            raise self.refuse(seconds, seconds + 25)

        with pytest.raises(pytest.fail.Exception, match=r"15 s.*again at"):
            budget.Budget.attempt(call, 15)

    def test_a_refusal_whose_figure_would_have_fit_fails(self):
        def call(seconds):
            raise self.refuse(seconds, 10)

        with pytest.raises(pytest.fail.Exception, match="10 s fits"):
            budget.Budget.attempt(call, 15)

    def test_a_refusal_whose_details_disagree_with_its_text_fails(self):
        def call(seconds):
            raise self.refuse(seconds, 40, {"smallest_budget_seconds": 41})

        with pytest.raises(pytest.fail.Exception, match="details name 41"):
            budget.Budget.attempt(call, 15)

    def test_a_refusal_without_a_figure_propagates_unchanged(self):
        def call(seconds):
            raise errors.BlockedError("blocked for another reason")

        with pytest.raises(errors.BlockedError, match="another reason"):
            budget.Budget.attempt(call, 15)

    def test_other_errors_are_never_retried(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            raise errors.InputError("wrong data")

        with pytest.raises(errors.InputError):
            budget.Budget.attempt(call, 15)
        assert seen == [15]

    def test_a_reported_refusal_is_read_and_retried(self):
        reasons = [
            (
                "BlockedError: the 20 s time budget cannot fit the minimum run "
                "...; the smallest budget that fits is about 33 s"
            ),
            None,
        ]

        def call(seconds):
            return seconds, reasons.pop(0)

        (seconds, reason), used = budget.Budget.attempt(
            call, 20, lambda result: result[1]
        )
        assert reason is None
        assert seconds == used == budget.Budget.retry(33)

    def test_a_reported_refusal_without_a_larger_figure_fails(self):
        def call(seconds):
            return "the smallest budget that fits is about 20 s"

        with pytest.raises(pytest.fail.Exception, match="20 s fits"):
            budget.Budget.attempt(call, 20, lambda result: result)

    def test_an_idle_machine_keeps_the_bound(self, monkeypatch):
        monkeypatch.setattr(budget.os, "getloadavg", lambda: (0.5, 0.5, 0.5))
        assert budget.Budget.stretch(100) == 100

    def test_a_loaded_machine_stretches_the_bound_by_its_load(
        self, monkeypatch
    ):
        monkeypatch.setattr(budget.os, "cpu_count", lambda: 10)
        monkeypatch.setattr(budget.os, "getloadavg", lambda: (40.0, 1.0, 1.0))
        assert budget.Budget.stretch(100) == 400

    def test_the_stretch_never_exceeds_the_worst_load(self, monkeypatch):
        monkeypatch.setattr(budget.os, "cpu_count", lambda: 1)
        monkeypatch.setattr(budget.os, "getloadavg", lambda: (1000.0, 1.0, 1.0))
        assert budget.Budget.stretch(100) == 100 * budget.WORST_LOAD

    @staticmethod
    def exhausted(*found):
        """The product's error when no trial succeeded, with the trial errors."""
        return errors.ScmleError(budget.EXHAUSTED, {"errors": list(found)})

    def test_trials_that_all_found_their_window_closed_are_retried_once(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            if len(seen) == 1:
                raise self.exhausted(WINDOW, WINDOW)
            return "run"

        result, used = budget.Budget.attempt(call, 15)
        assert result == "run"
        assert seen == [15, used]
        assert used >= budget.HEADROOM * 15

    def test_trials_that_failed_for_another_reason_are_not_retried(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            raise self.exhausted(WINDOW, "ValueError: Input contains NaN")

        with pytest.raises(errors.ScmleError, match=budget.EXHAUSTED):
            budget.Budget.attempt(call, 15)
        assert seen == [15]

    def test_a_trial_process_that_died_is_not_counted_as_starved(self):
        # The mix a reviewer saw: two trials out of time and one whose process
        # died without a result. A dead process is a crash, not a closed window
        # (`scmle.runtime.limits` sets no limit inside the child), so the run
        # is not retried and the test sees the crash.
        seen = []

        def call(seconds):
            seen.append(seconds)
            raise self.exhausted(
                "TrialError: trial exceeded its 2.6s hard time ceiling and was "
                "killed",
                WINDOW,
                "TrialError: trial process died unexpectedly",
            )

        with pytest.raises(errors.ScmleError, match=budget.EXHAUSTED):
            budget.Budget.attempt(call, 15)
        assert seen == [15]

    def test_a_second_closed_window_fails_with_both(self):
        def call(seconds):
            raise self.exhausted(WINDOW)

        with pytest.raises(pytest.fail.Exception, match="again at"):
            budget.Budget.attempt(call, 15)

    def test_a_reported_closed_window_is_retried(self):
        reports = [self.exhausted(WINDOW), None]

        def call(seconds):
            return seconds, reports.pop(0)

        (seconds, report), used = budget.Budget.attempt(
            call, 20, lambda result: result[1]
        )
        assert report is None
        assert seconds == used >= budget.HEADROOM * 20

    def test_trials_killed_at_their_time_ceiling_count_as_starved(self):
        seen = []

        def call(seconds):
            seen.append(seconds)
            if len(seen) == 1:
                raise self.exhausted(WINDOW, CEILING)
            return "run"

        assert budget.Budget.attempt(call, 15)[0] == "run"
        assert len(seen) == 2

    def test_a_run_where_only_the_baseline_fit_is_retried(self):
        runs = [
            Run(Trial("dummy", "ok"), Trial("knn", "skipped", WINDOW)),
            Run(Trial("dummy", "ok"), Trial("knn", "ok")),
        ]

        def call(seconds):
            return runs.pop(0)

        result, used = budget.Budget.attempt(call, 30, budget.Budget.starved)
        assert budget.Budget.starved(result) is None
        assert used >= budget.HEADROOM * 30

    def test_a_run_whose_learners_failed_for_another_reason_is_not_retried(
        self,
    ):
        seen = []

        def call(seconds):
            seen.append(seconds)
            return Run(
                Trial("dummy", "ok"), Trial("knn", "failed", "NaN input")
            )

        assert budget.Budget.attempt(call, 30, budget.Budget.starved)[1] == 30
        assert len(seen) == 1
