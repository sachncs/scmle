"""Tests for the Step 2 run diagnostics, on a real tiny SCMLE run."""

import numpy
import pandas
import pytest

from benchmarks.sota import diagnostics
import scmle.api.project
from tests import budget

# The budget the run states; a loaded machine may need the larger one an
# honest refusal names (`tests.budget.attempt`).
BUDGET_SECONDS = 15


class TestSotaDiagnostics:
    """The sota diagnostics tests."""

    @pytest.fixture(scope="module")
    def outcome(self, tmp_path_factory):
        rng = numpy.random.default_rng(0)
        data = pandas.DataFrame(
            rng.normal(size=(200, 3)), columns=["a", "b", "c"]
        )
        data["y"] = numpy.where(data["a"] + rng.normal(size=200) > 0, "p", "n")
        root = tmp_path_factory.mktemp("runs")
        result, used = budget.Budget.attempt(
            lambda seconds: scmle.api.project.Project(
                data=data, target="y", budget=seconds, seed=3, directory=root
            ).run(),
            BUDGET_SECONDS,
        )
        return diagnostics.summarize_run(result.directory), used

    @pytest.fixture(scope="module")
    def summary(self, outcome):
        return outcome[0]

    def test_the_budget_and_time_used_are_reported(self, outcome):
        summary, used = outcome
        assert summary["budget_s"] == used
        assert summary["seconds_events"] > 0
        assert summary["fraction_used"] == pytest.approx(
            summary["seconds_events"] / used, abs=0.01
        )

    def test_every_trial_status_is_counted(self, summary):
        assert set(summary["trials"]) == {"ok", "failed", "pruned", "skipped"}
        assert summary["trials"]["ok"] > 0
        assert sum(summary["models"].values()) == summary["trials"]["ok"]

    def test_the_selected_model_ran(self, summary):
        assert summary["selected"] in summary["models"]

    def test_skipped_stages_are_listed_with_a_reason(self, summary):
        for stage in summary["skipped_stages"]:
            assert stage["event"].endswith(".skipped")
            assert "reason" in stage
