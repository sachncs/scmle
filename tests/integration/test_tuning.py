"""Hyperparameter search with pruning, end to end."""

import json
import logging

import numpy
import pytest
import support

import scmle.artifacts.bundle
from scmle.contracts import tasks

SEARCH = tasks.Search(leaders=1, configurations=6, discard=0.5)


class TestTuning:
    """The tuning tests."""

    @staticmethod
    def run(frame, tmp_path, search=SEARCH, **kwargs):
        project = support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            search=search,
            **kwargs,
        )
        return project.run()

    def test_tuning_adds_pruned_and_completed_trials(
        self, binary_frame, tmp_path
    ):
        result = self.run(binary_frame, tmp_path)
        tuned = [t for t in result.trials if t.params]
        pruned = [t for t in tuned if t.status == "pruned"]
        completed = [t for t in tuned if t.status == "ok"]
        assert len(pruned) == 3 and len(completed) == 3
        assert len({t.model for t in tuned}) == 1
        assert all(len(t.folds) == 1 for t in pruned)
        assert all(len(t.folds) > 1 for t in completed)
        trial_ids = [t.identifier for t in result.trials]
        assert len(trial_ids) == len(set(trial_ids))
        assert (
            result.directory / "trials" / f"{tuned[0].identifier}.json"
        ).exists()

    def test_selection_can_pick_a_tuned_configuration(
        self, regression_frame, tmp_path
    ):
        result = self.run(regression_frame, tmp_path, task="regression")
        best_default = min(
            t.score
            for t in result.trials
            if t.status == "ok" and not t.params and t.model != "dummy"
        )
        assert result.evaluation["selected"]["score"] <= best_default + 1e-12
        selected = result.evaluation["selected"]["params"]
        assert result.bundle.info.params == selected

    def test_params_survive_in_leaderboard_and_bundle(
        self, binary_frame, tmp_path
    ):
        result = self.run(binary_frame, tmp_path)
        board = result.leaderboard()
        assert (
            board["params"]
            .map(lambda value: isinstance(json.loads(value), dict))
            .all()
        )
        loaded = scmle.artifacts.bundle.Bundle.load(
            result.bundle.save(tmp_path / "exported"), trusted=True
        )
        assert loaded.info.params == result.bundle.info.params
        features = binary_frame.drop(columns="y")
        numpy.testing.assert_allclose(
            result.bundle.predict_proba(features),
            loaded.predict_proba(features),
        )

    def test_tuning_can_be_disabled(self, binary_frame, tmp_path):
        result = self.run(
            binary_frame, tmp_path, search=tasks.Search(leaders=0)
        )
        assert not any(t.params for t in result.trials)
        assert any(
            d.technique == "hyperparameter_tuning" and d.action == "defer"
            for d in result.plan.decisions
        )

    def test_plan_documents_the_search(self, binary_frame):
        plan = support.make_project(binary_frame, "y", search=SEARCH).plan()
        decision = next(
            d for d in plan.decisions if d.technique == "hyperparameter_tuning"
        )
        assert (
            decision.action == "include" and "random search" in decision.reason
        )

    def test_search_stops_when_budget_is_exhausted(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=12, directory=tmp_path, search=SEARCH
        ).run()
        assert result.state == "COMPLETED"
        assert sum(1 for t in result.trials if t.params) <= 6

    def test_tuning_is_reproducible(self, binary_frame, tmp_path):
        first, second = (
            self.run(binary_frame, tmp_path),
            self.run(binary_frame, tmp_path),
        )
        assert [t.params for t in first.trials] == [
            t.params for t in second.trials
        ]
        assert (
            first.evaluation["selected"]["params"]
            == second.evaluation["selected"]["params"]
        )

    def test_optuna_backend(self, binary_frame, tmp_path):
        pytest.importorskip("optuna")
        search = tasks.Search(leaders=1, configurations=6, optimizer="optuna")
        result = self.run(binary_frame, tmp_path, search=search)
        assert (
            any(t.params for t in result.trials) and result.state == "COMPLETED"
        )

    def test_cli_exposes_search_options(self, binary_frame, tmp_path, caplog):
        caplog.set_level(logging.INFO)
        from scmle import cli

        path = tmp_path / "d.csv"
        binary_frame.to_csv(path, index=False)
        code = cli.Registry.main(
            [
                "run",
                str(path),
                "--target",
                "y",
                "--output-dir",
                str(tmp_path / "r"),
                "--leaders",
                "1",
                "--configurations",
                "2",
                "--budget",
                "300",
            ]
        )
        assert code == 0 and "selected" in caplog.text
