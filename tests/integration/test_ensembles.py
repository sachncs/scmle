"""Stacking ensembles, end to end."""

import numpy
import pytest
import support

import scmle.api.project
import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models import ensembles
import scmle.models.registry

ENSEMBLE = tasks.Stacking(size=3)


class TestEnsembles:
    """The ensembles tests."""

    @staticmethod
    def run(frame, tmp_path, **kwargs):
        return support.make_project(
            frame,
            "y",
            budget=600,
            directory=tmp_path,
            ensemble=ENSEMBLE,
            **kwargs,
        ).run()

    def test_stack_is_evaluated_against_its_members(
        self, binary_frame, tmp_path
    ):
        result = self.run(binary_frame, tmp_path)
        stacks = [t for t in result.trials if t.model == "stacking"]
        assert len(stacks) == 1 and stacks[0].status == "ok"
        members = stacks[0].params["members"]
        assert 2 <= len(members) <= 3
        assert len({m["model"] for m in members}) == len(members)
        assert "dummy" not in {m["model"] for m in members}
        log = (
            result.directory / "diagnostics" / "decision_log.json"
        ).read_text()
        assert "stacking of" in log and "blending of" in log
        assert "best member" in log
        blends = [t for t in result.trials if t.model == "blending"]
        assert len(blends) == 1 and blends[0].status == "ok"
        assert blends[0].params["members"] == members

    def test_stack_is_cross_fitted_inside_each_training_fold(
        self, binary_frame
    ):
        registry = scmle.models.registry.Catalog.stock()
        adapter = registry.get("stacking")
        params = {
            "members": [
                {"model": "logistic_regression"},
                {"model": "random_forest"},
            ]
        }
        stack = adapter.build(tasks.Task.BINARY, 0, params)
        assert stack.cv == ensembles.FOLDS
        assert [pair[0].split("_", 1)[1] for pair in stack.estimators] == [
            "logistic_regression",
            "random_forest",
        ]

    def test_regression_stack(self, regression_frame, tmp_path):
        result = self.run(regression_frame, tmp_path, task="regression")
        stacks = [t for t in result.trials if t.model == "stacking"]
        assert stacks and stacks[0].status == "ok"

    def test_a_winning_stack_is_selected_refit_and_packaged(
        self, regression_frame, tmp_path
    ):
        result = self.run(regression_frame, tmp_path, task="regression")
        stack = next(t for t in result.trials if t.model == "stacking")
        best_other = min(
            t.score
            for t in result.trials
            if t.status == "ok" and t.model != "stacking"
        )
        if stack.score < best_other:
            assert result.model == "stacking"
            assert result.bundle.info.params["members"]
            features = regression_frame.drop(columns="y")
            loaded = scmle.artifacts.bundle.Bundle.load(
                result.bundle.save(tmp_path / "bundle"), trusted=True
            )
            numpy.testing.assert_allclose(
                result.bundle.predict(features), loaded.predict(features)
            )

    def test_stacking_is_never_a_screening_candidate(self, binary_frame):
        registry = scmle.models.registry.Catalog.stock()
        names = {a.name for a in registry.candidates(tasks.Task.BINARY)[0]}
        assert "stacking" not in names
        rejected = registry.candidates(tasks.Task.BINARY)[1]
        assert "stacking" not in rejected

    def test_stacking_needs_two_members(self):
        registry = scmle.models.registry.Catalog.stock()
        with pytest.raises(errors.ConfigError, match="at least two"):
            registry.get("stacking").build(
                tasks.Task.BINARY, 0, {"members": [{"model": "ridge"}]}
            )

    def test_ensemble_can_be_disabled_and_is_planned(
        self, binary_frame, tmp_path
    ):
        off = support.make_project(binary_frame, "y", directory=tmp_path).run()
        assert not any(t.model == "stacking" for t in off.trials)
        plan = scmle.api.project.Project(data=binary_frame, target="y").plan()
        decision = next(d for d in plan.decisions if d.technique == "stacking")
        assert decision.action == "include"

    def test_stack_resumes_without_recomputation(
        self, binary_frame, tmp_path, monkeypatch
    ):
        from scmle.pipeline import trials

        directory = support.interrupt(
            support.make_project(
                binary_frame,
                "y",
                budget=600,
                directory=tmp_path,
                ensemble=ENSEMBLE,
            )
        )
        calls = []
        real = trials.Payload.evaluate
        monkeypatch.setattr(
            trials.Payload,
            "evaluate",
            lambda p: calls.append(p.job.trial) or real(p),
        )
        resumed = scmle.api.project.Project.resume(directory, data=binary_frame)
        assert calls == [] and resumed.state == "COMPLETED"
