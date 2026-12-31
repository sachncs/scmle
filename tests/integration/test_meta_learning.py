"""Meta-learning from the experiment history, end to end."""

import numpy
import pandas
import pytest
import support

import scmle.api.project
from scmle.contracts import errors
from scmle.storage import stores


class TestMetaLearning:
    """The meta learning tests."""

    @staticmethod
    def make_frame(rows, seed):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        frame["y"] = (frame.a + frame.b + rng.normal(size=rows) > 0).astype(int)
        return frame

    @staticmethod
    def run(frame, directory):
        return support.make_project(
            frame, "y", budget=300, directory=directory
        ).run()

    def test_runs_store_fingerprints_and_winning_strategies(self, tmp_path):
        result = self.run(self.make_frame(400, 0), tmp_path)
        history = stores.Sqlite(tmp_path / "experiments.sqlite").history()
        assert len(history) == 1
        record = history[0]
        assert record.run == result.identifier and record.model == result.model
        assert set(record.fingerprint) >= {"log_rows", "log_imbalance"}
        assert record.task == "binary_classification"

    def test_plan_prioritizes_models_that_won_on_similar_datasets(
        self, tmp_path
    ):
        for seed in (1, 2, 3):
            self.run(self.make_frame(400, seed), tmp_path)
        winners = {
            r.model
            for r in stores.Sqlite(tmp_path / "experiments.sqlite").history()
        }
        project = support.make_project(
            self.make_frame(420, 9), "y", directory=tmp_path
        )
        plan = project.plan()
        decision = next(
            d for d in plan.decisions if d.technique == "meta_learning"
        )
        assert decision.action == "include"
        models = list(plan.candidates)
        assert models[0] == "dummy"  # baselines stay first
        preferred = [m for m in models[1:] if m in winners]
        assert models[1 : 1 + len(preferred)] == preferred
        assert set(models) >= winners  # nothing is dropped, only reordered

    def test_same_dataset_history_is_never_used(self, tmp_path):
        frame = self.make_frame(400, 0)
        self.run(frame, tmp_path)
        plan = support.make_project(frame, "y", directory=tmp_path).plan()
        decision = next(
            d for d in plan.decisions if d.technique == "meta_learning"
        )
        assert (
            decision.action == "defer"
            and "no comparable history" in decision.reason
        )

    def test_planning_without_a_database_creates_nothing(self, tmp_path):
        plan = support.make_project(
            self.make_frame(300, 4), "y", directory=tmp_path / "runs"
        ).plan()
        assert not (tmp_path / "runs").exists()
        assert any(
            d.technique == "meta_learning" and d.action == "defer"
            for d in plan.decisions
        )

    def test_old_databases_are_refused(self, tmp_path):
        import sqlite3

        path = tmp_path / "experiments.sqlite"
        connection = sqlite3.connect(path)
        connection.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, config_hash TEXT NOT NULL, "
            "dataset_id TEXT, data_hash TEXT, split_fingerprint TEXT, state TEXT NOT NULL, "
            "started_at TEXT NOT NULL, updated_at TEXT NOT NULL, selected_model TEXT, "
            "metric TEXT, cv_score REAL, test_metrics TEXT, run_dir TEXT)"
        )
        connection.commit()
        connection.close()
        with pytest.raises(errors.ArtifactError, match="older runs table"):
            stores.Sqlite(path)
        assert isinstance(scmle.api.project.Project, type)
