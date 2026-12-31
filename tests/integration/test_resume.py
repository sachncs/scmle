"""Resume, checkpoint reuse and experiment tracking."""

import dataclasses
import json
import pathlib

import pytest
from sklearn import dummy
import support

import scmle.api.project
from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
import scmle.models.registry
from scmle.pipeline import trials
import scmle.pipeline.orchestrator
from scmle.pipeline.stages import summary
from scmle.storage import stores

BINARY = frozenset({tasks.Task.BINARY})


class Counting(dummy.DummyClassifier):
    fits = 0

    def fit(self, features, target):
        type(self).fits += 1
        return super().fit(features, target)


class Canceller(Counting):
    fits = 0
    orchestrator = None
    armed = False

    def fit(self, features, target):
        if type(self).armed:
            type(self).orchestrator.cancel()
        return super().fit(features, target)


class CountedAdapter(models.Model):
    name = "counted"
    family = "test"
    capabilities = models.Capabilities(tasks=BINARY, cost=2)

    def build(self, task, seed, params=None):
        return Counting()


class CancellerAdapter(CountedAdapter):
    name = "canceller"

    def build(self, task, seed, params=None):
        return Canceller()


class TestResume:
    """The resume tests."""

    @staticmethod
    def read_events(run_dir):
        with pathlib.Path(f"{run_dir}/events.jsonl").open(
            encoding="utf-8"
        ) as handle:
            return [json.loads(line) for line in handle]

    def test_cancelled_run_resumes_and_reuses_completed_trials(
        self, binary_frame, tmp_path, monkeypatch
    ):
        # The holistic probes refit the model (M1, A3 and others); the fits
        # counted below are the pipeline's, so the suite gets no time.
        monkeypatch.setattr(
            summary.Audit,
            "allowance",
            staticmethod(lambda board, before=0.0: 0.0),
        )
        counting, canceller = Counting, Canceller
        counting.fits = canceller.fits = 0
        canceller.armed = True
        registry = scmle.models.registry.Catalog.stock()
        registry.register(CountedAdapter())
        registry.register(CancellerAdapter())
        project = support.make_project(binary_frame, "y", directory=tmp_path)
        project.orchestrator.registry = registry
        canceller.orchestrator = project.orchestrator
        plan = dataclasses.replace(
            project.plan(), candidates=("dummy", "canceller", "counted")
        )

        with pytest.raises(errors.CancelledError) as caught:
            project.run(plan)
        run_dir = caught.value.details["run_dir"]
        assert canceller.fits == 5 and counting.fits == 0
        saved = sorted(
            p.name for p in (pathlib.Path(run_dir) / "trials").iterdir()
        )
        assert saved == ["trial_001.json", "trial_002.json"]

        canceller.armed = False
        resumed = scmle.pipeline.orchestrator.Orchestrator.reload(
            run_dir, frame=binary_frame, registry=registry
        ).resume(run_dir)
        assert resumed.state == "COMPLETED"
        # 5 CV fits were reused. The new fits are the final refit of the selected
        # model (ties go to the alphabetically first equal-cost model), its refit
        # on every row for the bundle (`shipped`), the 5 out-of-fold fits that
        # calibrate the conformal intervals and the 5 fits of the learning curve.
        assert resumed.model == "canceller"
        assert canceller.fits == 5 + 1 + 1 + 5 + 5, (
            "the cancelled trial must be reused"
        )
        assert counting.fits >= 5, "the unfinished trial must be computed"
        assert [t.model for t in resumed.trials] == [
            "dummy",
            "canceller",
            "counted",
        ]

        events = self.read_events(run_dir)
        kinds = [e["kind"] for e in events]
        assert "state.CANCELLED" in kinds and kinds[-1] == "state.COMPLETED"
        created = [e["reason"] for e in events if e["kind"] == "state.CREATED"]
        assert created == ["run created", "run resumed"]

    def test_resume_of_tuned_run_recomputes_nothing(
        self, binary_frame, tmp_path, monkeypatch
    ):
        search = tasks.Search(leaders=1, configurations=4)
        original = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path, search=search
        ).run()
        # A crash after the last trial, before the test set opens. Deleting a
        # completed run's evaluation.json is no crash: its test set was opened
        # and the custody journal refuses that resume.
        directory = support.interrupt(
            support.make_project(
                binary_frame,
                "y",
                budget=300,
                directory=tmp_path,
                search=search,
            )
        )
        calls = []
        real = trials.Payload.evaluate
        monkeypatch.setattr(
            trials.Payload,
            "evaluate",
            lambda *a, **k: calls.append(1) or real(*a, **k),
        )
        resumed = scmle.api.project.Project.resume(directory, data=binary_frame)
        assert calls == [], (
            "all trials were checkpointed, none may be recomputed"
        )
        assert [(t.identifier, t.status, t.params) for t in resumed.trials] == [
            (t.identifier, t.status, t.params) for t in original.trials
        ]
        assert (
            resumed.evaluation["selected"]["params"]
            == original.evaluation["selected"]["params"]
        )
        assert resumed.evaluation["selected"]["score"] == pytest.approx(
            original.evaluation["selected"]["score"]
        )

    def test_cannot_resume_completed_run_or_changed_config(
        self, binary_frame, tmp_path
    ):
        # Enforces website/src/pages/docs/operations.astro:19.
        result = support.make_project(
            binary_frame, "y", directory=tmp_path
        ).run()
        with pytest.raises(errors.ConfigError, match="already completed"):
            scmle.api.project.Project.resume(
                result.directory, data=binary_frame
            )
        (result.directory / "evaluation.json").unlink()
        changed = support.make_project(binary_frame, "y", seed=1).orchestrator
        with pytest.raises(errors.ConfigError, match="configuration differs"):
            changed.resume(result.directory)
        with pytest.raises(FileNotFoundError):
            scmle.api.project.Project.resume(tmp_path / "nope")

    def test_tracking_database_records_runs_trials_and_lineage(
        self, binary_frame, tmp_path
    ):
        first = support.make_project(
            binary_frame, "y", directory=tmp_path
        ).run()
        support.make_project(
            binary_frame, "y", directory=tmp_path, seed=3
        ).run()
        store = stores.Sqlite(tmp_path / "experiments.sqlite")
        runs = store.runs()
        assert len(runs) == 2 and {r["state"] for r in runs} == {"COMPLETED"}
        row = next(r for r in runs if r["run_id"] == first.identifier)
        assert row["dataset_id"] == first.profile.manifest.identifier
        assert row["data_hash"] == first.profile.manifest.digests["data"]
        assert row["split_fingerprint"] == first.evaluation["digests"]["split"]
        assert row["selected_model"] == first.model
        assert json.loads(row["test_metrics"])["roc_auc"] == pytest.approx(
            first.evaluation["metrics"]["roc_auc"]
        )
        assert len(store.trials(first.identifier)) == len(first.trials)
        assert {t["strategy"] for t in store.trials(first.identifier)} >= {
            "default"
        }
        config = json.loads(row["config_json"])
        assert (
            config["data"]["target"] == "y"
            and config["validation"]["seed"] == 42
        )
        lineage = json.loads(row["artifacts"])
        from scmle.artifacts import bundle

        assert {
            "config.json",
            "evaluation.json",
            f"model/{bundle.MANIFEST_FILE}",
        } <= set(lineage)

        for name, digest in lineage.items():
            assert bundle.Manifest.checksum(first.directory / name) == digest

    def test_custom_tracker_is_honoured(self, binary_frame, tmp_path):
        class Recording(stores.Null):
            def __init__(self):
                self.seen = []

            def transcribe(self, run_id, trial):
                self.seen.append(trial.identifier)

        recorder = Recording()
        spec = support.make_project(binary_frame, "y").spec
        orchestrator = scmle.pipeline.orchestrator.Orchestrator(
            spec, binary_frame, tracker=recorder
        )
        result = orchestrator.run(tmp_path)
        assert recorder.seen == [t.identifier for t in result.trials]
        assert not (tmp_path / "experiments.sqlite").exists()

    def test_resume_refuses_checkpoints_computed_on_different_data(
        self, binary_frame, tmp_path
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:193.
        # Enforces website/src/learn/when-things-go-wrong.html:97.
        # Enforces website/src/pages/docs/operations.astro:19.
        # Enforces website/src/pages/docs/operations.astro:8.
        counting, canceller = Counting, Canceller
        counting.fits = canceller.fits = 0
        canceller.armed = True
        registry = scmle.models.registry.Catalog.stock()
        registry.register(CancellerAdapter())
        project = support.make_project(binary_frame, "y", directory=tmp_path)
        project.orchestrator.registry = registry
        canceller.orchestrator = project.orchestrator
        plan = dataclasses.replace(
            project.plan(), candidates=("dummy", "canceller")
        )
        with pytest.raises(errors.CancelledError) as caught:
            project.run(plan)
        run_dir = caught.value.details["run_dir"]
        canceller.armed = False
        changed = binary_frame.copy()
        changed.iloc[1, 1] = changed.iloc[1, 1] + 1000.0
        orchestrator = scmle.pipeline.orchestrator.Orchestrator.reload(
            run_dir, frame=changed, registry=registry
        )
        with pytest.raises(errors.ConfigError, match="data changed"):
            orchestrator.resume(run_dir)

    def test_every_trial_records_its_evaluation_config_and_runtime(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", directory=tmp_path, folds=4, seed=7
        ).run()
        for trial in result.trials:
            assert trial.evaluation == {
                "metric": "roc_auc",
                "folds": 4,
                "seed": 7,
                "weighted": False,
            }
            assert trial.runtime["python"].count(".") == 2
        record = json.loads(
            (result.directory / "trials" / "trial_002.json").read_text()
        )
        assert record["evaluation"]["folds"] == 4
        lightgbm = [t for t in result.trials if t.model == "lightgbm"]
        for trial in lightgbm:
            assert "lightgbm" in trial.runtime["libraries"]
