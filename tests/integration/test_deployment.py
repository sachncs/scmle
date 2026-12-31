"""Model registry, serving adapters and lifecycle automation."""

import copy
import dataclasses
import json
import urllib.error
import urllib.request

import numpy
import pandas
import pytest
import support

from scmle import durability
import scmle.api.project
from scmle.contracts import errors
from scmle.governance import registry
from scmle.monitoring import champion
from scmle.operations import lifecycle
from scmle.serving import server

APPROVAL_KEY = "promotion-review-key"


FAST_OPTIONS = {
    "budget": 300,
    "search": support.NO_TUNING,
    "strategies": support.NO_STRATEGIES,
    "ensemble": support.NO_ENSEMBLE,
}


class TestDeployment:
    """The deployment tests."""

    @staticmethod
    def make_frame(rows, seed, relabel=False):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y", "z"], rows),
            }
        )
        signal = frame.a + 0.5 * frame.b + (frame.c == "x")
        signal = -signal if relabel else signal
        frame["y"] = (signal + rng.normal(scale=0.5, size=rows) > 0.5).astype(
            int
        )
        return frame

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        directory = tmp_path_factory.mktemp("deploy")
        return support.make_project(
            self.make_frame(700, 0), "y", budget=300, directory=directory
        ).run()

    @staticmethod
    def post(url, payload):
        request = urllib.request.Request(
            url,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    @staticmethod
    def sanction(record):
        return registry.Sanction(
            model=record.model,
            version=record.version,
            content=record.content_id,
            reviewer="integration-reviewer",
            decision=registry.Verdict.APPROVED,
            reason="verified integration fixture",
            evidence=("integration-evidence.json",),
            approved="2026-10-20T00:00:00+00:00",
        ).sign(APPROVAL_KEY)

    @staticmethod
    def register_champion(manager, store, result):
        record = manager.enlist(result)
        store.promote(
            manager.model,
            record.version,
            approval=TestDeployment.sanction(record),
            signing_key=APPROVAL_KEY,
        )
        return record

    def test_registry_versions_aliases_and_audit(self, trained, tmp_path):
        store = registry.Registry(tmp_path / "registry")
        bundle_dir = trained.bundle.save(tmp_path / "export")
        first = store.register(
            "churn", bundle_dir, {"roc_auc": 0.9}, run_id="r1", trusted=True
        )
        newer = copy.copy(trained.bundle)
        newer.info = dataclasses.replace(trained.bundle.info, version="v2")
        changed = newer.save(tmp_path / "export2")
        second = store.register(
            "churn", changed, {"roc_auc": 0.91}, run_id="r2", trusted=True
        )
        assert (first.version, second.version) == (1, 2)
        assert first.content_id != second.content_id
        store.promote(
            "churn", 1, approval=self.sanction(first), signing_key=APPROVAL_KEY
        )
        store.promote("churn", 2, "challenger")
        assert store.aliases("churn") == {"champion": 1, "challenger": 2}
        assert store.resolve("churn", "challenger").run_id == "r2"
        assert store.resolve("churn", 2).metrics == {"roc_auc": 0.91}
        store.promote(
            "churn", 2, approval=self.sanction(second), signing_key=APPROVAL_KEY
        )
        assert store.resolve("churn").version == 2
        audit = [
            json.loads(line)
            for line in (store.root / "audit.jsonl").read_text().splitlines()
        ]
        assert [a["action"] for a in audit] == [
            "register",
            "register",
            "promote",
            "promote",
            "promote",
        ]
        assert audit[-1]["previous"] == 1
        assert audit[-1]["approval_record"] == self.sanction(second).encode()
        features = self.make_frame(20, 1).drop(columns="y")
        numpy.testing.assert_array_equal(
            store.load("churn").predict(features),
            trained.bundle.predict(features),
        )
        reopened = registry.Registry(tmp_path / "registry")
        assert [v.version for v in reopened.versions("churn")] == [1, 2]

    def test_registry_rejects_bad_requests(self, trained, tmp_path):
        store = registry.Registry(tmp_path / "registry")
        with pytest.raises(errors.ArtifactError, match="unknown model"):
            store.versions("ghost")
        store.register(
            "m", trained.bundle.save(tmp_path / "export"), trusted=True
        )
        with pytest.raises(errors.ArtifactError, match="not registered"):
            store.promote("m", 9)
        with pytest.raises(errors.ArtifactError, match="no alias"):
            store.resolve("m", "champion")
        broken = tmp_path / "broken"
        broken.mkdir()
        with pytest.raises(errors.ArtifactError):
            store.register("m", broken, trusted=True)

    def test_champion_promotion_requires_matching_independent_approval(
        self, trained, tmp_path
    ):
        store = registry.Registry(tmp_path / "registry")
        record = store.register(
            "m", trained.bundle.save(tmp_path / "export"), trusted=True
        )
        with pytest.raises(errors.ArtifactError, match="independent approval"):
            store.promote("m", record.version)
        with pytest.raises(errors.ArtifactError, match="bundle identity"):
            store.promote(
                "m",
                record.version,
                approval=dataclasses.replace(
                    self.sanction(record), content="wrong-content"
                ),
                signing_key=APPROVAL_KEY,
            )
        with pytest.raises(errors.ArtifactError, match="rejected"):
            store.promote(
                "m",
                record.version,
                approval=dataclasses.replace(
                    self.sanction(record),
                    decision=registry.Verdict.REJECTED,
                ),
                signing_key=APPROVAL_KEY,
            )
        with pytest.raises(errors.ArtifactError, match="valid signature"):
            store.promote(
                "m",
                record.version,
                approval=dataclasses.replace(
                    self.sanction(record), signature=None
                ),
                signing_key=APPROVAL_KEY,
            )
        with pytest.raises(errors.ArtifactError, match="valid signature"):
            store.promote(
                "m",
                record.version,
                approval=dataclasses.replace(
                    self.sanction(record), reason="tampered review"
                ),
                signing_key=APPROVAL_KEY,
            )
        assert store.aliases("m") == {}

    def test_registry_refuses_tampered_bundles(self, trained, tmp_path):
        bundle_dir = trained.bundle.save(tmp_path / "export")
        with (bundle_dir / "pipeline.joblib").open("ab") as handle:
            handle.write(b"x")
        store = registry.Registry(tmp_path / "registry")
        with pytest.raises(errors.ArtifactError, match="checksum"):
            store.register("m", bundle_dir, trusted=True)
        assert not (tmp_path / "registry" / "m").exists()

    def test_http_serving_predict_health_schema_and_errors(self, trained):
        adapter = server.Service(trained.bundle)
        adapter.start()
        try:
            base = adapter.address
            with urllib.request.urlopen(f"{base}/health") as response:
                health = json.loads(response.read())
                assert health["status"] == "ok"
                assert health["task"] == "binary_classification"
                assert health["model_version"] == trained.bundle.info.version
            with urllib.request.urlopen(f"{base}/schema") as response:
                assert json.loads(response.read())["schema"]["target"] == "y"
            records = self.make_frame(5, 2).drop(columns="y").to_dict("records")
            status, body = self.post(f"{base}/predict", {"records": records})
            assert status == 200 and len(body["predictions"]) == 5
            assert body["schema_valid"] is True and body["classes"] == [0, 1]
            assert numpy.allclose(
                numpy.array(body["probabilities"]).sum(axis=1), 1.0
            )
            assert (
                body["predictions"]
                == trained.bundle.predict(pandas.DataFrame(records)).tolist()
            )
            status, body = self.post(
                f"{base}/predict", {"records": [{"a": 1.0}]}
            )
            assert (
                status == 422
                and body["category"] == "schema"
                and "missing" in body["details"]
            )
            status, body = self.post(f"{base}/predict", {"nope": 1})
            assert status == 400 and body["category"] == "request"
            status, body = self.post(f"{base}/other", {})
            assert status == 404
        finally:
            adapter.stop()
        with pytest.raises(errors.ScmleError):
            print(adapter.address)

    def test_http_serving_reports_diagnostics_for_messy_input(self, trained):
        adapter = server.Service(trained.bundle)
        adapter.start()
        try:
            records = [{"a": 0.1, "b": None, "c": "never_seen", "extra": 1}]
            status, body = self.post(
                f"{adapter.address}/predict", {"records": records}
            )
            assert status == 200
            diagnostics = body["diagnostics"]
            assert diagnostics["ignored_columns"] == ["extra"]
            assert diagnostics["unseen_categories"] == {"c": ["never_seen"]}
            assert diagnostics["missing_values"] == {"b": 1}
        finally:
            adapter.stop()

    def test_batch_serving_scores_files(self, trained, tmp_path, monkeypatch):
        source = tmp_path / "in.csv"
        self.make_frame(40, 3).drop(columns="y").to_csv(source, index=False)
        adapter = server.Batcher(trained.bundle)
        writes = []
        real_write = durability.disk.write

        def record_write(path, content):
            writes.append((path, content))
            return real_write(path, content)

        swaps = []
        real_swap = durability.disk.swap

        def record_swap(staged, path):
            swaps.append((staged, path))
            return real_swap(staged, path)

        monkeypatch.setattr(durability.disk, "write", record_write)
        monkeypatch.setattr(durability.disk, "swap", record_swap)
        destination = tmp_path / "out.csv"
        assert adapter.score(source, destination) == 40
        # The scored rows are staged beside the destination and swapped in whole;
        # the progress journal and the manifest are written atomically.
        placed = [staged for staged, path in swaps if path == destination]
        assert placed == [tmp_path / "out.csv.partial"]
        assert not (tmp_path / "out.csv.partial").exists()
        assert writes[-1][0] == tmp_path / "out.csv.manifest.json"
        assert not (tmp_path / "out.csv.progress.json").exists()
        out = pandas.read_csv(destination)
        assert {"prediction", "proba_0", "proba_1"} <= set(out.columns)

    def test_lifecycle_keeps_a_healthy_champion(self, trained, tmp_path):
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "work"))
        record = self.register_champion(manager, store, trained)
        assert store.resolve("churn").version == record.version == 1
        outcome = manager.review(self.make_frame(600, 4), "y")
        assert not outcome.retrained and outcome.promoted is None
        assert outcome.monitoring.recommendation.action == "none"

    def test_lifecycle_retrains_and_promotes_after_concept_drift(
        self, trained, tmp_path
    ):
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "work"))
        self.register_champion(manager, store, trained)
        drifted = self.make_frame(2400, 5, relabel=True)
        outcome = manager.review(
            drifted,
            "y",
            configure={
                "budget": 300,
                "search": support.NO_TUNING,
                "strategies": support.NO_STRATEGIES,
                "ensemble": support.NO_ENSEMBLE,
            },
        )
        assert outcome.monitoring.recommendation.action == "retrain"
        assert outcome.retrained and outcome.comparison.decision == "promote"
        assert outcome.promoted is None
        candidate = store.resolve("churn", registry.CHALLENGER)
        manager.elevate(self.sanction(candidate), signing_key=APPROVAL_KEY)
        assert store.resolve("churn").version == 2
        assert [v.version for v in store.versions("churn")] == [1, 2]
        assert any("independent approval" in note for note in outcome.notes)
        fresh = self.make_frame(300, 6, relabel=True)
        new = store.load("churn")
        accuracy = (new.predict(fresh.drop(columns="y")) == fresh["y"]).mean()
        assert accuracy > 0.75

    def test_review_can_be_report_only(self, trained, tmp_path):
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "work"))
        self.register_champion(manager, store, trained)
        outcome = manager.review(
            self.make_frame(1000, 7, relabel=True), "y", retrain=False
        )
        assert outcome.monitoring.recommendation.action == "retrain"
        assert not outcome.retrained and store.resolve("churn").version == 1

    def test_registering_identical_content_is_idempotent(
        self, trained, tmp_path
    ):
        store = registry.Registry(tmp_path / "registry")
        bundle_dir = trained.bundle.save(tmp_path / "export")
        first = store.register("churn", bundle_dir, run_id="r1", trusted=True)
        again = store.register("churn", bundle_dir, run_id="r2", trusted=True)
        copy = trained.bundle.save(tmp_path / "export_copy")
        third = store.register("churn", copy, run_id="r3", trusted=True)
        assert again.version == third.version == first.version == 1
        assert len(store.versions("churn")) == 1
        assert first.content_id == registry.Store.identify(bundle_dir)
        audit = (store.root / "audit.jsonl").read_text().splitlines()
        assert len(audit) == 1  # duplicates leave no extra audit noise

    def test_registry_refuses_unsigned_bundles_unless_vouched_for(
        self, trained, tmp_path
    ):
        store = registry.Registry(tmp_path / "registry")
        bundle_dir = trained.bundle.save(tmp_path / "export")
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            store.register("m", bundle_dir)
        assert not (tmp_path / "registry" / "m").exists()
        record = store.register("m", bundle_dir, trusted=True)
        assert record.signed is False

    def test_registry_accepts_signed_bundles_and_reauthenticates_on_load(
        self, trained, tmp_path
    ):
        key = "registry-test-key"
        store = registry.Registry(tmp_path / "registry")
        bundle_dir = trained.bundle.save(tmp_path / "export", signing_key=key)
        record = store.register("m", bundle_dir, signing_key=key)
        assert record.signed is True
        store.promote(
            "m",
            record.version,
            approval=self.sanction(record),
            signing_key=APPROVAL_KEY,
        )
        features = self.make_frame(10, 3).drop(columns="y")
        loaded = store.load("m", signing_key=key)
        assert len(loaded.predict(features)) == 10
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            store.load("m")  # a signed bundle needs its key at load time

    @staticmethod
    def count_trainings(monkeypatch):
        runs = []
        original = scmle.api.project.Project.run

        def counted(self, *args, **kwargs):
            runs.append(1)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(scmle.api.project.Project, "run", counted)
        return runs

    @staticmethod
    def audit_actions(store):
        lines = (store.root / registry.AUDIT_FILE).read_text().splitlines()
        return [json.loads(line)["action"] for line in lines]

    def test_repeated_checks_of_the_same_drift_retrain_exactly_once(
        self, trained, tmp_path, monkeypatch
    ):
        runs = self.count_trainings(monkeypatch)
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "work"))
        self.register_champion(manager, store, trained)
        runs.clear()
        drifted = self.make_frame(2400, 5, relabel=True)

        first = manager.review(drifted, "y", configure=FAST_OPTIONS)
        second = manager.review(drifted, "y", configure=FAST_OPTIONS)
        third = manager.review(drifted, "y", configure=FAST_OPTIONS)

        assert len(runs) == 1
        assert first.promoted is None
        assert store.resolve("churn", registry.CHALLENGER).version == 2
        assert second.skipped in {None, "already_handled"}
        assert not second.retrained and not third.retrained

    def test_a_rejected_challenger_is_recorded_and_not_retried_at_once(
        self, trained, tmp_path, monkeypatch
    ):
        runs = self.count_trainings(monkeypatch)
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(
            store,
            "churn",
            str(tmp_path / "work"),
            lifecycle.Cadence(rows=200, cooldown=1500),
        )
        self.register_champion(manager, store, trained)
        runs.clear()
        monkeypatch.setattr(
            champion.Referee,
            "compare",
            lambda self, data, outcomes, metric_name=None: champion.Comparison(
                metric="roc_auc",
                rows=len(data),
                champion=0.9,
                challenger=0.9,
                advantage=0.0,
                interval=(-0.01, 0.01),
                better=0.5,
                decision="keep",
            ),
        )

        first = manager.review(
            self.make_frame(1200, 5, relabel=True), "y", configure=FAST_OPTIONS
        )
        soon = manager.review(
            self.make_frame(400, 8, relabel=True), "y", configure=FAST_OPTIONS
        )
        later = manager.review(
            self.make_frame(1400, 9, relabel=True), "y", configure=FAST_OPTIONS
        )

        assert first.retrained and first.promoted is None
        assert store.resolve("churn").version == 1
        assert soon.skipped == "cooldown" and not soon.retrained
        assert later.retrained and len(runs) == 2
        actions = self.audit_actions(store)
        assert actions.count("lifecycle.challenger_rejected") == 2
        assert "lifecycle.retrain_skipped" in actions
        lines = (store.root / registry.AUDIT_FILE).read_text().splitlines()
        rejected = next(
            json.loads(line) for line in lines if "challenger_rejected" in line
        )
        assert rejected["decision"] == "keep" and "interval" in rejected

    def test_too_few_labeled_rows_do_not_trigger_training(
        self, trained, tmp_path, monkeypatch
    ):
        runs = self.count_trainings(monkeypatch)
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(
            store,
            "churn",
            str(tmp_path / "work"),
            lifecycle.Cadence(rows=5000),
        )
        self.register_champion(manager, store, trained)
        runs.clear()

        outcome = manager.review(
            self.make_frame(2400, 5, relabel=True), "y", configure=FAST_OPTIONS
        )

        assert outcome.skipped == "too_few_rows" and not runs

    def test_a_bound_rollout_stages_the_challenger_whatever_the_bootstrap_says(
        self, trained, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            champion.Referee,
            "compare",
            lambda self, data, outcomes, metric_name=None: champion.Comparison(
                metric="roc_auc",
                rows=len(data),
                champion=0.9,
                challenger=0.9,
                advantage=0.0,
                interval=(-0.01, 0.01),
                better=0.5,
                decision="keep",
            ),
        )
        store = registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "work"))
        self.register_champion(manager, store, trained)
        manager.delegate()

        outcome = manager.review(
            self.make_frame(1200, 5, relabel=True), "y", configure=FAST_OPTIONS
        )

        assert outcome.retrained and outcome.promoted is None
        assert store.resolve("churn").version == 1
        assert store.resolve("churn", registry.CHALLENGER).version == 2
        actions = self.audit_actions(store)
        assert "lifecycle.challenger_rejected" not in actions
        assert "lifecycle.challenger_staged" in actions
        lines = (store.root / registry.AUDIT_FILE).read_text().splitlines()
        diagnostic = next(
            json.loads(line) for line in lines if "bootstrap_diagnostic" in line
        )
        assert (
            diagnostic["descriptive"] is True and diagnostic["decides"] is False
        )
        assert diagnostic["decision"] == "keep"
        assert any("descriptive" in note for note in outcome.notes)
