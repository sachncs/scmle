"""Behaviour of the fault harness, the outage scenarios and the catalogue."""

import json
import pathlib
import subprocess
import sys

import pytest

from scmle.artifacts import bundle
from scmle.deploy import mocks
from scmle.operations import recovery
from scmle.rehearsal.faults import crashes
from scmle.rehearsal.faults import harness
from scmle.rehearsal.faults import outages
from scmle.rehearsal.faults import release
from scmle.rehearsal.faults import service

ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestUnitFaultharness:
    """The unit faultharness tests."""

    @pytest.fixture(autouse=True)
    def golden_paths(self, monkeypatch):
        """The harness reads the golden files relative to the repository root."""
        monkeypatch.chdir(ROOT)

    # ---- harness ---------------------------------------------------------------

    def test_harness_constants_are_the_documented_policy(self):
        assert harness.MODEL == "recovery-model"
        assert harness.ENVIRONMENT == "production"
        assert harness.READY_SECONDS == 60.0
        assert harness.SPOOLED_SAMPLES == 50
        assert harness.FULL_TRAFFIC_PERCENT == 100
        assert harness.LABEL_NOISE_RATE == 0.05
        assert harness.INTERRUPTED_STEP_RUNS == 2
        assert harness.ROTATED_KEY != harness.WRONG_KEY

    def test_records_returns_the_first_golden_records(self):
        loaded = json.loads(
            (ROOT / "deploy/local/golden/records.json").read_text()
        )
        assert harness.Golden().records() == loaded["records"][:3]
        assert harness.Golden().records(1) == loaded["records"][:1]
        assert len(harness.Golden().records(5)) == 5

    def test_invert_negates_every_coefficient(self):
        golden = harness.Golden()
        spec = golden.specify()
        wrong = golden.invert()
        assert wrong["model_version"] == "golden-inverted"
        assert wrong["intercept"] == -spec["intercept"]
        assert wrong["coefficients"] == {
            k: -v for k, v in spec["coefficients"].items()
        }
        assert golden.specify() == spec

    def test_corrupt_appends_to_the_model_file_and_changes_its_digest(
        self, tmp_path
    ):
        folder = harness.Folder.export(
            tmp_path / "svc", harness.Golden().specify()
        )
        assert (folder.path / "serve.py").is_file()
        before = folder.digest()
        assert before.startswith("sha256:")
        broken = folder.corrupt(tmp_path / "broken")
        assert broken.path == tmp_path / "broken"
        assert broken.digest() != before
        assert folder.digest() == before
        assert (
            (broken.path / "model" / bundle.MODEL_FILE)
            .read_bytes()
            .endswith(b"tampered")
        )

    def test_an_instance_names_its_base_and_liveness(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        made = harness.Instance(process=child, port=8123, folder=pathlib.Path())
        assert made.base == "http://127.0.0.1:8123"
        assert made.alive() is False

    def test_a_fleet_kills_its_children_and_counts_strays(self):
        fleet = harness.Fleet()
        child = fleet.child("import time; time.sleep(60)")
        assert fleet.children == [child]
        assert fleet.close() == 0
        assert child.poll() is not None
        assert child.stdout.closed

    def test_a_fleet_stops_its_emulators(self, tmp_path):
        fleet = harness.Fleet()
        store = fleet.serve(mocks.Depot(tmp_path / "objects"))
        assert store.httpd is not None
        assert fleet.close() == 0
        assert store.httpd is None

    def test_interrupt_returns_the_last_acknowledged_unit(self, tmp_path):
        fleet = harness.Fleet()
        code = "import sys\nfor n in range(1000):\n    print(n, flush=True)\n"
        try:
            assert fleet.interrupt(code, tmp_path / "x", 5) == 4
            assert fleet.interrupt("pass", tmp_path / "y", 5) == -1
        finally:
            fleet.close()

    def test_predict_and_failing_report_an_unreachable_service(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        port = harness.demo.Child.unused()
        instance = harness.Instance(
            process=child, port=port, folder=pathlib.Path()
        )
        assert instance.predict() == (0, {})
        seen = instance.failing(timeout=0.3)
        assert seen.encode() == {
            "readyz": 0,
            "phase": None,
            "reason": None,
            "livez": 0,
            "predict": 0,
        }
        assert instance.boot(timeout=0.3) is None

    @staticmethod
    def run_broken_stage(kept):
        with harness.Stage("t", "fault", "here") as stage:
            kept["base"] = stage.folder
            kept["result"] = stage.result
            kept["existed"] = stage.folder.is_dir()
            stage.fleet.child("import time; time.sleep(60)")
            raise RuntimeError("scenario broke")

    def test_stage_closes_the_fleet_and_removes_the_folder_even_on_error(self):
        kept = {}
        with pytest.raises(RuntimeError, match="scenario broke"):
            self.run_broken_stage(kept)
        assert kept["existed"] is True
        assert kept["base"].name.startswith("scmle-recovery-t-")
        assert not kept["base"].exists()
        assert kept["result"].fault == "fault"
        assert kept["result"].environment == "here"
        assert kept["result"].detail["processes_still_alive_after_close"] == 0

    @pytest.mark.parametrize(
        ("livez", "readyz", "predict", "expected"),
        [
            (200, 503, 503, True),
            (0, 503, 503, False),
            (200, 200, 503, False),
            (200, 503, 200, False),
        ],
    )
    def test_unready_means_alive_but_refusing(
        self, livez, readyz, predict, expected
    ):
        verdict = harness.Verdict(livez=livez, readyz=readyz, predict=predict)
        assert verdict.unready() is expected

    def test_a_real_service_boots_and_predicts(self, tmp_path):
        folder = harness.Folder.export(
            tmp_path / "svc", harness.Golden().specify()
        )
        fleet = harness.Fleet()
        try:
            running = fleet.start(folder)
            assert running.alive()
            assert running.boot() is not None
            status, body = running.predict(2)
            assert status == 200
            assert len(body["predictions"]) == 2
        finally:
            assert fleet.close() == 0

    # ---- outages ---------------------------------------------------------------

    @staticmethod
    def passed(result):
        assert result.checks, result
        assert all(result.checks.values()), result.checks
        assert result.detail["processes_still_alive_after_close"] == 0

    def test_the_object_store_outage_recovers_without_loss(self):
        result = outages.Disconnect().run()
        self.passed(result)
        assert result.fault == "lost_object_store_access"
        assert result.environment == "local emulator + subprocess"
        measured = result.measurements[0]
        assert measured.component == "object_store"
        assert measured.lost == 0
        assert measured.rto > 0
        assert result.detail["objects"] > 0

    def test_a_metrics_outage_spools_and_drains_every_sample(self):
        result = outages.Blackout().run()
        self.passed(result)
        assert result.fault == "dependency_outage"
        measured = result.measurements[0]
        assert measured.component == "telemetry_spool"
        assert measured.lost == 0
        down = result.detail["flush_while_down"]
        assert down["sent"] == 0
        assert down["remaining"] == harness.SPOOLED_SAMPLES

    # ---- catalogue -------------------------------------------------------------

    def test_the_catalogue_maps_every_local_fault_to_its_scenario(self):
        registry = harness.Scenario.registry
        assert registry["process_kill"] is crashes.Kill
        assert registry["bad_release"] is release.Restore
        assert registry["dependency_outage"] is outages.Blackout
        assert registry["secret_rotation_recovery"] is service.Rotation
        assert set(registry) == {f.id for f in recovery.CATALOGUE if f.local}

    def test_run_all_reports_unselected_faults_as_not_run(self):
        report = harness.Scenario.rehearse(["no-such-fault"])
        statuses = {r["fault"]: r["status"] for r in report["results"]}
        assert set(statuses.values()) == {recovery.NOT_RUN}
        assert set(statuses) == {f.id for f in recovery.CATALOGUE}

    def test_run_all_runs_only_the_selected_fault(self):
        report = harness.Scenario.rehearse(["job_interruption"])
        found = {r["fault"]: r for r in report["results"]}
        assert found["job_interruption"]["status"] == recovery.PASSED
        assert found["process_kill"]["status"] == recovery.NOT_RUN
