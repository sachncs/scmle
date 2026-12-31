"""Behaviour of the demo's transcript, fixture, client and command line."""

import json
import pathlib
import re
import select
import subprocess
import sys
import urllib.request

import pandas
import pytest

import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.deploy import mocks
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import provenance
from scmle.governance import registry
from scmle.rehearsal.demo import client
from scmle.rehearsal.demo import command
from scmle.rehearsal.demo import fixture
from scmle.rehearsal.demo import journal
from scmle.rehearsal.demo import stages
from scmle.serving.server import web

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "deploy" / "local" / "golden"
DATA = ROOT / "deploy" / "local" / "data"
ROW = {"age": 52.0, "balance": 2300.0, "plan": "pro"}
# Seconds `client.Child.halt` may take: 15 s for a terminated service to exit,
# then 15 s more after a kill.
HALT_SECONDS = 30.0
# The two tests below that spawn services took 5.57 s together (3.63 s and
# 1.94 s, pytest --durations) on a 12-core arm64 Mac shared with other
# agents, at 1-minute load average 83. They were not measured on an idle
# machine. The time is scaled once to the worst load average seen while
# these tests ran (150 / 83), and four times that is the allowance, so a
# slow run under load passes while a hang fails.
MEASURED_SECONDS = 5.57
MEASURED_LOAD = 83.0
WORST_LOAD = 150.0
SERVING_SECONDS = 4 * MEASURED_SECONDS * WORST_LOAD / MEASURED_LOAD
# Hang guard for a test that spawns services: the readiness the client may
# wait out, the halts, and the work at worst load. A test past it fails with
# the services' stderr instead of hanging the suite.
SPAWNED_SECONDS = int(
    fixture.READY_TIMEOUT_SECONDS + HALT_SECONDS + SERVING_SECONDS
)


# A grandchild that outlives the service and keeps its stderr open: the
# service's own output must come back within `client.DRAIN_SECONDS` of the
# stop (the 15 s halt is the only other wait), never after the grandchild.
ORPHAN_SECONDS = 120
DRAIN_GUARD_SECONDS = int(HALT_SECONDS + 2 * client.DRAIN_SECONDS + 10)


# ---- command ---------------------------------------------------------------


class Fake:
    """Stands in for the stages that train, so the run's wiring shows."""

    def __init__(self, drill):
        self.calls = []
        self.drill = drill

    def patch(self, monkeypatch, tmp_path):
        def prepare(live):
            self.calls.append("prepare")
            live.transcript.record("train and evaluate", 0.0, ok=True)
            return {"service": tmp_path / "s", "golden_service": tmp_path / "g"}

        def mirror(live, store, service):
            self.calls.append(("mirror", store.base.startswith("http://")))
            return tmp_path / "f"

        def serve(live, fetched):
            self.calls.append("serve")
            return client.Endpoint(base="http://x"), None, 1.0

        def note(name):
            def step(*args, **kwargs):
                self.calls.append(name)

            return step

        monkeypatch.setattr(stages.Live, "prepare", prepare)
        monkeypatch.setattr(stages.Live, "mirror", mirror)
        monkeypatch.setattr(stages.Live, "serve", serve)
        for name in ("score", "corroborate", "reject", "instrument"):
            monkeypatch.setattr(stages.Live, name, note(name))
        monkeypatch.setattr(stages.Live, "rollback", lambda live: self.drill)


GOOD_DRILL = {
    "rolled_back": True,
    "champion_before_rollback": 2,
    "champion_after_rollback": 1,
    "serves_restored_model": True,
    "audit_has_rollback_check": True,
}


class TestUnitDemoclient:
    """The unit democlient tests."""

    @pytest.fixture(scope="module")
    def golden(self):
        return parity.Model(spec=parity.Goldens.load(GOLDEN).spec).handwrite()

    @pytest.fixture(scope="module")
    def running(self, golden, tmp_path_factory):
        folder = tmp_path_factory.mktemp("bundle") / "b"
        golden.save(folder)
        loaded = scmle.artifacts.bundle.Bundle.load(folder, trusted=True)
        adapter = web.Service(loaded)
        adapter.start()
        yield adapter
        adapter.stop()

    @pytest.fixture(scope="module")
    def service(self, golden, tmp_path_factory):
        folder = tmp_path_factory.mktemp("service") / "service"
        return packaging.Service.scaffold(
            golden, folder, key=fixture.DEMO_SIGNING_KEY
        )

    @pytest.fixture
    def depot(self, tmp_path):
        made = mocks.Depot(tmp_path / "store")
        made.start()
        yield made
        made.stop()

    @pytest.fixture
    def sink(self, tmp_path):
        made = mocks.Collector(tmp_path / "metrics.jsonl")
        made.start()
        yield made
        made.stop()

    @staticmethod
    def reap(processes):
        """Stops spawned services and prints the tail of each one's stderr.

        Printed output shows in the report of a failing test, so a service that
        never answered leaves its reason there. Each wait is bounded.
        """
        for child in processes:
            item = child.process
            if item.poll() is None:
                item.terminate()
            try:
                output = item.communicate(timeout=HALT_SECONDS / 2)[1]
            except subprocess.TimeoutExpired:
                # handled: a service deaf to SIGTERM is killed
                item.kill()
                output = item.communicate(timeout=HALT_SECONDS / 2)[1]
            tail = (output or b"").decode(errors="replace")[-2000:]
            print(
                f"service {item.pid} exited {item.returncode}; stderr:\n{tail}"
            )

    # ---- journal ---------------------------------------------------------------

    def test_an_empty_transcript_has_not_passed(self):
        log = journal.Transcript()
        assert log.passed is False
        assert log.encode() == {"passed": False, "steps": []}

    def test_a_transcript_records_and_prints_each_step(self, capsys):
        log = journal.Transcript(stream=sys.stdout)
        log.record("first", 0.0, True, rows=3)
        output = capsys.readouterr().out
        assert re.match(
            r"\[ok\] first \(\d+(\.\d+)?s\)\n      rows: 3\n", output
        )
        assert log.passed is True
        log.record("second", 0.0, False)
        assert "[FAIL] second" in capsys.readouterr().out
        assert log.passed is False
        record = log.encode()
        assert [s["name"] for s in record["steps"]] == ["first", "second"]
        assert record["steps"][0]["detail"] == {"rows": 3}
        assert record["steps"][1]["ok"] is False

    # ---- fixture ---------------------------------------------------------------

    def test_fixture_constants_are_the_published_demo_values(self):
        assert fixture.DEMO_SIGNING_KEY.endswith("published-fixture")
        assert fixture.MODEL == "churn"
        assert fixture.TARGET == "churned"
        assert fixture.MINIMUM_ROC_AUC == 0.8
        assert fixture.EXPECTED_SAMPLES == 4
        assert fixture.PROMOTED_VERSION == 2
        assert fixture.FAST_OPTIONS["seed"] == 7
        assert fixture.FAST_OPTIONS["search"].leaders == 0

    def test_now_is_an_iso_utc_second(self):
        assert re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", fixture.Fixture.now()
        )

    def test_sanction_approves_one_version_with_the_demo_key(self):
        record = registry.Release(
            model="churn",
            version=4,
            registered_at=fixture.Fixture.now(),
            metrics={},
            config={},
            run_id="r",
            path="churn/v4",
            content_id="a" * 64,
            signed=True,
        )
        made = fixture.Fixture().sanction(record, "fine", "report.json")
        assert (made.model, made.version, made.content) == (
            "churn",
            4,
            "a" * 64,
        )
        assert made.reviewer == "demo-reviewer"
        assert made.decision is registry.Verdict.APPROVED
        assert made.evidence == ("report.json",)
        made.validate(
            "churn", 4, "a" * 64, signing_key=fixture.DEMO_SIGNING_KEY
        )

    # ---- client ----------------------------------------------------------------

    def test_the_authenticator_adds_a_token_only_to_listed_services(self):
        handler = client.Authenticator("tok", ("http://a/",))
        inside = urllib.request.Request("http://a/x")
        outside = urllib.request.Request("http://b/x")
        assert handler.http_request(inside) is inside
        assert inside.get_header("Authorization") == "Bearer tok"
        handler.http_request(outside)
        assert outside.get_header("Authorization") is None
        assert client.Authenticator.handler_order == 100

    def test_authenticate_installs_a_token_only_with_a_secret(self):
        assert client.Authenticator.install({}, ("http://a/",)) is False
        try:
            assert client.Authenticator.install(
                {"SCMLE_AUTH_HS256_SECRET": "s" * 32}, ("http://a/",)
            )
        finally:
            urllib.request.install_opener(None)

    def test_retrieve_and_post_return_errors_as_statuses(self, running):
        endpoint = client.Endpoint(base=running.address)
        status, body = endpoint.get("/readyz")
        assert status == 200
        assert body["ready"] is True
        assert endpoint.get("/nope")[0] == 404
        status, body = endpoint.post("/predict", {"records": [ROW]})
        assert (status, body["predictions"]) == (200, [1])
        assert endpoint.post("/predict", {"records": []})[0] == 400

    def test_settle_reports_readiness_or_a_dead_process(self, running):
        endpoint = client.Endpoint(base=running.address)
        assert endpoint.settle(timeout=5.0) >= 0.0
        done = subprocess.Popen([sys.executable, "-c", "pass"])
        done.wait()
        assert endpoint.settle(client.Child(process=done), timeout=5.0) is None
        closed = client.Endpoint(
            base=f"http://127.0.0.1:{client.Child.unused()}"
        )
        assert closed.settle(timeout=0.3) is None

    def test_halt_stops_a_process(self):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stderr=subprocess.PIPE,
        )
        client.Child(process=child).halt()
        assert child.returncode is not None
        assert child.stderr.closed

    def test_unused_finds_a_bindable_port(self):
        port = client.Child.unused()
        assert 0 < port < 65536

    def test_sync_and_download_round_trip_a_folder(self, depot, tmp_path):
        folder = tmp_path / "up"
        (folder / "deep").mkdir(parents=True)
        (folder / "a.txt").write_bytes(b"alpha")
        (folder / "deep" / "b.bin").write_bytes(b"beta")
        store = client.Endpoint(base=depot.address)
        etags = store.sync(folder, "models/x")
        assert sorted(etags) == ["a.txt", "deep/b.bin"]
        assert etags["a.txt"] == provenance.Digest.of(b"alpha")
        back = tmp_path / "down"
        store.download("models/x", etags, back)
        assert (back / "deep" / "b.bin").read_bytes() == b"beta"
        with pytest.raises(errors.ArtifactError):
            store.download("models/x", {"a.txt": "sha256:" + "0" * 64}, back)

    def test_serialize_gives_string_keys(self):
        frame = pandas.DataFrame({1: [2], "b": ["x"]})
        assert client.Endpoint.serialize(frame) == [{"1": 2, "b": "x"}]

    def test_footprint_reads_a_resident_size(self):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        try:
            size = client.Child(process=child).footprint()
            assert size is None or size > 0
        finally:
            child.kill()
            child.wait()

    def test_measure_reports_latency_percentiles(self, running):
        found = client.Endpoint(base=running.address).measure([ROW], 5)
        assert found["requests"] == 5.0
        assert sorted(found) == [
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "requests",
        ]
        assert 0 < found["p50_ms"] <= found["p95_ms"] <= found["p99_ms"]

    def test_measure_refuses_a_failed_request(self, running):
        with pytest.raises(
            errors.ScmleError, match="measurement request 0 failed: 422"
        ):
            client.Endpoint(base=running.address).measure([{"age": 1.0}], 3)

    def test_push_sends_typed_samples(self, sink):
        accepted = client.Endpoint(base=sink.address).push(
            {
                "latency_x": (1.0, "ms"),
                "memory_y": (2.0, "MiB"),
                "drift_z": (0.0, "bool"),
            },
            "v9",
        )
        assert accepted == 3
        kinds = [s["kind"] for s in sink.samples()]
        assert kinds == ["latency", "memory", "drift"]
        assert sink.samples()[0]["labels"] == {
            "model": "churn",
            "model_version": "v9",
        }

    def test_unready_raises_the_tail_of_stderr(self):
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('x' * 900 + 'END')",
            ],
            stderr=subprocess.PIPE,
        )
        child.wait()
        with pytest.raises(errors.ArtifactError) as caught:
            client.Child(process=child).unready()
        assert str(caught.value).endswith("END")
        assert str(caught.value).startswith("not ready: None; stderr tail: ")
        assert (
            len(str(caught.value).partition("stderr tail: ")[2]) == client.TAIL
        )
        child.stderr.close()

    @pytest.mark.timeout(DRAIN_GUARD_SECONDS)
    def test_unready_does_not_wait_for_a_descendant_holding_stderr(self):
        script = (
            "import subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', "
            f"'import time; time.sleep({ORPHAN_SECONDS})']); "
            "sys.stderr.write('checksum mismatch'); sys.stderr.flush(); "
            "time.sleep(600)"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", script], stderr=subprocess.PIPE
        )
        try:
            # The service has written once its stderr turns readable.
            assert select.select([child.stderr], [], [], ORPHAN_SECONDS)[0]
            with pytest.raises(errors.ArtifactError) as caught:
                client.Child(process=child).unready("load failed")
        finally:
            child.kill()
            child.wait()
            child.stderr.close()
        assert str(caught.value).endswith("checksum mismatch")
        assert child.returncode is not None

    # ---- stages that need no training ------------------------------------------

    def test_mirror_round_trips_a_service_folder(
        self, service, depot, tmp_path
    ):
        live = stages.Live(workdir=tmp_path)
        log = live.transcript
        store = client.Endpoint(base=depot.address)
        fetched = live.mirror(store, service)
        assert fetched == tmp_path / "fetched-service"
        assert provenance.Digest.directory(
            fetched / "model"
        ) == provenance.Digest.directory(service / "model")
        step = log.steps[0]
        assert step.name == "object store round trip"
        assert step.ok is True
        assert step.detail["objects"] > 0
        live.mirror(store, service)
        assert log.steps[1].ok is True

    @pytest.mark.timeout(SPAWNED_SECONDS)
    def test_serve_score_and_instrument_a_service(
        self, service, sink, tmp_path
    ):
        live = stages.Live(workdir=tmp_path, data=DATA)
        log = live.transcript
        processes = live.children
        try:
            endpoint, process, startup = live.serve(service)
            assert processes == [process]
            assert startup > 0
            assert log.steps[0].ok is True
            assert log.steps[0].detail["artifact_digest"].startswith("sha256:")
            live.score(endpoint, service)
            scored = log.steps[1]
            assert scored.name == "predict (online and batch)"
            assert scored.detail["online_matches_bundle"] is True
            assert scored.detail["batch_matches_bundle"] is True
            assert scored.detail["same_digest"] is True
            assert scored.ok is True
            live.instrument(
                endpoint=endpoint,
                child=process,
                sink=client.Endpoint(base=sink.address),
                rolled=True,
                startup=startup,
            )
            measured = log.steps[2]
            assert measured.ok is True
            assert measured.detail["samples_in_sink"] == 4
            assert sink.samples()[-1]["value"] == 1.0
        finally:
            self.reap(processes)

    def test_reject_sees_damaged_copies_never_ready(self, service, tmp_path):
        live = stages.Live(workdir=tmp_path)
        log = live.transcript
        live.reject(service)
        step = log.steps[0]
        assert step.ok is True
        for label in ("corrupted", "unsigned"):
            assert step.detail[label]["livez"] == 200
            assert step.detail[label]["readyz"] == 503
            assert step.detail[label]["predict"] == 503
            assert step.detail[label]["reason"]

    @pytest.mark.timeout(SPAWNED_SECONDS)
    def test_corroborate_checks_golden_parity(self, service):
        live = stages.Live(workdir=pathlib.Path())
        log = live.transcript
        processes = live.children
        try:
            live.corroborate(service)
        finally:
            self.reap(processes)
        assert len(processes) == 1
        assert log.steps[0].name == "golden-record parity"
        assert log.steps[0].ok is True

    def test_run_wires_every_stage_and_records_the_drill(
        self, monkeypatch, tmp_path
    ):
        fake = Fake(GOOD_DRILL)
        fake.patch(monkeypatch, tmp_path)
        log = command.Run(workdir=tmp_path).perform()
        assert fake.calls == [
            "prepare",
            ("mirror", True),
            "serve",
            "score",
            "corroborate",
            "reject",
            "instrument",
        ]
        assert [s.name for s in log.steps] == [
            "train and evaluate",
            "monitor and rollback drill",
        ]
        assert log.passed is True

    @pytest.mark.parametrize(
        "change",
        [
            {"rolled_back": False},
            {"champion_before_rollback": 1},
            {"champion_after_rollback": 2},
            {"serves_restored_model": False},
            {"audit_has_rollback_check": False},
        ],
    )
    def test_a_drill_that_misses_any_check_fails(
        self, monkeypatch, tmp_path, change
    ):
        Fake({**GOOD_DRILL, **change}).patch(monkeypatch, tmp_path)
        assert command.Run(workdir=tmp_path).perform().steps[-1].ok is False

    def test_a_stage_that_raises_stops_the_run_in_the_transcript(
        self, monkeypatch, tmp_path
    ):
        def broken(*args, **kwargs):
            raise OSError("disk")

        monkeypatch.setattr(stages.Live, "prepare", broken)
        log = command.Run(
            workdir=tmp_path, store="http://s", metrics="http://m"
        ).perform()
        assert [s.name for s in log.steps] == ["demo stopped"]
        assert log.steps[0].detail["error"] == "OSError('disk')"
        assert log.passed is False

    def test_main_writes_the_transcript_and_returns_its_verdict(
        self, monkeypatch, tmp_path, capsys
    ):
        def prepare(rehearsal):
            rehearsal.transcript.record("prepared", 0.0, ok=True)

        monkeypatch.setattr(stages.Rehearsal, "prepare", prepare)
        assert (
            command.Action.main(
                sys.stdout, ["prepare", "--workdir", str(tmp_path / "w")]
            )
            == 0
        )
        written = json.loads(
            (tmp_path / "w" / "transcript-prepare.json").read_text()
        )
        assert written["passed"] is True
        assert "DEMO PASSED" in capsys.readouterr().out
        monkeypatch.setattr(
            command.Run, "perform", lambda action: journal.Transcript()
        )
        assert (
            command.Action.main(
                sys.stdout, ["run", "--workdir", str(tmp_path / "r")]
            )
            == 1
        )
        assert "DEMO FAILED" in capsys.readouterr().out
        seen = []

        def verify(action):
            seen.append((action.api, action.golden, action.metrics))
            return journal.Transcript()

        monkeypatch.setattr(command.Verify, "perform", verify)
        assert (
            command.Action.main(
                sys.stdout,
                [
                    "verify",
                    "--workdir",
                    str(tmp_path / "v"),
                    "--api-url",
                    "http://a",
                    "--golden-api-url",
                    "http://g",
                    "--metrics-url",
                    "http://m",
                ],
            )
            == 1
        )
        assert seen == [("http://a", "http://g", "http://m")]

    def test_verify_stops_when_the_services_are_not_ready(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(client.Endpoint, "settle", lambda endpoint: None)
        log = command.Verify(
            api="http://a",
            golden="http://g",
            workdir=tmp_path,
            data=DATA,
            metrics="http://m",
        ).perform()
        assert [(s.name, s.ok) for s in log.steps] == [
            ("services ready", False)
        ]
