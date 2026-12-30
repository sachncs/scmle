"""Golden outputs of the rehearsal package that need no running service.

The local fault scenarios, the fault harness's pure parts and the demo's
journal, fixture and client helpers. Everything that launches `scmle serve`
(the demo stages and command, the fault catalogue and its service, crash,
outage and release faults) drives `scmle.serving`, which is deferred: see
test_artifactsdeferred.py.
"""

import json
import pathlib
import urllib.request

import pandas

from scmle.contracts import reliability
from scmle.governance import registry
from scmle.rehearsal.demo import client
from scmle.rehearsal.demo import fixture
from scmle.rehearsal.demo import journal
from scmle.rehearsal.faults import harness
from scmle.rehearsal.local_faults import executor
from scmle.rehearsal.local_faults import interruptions
from scmle.rehearsal.local_faults import resources
from scmle.rehearsal.local_faults import workspace

ROOT = pathlib.Path(__file__).resolve().parents[3]
# Fields of emitted evidence that carry the clock or a process id.
CLOCK = (
    "timestamp",
    "created",
    "observed",
    "seconds",
    "elapsed",
    "pid",
    "started",
    "finished",
    "latency",
    "duration",
    "at",
    "time",
)


class TestLocalFaults:
    @staticmethod
    def facts(artifacts):
        return [
            {"kind": item.kind, "record": json.loads(item.content)}
            for item in artifacts
        ]

    def test_scenarios(self, golden, tmp_path):
        runner = executor.Executor(root=tmp_path / "faults")
        found = {
            scenario.value: golden.outcome(
                lambda chosen=scenario: self.facts(runner.execute(chosen))
            )
            for scenario in reliability.Contingency
        }
        found["refused"] = golden.outcome(runner.execute, "timeout")
        golden.check("rehearsallocalfaults", found, masked=CLOCK)

    def test_parts(self, golden, tmp_path):
        space = workspace.Workspace(root=tmp_path / "w")
        made = space.artifact(
            reliability.Contingency.TIMEOUT,
            "kind",
            "seen",
            {"b": 1, "a": "é"},
        )
        space.write(tmp_path / "w" / "r.json", {"b": 2, "a": 1})
        golden.check(
            "rehearsalparts",
            {
                "artifact": [made.kind, json.loads(made.content)],
                "written": (tmp_path / "w" / "r.json").read_text(),
                "unreachable": golden.outcome(
                    interruptions.Interruptions.unreachable
                ),
                "cap": [
                    resources.Resources.cap(b"x"),
                    golden.outcome(
                        resources.Resources.cap,
                        b"x" * (resources.DISK_BUDGET_BYTES + 1),
                    ),
                ],
                "ration": [
                    resources.Resources.ration(bytearray(1)),
                    golden.outcome(
                        resources.Resources.ration,
                        bytearray(resources.MEMORY_BUDGET_BYTES + 1),
                    ),
                ],
            },
            masked=CLOCK,
        )


class TestHarness:
    def test_harness(self, golden, tmp_path, monkeypatch):
        monkeypatch.chdir(ROOT)
        service = tmp_path / "service"
        (service / "model").mkdir(parents=True)
        (service / "model" / "pipeline.joblib").write_bytes(b"model")
        before = harness.Folder(path=service).digest()
        reference = harness.Golden()
        golden.check(
            "rehearsalharness",
            {
                "records": reference.records(2),
                "specify": reference.specify(),
                "invert": reference.invert(),
                "digest": before,
                "unready": [
                    harness.Verdict(
                        livez=200, readyz=503, predict=503
                    ).unready(),
                    harness.Verdict(
                        livez=200, readyz=200, predict=200
                    ).unready(),
                ],
                "constants": [
                    harness.MODEL,
                    harness.ENVIRONMENT,
                    harness.READY_SECONDS,
                    harness.SPOOLED_SAMPLES,
                    harness.FULL_TRAFFIC_PERCENT,
                    harness.LABEL_NOISE_RATE,
                    harness.INTERRUPTED_STEP_RUNS,
                ],
            },
        )


class TestDemo:
    def test_demo(self, golden):
        transcript = journal.Transcript()
        empty = transcript.passed
        transcript.record("prepare", 0.0, True, rows=4)
        transcript.record("score", 0.0, False, reason="refused")
        release = registry.Release(
            model="churn",
            version=4,
            registered_at="2026-10-20T00:00:00",
            metrics={},
            config={},
            run_id="r",
            path="churn/v4",
            content_id="a" * 64,
            signed=True,
        )
        handler = client.Authenticator("tok", ("http://a/",))
        inside = urllib.request.Request("http://a/x")
        outside = urllib.request.Request("http://b/x")
        handler.http_request(inside)
        handler.http_request(outside)
        golden.check(
            "rehearsaldemo",
            {
                "empty": empty,
                "transcript": transcript.encode(),
                "passed": transcript.passed,
                "sanction": fixture.Fixture().sanction(
                    release, "fine", "report.json"
                ),
                "headers": [
                    inside.get_header("Authorization"),
                    outside.get_header("Authorization"),
                ],
                "authenticate": client.Authenticator.install(
                    {}, ("http://a/",)
                ),
                "anchor": client.Child.anchor({}),
                "serialize": client.Endpoint.serialize(
                    pandas.DataFrame({1: [1.5, 2.0], "b": ["x", "y"]})
                ),
                "constants": [
                    fixture.MODEL,
                    fixture.TARGET,
                    fixture.MINIMUM_ROC_AUC,
                    fixture.EXPECTED_SAMPLES,
                    fixture.PROMOTED_VERSION,
                ],
            },
            masked=(*CLOCK, "approved", "signature"),
        )
