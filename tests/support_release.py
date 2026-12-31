"""Recorded responses and a release candidate for the gate and live tests."""

import copy
import json
import pathlib

from scmle.deploy import gate
from scmle.deploy import livetests
from scmle.deploy import observation
from scmle.deploy import parity
from scmle.governance import registry

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "deploy" / "local" / "golden"
RECORDED = ROOT / "tests" / "fixtures" / "cloud" / "staging-http.json"
KEY = "release-test-signing-key"
COMMIT = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
CONTAINER = "sha256:" + "c" * 64
OTHER_CONTAINER = "sha256:" + "d" * 64
CONFIG = "sha256:" + "e" * 64
SCAN_REPORT = "sha256:" + "f" * 64
NOW = "2026-11-05T10:00:00+00:00"


class SupportRelease:
    """The support release helpers."""

    @staticmethod
    def recorded(model_digest=None):
        text = RECORDED.read_text(encoding="utf-8")
        document = json.loads(text)
        if model_digest is not None:
            text = text.replace(document["model_digest"], model_digest)
        return copy.deepcopy(json.loads(text))

    @staticmethod
    def fetch_from(document):
        """A fetch that answers from the recorded exchanges and nothing else."""
        labels = {f"Bearer {v}": k for k, v in document["tokens"].items()}
        table = {
            (e["method"], e["path"], e["auth"]): e
            for e in document["exchanges"]
        }

        def fetch(method, path, headers, body):
            auth = labels.get(headers.get("Authorization", ""), "none")
            found = table.get((method, path, auth))
            if found is None:
                return livetests.Response(status=404, headers={}, body=b"{}")
            raw = found["body"]
            data = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
            return livetests.Response(
                status=found["status"], headers=found["headers"], body=data
            )

        return fetch

    @staticmethod
    def target(document=None, **changes):
        document = document or SupportRelease.recorded()
        values = {
            "environment": "staging",
            "source_commit": COMMIT,
            "container_digest": CONTAINER,
            "model_digest": document["model_digest"],
            "token": document["tokens"]["valid"],
            "base_url": document["base_url"],
            "read_only_token": document["tokens"]["readonly"],
        }
        values.update(changes)
        return livetests.Target(**values)

    @staticmethod
    def golden():
        loaded = parity.Goldens.load(GOLDEN)
        return loaded, parity.Goldens.read(GOLDEN / "expected.json")

    @staticmethod
    def run_live(document=None, **changes):
        document = document or SupportRelease.recorded()
        loaded, expected = SupportRelease.golden()
        return livetests.Session(
            fetch=SupportRelease.fetch_from(document),
            target=SupportRelease.target(document, **changes),
        ).check(loaded, expected)

    @staticmethod
    def version(signed=True):
        return registry.Release(
            model="churn",
            version=3,
            registered_at=NOW,
            metrics={},
            config={},
            run_id="run-1",
            path="churn/v3",
            content_id="9" * 64,
            signed=signed,
        )

    @staticmethod
    def approval(**changes):
        values = {
            "model": "churn",
            "version": 3,
            "content": "9" * 64,
            "reviewer": "reviewer-1",
            "decision": registry.Verdict.APPROVED,
            "reason": "evidence reviewed",
            "evidence": ("ticket-17",),
            "approved": NOW,
            "independent": True,
        }
        values.update(changes)
        return registry.Sanction(**values).sign(KEY)

    @staticmethod
    def seen(**changes):
        values = {
            "provider": "aws",
            "service": "serve",
            "revision": "serve:12",
            "image_digest": CONTAINER,
            "ready": True,
            "traffic": (observation.Traffic(revision="serve:12", percent=100),),
            "observed": NOW,
        }
        values.update(changes)
        return observation.Observation(**values)

    @staticmethod
    def candidate(environment="staging", **changes):
        document = SupportRelease.recorded()
        checks = tuple(
            SupportRelease.run_live(document, environment=environment)
        )
        values = {
            "environment": environment,
            "provider": "aws",
            "commit": COMMIT,
            "model": SupportRelease.version(),
            "reported": document["model_digest"],
            "approval": SupportRelease.approval(),
            "container": CONTAINER,
            "digest": CONFIG,
            "requester": "author",
            "approver": "release-manager",
            "approved": NOW,
            "scan": gate.Scan(
                digest=CONTAINER, passed=True, report=SCAN_REPORT
            ),
            "checks": checks,
            "observation": SupportRelease.seen(),
        }
        values.update(changes)
        return gate.Candidate(**values)

    @staticmethod
    def staging_record():
        decision = gate.Decision.certify(
            SupportRelease.candidate("staging"), KEY, NOW
        )
        assert decision.allowed, decision.reasons
        return decision.record
