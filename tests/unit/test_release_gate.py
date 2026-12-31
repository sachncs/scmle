"""Live checks and the promotion gate against recorded responses.

The HTTP exchanges in tests/fixtures/cloud/staging-http.json are shaped by
the documented service contract; none was captured from a cloud.
"""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.deploy import gate
from scmle.deploy import livetests
import scmle.deploy.record
from scmle.governance import registry
from tests import support_release


class ReleaseGate:
    """Fixtures and helpers the release gate tests share."""

    @staticmethod
    def mutate(path, method, auth, **fields):
        document = support_release.SupportRelease.recorded()
        for item in document["exchanges"]:
            if (item["path"], item["method"], item["auth"]) == (
                path,
                method,
                auth,
            ):
                for key, value in fields.items():
                    if key == "body_update":
                        item["body"].update(value)
                    else:
                        item[key] = value
        return document


SEEDED = {
    "health: not ready": (
        ReleaseGate.mutate(
            "/readyz", "GET", "none", status=503, body_update={"ready": False}
        ),
        "health",
    ),
    "health: other model": (
        ReleaseGate.mutate(
            "/health",
            "GET",
            "valid",
            body_update={"artifact_digest": "sha256:" + "1" * 64},
        ),
        "health",
    ),
    "schema: no digest": (
        ReleaseGate.mutate("/schema", "GET", "valid", status=503),
        "schema",
    ),
    "schema: other model": (
        ReleaseGate.mutate(
            "/schema",
            "GET",
            "valid",
            body_update={"artifact_digest": "sha256:" + "1" * 64},
        ),
        "schema",
    ),
    "inference: other model": (
        ReleaseGate.mutate(
            "/predict",
            "POST",
            "valid",
            body_update={"artifact_digest": "sha256:" + "1" * 64},
        ),
        "inference",
    ),
    "inference: error": (
        ReleaseGate.mutate("/predict", "POST", "valid", status=500),
        "inference",
    ),
    "security: anonymous predict allowed": (
        ReleaseGate.mutate("/predict", "POST", "none", status=200),
        "security",
    ),
    "security: forged token allowed": (
        ReleaseGate.mutate("/predict", "POST", "forged", status=200),
        "security",
    ),
    "security: anonymous schema allowed": (
        ReleaseGate.mutate("/schema", "GET", "none", status=200),
        "security",
    ),
    "security: traceback leaked": (
        ReleaseGate.mutate(
            "/predict",
            "POST",
            "none",
            body={"error": "Traceback (most recent call last)"},
        ),
        "security",
    ),
    "security: read-only token reaches predict": (
        ReleaseGate.mutate("/predict", "POST", "readonly", status=200),
        "security",
    ),
    "security: no challenge header": (
        ReleaseGate.mutate(
            "/predict",
            "POST",
            "none",
            headers={"content-type": "application/json"},
        ),
        "security",
    ),
}


MODEL_FAILURES = {
    "unsigned": (
        {"model": support_release.SupportRelease.version(signed=False)},
        "unsigned",
    ),
    "unapproved": ({"approval": None}, "has no approval"),
    "rejected": (
        {
            "approval": support_release.SupportRelease.approval(
                decision=registry.Verdict.REJECTED
            )
        },
        "rejected by the reviewer",
    ),
    "not independent": (
        {
            "approval": support_release.SupportRelease.approval(
                independent=False
            )
        },
        "independent review",
    ),
    "other bundle": (
        {"approval": support_release.SupportRelease.approval(content="8" * 64)},
        "does not match bundle identity",
    ),
    "other version": (
        {"approval": support_release.SupportRelease.approval(version=2)},
        "does not match",
    ),
    "forged": (
        {
            "approval": dataclasses.replace(
                support_release.SupportRelease.approval(), signature="00" * 32
            )
        },
        "valid signature",
    ),
}


SCAN_FAILURES = {
    "no scan": ({"scan": None}, "no scan result"),
    "failed scan": (
        {
            "scan": gate.Scan(
                digest=support_release.CONTAINER,
                passed=False,
                report=support_release.SCAN_REPORT,
            )
        },
        "did not pass",
    ),
    "scan of another image": (
        {
            "scan": gate.Scan(
                digest=support_release.OTHER_CONTAINER,
                passed=True,
                report=support_release.SCAN_REPORT,
            )
        },
        "different image",
    ),
    "no approver": ({"approver": ""}, "no approver"),
    "self approval": ({"approver": "author"}, "requested the release"),
    "short commit": ({"commit": "abc"}, "full commit hash"),
    "unknown environment": ({"environment": "prod"}, "unknown environment"),
    "bad model digest": ({"reported": "latest"}, "model_digest"),
}


class TestReleaseGate:
    """The release gate tests."""

    @staticmethod
    def named(results):
        return {r.name: r for r in results}

    def test_the_recorded_staging_responses_pass_every_live_check(self):
        results = support_release.SupportRelease.run_live()
        assert [r.name for r in results] == list(livetests.CHECK_NAMES)
        assert all(r.passed for r in results), [r.problems for r in results]
        assert all(r.commit == support_release.COMMIT for r in results)
        assert all(r.digests["evidence"].startswith("sha256:") for r in results)

    def test_the_evidence_digest_is_repeatable_and_tracks_the_exchange(self):
        first = self.named(support_release.SupportRelease.run_live())
        again = self.named(support_release.SupportRelease.run_live())
        assert {k: v.digests["evidence"] for k, v in first.items()} == {
            k: v.digests["evidence"] for k, v in again.items()
        }
        document = support_release.SupportRelease.recorded()
        for item in document["exchanges"]:
            if item["path"] == "/livez":
                item["body"] = {"status": "alive", "uptime": 1}
        changed = self.named(support_release.SupportRelease.run_live(document))
        health = changed["health"].digests["evidence"]
        assert health != first["health"].digests["evidence"]
        schema = changed["schema"].digests["evidence"]
        assert schema == first["schema"].digests["evidence"]

    @pytest.mark.parametrize("name", sorted(SEEDED))
    def test_each_seeded_live_failure_fails_its_check_only(self, name):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:812.
        # Enforces website/src/learn/when-things-go-wrong.html:363.
        document, failing = SEEDED[name]
        results = self.named(support_release.SupportRelease.run_live(document))
        assert not results[failing].passed
        assert results[failing].problems
        assert all(r.passed for k, r in results.items() if k != failing)

    def test_shifted_probabilities_fail_inference(self):
        document = support_release.SupportRelease.recorded()
        for item in document["exchanges"]:
            if item["path"] == "/predict" and item["auth"] == "valid":
                item["body"]["probabilities"][0][1] += 0.01
        result = self.named(support_release.SupportRelease.run_live(document))[
            "inference"
        ]
        assert not result.passed and "record 0" in result.problems[0]

    def test_a_plain_http_url_fails_the_security_check_unless_loopback(self):
        assert not self.named(
            support_release.SupportRelease.run_live(
                base_url="http://staging.example.test"
            )
        )["security"].passed
        assert self.named(
            support_release.SupportRelease.run_live(
                base_url="http://localhost:8000"
            )
        )["security"].passed

    def test_check_results_round_trip_and_refuse_unknown_fields(self):
        result = support_release.SupportRelease.run_live()[0]
        assert livetests.Check.decode(result.encode()) == result
        with pytest.raises(errors.ConfigError):
            livetests.Check.decode({**result.encode(), "extra": 1})

    def test_http_fetch_refuses_a_relative_url(self):
        with pytest.raises(errors.ConfigError):
            livetests.Transport.open("staging.example.test")

    # ---- the gate ----------------------------------------------------------

    def test_a_complete_staging_release_is_admitted_and_certified_with_a_record(
        self,
    ):
        candidate = support_release.SupportRelease.candidate("staging")
        assert gate.Decision.admit(candidate, support_release.KEY).allowed
        decision = gate.Decision.certify(
            candidate, support_release.KEY, support_release.NOW
        )
        assert decision.allowed and decision.reasons == ()
        record = decision.record
        assert record.verify(support_release.KEY)
        assert (record.commit, record.digests["container"]) == (
            support_release.COMMIT,
            support_release.CONTAINER,
        )
        assert record.digests["model"] == candidate.reported
        assert record.digests["config"] == support_release.CONFIG
        assert record.approver == "release-manager"
        assert set(dict(record.evidence)) == set(livetests.CHECK_NAMES)
        assert record.revision == "serve:12"

    def test_a_record_round_trips_and_detects_tampering(self, tmp_path):
        record = support_release.SupportRelease.staging_record()
        path = tmp_path / "staging.json"
        record.write(path)
        again = scmle.deploy.record.Record.read(path)
        assert again == record and again.verify(support_release.KEY)
        assert not again.verify("another-key")
        forged = dataclasses.replace(again, approver="someone-else")
        assert not forged.verify(support_release.KEY)
        assert again.digest() == record.digest() != forged.digest()

    def test_a_record_refuses_malformed_fields(self):
        record = support_release.SupportRelease.staging_record()
        with pytest.raises(errors.ConfigError):
            dataclasses.replace(record, commit="abc123")
        with pytest.raises(errors.ConfigError):
            dataclasses.replace(
                record, digests={**record.digests, "container": "repo:latest"}
            )
        with pytest.raises(errors.ConfigError):
            dataclasses.replace(record, environment="local")
        with pytest.raises(errors.ConfigError):
            scmle.deploy.record.Record.decode(
                {**record.encode(), "schema_version": 9}
            )

    @staticmethod
    def refused(candidate, expected, certify=False):
        step = gate.Decision.certify if certify else gate.Decision.admit
        decision = step(candidate, support_release.KEY)
        assert not decision.allowed
        assert decision.record is None
        assert any(expected in reason for reason in decision.reasons), (
            decision.reasons
        )
        return decision

    @pytest.mark.parametrize("name", sorted(MODEL_FAILURES))
    @pytest.mark.parametrize("environment", ["staging", "production"])
    def test_a_bad_model_is_refused_at_every_step(self, name, environment):
        changes, expected = MODEL_FAILURES[name]
        staging = (
            {"record": support_release.SupportRelease.staging_record()}
            if environment == "production"
            else {}
        )
        candidate = support_release.SupportRelease.candidate(
            environment, **changes, **staging
        )
        self.refused(candidate, expected)
        self.refused(candidate, expected, certify=True)

    @pytest.mark.parametrize("name", sorted(SCAN_FAILURES))
    def test_missing_or_failed_pre_deploy_evidence_is_refused(self, name):
        # Enforces docs/DECISIONS.md:201.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:795.
        # Enforces website/src/learn/decisions.html:73.
        # Enforces website/src/learn/when-things-go-wrong.html:356-357.
        changes, expected = SCAN_FAILURES[name]
        base = support_release.SupportRelease.candidate("staging")
        self.refused(dataclasses.replace(base, **changes), expected)

    def test_missing_evidence_is_never_a_pass(self):
        full = support_release.SupportRelease.candidate("staging")
        for name in livetests.CHECK_NAMES:
            fewer = tuple(c for c in full.checks if c.name != name)
            self.refused(
                dataclasses.replace(full, checks=fewer),
                f"live check {name} is missing",
                certify=True,
            )
        self.refused(
            dataclasses.replace(full, checks=()), "is missing", certify=True
        )
        self.refused(
            dataclasses.replace(full, observation=None),
            "was not read",
            certify=True,
        )

    @pytest.mark.parametrize("name", livetests.CHECK_NAMES)
    def test_a_failed_live_check_blocks_the_record(self, name):
        full = support_release.SupportRelease.candidate("staging")
        failed = tuple(
            dataclasses.replace(c, passed=False, problems=("seeded",))
            if c.name == name
            else c
            for c in full.checks
        )
        decision = self.refused(
            dataclasses.replace(full, checks=failed),
            f"live check {name} failed: seeded",
            certify=True,
        )
        assert len(decision.reasons) == 1

    def test_evidence_from_another_build_is_refused(self):
        full = support_release.SupportRelease.candidate("staging")
        for field, value in (
            ("commit", "0" * 40),
            ("container", support_release.OTHER_CONTAINER),
            ("environment", "production"),
            ("model", "sha256:" + "5" * 64),
        ):
            stale = tuple(
                dataclasses.replace(
                    c,
                    **(
                        {field: value}
                        if field in ("commit", "environment")
                        else {"digests": {**c.digests, field: value}}
                    ),
                )
                for c in full.checks
            )
            self.refused(
                dataclasses.replace(full, checks=stale),
                "different build",
                certify=True,
            )

    def test_the_platform_must_show_the_candidate_running(self):
        full = support_release.SupportRelease.candidate("staging")
        self.refused(
            dataclasses.replace(
                full,
                observation=support_release.SupportRelease.seen(
                    image_digest=support_release.OTHER_CONTAINER
                ),
            ),
            "not " + support_release.CONTAINER,
            certify=True,
        )
        self.refused(
            dataclasses.replace(
                full,
                observation=support_release.SupportRelease.seen(ready=False),
            ),
            "not report the service ready",
            certify=True,
        )
        self.refused(
            dataclasses.replace(
                full,
                observation=support_release.SupportRelease.seen(provider="gcp"),
            ),
            "another provider",
            certify=True,
        )

    def test_production_needs_a_matching_signed_staging_record(self):
        staged = support_release.SupportRelease.staging_record()
        good = support_release.SupportRelease.candidate(
            "production", record=staged
        )
        assert gate.Decision.certify(
            good, support_release.KEY, support_release.NOW
        ).allowed
        self.refused(
            support_release.SupportRelease.candidate("production"),
            "needs a staging deployment record",
        )
        forged = dataclasses.replace(staged, approver="intruder")
        self.refused(
            support_release.SupportRelease.candidate(
                "production", record=forged
            ),
            "signature is not valid",
        )
        for field, value, expected in (
            (
                "container",
                support_release.OTHER_CONTAINER,
                "different container digest",
            ),
            ("commit", "0" * 40, "different commit"),
            ("model", "sha256:" + "2" * 64, "different model digest"),
        ):
            changes = (
                {field: value}
                if field == "commit"
                else {"digests": {**staged.digests, field: value}}
            )
            other = dataclasses.replace(staged, **changes).signed(
                support_release.KEY
            )
            self.refused(
                support_release.SupportRelease.candidate(
                    "production", record=other
                ),
                expected,
            )
        thin = dataclasses.replace(staged, evidence=staged.evidence[:2]).signed(
            support_release.KEY
        )
        self.refused(
            support_release.SupportRelease.candidate("production", record=thin),
            "staging evidence is missing",
        )
        again = dataclasses.replace(staged, environment="production").signed(
            support_release.KEY
        )
        self.refused(
            support_release.SupportRelease.candidate(
                "production", record=again
            ),
            "not for staging",
        )

    def test_a_staging_record_signed_with_another_key_is_refused(self):
        other = dataclasses.replace(
            support_release.SupportRelease.staging_record()
        ).signed("some-other-key")
        self.refused(
            support_release.SupportRelease.candidate(
                "production", record=other
            ),
            "signature is not valid",
        )

    def test_every_reason_is_reported_not_only_the_first(self):
        # Enforces docs/CLI.md:244.
        # Enforces docs/GLOSSARY.md:701.
        # Enforces website/src/learn/glossary.html:351.
        # Enforces website/src/pages/docs/cli.astro:141.
        decision = gate.Decision.admit(
            support_release.SupportRelease.candidate(
                "staging",
                model=support_release.SupportRelease.version(signed=False),
                approval=None,
                scan=None,
                approver="author",
            ),
            support_release.KEY,
        )
        assert len(decision.reasons) >= 4
        assert (
            gate.Decision.admit(
                support_release.SupportRelease.candidate("staging"),
                support_release.KEY,
            ).encode()["allowed"]
            is True
        )

    def test_an_unusable_signing_key_never_certifies(self):
        decision = gate.Decision.certify(
            support_release.SupportRelease.candidate("staging"),
            "",
            support_release.NOW,
        )
        assert not decision.allowed and decision.record is None
