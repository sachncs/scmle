"""The exact record of a claims-audit verification."""

from scmle.artifacts.claims_audit import verdict


class TestMutationVerdict:
    """The mutation verdict tests."""

    def test_a_verification_writes_every_key(self):
        findings = (
            verdict.Finding(name="hash", status=verdict.PASS, detail="matches"),
            verdict.Finding(
                name="plot", status=verdict.SKIPPED, detail="absent"
            ),
            verdict.Finding(
                name="score", status=verdict.FAIL, detail="differs"
            ),
        )

        record = verdict.Verification(
            directory="runs/a", findings=findings
        ).encode()

        assert record == {
            "directory": "runs/a",
            "ok": False,
            "passed": 1,
            "findings": [
                {"name": "hash", "status": "pass", "detail": "matches"},
                {"name": "plot", "status": "skipped", "detail": "absent"},
                {"name": "score", "status": "fail", "detail": "differs"},
            ],
        }

    def test_a_verification_without_failures_is_ok(self):
        findings = (
            verdict.Finding(name="hash", status=verdict.PASS, detail="matches"),
        )

        record = verdict.Verification(
            directory="runs/b", findings=findings
        ).encode()

        assert record["ok"] is True
        assert record["passed"] == 1
