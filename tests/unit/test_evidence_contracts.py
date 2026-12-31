"""Tests for deterministic release evidence contracts."""

import pytest

from scmle.contracts import evidence


class TestEvidenceContracts:
    """The evidence contracts tests."""

    @staticmethod
    def make_record(
        criterion: str = "quality.contracts",
        result: evidence.Outcome = evidence.Outcome.PASS,
        decision: evidence.Disposition = evidence.Disposition.ACCEPTED,
    ) -> evidence.Record:
        """Builds a representative release evidence record."""
        return evidence.Record(
            criterion=criterion,
            claim="structured curation findings are persisted",
            scope={"release": "beta", "area": "data"},
            inputs={"dataset": "sha256:dataset"},
            command="uv run pytest tests/unit/test_evidence_contracts.py",
            artifact={
                "path": "curation_report.json",
                "digest": "sha256:report",
            },
            result=result,
            reviewer="independent-reviewer",
            observed="2026-10-20T12:00:00+00:00",
            limitations=(
                "This fixture does not prove external connector behavior.",
            ),
            decision=decision,
        )

    def test_record_round_trips_and_index_is_deterministic(self):
        index = evidence.Index(
            [self.make_record("z.last"), self.make_record("a.first")]
        )

        assert [record.criterion for record in index.ordered()] == [
            "a.first",
            "z.last",
        ]
        assert (
            evidence.Record.decode(self.make_record().encode())
            == self.make_record()
        )
        assert index.ready()
        assert (
            index.canonize()
            == evidence.Index(
                [self.make_record("a.first"), self.make_record("z.last")]
            ).canonize()
        )

    def test_signed_index_round_trips_and_rejects_tampering(self):
        index = evidence.Index([self.make_record()])
        signature = index.sign("evidence-key")

        assert signature
        assert index.verify("evidence-key")
        restored = evidence.Index.decode(index.encode())
        assert restored.verify("evidence-key")
        assert restored.encode() == index.encode()
        restored.records["quality.contracts"] = evidence.Record.decode(
            {**self.make_record().encode(), "claim": "tampered claim"}
        )
        assert not restored.verify("evidence-key")

    def test_signed_index_cannot_be_changed(self):
        index = evidence.Index([self.make_record()])
        index.sign("evidence-key")

        with pytest.raises(ValueError, match="signed evidence index"):
            index.register(self.make_record("second"))

    def test_index_rejects_duplicate_and_pending_records(self):
        index = evidence.Index([self.make_record()])

        with pytest.raises(ValueError, match="duplicate"):
            index.register(self.make_record())

        blocked = evidence.Index(
            [
                self.make_record(
                    result=evidence.Outcome.FAIL,
                    decision=evidence.Disposition.BLOCKED,
                )
            ]
        )
        assert not blocked.ready()
        assert [item.criterion for item in blocked.pending()] == [
            "quality.contracts"
        ]

    @pytest.mark.parametrize("observed", ["2026-10-20T12:00:00", "not-a-time"])
    def test_record_requires_aware_timestamp(self, observed):
        with pytest.raises(ValueError):
            evidence.Record(
                **{
                    **self.make_record().encode(),
                    "result": evidence.Outcome.PASS,
                    "decision": evidence.Disposition.ACCEPTED,
                    "observed": observed,
                }
            )
