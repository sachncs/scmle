"""Guarantees of docs/TRAIL.md that no other test enforced."""

import shutil

import pytest

from scmle.contracts import signing
from scmle.trail import trace
from tests.unit import test_trail


class TestDocTrail:
    """The doc trail tests."""

    @pytest.fixture
    def folder(self, tmp_path):
        """A writable copy of the committed trail folder."""
        target = tmp_path / "trail"
        shutil.copytree(test_trail.EVIDENCE / "trail", target)
        return target

    @pytest.mark.parametrize(
        "change", [{"decision": "rejected"}, {"independent": False}]
    )
    def test_a_rejected_or_dependent_approval_is_an_unapproved_step(
        self, folder, change
    ):
        """Enforces docs/TRAIL.md:66 (rejected, not independent).

        Also enforces website/src/learn/trail.html:29.
        """
        path = folder / "retained/registry/audit.jsonl"
        rows = test_trail.Trail.audit_rows(folder)
        record = test_trail.Trail.promotion_row(rows)["approval_record"]
        record.update(change)
        record.pop("signature")
        record["signature"] = signing.Signer(
            key=test_trail.KEYS["reviewer"]
        ).mac(record)
        test_trail.Trail.write_rows(path, rows)
        report = test_trail.Trail.reseal(folder)
        assert trace.UNAPPROVED in test_trail.Trail.kinds(report)
        assert trace.UNSIGNED not in test_trail.Trail.kinds(report)
