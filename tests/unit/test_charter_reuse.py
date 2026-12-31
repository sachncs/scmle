"""Charter format 12: the reuse limits of the budget (`budget.reuse`).

A charter that fixes the limits of the reuse session on `C` needs format 12;
one without them keeps its format and its hash, because the field is written
only when set.
"""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.assurance.ledger import budget
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_charter_ingest import PINNED_HASH


class TestEdition:
    """The format a charter is stored at follows its reuse limits."""

    def test_reuse_limits_need_the_newest_format(self):
        charter = CharterContracts.make_charter(
            budget=budget.Alpha.create(
                0.05, 0.1, reuse=budget.Reuse(queries=3, budget=2)
            )
        )
        assert charter.edition == sealing.REUSE_FORMAT == 12
        assert contracts.FORMAT_VERSION == sealing.REUSE_FORMAT

    def test_a_charter_without_limits_keeps_its_format_and_hash(self):
        plain = CharterContracts.make_charter()
        assert plain.edition == 2
        assert plain.digest == PINNED_HASH
        assert "reuse" not in plain.encode()["budget"]

    def test_the_wrapper_round_trips_at_format_twelve(self, tmp_path):
        charter = CharterContracts.make_charter(
            budget=budget.Alpha.create(
                0.05, 0.1, reuse=budget.Reuse(queries=3, budget=2)
            )
        )
        path = sealing.File(path=tmp_path / "c.json").inscribe(charter, b"k")
        assert json.loads(path.read_text("utf-8"))["format"] == 12
        assert sealing.File(path=path).read(
            b"k", require_signature=True
        ).charter == (charter)

    def test_an_older_wrapper_carrying_limits_is_refused(self, tmp_path):
        charter = CharterContracts.make_charter(
            budget=budget.Alpha.create(
                0.05, 0.1, reuse=budget.Reuse(queries=3, budget=2)
            )
        )
        record = sealing.File.envelope(charter, b"k")
        record["format"] = sealing.REUSE_FORMAT - 1
        with pytest.raises(errors.ConfigError) as caught:
            sealing.File(path="c.json").check(record)
        assert str(caught.value) == (
            "charter c.json declares format 11 but its budget block carries "
            "'reuse' (the limits of the reuse session on C), which needs "
            "format 12"
        )
