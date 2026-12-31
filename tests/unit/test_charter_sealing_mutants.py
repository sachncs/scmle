"""Pins the format boundaries and the write call of the charter envelope."""

from pathlib import Path

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts


class TestCharterSealingMutants:
    """The charter sealing mutants tests."""

    @staticmethod
    def accepted(record):
        sealing.File(path="c.json").check(record)

    @staticmethod
    def refused(record):
        with pytest.raises(errors.ConfigError) as caught:
            sealing.File(path="c.json").check(record)
        return str(caught.value)

    def test_the_current_format_is_readable_and_the_next_one_is_not(self):
        self.accepted({"format": contracts.FORMAT_VERSION})
        message = self.refused({"format": contracts.FORMAT_VERSION + 1})
        assert message == (
            f"charter c.json has format {contracts.FORMAT_VERSION + 1}; this "
            f"version reads formats up to {contracts.FORMAT_VERSION}"
        )

    def test_a_block_is_accepted_in_the_format_that_introduced_it(self):
        self.accepted(
            {
                "format": sealing.CAUSAL_FORMAT,
                "charter": {"estimand": {"causal": {"x": 1}}},
            }
        )
        self.accepted(
            {
                "format": sealing.CONFIRMATION_COVERAGE_FORMAT,
                "charter": {"uncertainty": {"confirmatory": True}},
            }
        )
        self.accepted(
            {
                "format": sealing.SUBGROUP_FORMAT,
                "charter": {
                    "estimand": {"causal": {"subgroups": [], "attestors": []}}
                },
            }
        )
        for name in ("entity", "reconcile"):
            self.accepted(
                {
                    "format": sealing.INGEST_ENTITY_FORMAT,
                    "charter": {"ingest": {name: {"x": 1}}},
                }
            )

    def test_a_block_is_refused_one_format_before_it_was_introduced(self):
        assert "needs format 4" in self.refused(
            {"format": 3, "charter": {"estimand": {"causal": {"x": 1}}}}
        )
        assert "needs format 11" in self.refused(
            {
                "format": 10,
                "charter": {"uncertainty": {"confirmatory": True}},
            }
        )
        assert "need format 9" in self.refused(
            {
                "format": 8,
                "charter": {"estimand": {"causal": {"subgroups": []}}},
            }
        )
        for name in ("entity", "reconcile"):
            message = self.refused(
                {"format": 7, "charter": {"ingest": {name: {}}}}
            )
            assert message == (
                f"charter c.json declares format 7 but its ingest block carries "
                f"{name!r}, which needs format 8"
            )

    def test_each_later_causal_field_is_named_in_the_refusal(self):
        for name in ("subgroups", "attestors", "attestations"):
            record = {
                "format": 8,
                "charter": {"estimand": {"causal": {name: []}}},
            }
            assert self.refused(record) == (
                "charter c.json declares format 8 but its causal block carries "
                f"{[name]}, which need format 9"
            )
        record = {
            "format": 8,
            "charter": {
                "estimand": {"causal": {"attestations": 1, "subgroups": 1}}
            },
        }
        assert "['subgroups', 'attestations']" in self.refused(record)

    def test_the_write_call_names_the_encoding_and_the_newline(
        self, tmp_path, monkeypatch
    ):
        seen = {}
        original = Path.write_text

        def spy(self, data, *args, **kwargs):
            seen.update(kwargs)
            seen["args"] = args
            return original(self, data, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", spy)
        sealing.File(path=tmp_path / "c.json").inscribe(
            CharterContracts.make_charter(), "k"
        )
        assert seen == {"args": (), "encoding": "utf-8", "newline": "\n"}
