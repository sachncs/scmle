"""C7 runs no table custody seals for stage D."""

import math

import pytest

from benchmarks import acceptance
from benchmarks.evidence import budget
from benchmarks.evidence import custody
from benchmarks.evidence import quality
from benchmarks.evidence.budget import practice
from benchmarks.evidence.refusal import openml
from scmle.contracts import errors


class TestEvidenceBudgetCustody:
    """The evidence budget custody tests."""

    @staticmethod
    def every():
        found = [("quality", t) for ids in quality.TASKS.values() for t in ids]
        return found + [("refusal", t) for t in openml.EXTRA]

    def test_no_real_table_is_sealed_for_acceptance(self):
        sealed = custody.sealed()
        for source, ident in budget.tables():
            assert budget.locate(source, ident) not in sealed, (source, ident)

    def test_only_the_sealed_tables_are_left_out(self):
        sealed = custody.sealed()
        kept = [t for t in self.every() if budget.locate(*t) not in sealed]
        assert budget.tables() == kept
        assert len(kept) < len(self.every())

    def test_a_sealed_table_is_refused_before_it_runs(self):
        source, ident = next(
            t for t in self.every() if budget.locate(*t) in custody.sealed()
        )
        with pytest.raises(errors.InputError):
            budget.attempt(0, source, ident, practice.ROOT, 0.0)

    def test_stored_runs_on_sealed_tables_are_reported(self):
        source, ident = next(
            t for t in self.every() if budget.locate(*t) in custody.sealed()
        )
        document = {
            "real": {"runs": [{"source": source, "id": ident, "pass": 0}]},
            "realcode": budget.realcode(),
            "realsettings": budget.realsettings(),
        }
        found = budget.problems(document)
        assert any("sealed for acceptance" in p for p in found), found

    def test_the_queued_passes_can_reach_the_floor(self):
        variables = acceptance.load()
        least = variables[budget.VARIABLE].rule.minimum(
            variables["alpha"].value
        )
        assert math.ceil(least / len(budget.tables())) <= budget.PASSES
