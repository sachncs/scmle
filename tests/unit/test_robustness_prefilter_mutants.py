"""Targeted tests for the stability stage's records, notes and checks."""

import types

from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import prefilter
from scmle.assurance.robustness import stability
from scmle.contracts import qualification
from scmle.runtime import randomness
from tests.unit.test_robustness_prefilter import RobustnessPrefilter


class TestRobustnessPrefilterMutants:
    """The robustness prefilter mutants tests."""

    @staticmethod
    def make_row(column, rejected):
        return types.SimpleNamespace(
            column=column,
            statistic=1.5,
            p_value=0.25,
            effect=0.5,
            rejected=rejected,
        )

    def test_feature_checks_put_rejected_columns_first_and_keep_their_seed_index(
        self,
    ):
        shift_result = types.SimpleNamespace(
            features=(
                self.make_row("a", False),
                self.make_row("b", True),
                self.make_row("c", False),
            )
        )

        checks = prefilter.Prefilter(
            compute=None, requested=False, rows=40, seed=7
        ).shifts(shift_result)

        assert [c.identifier for c in checks] == [
            "f6-shift-feature:b",
            "f6-shift-feature:a",
            "f6-shift-feature:c",
        ]
        assert [c.decision for c in checks] == [
            qualification.Decision.WARN,
            qualification.Decision.PASS,
            qualification.Decision.PASS,
        ]
        assert [c.seeds for c in checks] == [
            randomness.Stream(
                seed=7, component=prefilter.FEATURE_SHIFT_ID, index=1
            ).path(),
            randomness.Stream(
                seed=7, component=prefilter.FEATURE_SHIFT_ID, index=0
            ).path(),
            randomness.Stream(
                seed=7, component=prefilter.FEATURE_SHIFT_ID, index=2
            ).path(),
        ]
        assert all(
            c.n == 40 and c.subset is qualification.Subset.EXPLORATION
            for c in checks
        )

    def test_feature_checks_are_capped(self):
        rows = tuple(self.make_row(f"c{i}", False) for i in range(300))
        checks = prefilter.Prefilter(
            compute=None, requested=False, rows=1, seed=0
        ).shifts(types.SimpleNamespace(features=rows))
        assert len(checks) == prefilter.MAX_FEATURE_ROWS

    def test_the_applied_stage_records_every_field_and_the_fragile_reason(
        self,
        tmp_path,
    ):
        result, stage = RobustnessPrefilter.run(
            True, directory=RobustnessPrefilter.gating(tmp_path)
        )

        record = result.confirmation.second["rule"]
        found = stage.found
        assert record["name"] == prefilter.FILTER_ID
        assert record["requested"] is True
        assert record["applied"] is True
        assert record["gate"] == certificates.Authority.GATING.value
        assert record["thresholds"] == stability.DEFAULT_RULE.encode()
        assert record["assessed"] == [f.name for f in found.findings]
        assert record["fragile"] == sorted(found.fragile) == ["o"]
        assert record["note"] == stage.note
        assert set(record) == {
            "name",
            "requested",
            "applied",
            "gate",
            "thresholds",
            "assessed",
            "fragile",
            "note",
        }
        reasons = result.confirmation.second["withdrawn"]
        assert len(reasons) == 1
        (reason,) = reasons.values()
        by_name = {f.name: f for f in found.findings}
        assert (
            reason == f"fragile across the declared grid: {by_name['o'].reason}"
        )
        assert "1 of 2 survivors withdrawn as fragile" in stage.note

    def test_a_not_applied_note_appends_the_rule_note_in_parentheses(self):
        loose = stability.Thresholds(agreement=0.5, band=0.9, exclusion=0.5)
        stage = RobustnessPrefilter.run(True, rule=loose)[1]

        found = stage.found
        assert found.note and not found.store_note
        assert stage.note.endswith(
            f"fragile verdicts are warnings ({found.note})"
        )
