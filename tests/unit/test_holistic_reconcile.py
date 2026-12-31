"""Tests for card reconciliation (N2) and the N3 and N4 report blocks."""

import dataclasses
import json

import pytest

from scmle.contracts import errors
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict


class Kit:
    """Builds a run's verdicts and the card that states them."""

    def verdicts(self) -> dict[str, verdict.Verdict]:
        return {
            "auc": verdict.Verdict(
                status=verdict.Status.PASS,
                ids=("A1",),
                axis=verdict.Axis.CORRECTNESS,
                cost=verdict.Cost.CHEAP,
                statistic=0.84,
                low=0.81,
                high=0.87,
                threshold=verdict.Floor(name="floor", value=0.7),
            ),
            "parity": verdict.Verdict(
                status=verdict.Status.PASS,
                ids=("C1",),
                axis=verdict.Axis.FAIRNESS,
                cost=verdict.Cost.CHEAP,
                statistic=0.03,
                low=0.0,
                high=0.07,
                detail={"selection": 0.41},
            ),
            "skipped": verdict.Verdict(
                status=verdict.Status.SKIPPED,
                ids=("D17",),
                axis=verdict.Axis.EVASION,
                cost=verdict.Cost.MID,
                reason="budget",
            ),
        }

    def card(
        self, recorded: dict[str, verdict.Verdict]
    ) -> list[reconcile.Statement]:
        sources = {
            name: reconcile.Source(name=name, found=found)
            for name, found in recorded.items()
        }
        return [
            reconcile.Statement.cite(
                section="performance",
                key="AUC",
                source=sources["auc"],
                field="statistic",
            ),
            reconcile.Statement.cite(
                section="performance",
                key="AUC lower",
                source=sources["auc"],
                field="low",
            ),
            reconcile.Statement.cite(
                section="fairness",
                key="parity gap",
                source=sources["parity"],
                field="high",
            ),
            reconcile.Statement.cite(
                section="fairness",
                key="selection rate",
                source=sources["parity"],
                field="selection",
            ),
        ]


class TestReconciler(Kit):
    def test_clean_card_reconciles(self):
        recorded = self.verdicts()
        found = reconcile.Reconciler().reconcile(
            self.card(recorded), reconcile.SECTIONS, recorded
        )
        assert found.outcome.status is verdict.Status.PASS
        assert found.outcome.ids == ("N2",)
        assert found.mismatches == found.missing == found.unstated == ()

    def test_stale_auc_off_by_two_hundredths_is_rejected(self):
        recorded = self.verdicts()
        card = self.card(recorded)
        card[0] = dataclasses.replace(card[0], value=card[0].value - 0.02)
        found = reconcile.Reconciler().reconcile(
            card, reconcile.SECTIONS, recorded
        )
        assert found.outcome.status is verdict.Status.FAIL
        (mismatch,) = found.mismatches
        assert mismatch.cause == "value"
        assert mismatch.found == pytest.approx(0.84)
        assert found.outcome.detail["defects"] == ["value:auc.statistic"]

    def test_missing_per_group_metrics_are_rejected(self):
        recorded = self.verdicts()
        card = [s for s in self.card(recorded) if s.section != "fairness"]
        found = reconcile.Reconciler().reconcile(
            card, reconcile.SECTIONS, recorded
        )
        assert found.unstated == ("parity",)
        assert found.outcome.status is verdict.Status.FAIL

    def test_verdict_changed_after_the_card_is_a_stale_link(self):
        recorded = self.verdicts()
        card = self.card(recorded)
        recorded["auc"] = dataclasses.replace(recorded["auc"], high=0.9)
        found = reconcile.Reconciler().reconcile(
            card, reconcile.SECTIONS, recorded
        )
        causes = {m.field: m.cause for m in found.mismatches}
        assert causes == {"statistic": "stale", "low": "stale"}

    def test_unknown_source_and_missing_field_are_rejected(self):
        recorded = self.verdicts()
        card = self.card(recorded)
        card[2] = dataclasses.replace(card[2], source="ghost")
        card[3] = dataclasses.replace(card[3], field="absent")
        found = reconcile.Reconciler().reconcile(
            card, reconcile.SECTIONS, recorded
        )
        assert {m.cause for m in found.mismatches} == {"source", "field"}

    def test_missing_section_is_rejected(self):
        recorded = self.verdicts()
        present = [s for s in reconcile.SECTIONS if s != "privacy"]
        found = reconcile.Reconciler().reconcile(
            self.card(recorded), present, recorded
        )
        assert found.missing == ("privacy",)
        assert "section:privacy" in found.outcome.detail["defects"]

    @pytest.mark.parametrize("section", ["resources", "provenance"])
    def test_missing_resources_or_provenance_is_rejected(self, section):
        recorded = self.verdicts()
        present = [s for s in reconcile.SECTIONS if s != section]
        found = reconcile.Reconciler().reconcile(
            self.card(recorded), present, recorded
        )
        assert found.missing == (section,)
        assert found.outcome.status is verdict.Status.FAIL

    def test_bar_and_per_group_gaps_are_citable(self):
        found = dataclasses.replace(
            self.verdicts()["parity"],
            threshold=verdict.Ceiling(name="parity", value=0.1),
            detail={
                "selection": 0.41,
                "rates": {"a": 0.2, "b": {"x": 0.3}},
                "worst": "a",
                "flagged": True,
            },
        )
        source = reconcile.Source(name="parity", found=found)
        assert source.read("threshold") == pytest.approx(0.1)
        assert source.read("rates.a") == pytest.approx(0.2)
        assert source.read("rates.b.x") == pytest.approx(0.3)
        assert source.read("rates") is None
        assert source.read("worst") is None
        assert source.fields() == (
            "statistic",
            "low",
            "high",
            "threshold",
            "rates.a",
            "rates.b.x",
            "selection",
        )
        skipped = reconcile.Source(
            name="skipped", found=self.verdicts()["skipped"]
        )
        assert skipped.fields() == ()

    def test_incomplete_mode_ignores_unstated_verdicts(self):
        recorded = self.verdicts()
        card = [s for s in self.card(recorded) if s.section != "fairness"]
        found = reconcile.Reconciler(complete=False).reconcile(
            card, reconcile.SECTIONS, recorded
        )
        assert found.outcome.status is verdict.Status.PASS

    def test_nothing_to_read_is_unassessable(self):
        found = reconcile.Reconciler().reconcile([], reconcile.SECTIONS, {})
        assert found.outcome.status is verdict.Status.UNASSESSABLE

    def test_citing_a_field_without_a_number_is_refused(self):
        source = reconcile.Source(
            name="skipped", found=self.verdicts()["skipped"]
        )
        with pytest.raises(errors.InputError, match="no number"):
            reconcile.Statement.cite(
                section="robustness", key="noise", source=source, field="low"
            )

    def test_statement_round_trips_and_refuses_partial_layouts(self):
        statement = self.card(self.verdicts())[0]
        back = reconcile.Statement.decode(
            json.loads(json.dumps(statement.encode()))
        )
        assert back == statement
        with pytest.raises(errors.InputError, match="statement"):
            reconcile.Statement.decode({"section": "performance"})

    def test_reconciliation_encodes_to_json(self):
        recorded = self.verdicts()
        found = reconcile.Reconciler().reconcile(
            self.card(recorded)[:1], ["performance"], recorded
        )
        layout = json.loads(json.dumps(found.encode()))
        assert layout["outcome"]["status"] == "fail"
        assert "fairness" in layout["missing"]


class TestBlocks:
    def test_datasheet_flags_missing_composition_and_pii(self):
        answers = {
            "motivation": "credit research",
            "collection": "bureau extract",
            "preprocessing": "deduplicated",
            "uses": ["scoring"],
            "distribution": "internal",
            "maintenance": "data team",
            "composition": "  ",
        }
        block = reconcile.Datasheet().check(answers)
        assert block.missing == ("composition", "pii")
        assert block.outcome.status is verdict.Status.FAIL
        assert block.outcome.ids == ("N3",)

    def test_complete_datasheet_passes_and_release_needs_anonymity(self):
        answers = {item.name: "recorded" for item in reconcile.Datasheet.items}
        del answers["anonymity"]
        assert reconcile.Datasheet().check(answers).outcome.status is (
            verdict.Status.PASS
        )
        released = reconcile.Datasheet(released=True).check(answers)
        assert released.missing == ("anonymity",)

    def test_reforms_flags_missing_leakage_and_reproducibility(self):
        answers = {item.name: "recorded" for item in reconcile.Reforms.items}
        answers["leakage"] = None
        answers["reproducibility"] = {}
        block = reconcile.Reforms().check(answers)
        assert block.missing == ("reproducibility", "leakage")
        assert block.outcome.ids == ("N4",)
        assert block.outcome.statistic == 2.0

    def test_complete_reforms_passes(self):
        answers = {item.name: "recorded" for item in reconcile.Reforms.items}
        block = reconcile.Reforms().check(answers)
        assert block.outcome.status is verdict.Status.PASS
        assert len(block.answered) == 8

    def test_block_round_trips_through_json(self):
        block = reconcile.Datasheet().check({"motivation": "why"})
        back = reconcile.Block.decode(json.loads(json.dumps(block.encode())))
        assert back == block
