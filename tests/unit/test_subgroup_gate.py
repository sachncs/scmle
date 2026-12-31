"""The subgroup family gates or only describes, by its certificate."""

import json

from scmle.causal.identification import certified
from scmle.causal.identification.run import analysis
from scmle.causal.identification.run import strata
from tests.unit.test_identification_run import BUDGET
from tests.unit.test_identification_run import GATES
from tests.unit.test_identification_run import NAMED
from tests.unit.test_identification_subgroups import IdentificationSubgroups

EFFECTS = {"g1": 2.0, "g2": 0.0, "g3": 0.0}


class TestSubgroupGate:
    """The subgroup gate tests."""

    @staticmethod
    def certificate(path, **entry):
        body = {
            "method_hash": certified.Gate.fingerprint(strata.Strata.stratify),
            "passed": True,
            "min_certified_rows": 200,
        }
        body.update(entry)
        path.write_text(json.dumps({"gates": {certified.SUBGROUP_GATE: body}}))
        return path

    def test_without_a_certificate_the_family_is_descriptive(self, tmp_path):
        # Enforces website/src/pages/docs/qualification.astro:123.
        gate = certified.Gate.decide(
            strata.Strata.stratify, tmp_path / "none.json"
        )
        assert gate.status == certified.DESCRIPTIVE
        assert "no subgroup certificate" in gate.reason

    def test_a_passing_current_certificate_makes_the_family_gating(
        self, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:52.
        gate = certified.Gate.decide(
            strata.Strata.stratify, self.certificate(tmp_path / "c.json")
        )
        assert gate.status == certified.GATING and gate.rows == 200

    def test_a_failed_or_stale_certificate_is_descriptive(self, tmp_path):
        # Enforces website/src/pages/docs/causal-decision.astro:41.
        missed = self.certificate(tmp_path / "m.json", passed=False)
        stale = self.certificate(tmp_path / "s.json", method_hash="0" * 64)
        assert (
            certified.Gate.decide(strata.Strata.stratify, missed).status
            == certified.DESCRIPTIVE
        )
        gate = certified.Gate.decide(strata.Strata.stratify, stale)
        assert gate.status == certified.DESCRIPTIVE and "stale" in gate.reason

    def test_the_report_carries_the_gate_and_the_certified_size(self):
        spec = IdentificationSubgroups.subgroup_spec(EFFECTS)
        x, c = (
            IdentificationSubgroups.world(1500, 1, EFFECTS),
            IdentificationSubgroups.world(1500, 2, EFFECTS),
        )
        out = IdentificationSubgroups.go(spec, x, c)
        found = out.documents["identification_report.json"]["subgroups"]
        assert found["gate"]["status"] == certified.DESCRIPTIVE
        summary = out.documents["causal_claims.json"]["subgroups"]
        assert summary["gate"] == certified.DESCRIPTIVE
        assert "descriptive" in found["statement_gate"]

    def test_naming_the_gate_among_the_certified_ones_makes_it_gating(self):
        spec = IdentificationSubgroups.subgroup_spec(EFFECTS)
        x, c = (
            IdentificationSubgroups.world(1500, 1, EFFECTS),
            IdentificationSubgroups.world(1500, 2, EFFECTS),
        )
        out = analysis.Identification(
            spec=spec, x=x, budget=BUDGET, seed=0
        ).identify(
            c, attestors=NAMED, certified=(*GATES, certified.SUBGROUP_GATE)
        )
        found = out.documents["identification_report.json"]["subgroups"]
        assert found["gate"]["status"] == certified.GATING
        sizes = {r["value"]: r["certified_size"] for r in found["hypotheses"]}
        assert sizes == {
            "g1": True,
            "g2": True,
            "g3": True,
        }  # about 500 rows each

    def test_the_gate_never_changes_the_tier(self):
        # Enforces website/src/pages/docs/causal-decision.astro:65.
        # Enforces website/src/pages/docs/qualification.astro:123.
        spec = IdentificationSubgroups.subgroup_spec(EFFECTS)
        x, c = (
            IdentificationSubgroups.world(1500, 1, EFFECTS),
            IdentificationSubgroups.world(1500, 2, EFFECTS),
        )
        plain = IdentificationSubgroups.go(spec, x, c)
        gated = analysis.Identification(
            spec=spec, x=x, budget=BUDGET, seed=0
        ).identify(
            c, attestors=NAMED, certified=(*GATES, certified.SUBGROUP_GATE)
        )
        assert plain.decision == gated.decision
