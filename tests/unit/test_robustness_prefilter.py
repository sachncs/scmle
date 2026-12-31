"""The stability filter as a pre-registered second stage of the confirmation."""

import json

import numpy
import pandas

from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
from scmle.assurance.robustness import prefilter
from scmle.assurance.robustness import qualify
from scmle.assurance.robustness import report
from scmle.assurance.robustness import stability
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_ledger_governed import LedgerGoverned
from tests.unit.test_robustness_qualify import RICH
from tests.unit.test_robustness_qualify_mutants import RobustnessQualifyMutants

SEED = 1


class RobustnessPrefilter:
    """Fixtures and helpers the robustness prefilter tests share."""

    @staticmethod
    def world(seed, rows=500):
        """A stable effect (s), an outlier-driven one (o) and noise (n)."""
        rng = numpy.random.default_rng(seed)
        s, o = rng.normal(size=rows), rng.normal(size=rows)
        y = 0.6 * s + rng.normal(size=rows)
        hit = rng.choice(rows, 25, replace=False)
        side = rng.choice([-1.0, 1.0], 25)
        o[hit] = side * 8
        y[hit] = side * 6 + 0.5 * rng.normal(size=25)
        frame = pandas.DataFrame({"s": s, "o": o, "n": rng.normal(size=rows)})
        return frame, pandas.Series(y)

    @staticmethod
    def stage_for(
        features, target, requested, reference=None, rule=None, **extra
    ):
        def compute(columns):
            return qualify.Stage(
                features=features,
                codes=target,
                survivors=list(columns),
                multiclass=False,
                choices=RICH,
                seed=SEED,
                permutations=20,
                reference=reference,
                candidates=list(features.columns),
                **{} if rule is None else {"rule": rule},
                **extra,
            ).run()

        return prefilter.Prefilter(compute, requested, len(features), SEED)

    @staticmethod
    def run(
        requested, tmp_path=None, reference=None, rule=None, directory=None
    ):
        features, target = RobustnessPrefilter.world(SEED)
        cfeatures, ctarget = RobustnessPrefilter.world(100 + SEED)
        extra = {} if directory is None else {"directory": directory}
        stage = RobustnessPrefilter.stage_for(
            features, target, requested, reference, rule, **extra
        )
        result = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=LedgerGoverned.locate(cfeatures, ctarget),
            run_dir=tmp_path,
            stage=stage,
        )
        return result, stage

    @staticmethod
    def gating(tmp_path):
        """A folder holding a stability certificate current for this code.

        Built here, not read from the shipped store, so a stale shipped file
        (checked by the certification tests) cannot turn the gate descriptive.
        """
        directory = tmp_path / "certificates"
        directory.mkdir()
        RobustnessQualifyMutants.certified_store(directory, shift_too=False)
        return directory


class TestRobustnessPrefilter:
    """The robustness prefilter tests."""

    @staticmethod
    def tiers(result):
        return {
            result.ledger.hypotheses[c.identifier].spec.column: c.tier.value
            for c in result.confirmation.claims
        }

    def test_a_fragile_planted_effect_is_not_tested_on_c(self, tmp_path):
        result, stage = RobustnessPrefilter.run(
            True, tmp_path, directory=RobustnessPrefilter.gating(tmp_path)
        )

        assert stage.found.gate is certificates.Authority.GATING
        assert {f.name: f.status for f in stage.found.findings} == {
            "s": stability.STABLE,
            "o": stability.FRAGILE,
        }
        assert self.tiers(result) == {"s": "confirmed", "o": "unverified"}
        tested = {
            c.identifier.split(":")[0] for c in result.confirmation.checks
        }
        fragile_id = next(
            h.identifier
            for h in result.ledger.survivors()
            if h.spec.column == "o"
        )
        assert fragile_id not in tested
        stage_two = result.confirmation.second
        assert set(stage_two["withdrawn"]) == {fragile_id}
        assert stage_two["rule"]["applied"] is True
        assert (
            stage_two["rule"]["thresholds"] == stability.DEFAULT_RULE.encode()
        )
        assert stage.applied and stage.note.startswith("applied before C")
        claims = json.loads((tmp_path / confirm.CLAIMS_FILE).read_text())
        assert claims["second"]["family_sha256"] == stage_two["family_sha256"]

    def test_without_the_charter_request_the_fragile_effect_is_still_tested(
        self,
    ):
        result, stage = RobustnessPrefilter.run(False)

        assert result.confirmation.second is None
        assert not stage.applied
        assert stage.note.startswith("not applied: the charter does not ask")
        tested = {
            c.identifier.split(":")[0] for c in result.confirmation.checks
        }
        assert len(tested) == 2
        assert self.tiers(result)["s"] == "confirmed"
        assert (
            report.Stability(found=stage.found, note=stage.note)
            .encode()["confirmation_filter"]
            .startswith("not applied")
        )

    def test_stability_results_are_wealth_free_ledger_diagnostics(self):
        result = RobustnessPrefilter.run(False)[0]

        ledger = result.ledger
        ids = {c.identifier for c in ledger.diagnostics}
        assert {"f6-stability:s", "f6-stability:o"} <= ids
        assert all(
            c.subset.value == "X" and c.tier.value == "unverified"
            for c in ledger.diagnostics
        )

    def test_shift_results_are_diagnostics_when_a_reference_exists(
        self, tmp_path
    ):
        features, target = RobustnessPrefilter.world(SEED)
        reference = features.copy()
        reference["s"] = reference["s"] + 1.5
        cfeatures, ctarget = RobustnessPrefilter.world(100 + SEED)
        stage = RobustnessPrefilter.stage_for(
            features, target, False, reference=reference
        )
        result = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=LedgerGoverned.locate(cfeatures, ctarget),
            run_dir=tmp_path,
            stage=stage,
        )

        ids = {c.identifier for c in result.ledger.diagnostics}
        assert {"f6-shift-feature:s", "f6-shift-feature:n"} <= ids
        assert "f6-shift-c2st" in ids and "f6-shift-mmd" in ids
        row = next(
            c
            for c in result.ledger.diagnostics
            if c.identifier == "f6-shift-feature:s"
        )
        assert row.decision.value == "warn" and row.p_value < 0.01
        loaded = type(result.ledger).load(
            tmp_path / "hypothesis_ledger.jsonl",
            expected_head=result.ledger.head,
        )
        assert [c.identifier for c in loaded.diagnostics] == [
            c.identifier for c in result.ledger.diagnostics
        ]
        assert loaded.wealth == result.ledger.wealth

    def test_diagnostics_spend_no_wealth(self):
        plain = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=RobustnessPrefilter.world(SEED)[0],
            target=RobustnessPrefilter.world(SEED)[1],
            classification=False,
            source=None,
            run_dir=None,
        )
        result = RobustnessPrefilter.run(False)[0]
        assert result.ledger.wealth == plain.ledger.wealth
        assert len(result.ledger.diagnostics) > len(plain.ledger.diagnostics)

    def test_thresholds_other_than_the_certified_rule_never_withdraw(self):
        loose = stability.Thresholds(agreement=0.5, band=0.9, exclusion=0.5)
        result, stage = RobustnessPrefilter.run(True, rule=loose)

        assert stage.found.gate is certificates.Authority.DESCRIPTIVE
        assert "differ from the certified" in stage.found.note
        assert not stage.applied
        assert stage.note.startswith("requested but not applied")
        assert result.confirmation.second["withdrawn"] == {}
        assert (
            result.confirmation.second["rule"]["thresholds"] == loose.encode()
        )
        document = report.Stability(found=stage.found, note=stage.note).encode()
        assert document["rule"] == loose.encode()
        assert document["certificate"]["note"] == stage.found.note

    def test_a_missing_certificate_means_a_warning_not_a_withdrawal(
        self, tmp_path
    ):
        features, target = RobustnessPrefilter.world(SEED)
        cfeatures, ctarget = RobustnessPrefilter.world(100 + SEED)
        stage = RobustnessPrefilter.stage_for(
            features, target, True, directory=tmp_path
        )
        result = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=LedgerGoverned.locate(cfeatures, ctarget),
            run_dir=None,
            stage=stage,
        )
        assert stage.found.gate is certificates.Authority.DESCRIPTIVE
        assert (
            not stage.applied and "no current passing certificate" in stage.note
        )
        assert result.confirmation.second["withdrawn"] == {}
