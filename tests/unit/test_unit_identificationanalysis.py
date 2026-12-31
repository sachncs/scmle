"""Select, estimate, falsify and tier one chartered causal claim."""

import dataclasses

import pandas
import pytest

from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.causal.identification import battery
from scmle.causal.identification import select
from scmle.causal.identification import tier
from scmle.causal.identification.run import adjustment
from scmle.causal.identification.run import analysis
from scmle.causal.identification.run import estimator
from scmle.causal.identification.run import exogeneity
from scmle.causal.identification.run import panel
from tests.unit.test_identification_run import IdentificationRun

BUDGET = budget.Alpha.create(0.05, 0.1)
ASSUMPTIONS = ("unconfoundedness_given:a,b", "positivity", "no_interference")


class Stub(estimator.Estimator):
    """A fixed estimate; settings come from class attributes."""

    name = "backdoor_aipw"
    prepare_error = None
    refuse_with = None
    estimate_error = None
    controls_error = None
    tests = ()

    def prepare(self):
        if self.prepare_error:
            raise ValueError(self.prepare_error)
        self.design = {"stub": True}
        self.refusal = self.refuse_with

    def estimate(self, c, level):
        if self.estimate_error:
            raise ValueError(self.estimate_error)
        return estimator.Est(
            estimate=1.0, se=0.1, low=0.8, high=1.2, n=len(c), detail={"k": 1}
        )

    def controls(self, c, level):
        if self.controls_error:
            raise ValueError(self.controls_error)
        return list(self.tests)

    # The stub stands in for backdoor_aipw, so it answers that strategy's
    # gates, caveats and adjustment check.
    gates = adjustment.Backdoor.gates

    def unsupported(self, control):
        return adjustment.Backdoor.unsupported(self, control)

    def checked(self, plan):
        return adjustment.Backdoor.checked(self, plan)


class TestUnitIdentificationanalysis:
    """The unit identificationanalysis tests."""

    @staticmethod
    def block(**changes):
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": ASSUMPTIONS,
            "strategies": ("backdoor_aipw",),
        }
        values.update(changes)
        return causal.Question(**values)

    @pytest.fixture
    def stubbed(self, monkeypatch):
        monkeypatch.setitem(
            estimator.Estimator.strategies, "backdoor_aipw", Stub
        )
        return Stub

    def test_the_gate_tables_are_pinned(self):
        assert {
            name: strategy.gates.interval
            for name, strategy in estimator.Estimator.strategies.items()
        } == {
            "backdoor_aipw": "coverage_aipw",
            "randomized_diff": "coverage_randomized",
            "did": "coverage_did",
            "iv": "coverage_iv",
            "rd": "coverage_rd",
            "synth": "size_synth",
        }
        assert {
            name: strategy.gates.design
            for name, strategy in estimator.Estimator.strategies.items()
            if strategy.gates.design
        } == {
            "backdoor_aipw": ("overlap",),
            "iv": ("iv_strength",),
            "rd": ("density_rd",),
        }
        assert {
            name: strategy.gates.battery
            for name, strategy in estimator.Estimator.strategies.items()
        } == {
            "backdoor_aipw": "battery_nco",
            "randomized_diff": "battery_nco",
            "did": "battery_pretrend",
            "iv": "battery_iv",
            "rd": "battery_rd",
            "synth": "battery_synth",
        }
        assert {
            name: strategy.gates.sensitivity
            for name, strategy in estimator.Estimator.strategies.items()
            if strategy.gates.sensitivity is not None
        } == {
            "backdoor_aipw": "sensitivity_bound",
            "did": "sensitivity_did",
        }

    def test_the_adapter_registry_maps_each_strategy_to_its_class(self):
        assert {
            "backdoor_aipw": adjustment.Backdoor,
            "randomized_diff": adjustment.Experiment,
            "did": panel.Differences,
            "iv": exogeneity.Instrument,
            "rd": exogeneity.Discontinuity,
            "synth": panel.Synth,
        } == estimator.Estimator.strategies
        assert set(estimator.Estimator.strategies) == set(select.STRATEGIES)

    def test_the_alphas_split_four_to_one(self):
        primary, falsify = analysis.Identification(
            spec=self.block(), x=None, budget=BUDGET
        ).levels()
        assert primary == pytest.approx(0.04, abs=1e-12)
        assert falsify == pytest.approx(0.01, abs=1e-12)
        wide = analysis.Identification(
            spec=self.block(), x=None, budget=budget.Alpha.create(0.1, 0.1)
        )
        assert wide.levels() == pytest.approx((0.08, 0.02), abs=1e-12)

    def test_a_single_unit_fragility_is_the_placebo_note(self):
        adapter = Stub(self.block(), pandas.DataFrame(), 0, "linear", 0.01)
        found = self.trial(adapter=adapter)
        assert found.fragility(None) == {
            "holds": None,
            "note": "no sensitivity analysis for this strategy",
        }
        adapter.unit = True
        assert found.fragility(None) == {
            "holds": None,
            "note": "single treated unit: inference is the placebo permutation",
        }

    def test_caveats_name_unsupported_exposures_then_the_unchecked_set(self):
        spec = self.block(
            controls=(
                causal.Exposure(variable="e1"),
                causal.Outcome(variable="o"),
                causal.Exposure(variable="e2"),
            )
        )
        unchecked = (
            "the adjustment set is an unchecked attestation (no DAG): the tier "
            "cannot exceed attested"
        )
        instrument = exogeneity.Instrument(
            spec, pandas.DataFrame(), 0, "linear", 0.01
        )
        other = dataclasses.replace(
            self.trial(spec), strategy="iv", adapter=instrument
        )
        assert other.caveats(checked=False) == [
            (
                "negative-control exposure e1 is only supported for backdoor_aipw "
                "and was not run"
            ),
            (
                "negative-control exposure e2 is only supported for backdoor_aipw "
                "and was not run"
            ),
            unchecked,
        ]
        assert self.trial(spec).caveats(checked=False) == [unchecked]
        assert self.trial(spec).caveats(checked=True) == []

    def test_a_design_returns_the_prepared_adapter(self, stubbed):
        spec = self.block()
        adapter = analysis.Identification(
            spec=spec, x="X", budget=BUDGET, seed=3, learner="boosted"
        ).design("backdoor_aipw", 0.02)
        assert isinstance(adapter, Stub)
        assert (adapter.x, adapter.seed, adapter.learner) == ("X", 3, "boosted")
        assert adapter.falsify == 0.02
        assert adapter.design == {"stub": True}

    def test_a_design_error_or_refusal_returns_the_refusal(
        self, stubbed, monkeypatch
    ):
        spec = self.block()
        monkeypatch.setattr(Stub, "prepare_error", "broken")
        identification = analysis.Identification(
            spec=spec, x="X", budget=BUDGET, checks={"d": 1}
        )
        out = identification.design("backdoor_aipw", 0.01)
        assert out.refusal == "design could not be assessed: broken"
        report = identification.diagnose().documents[
            "identification_report.json"
        ]
        assert report["reason"] == "design could not be assessed: broken"
        assert report["dag"] == {"d": 1}
        monkeypatch.setattr(Stub, "prepare_error", None)
        monkeypatch.setattr(Stub, "refuse_with", "no overlap")
        out = identification.design("backdoor_aipw", 0.01)
        assert out.refusal == "no overlap"

    @staticmethod
    def trial(spec=None, adapter=None):
        spec = spec or TestUnitIdentificationanalysis.block()
        plan = select.Plan.select(spec)
        adapter = adapter or Stub(spec, pandas.DataFrame(), 0, "linear", 0.01)
        primary = estimator.Est(
            estimate=1.0, se=0.1, low=0.8, high=1.2, n=10, detail={"k": 1}
        )
        return analysis.Trial(
            plan=plan,
            spec=spec,
            strategy="backdoor_aipw",
            adapter=adapter,
            primary=primary,
            level=0.96,
            alpha=0.04,
            falsify=0.01,
        )

    def test_a_falsification_runs_the_battery_without_strata(self):
        found = self.trial()
        found.adapter.tests = (
            battery.Test.wald("n", "negative_outcome", 0.0, 1.0),
        )
        report, rep, notes = found.refute(pandas.DataFrame())
        assert report.ran is True and report.passed is True
        assert rep == {"by_column": {}, "passed": None}
        assert notes == []

    def test_a_falsification_notes_failing_controls(self):
        found = self.trial()
        found.adapter.controls_error = "no nco"
        report, ignored, notes = found.refute(pandas.DataFrame())
        assert notes == ["controls could not run: no nco"]
        assert report.ran is False

    def test_a_falsification_replicates_over_declared_strata(self):
        spec = self.block(strata=("region",))
        found = self.trial(
            spec, Stub(spec, pandas.DataFrame(), 0, "linear", 0.01)
        )
        rows = pandas.DataFrame({"region": ["a"] * 50 + ["b"] * 50})
        ignored, rep, ignored = found.refute(rows)
        assert rep["passed"] is True
        found.adapter.unit = True
        ignored, rep, ignored = found.refute(rows)
        assert rep == {"by_column": {}, "passed": None}

    def test_a_grade_is_the_tier_decision_of_the_facts(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            tier.Assignment, "decide", lambda facts: seen.append(facts) or "D"
        )
        found = self.trial(
            self.block(controls=(causal.Outcome(variable="nco"),))
        )
        found.adapter.weak = True
        report = battery.Battery.correct([], 0.01)
        decision, needed, checked = found.grade(
            report, {"passed": False}, {"holds": True}, {"p": "A"}, ("g",)
        )
        assert decision == "D"
        assert needed == select.STRATEGIES["backdoor_aipw"].prerequisites(
            found.spec
        )
        assert checked is False
        facts = seen[0]
        assert facts.identified is True
        assert facts.attestors == {"p": "A"}
        assert facts.confirmatory is True
        assert facts.gates == ("overlap",)
        assert facts.interval == "coverage_aipw"
        assert facts.ran is False
        assert facts.negative is True
        assert facts.gate == "battery_nco"
        assert facts.replicated is False
        assert facts.holds is True
        assert facts.sensitivity == "sensitivity_bound"
        assert facts.instrument is True
        assert facts.certified == ("g",)
        assert facts.checked is False

    def test_a_chronicle_reports_the_estimate_and_verdict(self):
        found = self.trial()
        report = found.chronicle(["n"], {"h": 1}, {"s": 2})
        assert report["status"] == select.IDENTIFIED
        assert report["strategy"] == "backdoor_aipw"
        assert report["level"] == 0.96
        assert report["alpha_primary"] == 0.04
        assert report["alpha_falsify"] == 0.01
        assert report["estimate"] == {
            "point": 1.0,
            "se": 0.1,
            "low": 0.8,
            "high": 1.2,
            "n": 10,
            "detail": {"k": 1},
        }
        assert report["verdict"]["interval_excludes_zero"] is True
        assert report["verdict"]["hypothesis"] == "ATE of t on y = 0"
        assert report["notes"] == ["n"]
        assert report["dag"] == {"h": 1}
        assert report["subgroups"] == {"s": 2}
        plain = found.chronicle([], None, None)
        assert "dag" not in plain and "subgroups" not in plain

    def test_a_chronicle_of_an_interval_without_limits_has_no_verdict(self):
        found = self.trial()
        nan = float("nan")
        found = dataclasses.replace(
            found,
            primary=estimator.Est(estimate=1.0, se=nan, low=nan, high=nan, n=3),
        )
        assert (
            found.chronicle([], None, None)["verdict"]["interval_excludes_zero"]
            is None
        )

    def test_an_identification_without_a_strategy_is_refused(self):
        out = analysis.Identification(
            spec=self.block(assumptions=("positivity",)),
            x=None,
            budget=BUDGET,
            checks={"x": 1},
        ).identify(None)
        assert out.documents["causal_claims.json"]["status"] == "not_identified"
        assert out.documents["identification_report.json"]["dag"] == {"x": 1}

    def test_an_identification_refuses_an_estimate_error(
        self, stubbed, monkeypatch
    ):
        monkeypatch.setattr(Stub, "estimate_error", "thin arm")
        out = analysis.Identification(
            spec=self.block(), x="X", budget=BUDGET
        ).identify(pandas.DataFrame(), certified=())
        assert (
            out.documents["identification_report.json"]["reason"] == "thin arm"
        )

    def test_an_identification_estimates_at_the_primary_level(self, stubbed):
        c = pandas.DataFrame({"a": range(7)})
        out = analysis.Identification(
            spec=self.block(), x="X", budget=BUDGET
        ).identify(
            c,
            attestors={"positivity": "A"},
            certified=(),
            attestations={"ok": True},
        )
        report = out.documents["identification_report.json"]
        assert report["level"] == pytest.approx(0.96)
        assert report["estimate"]["n"] == 7
        claims = out.documents["causal_claims.json"]
        assert claims["attestations"] == {"ok": True}
        assert claims["assumptions"]["positivity"] == "A"
        falsification = out.documents["falsification_report.json"]
        assert falsification["gate"] == "battery_nco"
        assert falsification["replication"] == {"by_column": {}, "passed": None}
        assert report["notes"][-1].startswith(
            "the adjustment set is an unchecked"
        )

    def test_a_design_only_run_never_estimates(self):
        assert analysis.NOT_ESTIMATED.startswith("no estimate was computed")
        out = analysis.Identification(
            spec=self.block(),
            x=IdentificationRun.observational(800, 1),
            budget=BUDGET,
            checks={"d": 2},
        ).diagnose()
        report = out.documents["identification_report.json"]
        assert report["estimate"] is None
        assert report["notes"] == [analysis.NOT_ESTIMATED]
        assert report["dag"] == {"d": 2}
        assert report["strategy"] == "backdoor_aipw"
        claims = out.documents["causal_claims.json"]
        assert claims["tier"] == "unverified"
        assert claims["conditions"] == dict.fromkeys(tier.CONDITIONS, False)
        assert claims["reasons"] == [analysis.NOT_ESTIMATED]
        assert claims["action"] == "downgrade_tier"
        assert out.documents["falsification_report.json"] == {
            "ran": False,
            "note": analysis.NOT_ESTIMATED,
        }
        assert out.documents["sensitivity_report.json"] == {
            "holds": None,
            "note": analysis.NOT_ESTIMATED,
        }

    def test_a_design_only_run_refuses_unidentified_or_failed_designs(
        self, stubbed, monkeypatch
    ):
        refused = analysis.Identification(
            spec=self.block(assumptions=("positivity",)), x=None, budget=BUDGET
        ).diagnose()
        assert (
            refused.documents["causal_claims.json"]["status"]
            == "not_identified"
        )
        monkeypatch.setattr(Stub, "refuse_with", "no")
        failed = analysis.Identification(
            spec=self.block(), x="X", budget=BUDGET
        ).diagnose()
        assert failed.documents["identification_report.json"]["reason"] == "no"
