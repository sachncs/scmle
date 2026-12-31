"""Exact documents, wording and branches of the identification runner."""

import hashlib
import json

import numpy
import pandas
import pytest

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.causal.identification import aipw
from scmle.causal.identification import battery
from scmle.causal.identification import certified
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import rd
from scmle.causal.identification import select
from scmle.causal.identification import sensitivity
from scmle.causal.identification import synth
from scmle.causal.identification import tier
from scmle.causal.identification.run import adjustment
from scmle.causal.identification.run import analysis
from scmle.causal.identification.run import documents
from scmle.causal.identification.run import estimator
from scmle.causal.identification.run import exogeneity
from scmle.causal.identification.run import strata
import scmle.causal.identification.run.panel
from scmle.contracts import qualification
from tests.unit.test_identification_run import IdentificationRun

BUDGET = budget.Alpha.create(0.05, 0.1)
COVARIATES = "unconfoundedness_given:a,b"
ASSUMPTIONS = (COVARIATES, "positivity", "no_interference")
UNCHECKED = (
    "the adjustment set is an unchecked attestation (no DAG): the tier "
    "cannot exceed attested"
)


class Stub(estimator.Estimator):
    """An adapter with a fixed estimate; the rows' size flags weakness."""

    name = "stub"

    def __init__(self, *args, se=0.1, estimate=1.0):
        super().__init__(*args)
        self.se = se
        self.value = estimate
        self.calls = []

    def estimate(self, c, level):
        self.calls.append((len(c), level))
        self.design["overlap_on_c"] = len(c)
        self.weak = self.weak or len(c) < 100
        value = self.value
        if "shift" in c.columns:
            value = float(c["shift"].iloc[0])
        if "bad" in c.columns and c["bad"].iloc[0] > 0:
            raise ValueError("cannot estimate here")
        return estimator.Est(
            estimate=value,
            se=self.se,
            low=value - 1,
            high=value + 1,
            n=len(c),
            detail={},
        )


class TestIdentificationRunMutants:
    """The identification run mutants tests."""

    @staticmethod
    def exposure_note(name):
        return (
            f"negative-control exposure {name} is only supported for "
            "backdoor_aipw and was not run"
        )

    @staticmethod
    def block(**changes) -> causal.Question:
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": ASSUMPTIONS,
            "strategies": ("backdoor_aipw",),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def stub_for(spec, **kw):
        frame = pandas.DataFrame({"y": [0.0], "t": [0]})
        return Stub(spec, frame, 0, "linear", 0.05, **kw)

    @staticmethod
    def strata_frame(**sizes):
        parts = [
            pandas.DataFrame({"region": name, "y": 0.0, "t": 0}, index=range(n))
            for name, n in sizes.items()
        ]
        return pandas.concat(parts, ignore_index=True)

    # constants

    def test_the_gate_tables_and_documents_are_pinned(self):
        assert documents.DOCUMENTS == (
            "identification_plan.json",
            "identification_report.json",
            "falsification_report.json",
            "sensitivity_report.json",
            "causal_claims.json",
        )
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
        assert strata.MIN_STRATUM_ROWS == 50
        assert documents.LIMITS == (
            "confirmed means: under the attested assumptions the interval has "
            "its measured coverage and the battery would have flagged a "
            "violation of the certified size; it does not say the assumptions "
            "are true, and a confounder the negative controls do not share "
            "passes undetected"
        )
        assert {
            k: v.name for k, v in estimator.Estimator.strategies.items()
        } == {k: k for k in select.STRATEGIES}
        assert set(estimator.Estimator.strategies) == set(select.STRATEGIES)
        assert (
            estimator.Estimator.strategies["backdoor_aipw"]
            is adjustment.Backdoor
        )
        assert (
            estimator.Estimator.strategies["synth"]
            is scmle.causal.identification.run.panel.Synth
        )

    # Est, digest, waldify

    @pytest.mark.parametrize(
        ("low", "high", "excludes"),
        [
            (0.1, 2.0, True),
            (-2.0, -0.1, True),
            (-1.0, 1.0, False),
            (0.0, 2.0, False),
            (-2.0, 0.0, False),
            (-1.0, -0.5, True),
            (0.5, 1.0, True),
        ],
    )
    def test_an_interval_excludes_zero_only_when_strictly_one_sided(
        self, low, high, excludes
    ):
        assert (
            estimator.Est(
                estimate=0.0, se=1.0, low=low, high=high, n=10
            ).conclusive()
            is excludes
        )

    def test_an_estimate_has_its_own_empty_detail(self):
        first = estimator.Est(estimate=0.0, se=1.0, low=-1.0, high=1.0, n=10)
        second = estimator.Est(estimate=0.0, se=1.0, low=-1.0, high=1.0, n=10)
        assert first.detail == {}
        assert first.detail is not second.detail
        assert (first.estimate, first.se, first.low, first.high, first.n) == (
            0.0,
            1.0,
            -1.0,
            1.0,
            10,
        )

    def test_the_digest_is_the_sha256_of_the_sorted_compact_json(self):
        document = {"b": 1, "a": [1, 2], "c": {"z": None, "y": "é"}}
        text = '{"a":[1,2],"b":1,"c":{"y":"\\u00e9","z":null}}'
        assert (
            documents.Outcome.digest(document)
            == hashlib.sha256(text.encode()).hexdigest()
        )

    def test_the_digest_writes_other_values_as_text(self):
        value = pandas.Timestamp("2026-01-02")
        text = json.dumps({"k": str(value)}, separators=(",", ":"))
        assert (
            documents.Outcome.digest({"k": value})
            == hashlib.sha256(text.encode()).hexdigest()
        )
        assert documents.Outcome.digest({"a": 1}) != documents.Outcome.digest(
            {"a": 2}
        )

    def test_a_wald_test_is_built_from_a_usable_standard_error_only(self):
        est = estimator.Est(estimate=2.0, se=1.0, low=0.0, high=4.0, n=10)
        assert est.waldify("n", "k") == battery.Test.wald("n", "k", 2.0, 1.0)
        for se in (float("nan"), 0.0, -1.0, float("inf")):
            assert (
                estimator.Est(estimate=2.0, se=se, low=0, high=1, n=1).waldify(
                    "n", "k"
                )
                is None
            )
        tiny = estimator.Est(estimate=1.0, se=1e-9, low=0, high=1, n=1).waldify(
            "n", "k"
        )
        assert tiny is not None
        assert tiny.name == "n"
        assert tiny.kind == "k"

    # the base adapter

    def test_the_base_adapter_stores_its_settings_and_does_nothing_by_default(
        self,
    ):
        spec = self.block()
        frame = pandas.DataFrame({"y": [0.0], "t": [0]})
        adapter = estimator.Estimator(spec, frame, 7, "boosted", 0.02)
        assert adapter.spec is spec
        assert adapter.x is frame
        assert adapter.seed == 7
        assert adapter.learner == "boosted"
        assert adapter.falsify == 0.02
        assert adapter.design == {}
        assert adapter.refusal is None
        assert adapter.weak is False
        assert adapter.unit is False
        assert adapter.notes == []
        assert adapter.prepare() is None
        assert adapter.controls(frame, 0.95) == []
        assert adapter.sensitivity(frame, 0.95) == {
            "holds": None,
            "note": "no sensitivity analysis for this strategy",
        }
        other = estimator.Estimator(spec, frame, 7, "boosted", 0.02)
        assert other.design is not adapter.design
        assert other.notes is not adapter.notes
        with pytest.raises(NotImplementedError):
            adapter.estimate(frame, 0.95)
        with pytest.raises(NotImplementedError):
            adapter.reckon(frame, 0.95)

    # alphas, assemble, refuse

    def test_the_confirmation_level_is_split_four_to_one_exactly(self):
        primary, falsify = analysis.Identification(
            spec=None, x=None, budget=BUDGET
        ).levels()
        assert isinstance(primary, float)
        assert isinstance(falsify, float)
        assert primary == pytest.approx(0.04, abs=1e-12)
        assert falsify == pytest.approx(0.01, abs=1e-12)
        wide = budget.Alpha.create(0.1, 0.1)
        assert analysis.Identification(
            spec=None, x=None, budget=wide
        ).levels() == pytest.approx((0.08, 0.02), abs=1e-12)

    @staticmethod
    def make_assignment(tier_value=qualification.Tier.ATTESTED):
        return tier.Assignment(
            tier=tier_value,
            status="identified",
            conditions={"estimated_on_c": True, "replication": False},
            reasons=("one", "two"),
            action="downgrade_tier",
        )

    def test_the_claim_file_records_the_decision_and_hashes_the_others(self):
        spec = self.block()
        plan = select.Plan.select(spec)
        out = documents.Outcome.assemble(
            plan,
            spec,
            {"r": 1},
            {"f": 2},
            {"s": 3},
            self.make_assignment(),
            "backdoor_aipw",
            ("positivity", "no_interference"),
            {"positivity": "A, 2026"},
            ("b", "a"),
        )
        assert list(out.documents) == [
            "identification_plan.json",
            "identification_report.json",
            "falsification_report.json",
            "sensitivity_report.json",
            "causal_claims.json",
        ]
        assert out.documents["identification_plan.json"] == {
            **plan.encode(),
            "causal_spec": spec.encode(),
        }
        assert out.documents["identification_report.json"] == {"r": 1}
        assert out.documents["falsification_report.json"] == {"f": 2}
        assert out.documents["sensitivity_report.json"] == {"s": 3}
        claims = out.documents["causal_claims.json"]
        assert claims == {
            "status": "identified",
            "strategy": "backdoor_aipw",
            "estimand": "ATE",
            "tier": "attested",
            "conditions": {"estimated_on_c": True, "replication": False},
            "reasons": ["one", "two"],
            "action": "downgrade_tier",
            "assumptions": {"positivity": "A, 2026", "no_interference": ""},
            "certified_gates_used": ["a", "b"],
            "hashes": {
                name: documents.Outcome.digest(out.documents[name])
                for name in documents.DOCUMENTS[:4]
            },
            "limits": documents.LIMITS,
        }
        assert out.hashes == {
            **claims["hashes"],
            "causal_claims.json": documents.Outcome.digest(claims),
        }
        assert out.decision == self.make_assignment()

    def test_the_claim_file_without_a_strategy_or_tier_writes_null(self):
        spec = self.block()
        plan = select.Plan.select(spec)
        decision = tier.Assignment(
            tier=None,
            status="not_identified",
            conditions={},
            reasons=(),
            action="refuse_claim",
        )
        out = documents.Outcome.assemble(
            plan, spec, {}, {}, {}, decision, "", ()
        )
        claims = out.documents["causal_claims.json"]
        assert claims["strategy"] is None
        assert claims["tier"] is None
        assert claims["assumptions"] == {}
        assert claims["certified_gates_used"] == []
        assert "subgroups" not in claims
        assert "attestations" not in claims

    def test_subgroup_and_attestation_summaries_are_copied_into_the_claim_file(
        self,
    ):
        spec = self.block()
        plan = select.Plan.select(spec)
        subgroups = {
            "rule": "holm",
            "alpha": 0.04,
            "family_size": 2,
            "rejected": ("g=1",),
            "gate": {"status": "gating", "reason": "x"},
            "hypotheses": ["not copied"],
        }
        out = documents.Outcome.assemble(
            plan,
            spec,
            {},
            {},
            {},
            self.make_assignment(),
            "backdoor_aipw",
            (),
            None,
            (),
            subgroups,
            {"applied": ["x"]},
        )
        claims = out.documents["causal_claims.json"]
        assert claims["subgroups"] == {
            "rule": "holm",
            "alpha": 0.04,
            "family_size": 2,
            "rejected": ["g=1"],
            "gate": "gating",
        }
        assert claims["attestations"] == {"applied": ["x"]}
        assert claims["hashes"] == {
            name: documents.Outcome.digest(out.documents[name])
            for name in documents.DOCUMENTS[:4]
        }

    def test_a_refusal_has_five_documents_and_no_tier(self):
        spec = self.block(assumptions=("positivity",))
        plan = select.Plan.select(spec)
        out = documents.Outcome.refuse(plan, spec)
        assert set(out.documents) == set(documents.DOCUMENTS)
        report = out.documents["identification_report.json"]
        assert report == dict(plan.refusal(spec))
        assert "reason" not in report
        assert "dag" not in report
        assert out.documents["falsification_report.json"] == {}
        assert out.documents["sensitivity_report.json"] == {}
        claims = out.documents["causal_claims.json"]
        assert claims["status"] == "not_identified"
        assert claims["tier"] is None
        assert claims["action"] == "refuse_claim"
        assert claims["strategy"] is None
        assert claims["assumptions"] == {}
        assert claims["certified_gates_used"] == []
        assert out.decision.tier is None
        assert out.decision.status == "not_identified"

    def test_a_refusal_carries_its_reason_and_the_dag_findings(self):
        spec = self.block(assumptions=("positivity",))
        plan = select.Plan.select(spec)
        out = documents.Outcome.refuse(plan, spec, "why not", {"hash": "abc"})
        report = out.documents["identification_report.json"]
        assert report["reason"] == "why not"
        assert report["dag"] == {"hash": "abc"}
        empty = documents.Outcome.refuse(plan, spec, None, {})
        assert empty.documents["identification_report.json"]["dag"] == {}
        assert "reason" not in empty.documents["identification_report.json"]

    # replication

    def test_replication_tests_each_declared_stratum_column(self):
        spec = self.block(strata=("region",))
        adapter = self.stub_for(spec)
        frame = self.strata_frame(a=60, b=80)
        out = strata.Strata(adapter=adapter, rows=frame, level=0.95).replicate(
            1.0, 0.05
        )
        assert out["passed"] is True
        column = out["by_column"]["region"]
        assert set(column["strata"]) == {"region=a", "region=b"}
        assert column["strata"]["region=a"] == [1.0, 0.1]
        assert column["alpha"] == 0.05
        assert column["sign"] == 1
        assert adapter.calls == [(60, 0.95), (80, 0.95)]

    def test_replication_skips_absent_columns_and_thin_or_failing_strata(self):
        spec = self.block(strata=("missing", "region"))
        adapter = self.stub_for(spec)
        out = strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=60, b=49), level=0.95
        ).replicate(1.0, 0.05)
        assert out["by_column"]["missing"] == {"skipped": "column not in C"}
        assert out["by_column"]["region"] == {
            "skipped": "fewer than two usable strata"
        }
        assert out["passed"] is None
        assert adapter.calls == [(60, 0.95)]
        only = strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=50, b=50), level=0.95
        ).replicate(1.0, 0.05)
        assert only["by_column"]["region"]["strata"].keys() == {
            "region=a",
            "region=b",
        }

    def test_a_stratum_the_estimator_cannot_handle_is_not_usable(self):
        spec = self.block(strata=("region",))
        adapter = self.stub_for(spec)
        frame = self.strata_frame(a=60, b=60, c=60)
        frame["bad"] = (frame["region"] == "c").astype(float)
        out = strata.Strata(adapter=adapter, rows=frame, level=0.95).replicate(
            1.0, 0.05
        )
        assert set(out["by_column"]["region"]["strata"]) == {
            "region=a",
            "region=b",
        }

    def test_strata_without_a_usable_standard_error_are_dropped(self):
        spec = self.block(strata=("region",))
        frame = self.strata_frame(a=60, b=60)
        for se in (0.0, float("nan"), -1.0):
            adapter = self.stub_for(spec, se=se)
            out = strata.Strata(
                adapter=adapter, rows=frame, level=0.95
            ).replicate(1.0, 0.05)
            assert out["by_column"]["region"] == {
                "skipped": "fewer than two usable strata"
            }
            assert out["passed"] is None
        tiny = self.stub_for(spec, se=1e-9)
        kept = strata.Strata(adapter=tiny, rows=frame, level=0.95).replicate(
            1.0, 0.05
        )
        assert len(kept["by_column"]["region"]["strata"]) == 2

    def test_replication_passes_only_when_every_usable_column_does(self):
        spec = self.block(strata=("region", "other"))
        frame = self.strata_frame(a=60, b=60)
        frame["other"] = ["p", "q"] * 60
        adapter = self.stub_for(spec)
        both = strata.Strata(adapter=adapter, rows=frame, level=0.95).replicate(
            1.0, 0.05
        )
        assert both["passed"] is True
        opposite = strata.Strata(
            adapter=adapter, rows=frame, level=0.95
        ).replicate(-1.0, 0.05)
        assert opposite["passed"] is False
        assert opposite["by_column"]["region"]["agreeing"] is False
        # first column fails, second passes: the failure must stick
        frame["shift"] = [1.0] * 60 + [-1.0] * 60
        mixed = strata.Strata(
            adapter=adapter, rows=frame, level=0.95
        ).replicate(1.0, 0.05)
        assert mixed["passed"] is False
        # first column passes, second fails
        swapped = frame.assign(region=frame["other"], other=frame["region"])
        again = strata.Strata(
            adapter=self.stub_for(self.block(strata=("region", "other"))),
            rows=swapped,
            level=0.95,
        ).replicate(1.0, 0.05)
        assert again["passed"] is False

    def test_replication_restores_design_and_weak_even_when_estimates_change_them(
        self,
    ):
        spec = self.block(strata=("region",))
        adapter = self.stub_for(spec)
        adapter.design = {"keep": 1}
        adapter.weak = False
        strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=60, b=60), level=0.95
        ).replicate(1.0, 0.05)
        assert adapter.design == {"keep": 1}
        assert adapter.weak is False
        adapter.weak = True
        strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=60, b=60), level=0.95
        ).replicate(1.0, 0.05)
        assert adapter.weak is True

    # subgroups

    @staticmethod
    def subgroup_block(**changes):
        values = {
            "subgroups": (
                causal.Subgroup(column="region", values=("a", "b")),
                causal.Subgroup(column="absent", values=("z",)),
            )
        }
        values.update(changes)
        return TestIdentificationRunMutants.block(**values)

    def test_the_subgroup_report_has_one_row_per_declared_value(self):
        spec = self.subgroup_block()
        adapter = self.stub_for(spec)
        adapter.design = {"keep": 1}
        frame = self.strata_frame(a=60, b=40, c=70)
        report = strata.Strata(
            adapter=adapter, rows=frame, level=0.95
        ).stratify(spec.subgroups)
        rows = report["hypotheses"]
        assert [(r["column"], r["value"]) for r in rows] == [
            ("region", "a"),
            ("region", "b"),
            ("absent", "z"),
        ]
        first, second, third = rows
        assert first["skipped"] is None
        assert (first["estimate"], first["se"], first["n"]) == (1.0, 0.1, 60)
        assert (first["low"], first["high"]) == (0.0, 2.0)
        assert first["p_value"] == pytest.approx(
            battery.Test.wald("region=a", "subgroup", 1.0, 0.1).p_value
        )
        assert second["skipped"] == "fewer than 50 rows"
        assert second["p_value"] == 1.0
        assert "estimate" not in second
        assert third["skipped"] == "column not in C"
        assert third["p_value"] == 1.0
        assert report["rule"] == "holm"
        assert report["alpha"] == pytest.approx(0.05)
        assert report["family_size"] == 3
        assert report["statement"] == "FWER <= alpha under arbitrary dependence"
        assert first["adjusted_p"] == pytest.approx(3 * first["p_value"])
        assert [r["adjusted_p"] for r in rows[1:]] == [1.0, 1.0]
        assert [r["rejected"] for r in rows] == [True, False, False]
        assert report["rejected"] == ["region=a"]
        assert adapter.design == {"keep": 1}

    def test_a_strong_subgroup_is_rejected_and_named(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("a", "b")),)
        )
        adapter = self.stub_for(spec, se=0.01, estimate=5.0)
        frame = self.strata_frame(a=60, b=60)
        report = strata.Strata(adapter=adapter, rows=frame, level=0.9).stratify(
            spec.subgroups
        )
        assert report["alpha"] == pytest.approx(0.1)
        assert report["rejected"] == ["region=a", "region=b"]
        assert all(r["rejected"] is True for r in report["hypotheses"])
        assert all(r["adjusted_p"] < 0.1 for r in report["hypotheses"])

    def test_a_subgroup_value_is_matched_as_text_and_errors_are_recorded(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("1", "bad")),)
        )
        frame = pandas.DataFrame(
            {"region": [1] * 60 + [2] * 60, "y": 0.0, "t": 0, "shift": 2.0}
        )
        adapter = self.stub_for(spec)
        report = strata.Strata(
            adapter=adapter, rows=frame, level=0.95
        ).stratify(spec.subgroups)
        assert report["hypotheses"][0]["n"] == 60
        assert report["hypotheses"][0]["estimate"] == 2.0
        assert report["hypotheses"][1]["skipped"] == "fewer than 50 rows"
        failing = pandas.DataFrame(
            {"region": ["x"] * 60, "y": 0.0, "t": 0, "bad": 1.0}
        )
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("x",)),)
        )
        out = strata.Strata(
            adapter=self.stub_for(spec), rows=failing, level=0.95
        ).stratify(spec.subgroups)
        row = out["hypotheses"][0]
        assert row["skipped"] == "cannot estimate here"
        assert row["p_value"] == 1.0
        assert "estimate" not in row

    def test_a_subgroup_without_a_standard_error_stays_in_the_family(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("a",)),)
        )
        for se in (0.0, float("nan")):
            adapter = self.stub_for(spec, se=se)
            report = strata.Strata(
                adapter=adapter, rows=self.strata_frame(a=60), level=0.95
            ).stratify(spec.subgroups)
            row = report["hypotheses"][0]
            assert row["skipped"] == "no usable standard error"
            assert row["p_value"] == 1.0
            assert report["family_size"] == 1

    @staticmethod
    def label(named, status_path=None):
        found = {"hypotheses": [{"n": 100}, {"n": 10}, {"n": None}, {}]}
        strata.Strata.certify(found, named)
        return found

    def test_naming_the_subgroup_gate_makes_the_family_gating(self):
        found = self.label((certified.SUBGROUP_GATE, "other"))
        gate = found["gate"]
        assert gate["status"] == "gating"
        assert gate["reason"] == "named among the certified gates"
        assert found["statement_gate"].startswith(
            "gating: the family-wise error and the power at the certified size "
            "met their pre-registered floors"
        )
        assert found["statement_gate"].endswith(
            "(a result for a subgroup under `rows` is still descriptive)"
        )
        flags = [row["certified_size"] for row in found["hypotheses"]]
        shipped = certified.Gate.decide(strata.Strata.stratify).rows
        if shipped is None:
            assert flags == [True, True, False, False]
        else:
            assert flags == [shipped <= 100, shipped <= 10, False, False]

    def test_leaving_the_subgroup_gate_out_keeps_the_family_descriptive(self):
        found = self.label(("coverage_aipw",))
        assert found["gate"]["status"] == "descriptive"
        assert found["gate"]["reason"] == (
            "the caller named the certified gates and this is not one"
        )
        assert found["statement_gate"] == (
            "descriptive: the family-wise error and power of the subgroup tests "
            "are not certified, so read a rejected level as exploratory; "
            "the caller named the certified gates and this is not one"
        )
        assert [r["certified_size"] for r in found["hypotheses"]] == [False] * 4
        empty = self.label(())
        assert empty["gate"]["status"] == "descriptive"

    def test_the_minimum_rows_come_from_the_shipped_certificate(self):
        found = self.label((certified.SUBGROUP_GATE,))
        shipped = certified.Gate.decide(strata.Strata.stratify)
        assert found["gate"]["rows"] == shipped.rows
        unnamed = self.label(None)
        assert unnamed["gate"] == shipped.encode()
        if shipped.status == "descriptive":
            assert unnamed["statement_gate"].endswith(shipped.reason)

    def test_subgroup_results_need_declared_subgroups_and_several_units(self):
        spec = self.subgroup_block()
        adapter = self.stub_for(spec)
        frame = self.strata_frame(a=60, b=60)
        out = strata.Strata(adapter=adapter, rows=frame, level=0.95).report(
            spec, ()
        )
        assert out is not None
        assert out["gate"]["status"] == "descriptive"
        assert out["family_size"] == 3
        plain = strata.Strata(adapter=adapter, rows=frame, level=0.95).report(
            self.block(), ()
        )
        assert plain is None
        single = self.stub_for(spec)
        single.unit = True
        assert (
            strata.Strata(adapter=single, rows=frame, level=0.95).report(
                spec, ()
            )
            is None
        )

    def test_subgroup_estimation_does_not_leave_the_instrument_weak(self):
        spec = self.subgroup_block()
        adapter = self.stub_for(spec)
        adapter.weak = False
        strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=60, b=60), level=0.95
        ).report(spec, ())
        assert adapter.weak is False
        adapter.weak = True
        strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=60, b=60), level=0.95
        ).report(spec, ())
        assert adapter.weak is True

    # small helpers

    def test_sensitivity_of_a_single_treated_unit_is_the_placebo_note(self):
        adapter = self.stub_for(self.block())
        adapter.unit = True
        frame = self.strata_frame(a=3)
        assert analysis.Trial(
            plan=None,
            spec=adapter.spec,
            strategy="",
            adapter=adapter,
            primary=None,
            level=0.95,
            alpha=1 - 0.95,
            falsify=0.01,
        ).fragility(frame) == {
            "holds": None,
            "note": "single treated unit: inference is the placebo permutation",
        }
        adapter.unit = False
        assert analysis.Trial(
            plan=None,
            spec=adapter.spec,
            strategy="",
            adapter=adapter,
            primary=None,
            level=0.95,
            alpha=1 - 0.95,
            falsify=0.01,
        ).fragility(frame) == {
            "holds": None,
            "note": "no sensitivity analysis for this strategy",
        }

    def test_the_closing_notes_name_unsupported_exposures_then_the_unchecked_set(
        self,
    ):
        spec = self.block(
            controls=(
                causal.Exposure(variable="e1"),
                causal.Outcome(variable="o1"),
                causal.Exposure(variable="e2"),
            )
        )
        args = (spec, pandas.DataFrame(), 0, "linear", 0.01)
        adapters = {
            "did": scmle.causal.identification.run.panel.Differences(*args),
            "backdoor_aipw": adjustment.Backdoor(*args),
            "iv": exogeneity.Instrument(*args),
        }
        assert analysis.Trial(
            plan=None,
            spec=spec,
            strategy="did",
            adapter=adapters["did"],
            primary=None,
            level=0.95,
            alpha=0.05,
            falsify=0.01,
        ).caveats(checked=True) == [
            self.exposure_note("e1"),
            self.exposure_note("e2"),
        ]
        assert (
            analysis.Trial(
                plan=None,
                spec=spec,
                strategy="backdoor_aipw",
                adapter=adapters["backdoor_aipw"],
                primary=None,
                level=0.95,
                alpha=0.05,
                falsify=0.01,
            ).caveats(checked=True)
            == []
        )
        assert analysis.Trial(
            plan=None,
            spec=spec,
            strategy="backdoor_aipw",
            adapter=adapters["backdoor_aipw"],
            primary=None,
            level=0.95,
            alpha=0.05,
            falsify=0.01,
        ).caveats(checked=False) == [UNCHECKED]
        both = analysis.Trial(
            plan=None,
            spec=spec,
            strategy="iv",
            adapter=adapters["iv"],
            primary=None,
            level=0.95,
            alpha=0.05,
            falsify=0.01,
        ).caveats(checked=False)
        assert len(both) == 3
        assert both[-1].startswith("the adjustment set is an unchecked")

    def test_the_verdict_states_the_hypothesis_in_words(self):
        assert documents.Outcome.arbitrate(self.block()) == {
            "hypothesis": "ATE of t on y = 0",
            "labelled": "causal, under the attested assumptions",
        }

    def test_the_needed_assumptions_replace_unconfoundedness_by_the_charter_words(
        self,
    ):
        spec = self.block(
            assumptions=(
                "positivity",
                COVARIATES,
                "no_interference",
                "unconfoundedness_given:c",
            )
        )
        assert select.STRATEGIES["backdoor_aipw"].prerequisites(spec) == (
            COVARIATES,
            "unconfoundedness_given:c",
            "positivity",
            "no_interference",
        )
        assert select.STRATEGIES["rd"].prerequisites(spec) == (
            "continuity_at_cutoff",
            "no_manipulation",
        )

    # the back-door adapter

    @staticmethod
    def with_exposure(frame, seed):
        rng = numpy.random.default_rng(seed)
        return frame.assign(
            z=(rng.uniform(size=len(frame)) < 0.4).astype(float)
        )

    @staticmethod
    def backdoor_spec(**changes):
        values = {
            "controls": (
                causal.Outcome(variable="nco"),
                causal.Exposure(variable="z"),
            ),
            "sensitivity": causal.Confounding(
                benchmark="strongest_observed", strength=1.0
            ),
        }
        values.update(changes)
        return TestIdentificationRunMutants.block(**values)

    @staticmethod
    def prepared(spec=None, rows=1500, seed=1):
        spec = spec or TestIdentificationRunMutants.backdoor_spec()
        x = TestIdentificationRunMutants.with_exposure(
            IdentificationRun.observational(rows, seed), 50
        )
        adapter = adjustment.Backdoor(spec, x, 3, "linear", 0.01)
        adapter.prepare()
        return adapter, x

    @staticmethod
    def confirm_rows():
        return TestIdentificationRunMutants.with_exposure(
            IdentificationRun.observational(2500, 2), 51
        )

    def test_the_backdoor_adapter_reads_its_covariates_and_starts_unfitted(
        self,
    ):
        adapter = adjustment.Backdoor(
            self.block(),
            IdentificationRun.observational(100, 1),
            0,
            "linear",
            0.01,
        )
        assert adapter.name == "backdoor_aipw"
        assert adapter.covariates == ("a", "b")
        assert adapter.nuisances is None
        none = self.block(
            assumptions=(
                "unconfoundedness_given:none",
                "positivity",
                "no_interference",
            )
        )
        assert (
            adjustment.Backdoor(
                none, IdentificationRun.observational(100, 1), 0, "linear", 0.01
            ).covariates
            == ()
        )
        bare = self.block(assumptions=("positivity",))
        assert (
            adjustment.Backdoor(
                bare, IdentificationRun.observational(100, 1), 0, "linear", 0.01
            ).covariates
            == ()
        )

    def test_preparing_records_overlap_digest_and_learner_from_x(self):
        adapter, x = self.prepared()
        expected = aipw.Nuisances.fit(x, ("a", "b"), "t", "y", 3, "linear")
        assert set(adapter.design) == {
            "overlap_on_x",
            "nuisance_digest",
            "learner",
        }
        assert adapter.design["nuisance_digest"] == expected.digest
        assert adapter.design["learner"] == "linear"
        e = expected.predict(x)[0]
        matrix = expected.scaler.transform(expected.design.matrix(x))
        report = aipw.Overlap(e=e, t=aipw.Nuisances.binary(x["t"], "t")).report(
            matrix
        )
        assert adapter.design["overlap_on_x"] == report
        assert adapter.refusal is None
        assert adapter.nuisances.digest == expected.digest

    @staticmethod
    def overlap_failing(n, seed):
        rng = numpy.random.default_rng(seed)
        a = rng.standard_normal(n)
        t = (rng.uniform(size=n) < 1 / (1 + numpy.exp(-4.0 * a))).astype(float)
        return pandas.DataFrame(
            {
                "a": a,
                "b": rng.standard_normal(n),
                "t": t,
                "y": 2 * t + a + rng.standard_normal(n),
            }
        )

    def test_a_failed_overlap_refuses_unless_trimming_is_declared(self):
        x = self.overlap_failing(3000, 0)
        strict = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        strict.prepare()
        assert strict.design["overlap_on_x"]["passed"] is False
        assert strict.refusal == (
            "the overlap gate failed on X and the charter declares no trimming rule"
        )
        trimmed = adjustment.Backdoor(
            self.block(trim=0.05), x, 0, "linear", 0.01
        )
        trimmed.prepare()
        assert trimmed.design["overlap_on_x"]["passed"] is False
        assert trimmed.refusal is None

    def test_the_backdoor_estimate_is_the_frozen_aipw_estimate_on_c(self):
        adapter = self.prepared(rows=1500)[0]
        c = self.confirm_rows()
        spec = adapter.spec
        out = adapter.estimate(c, 0.9)
        direct = adapter.nuisances.estimate(
            c, "t", "y", "ATE", 0.9, spec.trim, spec.retained
        )
        assert (out.estimate, out.se, out.low, out.high, out.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert out.detail == {"population": direct.population}
        assert adapter.design["overlap_on_c"] == direct.overlap
        assert adapter.design["population"] == direct.population
        wide = adapter.estimate(c, 0.99)
        assert wide.high - wide.low > out.high - out.low

    def test_the_backdoor_estimate_needs_a_prepared_adapter(self):
        adapter = adjustment.Backdoor(
            self.block(),
            IdentificationRun.observational(100, 1),
            0,
            "linear",
            0.01,
        )
        with pytest.raises(ValueError, match=r"prepare\(\) must run first"):
            adapter.estimate(IdentificationRun.observational(100, 2), 0.95)

    def test_the_backdoor_estimate_for_another_outcome_refits_on_x(self):
        adapter, x = self.prepared()
        c = self.confirm_rows()
        spec = adapter.spec
        same = adapter.reckon(c, 0.95)
        main = adapter.estimate(c, 0.95)
        assert (same.estimate, same.se, same.low, same.high, same.n) == (
            main.estimate,
            main.se,
            main.low,
            main.high,
            main.n,
        )
        assert same.detail == {}
        other = adapter.reckon(c, 0.9, "nco")
        fitted = aipw.Nuisances.fit(x, ("a", "b"), "t", "nco", 3, "linear")
        direct = fitted.estimate(
            c, "t", "nco", "ATE", 0.9, spec.trim, spec.retained
        )
        assert (other.estimate, other.se, other.low, other.high, other.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert other.estimate != main.estimate

    def test_the_backdoor_controls_test_each_negative_outcome_and_exposure(
        self,
    ):
        adapter, x = self.prepared()
        c = self.confirm_rows()
        tests = adapter.controls(c, 0.95)
        assert [(t.name, t.kind) for t in tests] == [
            ("negative_outcome:nco", "negative_outcome"),
            ("negative_exposure:z", "negative_exposure"),
        ]
        spec = adapter.spec
        fitted = aipw.Nuisances.fit(x, ("a", "b"), "z", "y", 3, "linear")
        found = fitted.estimate(
            c, "z", "y", "ATE", 0.95, spec.trim, spec.retained
        )
        assert tests[1] == battery.Test.wald(
            "negative_exposure:z", "negative_exposure", found.estimate, found.se
        )
        outcome = adapter.reckon(c, 0.95, "nco")
        assert tests[0] == battery.Test.wald(
            "negative_outcome:nco",
            "negative_outcome",
            outcome.estimate,
            outcome.se,
        )
        only = self.backdoor_spec(controls=())
        quiet = self.prepared(only)[0]
        assert quiet.controls(c, 0.95) == []

    def test_the_backdoor_sensitivity_wording_when_it_cannot_run(self):
        adapter = self.prepared(self.backdoor_spec(sensitivity=None))[0]
        assert adapter.sensitivity(self.confirm_rows(), 0.95) == {
            "holds": None,
            "note": "no sensitivity block in the charter",
        }
        none = self.backdoor_spec(
            assumptions=(
                "unconfoundedness_given:none",
                "positivity",
                "no_interference",
            )
        )
        bare = adjustment.Backdoor(
            none, IdentificationRun.observational(100, 1), 0, "linear", 0.01
        )
        assert bare.sensitivity(
            IdentificationRun.observational(100, 2), 0.95
        ) == {
            "holds": None,
            "note": "benchmarking needs a covariate",
        }
        unprepared = adjustment.Backdoor(
            self.backdoor_spec(),
            IdentificationRun.observational(100, 1),
            0,
            "linear",
            0.01,
        )
        with pytest.raises(ValueError, match=r"prepare\(\) must run first"):
            unprepared.sensitivity(
                IdentificationRun.observational(100, 2), 0.95
            )

    def test_the_backdoor_sensitivity_is_the_linear_summary_on_c(self):
        spec = self.backdoor_spec(
            sensitivity=causal.Confounding(benchmark="fixed", strength=0.3)
        )
        adapter = self.prepared(spec)[0]
        c = self.confirm_rows()
        out = adapter.sensitivity(c, 0.9)
        matrix = adapter.nuisances.design.matrix(c)
        names = [f"x{j}" for j in range(matrix.shape[1])]
        frame = pandas.DataFrame(matrix, columns=names)
        frame["t"] = c["t"].to_numpy(dtype=float)
        frame["y"] = c["y"].to_numpy(dtype=float)
        expected = sensitivity.Sensitivity.assess(
            frame, "t", "y", tuple(names), "fixed", 0.3, 0.9
        ).encode()
        expected["scale"] = (
            "linear-model coefficient of the treatment on the rows of C; a "
            "description of how fragile that summary is, not of the AIPW "
            "estimate itself"
        )
        assert out == expected
        other = adapter.sensitivity(c, 0.99)
        assert other != out

    # the randomized adapter

    def test_the_randomized_adapter_is_the_difference_in_means(self):
        spec = self.block(
            estimand="ATE",
            strategies=("randomized_diff",),
            controls=(
                causal.Exposure(variable="z"),
                causal.Outcome(variable="nco"),
            ),
        )
        x = IdentificationRun.observational(300, 1)
        adapter = adjustment.Experiment(spec, x, 0, "linear", 0.01)
        assert adapter.name == "randomized_diff"
        c = IdentificationRun.observational(600, 2)
        direct = aipw.Difference.contrast(c, "t", "y", 0.9)
        out = adapter.estimate(c, 0.9)
        assert (out.estimate, out.se, out.low, out.high, out.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert out.detail == {}
        other = aipw.Difference.contrast(c, "t", "nco", 0.9)
        assert adapter.reckon(c, 0.9, "nco").estimate == other.estimate
        assert adapter.reckon(c, 0.9).estimate == direct.estimate
        tests = adapter.controls(c, 0.9)
        assert tests == [
            battery.Test.wald(
                "negative_outcome:nco",
                "negative_outcome",
                other.estimate,
                other.se,
                other.df,
            )
        ]
        assert out.df == direct.df
        assert adapter.sensitivity(c, 0.9) == {
            "holds": True,
            "note": "randomized assignment: no unmeasured confounding to bound",
            "applicable": False,
        }

    # the difference-in-differences adapter

    @staticmethod
    def did_spec(**changes):
        values = {
            "treatment": "g",
            "outcome": "y",
            "estimand": "ATT_DID",
            "unit": "id",
            "time": "t",
            "adoption": "g",
            "assumptions": (
                "parallel_trends",
                "no_anticipation",
                "no_interference",
            ),
            "strategies": ("did",),
            "controls": (
                causal.Outcome(variable="nco"),
                causal.Exposure(variable="z"),
            ),
            "sensitivity": causal.Confounding(multiple=1.0),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def early_adopters(frame):
        return frame.assign(g=frame["g"].where(frame["g"].isna(), 1.0))

    def test_the_did_adapter_needs_all_three_panel_columns(self):
        frame = IdentificationRun.did_frame(1, 100)
        ok = scmle.causal.identification.run.panel.Differences(
            self.did_spec(), frame, 0, "linear", 0.01
        )
        assert ok.name == "did"
        assert ok.columns() == ("id", "t", "g")
        for missing in ("unit", "time", "adoption"):
            adapter = scmle.causal.identification.run.panel.Differences(
                self.did_spec(**{missing: None}), frame, 0, "linear", 0.01
            )
            with pytest.raises(
                ValueError, match="did needs unit, time and adoption"
            ):
                adapter.columns()

    def test_the_did_design_is_read_from_x_at_the_default_level(self):
        frame = IdentificationRun.did_frame(1, 200)
        adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(), frame, 0, "linear", 0.01
        )
        adapter.prepare()
        fit = did.Estimate.fit(frame, "id", "t", "g", "y")
        assert adapter.design == {
            "groups": fit.groups,
            "n_never_treated": fit.untreated,
            "events": list(fit.events),
            "pretrend_p_on_x": fit.pretrend,
            "pre_periods_support_sensitivity": True,
        }
        early = self.early_adopters(frame)
        other = scmle.causal.identification.run.panel.Differences(
            self.did_spec(), early, 0, "linear", 0.01
        )
        other.prepare()
        assert other.design["pre_periods_support_sensitivity"] is False
        assert other.design["pretrend_p_on_x"] is None

    def test_the_did_estimate_is_the_overall_att_with_its_event_study(self):
        adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(),
            IdentificationRun.did_frame(1, 200),
            0,
            "linear",
            0.01,
        )
        c = IdentificationRun.did_frame(2, 200)
        out = adapter.estimate(c, 0.9)
        fit = did.Estimate.fit(c, "id", "t", "g", "y", 0.9)
        assert (out.estimate, out.se, out.low, out.high) == (
            fit.estimate,
            fit.se,
            fit.low,
            fit.high,
        )
        assert out.n == len(c)
        assert out.detail == {
            "pretrend_p": fit.pretrend,
            "event_study": dict(zip(fit.events, fit.coefficients, strict=True)),
        }
        other = adapter.reckon(c, 0.9, "nco")
        direct = did.Estimate.fit(c, "id", "t", "g", "nco", 0.9)
        assert (other.estimate, other.se, other.low, other.high, other.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            len(c),
        )
        assert other.detail == {}
        assert adapter.reckon(c, 0.9).estimate == fit.estimate

    def test_the_did_controls_start_with_the_pretrend_wald_test(self):
        adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(),
            IdentificationRun.did_frame(1, 200),
            0,
            "linear",
            0.01,
        )
        c = IdentificationRun.did_frame(2, 200)
        tests = adapter.controls(c, 0.9)
        fit = did.Estimate.fit(c, "id", "t", "g", "y", 0.9)
        assert tests[0] == battery.Test(
            name="pretrend_wald", kind="placebo", p_value=fit.pretrend
        )
        direct = did.Estimate.fit(c, "id", "t", "g", "nco", 0.9)
        assert tests[1:] == [
            battery.Test.wald(
                "negative_outcome:nco",
                "negative_outcome",
                direct.estimate,
                direct.se,
            )
        ]
        early = adapter.controls(self.early_adopters(c), 0.9)
        assert [t.name for t in early] == ["negative_outcome:nco"]

    def test_the_did_sensitivity_widens_the_interval_at_m_max(self):
        adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(),
            IdentificationRun.did_frame(1, 200),
            0,
            "linear",
            0.01,
        )
        c = IdentificationRun.did_frame(2, 200)
        out = adapter.sensitivity(c, 0.9)
        fit = did.Estimate.fit(c, "id", "t", "g", "y", 0.9)
        low, high = fit.sensitivity(1.0)
        assert out == {
            "holds": bool(low > 0 or high < 0),
            "m_max": 1.0,
            "low": low,
            "high": high,
            "breakdown_m": fit.breakdown(),
            "max_pre_change": fit.drift,
            "note": "simplified relative-magnitudes bound, not HonestDiD",
        }
        wide = scmle.causal.identification.run.panel.Differences(
            self.did_spec(sensitivity=causal.Confounding(multiple=50.0)),
            IdentificationRun.did_frame(1, 200),
            0,
            "linear",
            0.01,
        )
        assert wide.sensitivity(c, 0.9)["holds"] is False
        assert wide.sensitivity(c, 0.9)["m_max"] == 50.0

    def test_the_did_sensitivity_says_when_it_cannot_run(self):
        adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(sensitivity=None),
            IdentificationRun.did_frame(1, 100),
            0,
            "linear",
            0.01,
        )
        assert adapter.sensitivity(
            IdentificationRun.did_frame(2, 100), 0.9
        ) == {
            "holds": None,
            "note": "no sensitivity block in the charter",
        }
        full = scmle.causal.identification.run.panel.Differences(
            self.did_spec(),
            IdentificationRun.did_frame(1, 100),
            0,
            "linear",
            0.01,
        )
        assert full.sensitivity(
            self.early_adopters(IdentificationRun.did_frame(2, 100)), 0.9
        ) == {
            "holds": None,
            "note": "fewer than two pre-periods",
        }

    # the instrumental-variable adapter

    @staticmethod
    def iv_world(n, seed, strength=1.0):
        rng = numpy.random.default_rng(seed)
        z = rng.standard_normal(n)
        u = rng.standard_normal(n)
        d = strength * z + u + rng.standard_normal(n)
        y = 2 * d + 1.5 * u + rng.standard_normal(n)
        return pandas.DataFrame(
            {"z": z, "d": d, "y": y, "nco": u + rng.standard_normal(n)}
        )

    @staticmethod
    def iv_spec(**changes):
        values = {
            "treatment": "d",
            "outcome": "y",
            "estimand": "LATE",
            "instrument": "z",
            "assumptions": (
                "instrument_relevance",
                "exclusion",
                "independence",
                "monotonicity",
            ),
            "strategies": ("iv",),
            "controls": (
                causal.Exposure(variable="z"),
                causal.Outcome(variable="nco"),
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    def test_the_iv_adapter_uses_the_declared_covariates_as_controls(self):
        frame = self.iv_world(100, 1)
        adapter = exogeneity.Instrument(
            self.iv_spec(), frame, 0, "linear", 0.01
        )
        assert adapter.name == "iv"
        assert adapter.covariates() == ()
        spec = self.iv_spec(
            assumptions=(
                *self.iv_spec().assumptions,
                "unconfoundedness_given:nco",
            )
        )
        controlled = exogeneity.Instrument(spec, frame, 0, "linear", 0.01)
        assert controlled.covariates() == ("nco",)

    def test_the_iv_fit_needs_an_instrument_and_passes_controls_and_outcome(
        self,
    ):
        frame = self.iv_world(300, 1)
        bare = exogeneity.Instrument(
            self.iv_spec(instrument=None), frame, 0, "linear", 0.01
        )
        with pytest.raises(ValueError, match="iv needs an instrument"):
            bare.fit(frame, 0.95)
        spec = self.iv_spec(
            assumptions=(
                *self.iv_spec().assumptions,
                "unconfoundedness_given:nco",
            )
        )
        adapter = exogeneity.Instrument(spec, frame, 0, "linear", 0.01)
        fit = adapter.fit(frame, 0.9)
        direct = iv.Estimate.fit(frame, "d", "y", "z", ("nco",), 0.9)
        assert (fit.estimate, fit.se, fit.fstat) == (
            direct.estimate,
            direct.se,
            direct.fstat,
        )
        other = adapter.fit(frame, 0.9, "nco")
        assert (
            other.estimate
            == iv.Estimate.fit(frame, "d", "nco", "z", ("nco",), 0.9).estimate
        )

    def test_the_iv_design_records_the_first_stage_on_x(self):
        frame = self.iv_world(1500, 1)
        adapter = exogeneity.Instrument(
            self.iv_spec(), frame, 0, "linear", 0.01
        )
        adapter.prepare()
        fit = iv.Estimate.fit(frame, "d", "y", "z", (), 0.95)
        assert adapter.weak is False
        assert adapter.design == {
            "first_stage_F_on_x": fit.fstat,
            "threshold": iv.F_THRESHOLD,
            "weak_on_x": False,
            "overidentification": "not applicable: one instrument, just identified",
        }
        weak = exogeneity.Instrument(
            self.iv_spec(),
            self.iv_world(1500, 2, strength=0.02),
            0,
            "linear",
            0.01,
        )
        weak.prepare()
        assert weak.weak is True
        assert weak.design["weak_on_x"] is True

    def test_the_iv_estimate_marks_a_weak_confirmation_set_and_keeps_weakness(
        self,
    ):
        strong = self.iv_world(1500, 1)
        faint = self.iv_world(1500, 2, strength=0.02)
        adapter = exogeneity.Instrument(
            self.iv_spec(), strong, 0, "linear", 0.01
        )
        adapter.prepare()
        out = adapter.estimate(strong, 0.9)
        fit = iv.Estimate.fit(strong, "d", "y", "z", (), 0.9)
        assert (out.estimate, out.se, out.low, out.high, out.n) == (
            fit.estimate,
            fit.se,
            fit.low,
            fit.high,
            fit.n,
        )
        assert out.detail == {
            "headline": fit.headline,
            "ar_kind": fit.ar_kind,
            "estimand": "LATE",
        }
        assert adapter.weak is False
        assert adapter.design["first_stage_F_on_c"] == fit.fstat
        adapter.estimate(faint, 0.9)
        assert adapter.weak is True
        adapter.estimate(strong, 0.9)
        assert adapter.weak is True

    def test_the_iv_estimate_for_another_outcome_gives_the_two_stage_interval(
        self,
    ):
        frame = self.iv_world(1500, 1)
        adapter = exogeneity.Instrument(
            self.iv_spec(), frame, 0, "linear", 0.01
        )
        out = adapter.reckon(frame, 0.9, "nco")
        fit = iv.Estimate.fit(frame, "d", "nco", "z", (), 0.9)
        assert (out.estimate, out.se, out.low, out.high, out.n) == (
            fit.estimate,
            fit.se,
            fit.wald_low,
            fit.wald_high,
            fit.n,
        )
        assert out.detail == {}
        assert (
            adapter.reckon(frame, 0.9).estimate
            == iv.Estimate.fit(frame, "d", "y", "z", (), 0.9).estimate
        )
        tests = adapter.controls(frame, 0.9)
        assert tests == [
            battery.Test.wald(
                "negative_outcome:nco", "negative_outcome", fit.estimate, fit.se
            )
        ]

    # the regression-discontinuity adapter

    @staticmethod
    def rd_world(n, seed):
        rng = numpy.random.default_rng(seed)
        x = rng.uniform(-1, 1, n)
        return pandas.DataFrame(
            {
                "x": x,
                "y": 2 * x + (x >= 0) + rng.normal(scale=0.5, size=n),
                "cov": 0.5 * x + rng.normal(scale=0.5, size=n),
            }
        )

    @staticmethod
    def rd_spec(**changes):
        values = {
            "treatment": "d",
            "outcome": "y",
            "estimand": "LATE_RD",
            "running_variable": "x",
            "cutoff": 0.0,
            "assumptions": ("continuity_at_cutoff", "no_manipulation"),
            "strategies": ("rd",),
            "controls": (
                causal.Outcome(variable="cov"),
                causal.Exposure(variable="z"),
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    def test_the_rd_adapter_balances_on_the_negative_control_outcomes(self):
        adapter = exogeneity.Discontinuity(
            self.rd_spec(), self.rd_world(100, 1), 0, "linear", 0.01
        )
        assert adapter.name == "rd"
        assert adapter.bandwidth == 0.0
        assert adapter.pretreatment() == ("cov",)
        none = exogeneity.Discontinuity(
            self.rd_spec(controls=()), self.rd_world(100, 1), 0, "linear", 0.01
        )
        assert none.pretreatment() == ()

    def test_the_rd_design_fixes_the_bandwidth_on_x(self):
        frame = self.rd_world(2000, 1)
        adapter = exogeneity.Discontinuity(
            self.rd_spec(), frame, 0, "linear", 0.01
        )
        adapter.prepare()
        fit = rd.Estimate.fit(frame, "x", "y", 0.0, covariates=("cov",))
        assert adapter.bandwidth == fit.bandwidth > 0
        assert adapter.design == {
            "bandwidth": fit.bandwidth,
            "density_p_on_x": fit.density,
            "alpha_density": 0.01,
            "n_left_in_bandwidth": fit.n_left,
            "n_right_in_bandwidth": fit.n_right,
        }
        assert adapter.refusal is None

    def test_the_rd_density_check_refuses_below_the_level_only(self):
        frame = self.rd_world(2000, 1)
        frame.loc[
            frame.x.between(-0.2, 0) & (numpy.arange(2000) % 2 == 0), "x"
        ] *= -1
        fit = rd.Estimate.fit(frame, "x", "y", 0.0, covariates=("cov",))
        refusing = exogeneity.Discontinuity(
            self.rd_spec(), frame, 0, "linear", fit.density * 2
        )
        refusing.prepare()
        assert refusing.refusal == (
            "the density check rejects at the cutoff on X: possible manipulation "
            "of the running variable"
        )
        exact = exogeneity.Discontinuity(
            self.rd_spec(), frame, 0, "linear", fit.density
        )
        exact.prepare()
        assert exact.refusal is None

    def test_the_rd_adapter_needs_a_running_variable_and_cutoff(self):
        frame = self.rd_world(100, 1)
        for change in ({"running_variable": None}, {"cutoff": None}):
            adapter = exogeneity.Discontinuity(
                self.rd_spec(**change), frame, 0, "linear", 0.01
            )
            with pytest.raises(
                ValueError, match="rd needs a running variable and cutoff"
            ):
                adapter.prepare()
            with pytest.raises(
                ValueError, match="rd needs a running variable and cutoff"
            ):
                adapter.fit(frame, 0.95)

    def test_a_cutoff_of_zero_is_a_valid_cutoff(self):
        frame = self.rd_world(1500, 1)
        adapter = exogeneity.Discontinuity(
            self.rd_spec(cutoff=0.0), frame, 0, "linear", 0.01
        )
        adapter.prepare()
        assert adapter.bandwidth > 0

    def test_the_rd_estimate_is_bias_corrected_at_the_frozen_bandwidth(self):
        x, c = self.rd_world(1500, 1), self.rd_world(1500, 2)
        adapter = exogeneity.Discontinuity(self.rd_spec(), x, 0, "linear", 0.01)
        adapter.prepare()
        out = adapter.estimate(c, 0.9)
        fit = rd.Estimate.fit(c, "x", "y", 0.0, 0.9, adapter.bandwidth, ())
        assert (out.estimate, out.se, out.low, out.high) == (
            fit.corrected,
            fit.se,
            fit.low,
            fit.high,
        )
        assert out.n == fit.n_left + fit.n_right
        assert out.detail == {
            "conventional": fit.estimate,
            "bandwidth": adapter.bandwidth,
        }
        other = adapter.reckon(c, 0.9, "cov")
        direct = rd.Estimate.fit(c, "x", "cov", 0.0, 0.9, adapter.bandwidth, ())
        assert (other.estimate, other.se, other.low, other.high, other.n) == (
            direct.corrected,
            direct.se,
            direct.low,
            direct.high,
            direct.n_left + direct.n_right,
        )
        assert other.detail == {}
        assert adapter.reckon(c, 0.9).estimate == fit.corrected

    def test_the_rd_controls_are_the_placebo_cutoffs_and_covariate_balance(
        self,
    ):
        x, c = self.rd_world(1500, 1), self.rd_world(1500, 2)
        adapter = exogeneity.Discontinuity(self.rd_spec(), x, 0, "linear", 0.01)
        adapter.prepare()
        tests = adapter.controls(c, 0.9)
        fit = rd.Estimate.fit(
            c, "x", "y", 0.0, 0.9, adapter.bandwidth, ("cov",)
        )
        expected = [
            battery.Test(
                name=f"placebo_cutoff:{name}",
                kind="placebo",
                p_value=float(row["p"]),
                estimate=float(row["bias_corrected"]),
                se=float(row["se"]),
            )
            for name, row in fit.placebos.items()
        ] + [
            battery.Test(
                name=f"covariate_balance:{name}",
                kind="negative_outcome",
                p_value=float(row["p"]),
                estimate=float(row["bias_corrected"]),
                se=float(row["se"]),
            )
            for name, row in fit.balance.items()
        ]
        assert expected
        assert tests == expected
        assert any(t.name == "covariate_balance:cov" for t in tests)

    def test_the_rd_sensitivity_is_descriptive_and_compares_conclusions(self):
        x, c = self.rd_world(1500, 1), self.rd_world(1500, 2)
        adapter = exogeneity.Discontinuity(self.rd_spec(), x, 0, "linear", 0.01)
        adapter.prepare()
        out = adapter.sensitivity(c, 0.9)
        fit = rd.Estimate.fit(c, "x", "y", 0.0, 0.9, adapter.bandwidth, ())
        stable = [
            (row["low"] <= 0 <= row["high"]) == (fit.low <= 0 <= fit.high)
            for row in fit.sensitivity.values()
        ]
        assert out == {
            "holds": True,
            "applicable": False,
            "note": "RD has no unmeasured-confounding bound; the bandwidth "
            "sensitivity is descriptive",
            "bandwidth_sensitivity": fit.sensitivity,
            "same_conclusion_at_all_multiples": all(stable),
        }
        assert isinstance(out["same_conclusion_at_all_multiples"], bool)

    # the synthetic-control adapter

    @staticmethod
    def synthetic_panel(donors=24, periods=16, first=12, seed=3):
        rng = numpy.random.default_rng(seed)
        factors = rng.standard_normal((periods, 2)).cumsum(axis=0) * 0.5
        loadings = rng.uniform(0, 1, (donors + 1, 2))
        rows = []
        for u in range(donors + 1):
            for t in range(periods):
                y = factors[t] @ loadings[u] + rng.normal(scale=0.1)
                treated = float(u == 0 and t >= first)
                rows.append((u, t, y + 3.0 * treated, treated))
        return pandas.DataFrame(rows, columns=["u", "t", "y", "d"])

    @staticmethod
    def synth_spec(**changes):
        values = {
            "treatment": "d",
            "outcome": "y",
            "estimand": "ATT_SC",
            "unit": "u",
            "time": "t",
            "assumptions": ("synthetic_hull", "no_interference"),
            "strategies": ("synth",),
        }
        values.update(changes)
        return causal.Question(**values)

    def test_the_synthetic_adapter_runs_on_x_and_marks_a_single_unit(self):
        panel = self.synthetic_panel()
        adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), panel, 0, "linear", 0.01
        )
        assert adapter.name == "synth"
        assert adapter.unit is True
        out = adapter.estimate(panel.iloc[:0], 0.95)
        fit = synth.Estimate.fit(panel, "u", "t", "y", 0, 12, 0.05)
        assert out.estimate == fit.effect
        assert numpy.isnan(out.se)
        assert numpy.isnan(out.low)
        assert numpy.isnan(out.high)
        assert out.n == len(panel)
        assert out.detail == {"p_value": fit.p_value, "ratio": fit.ratio}
        assert adapter.design == {
            "donors": fit.donors,
            "min_attainable_p": fit.floor,
            "pre_rmspe": fit.pre_rmspe,
            "weights": fit.weights,
        }

    def test_the_synthetic_adapter_checks_the_donor_count_at_one_minus_level(
        self,
    ):
        panel = self.synthetic_panel()
        adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), panel, 0, "linear", 0.01
        )
        adapter.estimate(panel, 0.95)
        with pytest.raises(ValueError, match="donors"):
            adapter.estimate(panel, 0.99)

    def test_the_synthetic_adapter_refuses_a_panel_it_cannot_use(self):
        panel = self.synthetic_panel()
        for change in ({"unit": None}, {"time": None}):
            adapter = scmle.causal.identification.run.panel.Synth(
                self.synth_spec(**change), panel, 0, "linear", 0.01
            )
            with pytest.raises(ValueError, match="synth needs unit and time"):
                adapter.estimate(panel, 0.95)
        two = panel.copy()
        two.loc[(two.u == 1) & (two.t >= 12), "d"] = 1.0
        adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), two, 0, "linear", 0.01
        )
        with pytest.raises(
            ValueError, match="synthetic control needs exactly one treated unit"
        ):
            adapter.estimate(two, 0.95)
        none = panel.assign(d=0.0)
        adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), none, 0, "linear", 0.01
        )
        with pytest.raises(ValueError, match="exactly one treated unit"):
            adapter.estimate(none, 0.95)
        with pytest.raises(NotImplementedError):
            adapter.reckon(panel, 0.95, "y")

    # identify and design_only, with scripted adapters

    @staticmethod
    def scripted(**attributes):
        """An adapter class whose hooks are set by class attributes."""

        class Scripted(estimator.Estimator):
            name = "scripted"
            prepare_error = None
            refusal_text = None
            estimate_error = None
            controls_error = None
            found = estimator.Est(
                estimate=1.5,
                se=0.2,
                low=1.1,
                high=1.9,
                n=40,
                detail={"extra": 1},
            )
            tests = ()
            sens = {"holds": True}
            weak_after = False
            single = False
            seen = []

            def __init__(self, *args):
                super().__init__(*args)
                self.unit = self.single
                type(self).seen = [args[2:], 0]

            def prepare(self):
                if self.prepare_error:
                    raise ValueError(self.prepare_error)
                self.design = {"prepared": True}
                self.refusal = self.refusal_text

            def estimate(self, c, level):
                type(self).seen[1] += 1
                type(self).level = level
                if self.estimate_error:
                    raise ValueError(self.estimate_error)
                self.weak = self.weak_after
                return self.found

            def controls(self, c, level):
                if self.controls_error:
                    raise ValueError(self.controls_error)
                return list(self.tests)

            def sensitivity(self, c, level):
                return dict(self.sens)

        for key, value in attributes.items():
            setattr(Scripted, key, value)
        return Scripted

    @staticmethod
    def install(monkeypatch, strategy="backdoor_aipw", **attributes):
        adapter = TestIdentificationRunMutants.scripted(**attributes)
        # The scripted adapter stands in for the strategy's class, so it answers
        # that strategy's caveats and adjustment check.
        real = estimator.Estimator.strategies[strategy]
        adapter.name = strategy
        adapter.unsupported = real.unsupported
        adapter.gates = real.gates
        adapter.checked = real.checked
        monkeypatch.setitem(estimator.Estimator.strategies, strategy, adapter)
        return adapter

    @staticmethod
    def record_decisions(monkeypatch):
        seen = []
        decide = tier.Assignment.decide

        def recording(facts):
            seen.append(facts)
            return decide(facts)

        monkeypatch.setattr(tier.Assignment, "decide", recording)
        return seen

    @staticmethod
    def frames():
        x = pandas.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0], "t": [0, 1]})
        c = pandas.DataFrame(
            {
                "a": numpy.linspace(0, 1, 120),
                "region": ["n", "s"] * 60,
                "t": [0, 1] * 60,
                "y": 0.0,
            }
        )
        return x, c

    def test_identify_runs_the_adapter_and_documents_every_step(
        self, monkeypatch
    ):
        adapter = self.install(
            monkeypatch,
            tests=(battery.Test(name="p1", kind="placebo", p_value=0.5),),
            sens={"holds": True, "note": "ok"},
        )
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            strata=("region",),
            controls=(causal.Outcome(variable="nco"),),
        )
        out = analysis.Identification(
            spec=spec, x=x, budget=BUDGET, seed=9, learner="boosted"
        ).identify(
            c,
            attestors={"positivity": "A"},
            certified=("coverage_aipw", "overlap"),
        )
        assert adapter.seen[0] == (9, "boosted", pytest.approx(0.01))
        assert adapter.level == pytest.approx(0.96)
        report = out.documents["identification_report.json"]
        assert report["status"] == "identified"
        assert report["strategy"] == "backdoor_aipw"
        assert report["estimand"] == "ATE"
        assert report["level"] == pytest.approx(0.96)
        assert report["alpha_primary"] == pytest.approx(0.04)
        assert report["alpha_falsify"] == pytest.approx(0.01)
        assert report["estimate"] == {
            "point": 1.5,
            "se": 0.2,
            "low": 1.1,
            "high": 1.9,
            "n": 40,
            "detail": {"extra": 1},
        }
        assert report["design"] == {"prepared": True}
        assert report["multiverse_not_run"] == []
        assert report["verdict"] == {
            "hypothesis": "ATE of t on y = 0",
            "labelled": "causal, under the attested assumptions",
            "interval_excludes_zero": True,
        }
        assert "dag" not in report
        assert "subgroups" not in report
        assert report["notes"] == [UNCHECKED]
        falsification = out.documents["falsification_report.json"]
        assert falsification["gate"] == "battery_nco"
        assert falsification["ran"] is True
        assert falsification["passed"] is True
        assert falsification["alpha"] == pytest.approx(0.01)
        assert falsification["tests"] == [
            {
                "name": "p1",
                "kind": "placebo",
                "p_value": 0.5,
                "estimate": None,
                "se": None,
            }
        ]
        replication = falsification["replication"]
        assert set(replication["by_column"]) == {"region"}
        assert replication["passed"] is True
        assert out.documents["sensitivity_report.json"] == {
            "holds": True,
            "note": "ok",
        }
        facts = decisions[0]
        assert facts == tier.Inputs(
            identified=True,
            needed=(COVARIATES, "positivity", "no_interference"),
            attestors={"positivity": "A"},
            confirmatory=True,
            sound=True,
            gates=("overlap",),
            interval="coverage_aipw",
            ran=True,
            passed=True,
            negative=True,
            gate="battery_nco",
            replicated=True,
            holds=True,
            sensitivity="sensitivity_bound",
            unit=False,
            instrument=False,
            certified=("coverage_aipw", "overlap"),
            checked=False,
        )
        claims = out.documents["causal_claims.json"]
        assert claims["certified_gates_used"] == ["coverage_aipw", "overlap"]
        assert claims["assumptions"] == {
            COVARIATES: "",
            "positivity": "A",
            "no_interference": "",
        }
        assert claims["strategy"] == "backdoor_aipw"

    def test_the_verdict_records_whether_the_interval_excludes_zero(
        self, monkeypatch
    ):
        x, c = self.frames()
        cases = [
            (
                estimator.Est(
                    estimate=1.0, se=0.1, low=-1.0, high=1.0, n=5, detail={}
                ),
                False,
            ),
            (
                estimator.Est(
                    estimate=-1.0, se=0.1, low=-2.0, high=-0.5, n=5, detail={}
                ),
                True,
            ),
            (
                estimator.Est(
                    estimate=0.0, se=0.1, low=0.0, high=1.0, n=5, detail={}
                ),
                False,
            ),
            (
                estimator.Est(
                    estimate=1.0,
                    se=float("nan"),
                    low=float("nan"),
                    high=float("nan"),
                    n=5,
                    detail={},
                ),
                None,
            ),
        ]
        for found, expected in cases:
            self.install(monkeypatch, found=found)
            out = analysis.Identification(
                spec=self.block(), x=x, budget=BUDGET
            ).identify(c, certified=())
            report = out.documents["identification_report.json"]
            assert report["verdict"]["interval_excludes_zero"] is expected

    def test_a_design_error_gives_a_refusal_with_the_error_text(
        self, monkeypatch
    ):
        adapter = self.install(monkeypatch, prepare_error="boom")
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, checks={"hash": "h"}
        ).identify(c, certified=())
        report = out.documents["identification_report.json"]
        assert report["reason"] == "design could not be assessed: boom"
        assert report["dag"] == {"hash": "h"}
        assert report["estimate"] is None
        assert adapter.seen[1] == 0
        assert out.documents["causal_claims.json"]["tier"] is None

    def test_a_refusal_from_the_design_stops_before_the_estimate(
        self, monkeypatch
    ):
        adapter = self.install(monkeypatch, refusal_text="not here")
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET
        ).identify(c, certified=())
        assert (
            out.documents["identification_report.json"]["reason"] == "not here"
        )
        assert adapter.seen[1] == 0
        assert out.documents["causal_claims.json"]["status"] == "not_identified"

    def test_an_estimate_error_gives_a_refusal_with_the_error_text(
        self, monkeypatch
    ):
        self.install(monkeypatch, estimate_error="too thin")
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, checks={"hash": "h"}
        ).identify(c, certified=())
        report = out.documents["identification_report.json"]
        assert report["reason"] == "too thin"
        assert report["dag"] == {"hash": "h"}
        assert out.documents["causal_claims.json"]["tier"] is None

    def test_a_controls_error_is_a_note_and_the_battery_did_not_run(
        self, monkeypatch
    ):
        self.install(monkeypatch, controls_error="no controls")
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET
        ).identify(c, certified=())
        report = out.documents["identification_report.json"]
        assert report["notes"][0] == "controls could not run: no controls"
        assert len(report["notes"]) == 2
        assert decisions[0].ran is False
        assert decisions[0].passed is False
        assert decisions[0].negative is False
        assert out.documents["falsification_report.json"]["ran"] is False

    def test_a_single_treated_unit_is_neither_replicated_nor_subgrouped(
        self,
        monkeypatch,
    ):
        self.install(monkeypatch, single=True)
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            strata=("region",),
            subgroups=(causal.Subgroup(column="region", values=("n",)),),
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(
            c, certified=()
        )
        falsification = out.documents["falsification_report.json"]
        assert falsification["replication"] == {"by_column": {}, "passed": None}
        assert "subgroups" not in out.documents["identification_report.json"]
        assert decisions[0].unit is True
        assert decisions[0].confirmatory is False
        assert decisions[0].replicated is None
        assert out.documents["sensitivity_report.json"] == {
            "holds": None,
            "note": "single treated unit: inference is the placebo permutation",
        }

    def test_without_strata_replication_is_not_attempted(self, monkeypatch):
        self.install(monkeypatch)
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET
        ).identify(c, certified=())
        falsification = out.documents["falsification_report.json"]
        assert falsification["replication"] == {"by_column": {}, "passed": None}

    def test_the_weak_flag_of_the_adapter_reaches_the_tier(self, monkeypatch):
        self.install(monkeypatch, weak_after=True)
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        analysis.Identification(spec=self.block(), x=x, budget=BUDGET).identify(
            c, certified=()
        )
        assert decisions[0].instrument is True

    def test_declared_subgroups_are_estimated_and_reported(self, monkeypatch):
        self.install(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("n", "s")),)
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(
            c, certified=("subgroup_holm",)
        )
        report = out.documents["identification_report.json"]
        assert report["subgroups"]["gate"]["status"] == "gating"
        claims = out.documents["causal_claims.json"]
        assert claims["subgroups"]["gate"] == "gating"
        assert claims["subgroups"]["family_size"] == 2
        assert claims["subgroups"]["alpha"] == pytest.approx(0.04)

    def test_unnamed_gates_come_from_the_shipped_certificate_sorted(
        self, monkeypatch
    ):
        self.install(monkeypatch)
        monkeypatch.setattr(
            certified.Certificates,
            "passed",
            lambda self: {"zeta", "alpha", "mid"},
        )
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("n",)),)
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(c)
        assert decisions[0].certified == ("alpha", "mid", "zeta")
        claims = out.documents["causal_claims.json"]
        assert claims["certified_gates_used"] == ["alpha", "mid", "zeta"]
        shipped = certified.Gate.decide(strata.Strata.stratify)
        group = out.documents["identification_report.json"]["subgroups"]
        assert group["gate"]["status"] == shipped.status

    def test_a_declared_dag_checks_the_set_and_the_reports_carry_the_extras(
        self,
        monkeypatch,
    ):
        self.install(monkeypatch)
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        graph = self.scmle_dag(
            ("a", "t"), ("a", "y"), ("b", "t"), ("b", "y"), ("t", "y")
        )
        out = analysis.Identification(
            spec=self.block(),
            x=x,
            budget=BUDGET,
            dag=graph,
            checks={"hash": "h"},
        ).identify(c, certified=(), attestations={"applied": []})
        assert decisions[0].checked is True
        report = out.documents["identification_report.json"]
        assert report["notes"] == []
        assert report["dag"] == {"hash": "h"}
        claims = out.documents["causal_claims.json"]
        assert claims["attestations"] == {"applied": []}
        plain = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET
        ).identify(c, certified=())
        assert "dag" not in plain.documents["identification_report.json"]
        assert "attestations" not in plain.documents["causal_claims.json"]

    @staticmethod
    def scmle_dag(*edges):
        return scmle.assurance.admissibility.dag.Dag.build(
            source="test", edges=edges
        )

    def test_other_strategies_count_as_checked_and_use_their_own_gates(
        self,
        monkeypatch,
    ):
        self.install(monkeypatch, strategy="randomized_diff")
        decisions = self.record_decisions(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            strategies=("randomized_diff",),
            assumptions=("randomized_assignment", "no_interference"),
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(
            c, certified=()
        )
        facts = decisions[0]
        assert facts.checked is True
        assert facts.interval == "coverage_randomized"
        assert facts.gate == "battery_nco"
        assert facts.gates == ()
        assert facts.sensitivity is None
        assert facts.needed == ("randomized_assignment", "no_interference")
        assert out.documents["identification_report.json"]["notes"] == []
        assert (
            out.documents["causal_claims.json"]["strategy"] == "randomized_diff"
        )

    def test_the_multiverse_that_was_not_run_is_listed(self, monkeypatch):
        self.install(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            strategies=("backdoor_aipw", "randomized_diff"),
            assumptions=(*ASSUMPTIONS, "randomized_assignment"),
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(
            c, certified=()
        )
        report = out.documents["identification_report.json"]
        assert report["multiverse_not_run"] == ["randomized_diff"]

    def test_without_an_eligible_strategy_identify_refuses_with_the_dag_findings(
        self,
    ):
        x, c = self.frames()
        spec = self.block(assumptions=("positivity",))
        out = analysis.Identification(
            spec=spec, x=x, budget=BUDGET, checks={"hash": "h"}
        ).identify(c)
        assert out.documents["identification_report.json"]["dag"] == {
            "hash": "h"
        }
        assert out.documents["causal_claims.json"]["status"] == "not_identified"

    def test_design_only_documents_a_design_with_no_estimate(self, monkeypatch):
        adapter = self.install(monkeypatch)
        x = self.frames()[0]
        spec = self.block(strategies=("backdoor_aipw", "randomized_diff"))
        out = analysis.Identification(
            spec=spec,
            x=x,
            budget=BUDGET,
            seed=4,
            learner="boosted",
            checks={"hash": "h"},
        ).diagnose()
        assert adapter.seen[0] == (4, "boosted", pytest.approx(0.01))
        assert analysis.NOT_ESTIMATED == (
            "no estimate was computed on the confirmation set: it was not "
            "available to the run, or the claim could not be registered, so the "
            "claim is unverified. `identify` computes the estimate on the single "
            "opening of C when the ledger hands it the released rows "
            "(`scmle.causal.claim`)."
        )
        assert out.documents["identification_report.json"] == {
            "status": "identified",
            "strategy": "backdoor_aipw",
            "estimand": "ATE",
            "estimate": None,
            "design": {"prepared": True},
            "multiverse_not_run": [],
            "notes": [analysis.NOT_ESTIMATED],
            "dag": {"hash": "h"},
        }
        assert out.documents["falsification_report.json"] == {
            "ran": False,
            "note": analysis.NOT_ESTIMATED,
        }
        assert out.documents["sensitivity_report.json"] == {
            "holds": None,
            "note": analysis.NOT_ESTIMATED,
        }
        assert out.decision == tier.Assignment(
            tier=qualification.Tier.UNVERIFIED,
            status="identified",
            conditions=dict.fromkeys(tier.CONDITIONS, False),
            reasons=(analysis.NOT_ESTIMATED,),
            action="downgrade_tier",
        )
        claims = out.documents["causal_claims.json"]
        assert claims["tier"] == "unverified"
        assert claims["status"] == "identified"
        assert claims["assumptions"] == {
            COVARIATES: "",
            "positivity": "",
            "no_interference": "",
        }
        assert claims["conditions"] == dict.fromkeys(tier.CONDITIONS, False)
        assert claims["action"] == "downgrade_tier"
        assert adapter.seen[1] == 0

    def test_design_only_without_a_dag_check_has_no_dag_entry(
        self, monkeypatch
    ):
        self.install(monkeypatch)
        x = self.frames()[0]
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET
        ).diagnose()
        assert "dag" not in out.documents["identification_report.json"]

    def test_design_only_refuses_like_identify(self, monkeypatch):
        x = self.frames()[0]
        none = analysis.Identification(
            spec=self.block(assumptions=("positivity",)),
            x=x,
            budget=BUDGET,
            checks={"hash": "h"},
        ).diagnose()
        assert none.documents["identification_report.json"]["dag"] == {
            "hash": "h"
        }
        assert (
            none.documents["causal_claims.json"]["status"] == "not_identified"
        )
        self.install(monkeypatch, prepare_error="boom")
        broken = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, checks={"hash": "h"}
        ).diagnose()
        report = broken.documents["identification_report.json"]
        assert report["reason"] == "design could not be assessed: boom"
        assert report["dag"] == {"hash": "h"}
        self.install(monkeypatch, refusal_text="no overlap")
        refused = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, checks={"hash": "h"}
        ).diagnose()
        report = refused.documents["identification_report.json"]
        assert report["reason"] == "no overlap"
        assert report["dag"] == {"hash": "h"}

    # further pins found by mutation testing

    @staticmethod
    def thin_overlap_rows(n, seed):
        frame = TestIdentificationRunMutants.overlap_failing(n, seed)
        rng = numpy.random.default_rng(seed + 100)
        reach = 1 / (1 + numpy.exp(-4.0 * frame["a"]))
        return frame.assign(z=(rng.uniform(size=n) < reach).astype(float))

    def test_the_declared_minimum_share_reaches_every_backdoor_estimate(self):
        x, c = self.thin_overlap_rows(3000, 0), self.thin_overlap_rows(3000, 1)
        spec = self.block(
            trim=0.2,
            retained=0.99,
            controls=(causal.Exposure(variable="z"),),
        )
        adapter = adjustment.Backdoor(spec, x, 0, "linear", 0.01)
        adapter.prepare()
        assert adapter.refusal is None
        with pytest.raises(ValueError, match=r"declared minimum share 0\.99"):
            adapter.estimate(c, 0.95)
        with pytest.raises(ValueError, match=r"declared minimum share 0\.99"):
            adapter.reckon(c, 0.95)
        with pytest.raises(ValueError, match=r"declared minimum share 0\.99"):
            adapter.controls(c, 0.95)
        lenient = self.block(
            trim=0.2,
            retained=0.1,
            controls=(causal.Exposure(variable="z"),),
        )
        ok = adjustment.Backdoor(lenient, x, 0, "linear", 0.01)
        ok.prepare()
        assert ok.estimate(c, 0.95).n < len(c)
        assert ok.reckon(c, 0.95).n < len(c)
        assert len(ok.controls(c, 0.95)) == 1

    def test_the_boosted_learner_and_seed_reach_every_nuisance_fit(self):
        x = self.with_exposure(IdentificationRun.observational(800, 1), 50)
        c = self.with_exposure(IdentificationRun.observational(800, 2), 51)
        spec = self.backdoor_spec(
            sensitivity=None,
            controls=(
                causal.Outcome(variable="nco"),
                causal.Exposure(variable="z"),
            ),
        )
        adapter = adjustment.Backdoor(spec, x, 5, "boosted", 0.01)
        adapter.prepare()
        direct = aipw.Nuisances.fit(x, ("a", "b"), "t", "y", 5, "boosted")
        assert adapter.design["nuisance_digest"] == direct.digest
        assert adapter.design["learner"] == "boosted"
        assert (
            direct.digest
            != aipw.Nuisances.fit(x, ("a", "b"), "t", "y", 0, "boosted").digest
        )
        other = aipw.Nuisances.fit(x, ("a", "b"), "t", "nco", 5, "boosted")
        found = other.estimate(c, "t", "nco", "ATE", 0.9, 0.0, 0.5)
        got = adapter.reckon(c, 0.9, "nco")
        assert (got.estimate, got.se) == (found.estimate, found.se)
        exposure = aipw.Nuisances.fit(x, ("a", "b"), "z", "y", 5, "boosted")
        expected = exposure.estimate(c, "z", "y", "ATE", 0.9, 0.0, 0.5)
        tests = adapter.controls(c, 0.9)
        assert tests[1] == battery.Test.wald(
            "negative_exposure:z",
            "negative_exposure",
            expected.estimate,
            expected.se,
        )

    def test_the_randomized_estimate_for_another_outcome_keeps_level_and_counts(
        self,
    ):
        spec = self.block(strategies=("randomized_diff",))
        adapter = adjustment.Experiment(
            spec, IdentificationRun.observational(300, 1), 0, "linear", 0.01
        )
        c = IdentificationRun.observational(600, 2)
        out = adapter.reckon(c, 0.8, "nco")
        direct = aipw.Difference.contrast(c, "t", "nco", 0.8)
        assert (out.estimate, out.se, out.low, out.high, out.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert out.detail == {}

    def test_the_backdoor_adapter_names_the_missing_preparation_exactly(self):
        adapter = adjustment.Backdoor(
            self.backdoor_spec(),
            IdentificationRun.observational(100, 1),
            0,
            "linear",
            0.01,
        )
        with pytest.raises(ValueError, match=r"^prepare\(\) must run first$"):
            adapter.estimate(IdentificationRun.observational(100, 2), 0.95)
        with pytest.raises(ValueError, match=r"^prepare\(\) must run first$"):
            adapter.sensitivity(IdentificationRun.observational(100, 2), 0.95)

    def test_the_adapters_name_their_missing_declarations_exactly(self):
        frame = IdentificationRun.did_frame(1, 50)
        did_adapter = scmle.causal.identification.run.panel.Differences(
            self.did_spec(unit=None), frame, 0, "linear", 0.01
        )
        with pytest.raises(
            ValueError, match=r"^did needs unit, time and adoption$"
        ):
            did_adapter.columns()
        iv_adapter = exogeneity.Instrument(
            self.iv_spec(instrument=None),
            self.iv_world(50, 1),
            0,
            "linear",
            0.01,
        )
        with pytest.raises(ValueError, match=r"^iv needs an instrument$"):
            iv_adapter.fit(self.iv_world(50, 1), 0.95)
        rd_adapter = exogeneity.Discontinuity(
            self.rd_spec(cutoff=None), self.rd_world(50, 1), 0, "linear", 0.01
        )
        message = r"^rd needs a running variable and cutoff$"
        with pytest.raises(ValueError, match=message):
            rd_adapter.prepare()
        with pytest.raises(ValueError, match=message):
            rd_adapter.fit(self.rd_world(50, 1), 0.95)
        panel = self.synthetic_panel()
        synth_adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(time=None), panel, 0, "linear", 0.01
        )
        with pytest.raises(ValueError, match=r"^synth needs unit and time$"):
            synth_adapter.estimate(panel, 0.95)
        two = panel.copy()
        two.loc[(two.u == 1) & (two.t >= 12), "d"] = 1.0
        many = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), two, 0, "linear", 0.01
        )
        with pytest.raises(
            ValueError,
            match=r"^synthetic control needs exactly one treated unit$",
        ):
            many.estimate(two, 0.95)

    def test_the_synthetic_interval_limits_are_not_a_number(self):
        panel = self.synthetic_panel()
        adapter = scmle.causal.identification.run.panel.Synth(
            self.synth_spec(), panel, 0, "linear", 0.01
        )
        out = adapter.estimate(panel, 0.95)
        assert out.se != out.se
        assert out.low != out.low
        assert out.high != out.high

    def test_the_rd_design_reads_the_balance_covariates_from_x(self):
        frame = self.rd_world(500, 1).drop(columns="cov")
        adapter = exogeneity.Discontinuity(
            self.rd_spec(), frame, 0, "linear", 0.01
        )
        with pytest.raises(KeyError, match="cov"):
            adapter.prepare()

    def test_the_rd_bandwidth_sensitivity_is_compared_with_the_headline_on_a_null(
        self,
    ):
        rng = numpy.random.default_rng(4)
        n = 3000
        running = rng.uniform(-1, 1, n)
        frame = pandas.DataFrame(
            {
                "x": running,
                "y": 0.3 * running + rng.normal(scale=0.5, size=n),
                "cov": rng.normal(size=n),
            }
        )
        other = frame.assign(
            y=0.3 * frame["x"] + rng.normal(scale=0.5, size=n),
        )
        adapter = exogeneity.Discontinuity(
            self.rd_spec(), frame, 0, "linear", 0.01
        )
        adapter.prepare()
        out = adapter.sensitivity(other, 0.95)
        fit = rd.Estimate.fit(other, "x", "y", 0.0, 0.95, adapter.bandwidth, ())
        stable = [
            (row["low"] <= 0 <= row["high"]) == (fit.low <= 0 <= fit.high)
            for row in fit.sensitivity.values()
        ]
        assert fit.low <= 0 <= fit.high
        assert out["same_conclusion_at_all_multiples"] is all(stable)
        flipped = frame.assign(y=frame["y"] + 2.0 * (frame["x"] >= 0))
        jump = adapter.sensitivity(flipped, 0.95)
        refit = rd.Estimate.fit(
            flipped, "x", "y", 0.0, 0.95, adapter.bandwidth, ()
        )
        assert jump["bandwidth_sensitivity"] == refit.sensitivity
        assert refit.low > 0

    @staticmethod
    def small_effect_panel(tau):
        return IdentificationRun.did_frame(2, 400, tau=tau)

    def test_the_did_sensitivity_holds_only_when_the_widened_interval_avoids_zero(
        self,
    ):
        spec = self.did_spec(sensitivity=causal.Confounding(multiple=0.01))
        adapter = scmle.causal.identification.run.panel.Differences(
            spec, IdentificationRun.did_frame(1, 100), 0, "linear", 0.01
        )
        positive = adapter.sensitivity(self.small_effect_panel(0.5), 0.95)
        assert 0 < positive["low"] < 1
        assert positive["holds"] is True
        negative = adapter.sensitivity(self.small_effect_panel(-0.5), 0.95)
        assert -1 < negative["high"] < 0
        assert negative["holds"] is True
        null = adapter.sensitivity(self.small_effect_panel(0.0), 0.95)
        assert null["low"] < 0 < null["high"] < 1
        assert null["holds"] is False
        mirror = adapter.sensitivity(
            self.small_effect_panel(0.0).assign(y=lambda f: -f["y"]), 0.95
        )
        assert -1 < mirror["low"] < 0 < mirror["high"]
        assert mirror["holds"] is False

    def test_replication_goes_on_after_a_thin_or_failing_stratum_or_column(
        self,
    ):
        spec = self.block(strata=("region", "other"))
        thin = self.strata_frame(a=10, b=60, c=60)
        thin["other"] = ["p", "q"] * 65
        out = strata.Strata(
            adapter=self.stub_for(spec), rows=thin, level=0.95
        ).replicate(1.0, 0.05)
        assert set(out["by_column"]["region"]["strata"]) == {
            "region=b",
            "region=c",
        }
        failing = self.strata_frame(a=60, b=60, c=60)
        failing["bad"] = (failing["region"] == "a").astype(float)
        failing["other"] = ["p", "q"] * 90
        out = strata.Strata(
            adapter=self.stub_for(spec), rows=failing, level=0.95
        ).replicate(1.0, 0.05)
        assert set(out["by_column"]["region"]["strata"]) == {
            "region=b",
            "region=c",
        }
        skipped = self.strata_frame(a=10, b=10, r=120)
        skipped["other"] = ["p", "q"] * 70
        out = strata.Strata(
            adapter=self.stub_for(spec), rows=skipped, level=0.95
        ).replicate(1.0, 0.05)
        assert out["by_column"]["region"] == {
            "skipped": "fewer than two usable strata"
        }
        assert set(out["by_column"]["other"]["strata"]) == {
            "other=p",
            "other=q",
        }

    def test_the_replication_level_is_the_one_asked_for(self):
        spec = self.block(strata=("region",))
        frame = self.strata_frame(a=60, b=60)
        out = strata.Strata(
            adapter=self.stub_for(spec), rows=frame, level=0.95
        ).replicate(1.0, 0.01)
        assert out["by_column"]["region"]["alpha"] == 0.01

    def test_a_subgroup_of_exactly_the_minimum_rows_is_estimated(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("a", "b")),)
        )
        adapter = self.stub_for(spec)
        report = strata.Strata(
            adapter=adapter, rows=self.strata_frame(a=50, b=49), level=0.93
        ).stratify(spec.subgroups)
        first, second = report["hypotheses"]
        assert first["skipped"] is None
        assert first["n"] == 50
        assert second["skipped"] == "fewer than 50 rows"
        assert adapter.calls == [(50, 0.93)]

    def test_the_subgroup_family_level_is_the_exact_complement_of_the_level(
        self,
    ):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("a",)),)
        )
        report = strata.Strata(
            adapter=self.stub_for(spec),
            rows=self.strata_frame(a=60),
            level=0.9877,
        ).stratify(spec.subgroups)
        assert report["alpha"] == pytest.approx(0.0123, abs=1e-12)

    @staticmethod
    def write_certificate(path, rows, passed=True):
        entry = {
            "method_hash": certified.Gate.fingerprint(strata.Strata.stratify),
            "passed": passed,
            "min_certified_rows": rows,
        }
        path.write_text(json.dumps({"gates": {"subgroup_holm": entry}}))

    def test_the_certified_minimum_size_decides_which_subgroups_gate(
        self, monkeypatch, tmp_path
    ):
        store = tmp_path / "subgroups.json"
        self.write_certificate(store, 80)
        monkeypatch.setattr(certified, "SUBGROUP_STORE_PATH", store)
        found = {"hypotheses": [{"n": 100}, {"n": 80}, {"n": 79}, {"n": None}]}
        strata.Strata.certify(found, ("subgroup_holm",))
        assert found["gate"]["status"] == "gating"
        assert found["gate"]["rows"] == 80
        assert [r["certified_size"] for r in found["hypotheses"]] == [
            True,
            True,
            False,
            False,
        ]
        unnamed = {"hypotheses": [{"n": 80}, {"n": 79}]}
        strata.Strata.certify(unnamed, None)
        assert unnamed["gate"] == {
            "status": "gating",
            "reason": "family-wise error and power met their pre-registered floors",
            "rows": 80,
        }
        assert [r["certified_size"] for r in unnamed["hypotheses"]] == [
            True,
            False,
        ]
        left_out = {"hypotheses": [{"n": 80}]}
        strata.Strata.certify(left_out, ("other",))
        assert left_out["gate"]["status"] == "descriptive"
        assert left_out["gate"]["rows"] == 80
        assert left_out["hypotheses"][0]["certified_size"] is False

    def test_a_refusal_from_the_design_keeps_the_dag_findings(
        self, monkeypatch
    ):
        self.install(monkeypatch, refusal_text="not here")
        x, c = self.frames()
        out = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, checks={"hash": "h"}
        ).identify(c, certified=())
        assert out.documents["identification_report.json"]["dag"] == {
            "hash": "h"
        }

    def test_an_exposure_control_is_only_a_note_for_other_strategies(
        self, monkeypatch
    ):
        self.install(monkeypatch)
        x, c = self.frames()
        spec = self.block(
            controls=(causal.Exposure(variable="z"),),
        )
        out = analysis.Identification(spec=spec, x=x, budget=BUDGET).identify(
            c, certified=()
        )
        assert out.documents["identification_report.json"]["notes"] == [
            UNCHECKED
        ]
        self.install(monkeypatch, strategy="iv")
        instrumental = self.block(
            estimand="LATE",
            strategies=("iv",),
            instrument="z",
            assumptions=(
                "instrument_relevance",
                "exclusion",
                "independence",
                "monotonicity",
            ),
            controls=(causal.Exposure(variable="z"),),
        )
        other = analysis.Identification(
            spec=instrumental, x=x, budget=BUDGET
        ).identify(c, certified=())
        assert other.documents["identification_report.json"]["notes"] == [
            self.exposure_note("z")
        ]

    def test_design_only_asks_the_declared_dag_about_the_adjustment_set(
        self,
        monkeypatch,
    ):
        self.install(monkeypatch)
        x = self.frames()[0]
        bad = self.scmle_dag(
            ("a", "t"),
            ("a", "y"),
            ("b", "t"),
            ("b", "y"),
            ("t", "y"),
            ("u", "t"),
            ("u", "y"),
        )
        refused = analysis.Identification(
            spec=self.block(), x=x, budget=BUDGET, dag=bad
        ).diagnose()
        assert (
            refused.documents["causal_claims.json"]["status"]
            == "not_identified"
        )
        declared = self.block(dag="dag.json")
        missing = analysis.Identification(
            spec=declared, x=x, budget=BUDGET
        ).diagnose()
        assert (
            missing.documents["causal_claims.json"]["status"]
            == "not_identified"
        )
        good = self.scmle_dag(
            ("a", "t"), ("a", "y"), ("b", "t"), ("b", "y"), ("t", "y")
        )
        kept = analysis.Identification(
            spec=declared, x=x, budget=BUDGET, dag=good
        ).diagnose()
        assert kept.documents["causal_claims.json"]["status"] == "identified"
        assert (
            kept.documents["causal_claims.json"]["strategy"] == "backdoor_aipw"
        )

    def test_the_family_level_keeps_the_denominator_limit_of_a_billion(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="region", values=("a",)),)
        )
        report = strata.Strata(
            adapter=self.stub_for(spec),
            rows=self.strata_frame(a=60),
            level=0.9894368340493388,
        ).stratify(spec.subgroups)
        assert report["alpha"] == 0.0105631659506612

    def test_the_backdoor_sensitivity_reads_boolean_columns_as_numbers(self):
        spec = self.backdoor_spec(
            sensitivity=causal.Confounding(benchmark="fixed", strength=0.3)
        )
        adapter = self.prepared(spec)[0]
        c = self.confirm_rows()
        flagged = c.assign(t=c["t"].astype(bool))
        assert adapter.sensitivity(flagged, 0.9) == adapter.sensitivity(c, 0.9)
