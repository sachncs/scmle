"""End to end: refusal, tiers, determinism and the held-out-only world."""

import json

import numpy
import pandas
import pytest

from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.causal.identification.run import analysis
from scmle.causal.identification.run import documents
from scmle.causal.identification.run import estimator
from scmle.causal.identification.run import strata

BUDGET = budget.Alpha.create(0.05, 0.1)
COVARIATES = "unconfoundedness_given:a,b"
ASSUMPTIONS = (COVARIATES, "positivity", "no_interference")
GATES = (
    "coverage_aipw",
    "overlap",
    "battery_nco",
    "sensitivity_bound",
    "coverage_did",
    "battery_pretrend",
    "sensitivity_did",
    "coverage_iv",
    "iv_strength",
    "coverage_rd",
    "density_rd",
    "battery_rd",
)
NAMED = dict.fromkeys(
    (
        "positivity",
        "no_interference",
        COVARIATES,
        "parallel_trends",
        "no_anticipation",
        "instrument_relevance",
        "exclusion",
        "independence",
        "monotonicity",
        "continuity_at_cutoff",
        "no_manipulation",
        "synthetic_hull",
    ),
    "A. Analyst, 2026-11-04",
)


class IdentificationRun:
    """Fixtures and helpers the identification run tests share."""

    @staticmethod
    def observational(n: int, seed: int, tau: float = 2.0, hidden: float = 0.0):
        """Confounded by observed a, b; optional hidden u hitting both outcomes."""
        rng = numpy.random.default_rng(seed)
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        u = rng.standard_normal(n)
        e = 1 / (1 + numpy.exp(-(0.8 * a + 0.4 * b + hidden * u)))
        t = (rng.uniform(size=n) < e).astype(float)
        base = 1.0 * a - 0.5 * b + hidden * u
        y = tau * t + base + rng.standard_normal(n)
        nco = 0.7 * a - 0.3 * b + hidden * u + rng.standard_normal(n)
        region = numpy.where(rng.uniform(size=n) < 0.5, "n", "s")
        return pandas.DataFrame(
            {"a": a, "b": b, "t": t, "y": y, "nco": nco, "region": region}
        )

    @staticmethod
    def block(**changes) -> causal.Question:
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": ASSUMPTIONS,
            "strategies": ("backdoor_aipw",),
            "controls": (causal.Outcome(variable="nco"),),
            "strata": ("region",),
            "sensitivity": causal.Confounding(
                benchmark="strongest_observed", strength=1.0
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def did_frame(seed, n=120, tau=1.5, periods=5):
        rng = numpy.random.default_rng(seed)
        rows = []
        for u in range(n):
            g = 3.0 if u < n // 2 else numpy.nan
            level = rng.normal()
            region = "n" if u % 2 else "s"
            for t in range(periods):
                y = level + 0.3 * t + rng.normal(scale=0.7)
                nco = level + 0.3 * t + rng.normal(scale=0.7)
                if g == g and t >= g:
                    y += tau
                rows.append((u, t, g, y, nco, region))
        return pandas.DataFrame(
            rows, columns=["id", "t", "g", "y", "nco", "region"]
        )


class StubAdapter(estimator.Estimator):
    name = "stub"

    def estimate(self, c, level):
        self.design["overlap_on_c"] = len(c)
        self.weak = self.weak or len(c) < 100
        return estimator.Est(
            estimate=1.0, se=0.1, low=0.8, high=1.2, n=len(c), detail={}
        )


class TestIdentificationRun:
    """The identification run tests."""

    @staticmethod
    def go(spec, x, c, dag=None, **kw):
        kw.setdefault("attestors", NAMED)
        kw.setdefault("certified", GATES)
        return analysis.Identification(
            spec=spec, x=x, budget=BUDGET, dag=dag
        ).identify(c, **kw)

    def test_no_eligible_strategy_prints_no_estimate(self):
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:135.
        # Enforces website/src/learn/what-scmle-cannot-do.html:27-28.
        spec = IdentificationRun.block(assumptions=("positivity",))
        out = self.go(
            spec,
            IdentificationRun.observational(500, 1),
            IdentificationRun.observational(500, 2),
        )
        claims = out.documents["causal_claims.json"]
        report = out.documents["identification_report.json"]
        assert claims["status"] == "not_identified" and claims["tier"] is None
        assert report["estimate"] is None and report["action"] == "refuse_claim"
        assert "associational" in report["note"]
        assert set(out.documents) == set(documents.DOCUMENTS)

    def test_an_identified_run_without_a_dag_is_attested_with_a_reason(self):
        out = self.go(
            IdentificationRun.block(),
            IdentificationRun.observational(3000, 1),
            IdentificationRun.observational(4000, 2),
        )
        report = out.documents["identification_report.json"]
        claims = out.documents["causal_claims.json"]
        est = report["estimate"]
        assert est["low"] < 2.0 < est["high"]
        assert claims["tier"] == "attested"
        assert any("unchecked attestation" in r for r in claims["reasons"])
        assert (
            claims["hashes"]["identification_report.json"]
            == out.hashes["identification_report.json"]
        )

    def test_with_a_checked_dag_and_certificates_the_claim_is_confirmed(self):
        import scmle.assurance.admissibility.dag

        graph = scmle.assurance.admissibility.dag.Dag.build(
            source="test",
            edges=(
                ("a", "t"),
                ("a", "y"),
                ("b", "t"),
                ("b", "y"),
                ("t", "y"),
                ("a", "nco"),
                ("b", "nco"),
            ),
        )
        spec = IdentificationRun.block(
            sensitivity=causal.Confounding(
                benchmark="strongest_observed", strength=0.2
            )
        )
        out = self.go(
            spec,
            IdentificationRun.observational(3000, 3),
            IdentificationRun.observational(5000, 4),
            dag=graph,
        )
        claims = out.documents["causal_claims.json"]
        assert claims["tier"] == "confirmed", claims["reasons"]
        assert all(claims["conditions"].values())
        assert "does not say the assumptions are true" in claims["limits"]

    def test_uncertified_gates_keep_the_claim_at_attested(self):
        # Enforces docs/ARTIFACTS.md:52.
        out = self.go(
            IdentificationRun.block(),
            IdentificationRun.observational(2000, 5),
            IdentificationRun.observational(3000, 6),
            certified=(),
        )
        assert out.documents["causal_claims.json"]["tier"] == "attested"

    def test_the_held_out_estimate_alone_is_not_confirmed(self):
        # unobserved confounding, significant on C, no negative control, no strata
        # Enforces docs/GLOSSARY.md:410.
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:134.
        # Enforces website/src/learn/glossary.html:199.
        # Enforces website/src/learn/what-scmle-cannot-do.html:27-28.
        # Enforces website/src/learn/when-things-go-wrong.html:168.
        # Enforces website/src/pages/docs/causal-decision.astro:64.
        spec = IdentificationRun.block(controls=(), strata=(), sensitivity=None)
        x, c = (
            IdentificationRun.observational(3000, 7, hidden=1.2),
            IdentificationRun.observational(5000, 8, hidden=1.2),
        )
        out = self.go(spec, x, c)
        est = out.documents["identification_report.json"]["estimate"]
        assert est["low"] > 0
        assert out.documents["causal_claims.json"]["tier"] != "confirmed"

    def test_a_shared_hidden_confounder_is_flagged_by_the_negative_control(
        self,
    ):
        x, c = (
            IdentificationRun.observational(4000, 9, hidden=1.5),
            IdentificationRun.observational(8000, 10, hidden=1.5),
        )
        out = self.go(IdentificationRun.block(), x, c)
        fals = out.documents["falsification_report.json"]
        assert fals["rejected"] == ["negative_outcome:nco"]
        assert out.documents["causal_claims.json"]["tier"] == "unverified"

    def test_missing_attestors_make_the_claim_unverified(self):
        out = self.go(
            IdentificationRun.block(),
            IdentificationRun.observational(1500, 11),
            IdentificationRun.observational(2000, 12),
            attestors={},
        )
        assert out.documents["causal_claims.json"]["tier"] == "unverified"

    def test_the_documents_are_deterministic_and_json_ready(self):
        first = self.go(
            IdentificationRun.block(),
            IdentificationRun.observational(1500, 13),
            IdentificationRun.observational(2000, 14),
        )
        second = self.go(
            IdentificationRun.block(),
            IdentificationRun.observational(1500, 13),
            IdentificationRun.observational(2000, 14),
        )
        assert first.hashes == second.hashes
        json.dumps(first.documents, allow_nan=False, default=str)

    def test_overlap_failure_without_trimming_refuses_and_with_trimming_runs(
        self,
    ):
        rng = numpy.random.default_rng(0)

        def world(n):
            a = rng.standard_normal(n)
            e = 1 / (1 + numpy.exp(-4.0 * a))
            t = (rng.uniform(size=n) < e).astype(float)
            y = 2 * t + a + rng.standard_normal(n)
            return pandas.DataFrame(
                {"a": a, "b": rng.standard_normal(n), "t": t, "y": y}
            )

        spec = IdentificationRun.block(controls=(), strata=(), sensitivity=None)
        refused = self.go(spec, world(3000), world(3000))
        assert (
            refused.documents["causal_claims.json"]["status"]
            == "not_identified"
        )
        assert (
            "overlap gate failed"
            in refused.documents["identification_report.json"]["reason"]
        )
        trimmed = self.go(
            IdentificationRun.block(
                trim=0.05, controls=(), strata=(), sensitivity=None
            ),
            world(3000),
            world(3000),
        )
        assert (
            trimmed.documents["identification_report.json"]["estimate"]
            is not None
        )
        assert "estimand changed" in json.dumps(
            trimmed.documents["identification_report.json"]
        )

    def test_randomized_difference_runs_and_is_labelled_not_applicable_for_sensitivity(
        self,
    ):
        spec = IdentificationRun.block(
            estimand="ATE",
            strategies=("randomized_diff",),
            assumptions=("randomized_assignment", "no_interference"),
        )
        x = IdentificationRun.observational(500, 1, hidden=0.0)
        c = x.assign(t=(numpy.arange(len(x)) % 2).astype(float))
        out = self.go(
            spec, x, c, attestors=NAMED | {"randomized_assignment": "R, 2026"}
        )
        assert out.documents["sensitivity_report.json"]["applicable"] is False
        assert (
            out.documents["identification_report.json"]["strategy"]
            == "randomized_diff"
        )

    def test_difference_in_differences_runs_through_the_same_documents(self):
        spec = causal.Question(
            treatment="g",
            outcome="y",
            estimand="ATT_DID",
            unit="id",
            time="t",
            adoption="g",
            assumptions=(
                "parallel_trends",
                "no_anticipation",
                "no_interference",
            ),
            strategies=("did",),
            controls=(causal.Outcome(variable="nco"),),
            strata=("region",),
            sensitivity=causal.Confounding(multiple=1.0),
        )
        out = self.go(
            spec,
            IdentificationRun.did_frame(1, 400),
            IdentificationRun.did_frame(2, 400),
        )
        est = out.documents["identification_report.json"]["estimate"]
        assert est["low"] < 1.5 < est["high"]
        tests = [
            t["name"]
            for t in out.documents["falsification_report.json"]["tests"]
        ]
        assert "pretrend_wald" in tests
        assert out.documents["sensitivity_report.json"]["holds"] is True
        assert out.documents["causal_claims.json"]["tier"] in {
            "attested",
            "confirmed",
        }

    def test_instrument_and_discontinuity_and_synthetic_control_run(self):
        rng = numpy.random.default_rng(3)

        def iv_world(n):
            z = rng.standard_normal(n)
            u = rng.standard_normal(n)
            d = z + u + rng.standard_normal(n)
            y = 2 * d + 1.5 * u + rng.standard_normal(n)
            return pandas.DataFrame({"z": z, "d": d, "y": y})

        iv_spec = causal.Question(
            treatment="d",
            outcome="y",
            estimand="LATE",
            instrument="z",
            assumptions=(
                "instrument_relevance",
                "exclusion",
                "independence",
                "monotonicity",
            ),
            strategies=("iv",),
        )
        out = self.go(iv_spec, iv_world(3000), iv_world(3000))
        assert (
            out.documents["identification_report.json"]["estimate"]["low"]
            < 2
            < out.documents["identification_report.json"]["estimate"]["high"]
        )
        assert out.documents["causal_claims.json"]["tier"] == "attested"

        def rd_world(n):
            x = rng.uniform(-1, 1, n)
            y = 2 * x + (x >= 0) + rng.normal(scale=0.5, size=n)
            return pandas.DataFrame({"x": x, "y": y})

        rd_spec = causal.Question(
            treatment="d",
            outcome="y",
            estimand="LATE_RD",
            running_variable="x",
            cutoff=0.0,
            assumptions=("continuity_at_cutoff", "no_manipulation"),
            strategies=("rd",),
        )
        out = self.go(rd_spec, rd_world(3000), rd_world(3000))
        assert (
            out.documents["identification_report.json"]["design"]["bandwidth"]
            > 0
        )
        manip = rd_world(3000)
        manip.loc[
            manip.x.between(-0.2, 0) & (numpy.arange(3000) % 2 == 0), "x"
        ] *= -1
        refused = self.go(rd_spec, manip, rd_world(3000))
        assert (
            "density"
            in refused.documents["identification_report.json"]["reason"]
        )

        rows = []
        factors = rng.standard_normal((16, 2)).cumsum(axis=0) * 0.5
        loadings = rng.uniform(0, 1, (25, 2))
        for u in range(25):
            for t in range(16):
                y = factors[t] @ loadings[u] + rng.normal(scale=0.1)
                treated = float(u == 0 and t >= 12)
                rows.append((u, t, y + 3.0 * treated, treated))
        panel = pandas.DataFrame(rows, columns=["u", "t", "y", "d"])
        sc_spec = causal.Question(
            treatment="d",
            outcome="y",
            estimand="ATT_SC",
            unit="u",
            time="t",
            assumptions=("synthetic_hull", "no_interference"),
            strategies=("synth",),
        )
        out = self.go(sc_spec, panel, panel.iloc[:0])
        assert (
            out.documents["identification_report.json"]["estimate"]["detail"][
                "p_value"
            ]
            <= 0.05
        )
        assert out.documents["causal_claims.json"]["tier"] == "attested"
        assert any(
            "nothing to hold out" in r
            for r in out.documents["causal_claims.json"]["reasons"]
        )

    def test_c_is_only_used_after_the_design_step(self):
        # the adapter receives X alone in prepare(); C never reaches it
        import inspect

        assert (
            "c" not in inspect.signature(estimator.Estimator.prepare).parameters
        )
        assert (
            "c"
            not in inspect.signature(estimator.Estimator.__init__).parameters
        )

    def test_alphas_split_the_confirmation_level_four_to_one(self):
        primary, falsify = analysis.Identification(
            spec=None, x=None, budget=BUDGET
        ).levels()
        assert primary == pytest.approx(0.04) and falsify == pytest.approx(0.01)

    def test_design_only_never_estimates_and_is_unverified(self):
        out = analysis.Identification(
            spec=IdentificationRun.block(),
            x=IdentificationRun.observational(1500, 20),
            budget=BUDGET,
        ).diagnose()
        claims = out.documents["causal_claims.json"]
        report = out.documents["identification_report.json"]
        assert report["estimate"] is None and report["design"]["overlap_on_x"]
        assert (
            claims["tier"] == "unverified" and claims["status"] == "identified"
        )
        refused = analysis.Identification(
            spec=IdentificationRun.block(assumptions=("positivity",)),
            x=IdentificationRun.observational(500, 21),
            budget=BUDGET,
        ).diagnose()
        assert (
            refused.documents["causal_claims.json"]["status"]
            == "not_identified"
        )

    def test_replication_leaves_the_adapter_design_and_weak_flag_unchanged(
        self,
    ):
        spec = IdentificationRun.block()
        frame = pandas.DataFrame(
            {"region": ["a"] * 60 + ["b"] * 80, "y": 0.0, "t": 0}
        )
        adapter = StubAdapter(spec, frame, 0, "linear", 0.05)
        adapter.design = {"overlap_on_c": "pooled"}
        strata.Strata(adapter=adapter, rows=frame, level=0.95).replicate(
            1.0, 0.05
        )
        assert adapter.design == {"overlap_on_c": "pooled"}
        assert adapter.weak is False
