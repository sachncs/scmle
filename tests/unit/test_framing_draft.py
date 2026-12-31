import json
import socket

import numpy
import pandas
import pytest

from benchmarks.qualification import framing_certify
from scmle.assurance.charter import contracts
from scmle.assurance.framing import costs
from scmle.assurance.framing import draft
from scmle.assurance.framing import provenance
from scmle.assurance.framing import refusal

HUMAN = (costs.Basis.HUMAN,) * 4
MODEL = costs.Tariff(
    c_00=0.0,
    c_01=5.0,
    c_10=1.0,
    c_11=0.0,
    low=0.05,
    high=0.5,
    sources=HUMAN,
    basis=costs.Basis.HUMAN,
)


class FramingDraft:
    """Fixtures and helpers the framing draft tests share."""

    @staticmethod
    def table(n=400, seed=0):
        rng = numpy.random.default_rng(seed)
        y = (rng.random(n) < 0.3).astype(int)
        return pandas.DataFrame(
            {
                "customer_id": numpy.arange(n),
                "as_of": pandas.date_range("2024-01-01", periods=n, freq="h"),
                "resolved_at": pandas.date_range(
                    "2024-03-01", periods=n, freq="h"
                ),
                "region": rng.choice(["n", "s"], n),
                "churn": y,
                "current_rule": (rng.random(n) < 0.3).astype(int),
            }
        )

    @staticmethod
    def request(frame, text="Predict churn for each customer.", **kw):
        if "resolved_at" in frame.columns:
            kw.setdefault("time", "resolved_at")
        source = draft.Offer(
            uri="warehouse://crm/accounts",
            columns=tuple(frame.columns),
            key=("customer_id",),
            **kw,
        )
        return draft.Request(text=text, source=source)

    @staticmethod
    def replay(samples, model_id="recorded-model"):
        return refusal.Replayer(model_id, samples)


SAMPLE = {
    "question": "q",
    "target": "churn",
    "prediction_moment": "as_of",
    "unit": ["customer_id"],
    "population": "region == 'n'",
    "deployment_population": "same",
    "summary_measure": "net benefit",
}


class TestFramingDraft:
    """The framing draft tests."""

    def test_deterministic_draft_assembles_an_unsigned_charter(self):
        frame = FramingDraft.table()
        result = draft.Framer(
            request=FramingDraft.request(frame), sample=frame, cost=MODEL
        ).frame()
        assert result.status == draft.WITH_QUESTIONS
        assert result.charter is not None
        assert result.charter.estimand.target == "churn"
        assert result.charter.estimand.moment == "as_of"
        assert result.charter.unit == "customer_id"
        assert result.charter.costs == MODEL
        assert "deployment_population" in result.pending
        assert provenance.Filling.LLM not in result.fields.values()
        again = draft.Framer(
            request=FramingDraft.request(frame), sample=frame, cost=MODEL
        ).frame()
        assert again.charter.digest == result.charter.digest

    def test_missing_named_column_refuses_and_lists_it(self):
        # Enforces docs/ARTIFACTS.md:85.
        # Enforces website/src/pages/docs/artifacts.astro:51.
        # Enforces website/src/pages/docs/causal-decision.astro:33.
        frame = FramingDraft.table()
        result = draft.Framer(
            request=FramingDraft.request(frame, "Predict `churn_flag` please."),
            sample=frame,
        ).frame()
        assert result.status == draft.REFUSED
        assert result.refusal["missing_columns"] == ["churn_flag"]
        assert result.charter is None

    def test_unfillable_critical_slot_refuses_with_a_closed_question(self):
        # Enforces docs/ARTIFACTS.md:85.
        # Enforces website/src/pages/docs/artifacts.astro:51.
        # Enforces website/src/pages/docs/causal-decision.astro:33.
        frame = FramingDraft.table().drop(columns=["as_of", "resolved_at"])
        result = draft.Framer(
            request=FramingDraft.request(frame), sample=frame
        ).frame()
        assert result.status == draft.REFUSED
        assert result.refusal["unfilled"] == ["prediction_moment"]

    def test_moment_after_target_time_is_a_blocking_check(self):
        # Enforces docs/ARTIFACTS.md:85.
        # Enforces website/src/pages/docs/artifacts.astro:51.
        frame = FramingDraft.table()
        frame["resolved_at"] = frame["as_of"] - pandas.Timedelta(days=1)
        result = draft.Framer(
            request=FramingDraft.request(frame, time="resolved_at"),
            sample=frame,
        ).frame()
        assert result.status == draft.REFUSED
        assert result.refusal["failed"] == ["moment_before_target"]

    def test_data_checks_flag_population_and_duplicates(self):
        frame = FramingDraft.table()
        slots = {
            "target": "churn",
            "unit": ["region"],
            "population": "region == 'n'",
        }
        checks = {
            c.name: c
            for c in draft.Sample(
                frame=frame, source=FramingDraft.request(frame).source
            ).vet(slots)
        }
        assert checks["unit_unique"].ok is False
        assert checks["population_coverage"].ok is True
        everything = draft.Sample(
            frame=frame, source=FramingDraft.request(frame).source
        ).vet({"population": "customer_id >= 0"})
        assert everything[0].ok is False
        odd = draft.Sample(
            frame=frame, source=FramingDraft.request(frame).source
        ).vet({"population": "__import__('os')"})
        assert odd[0].blocking and not odd[0].ok

    def test_causal_wording_sets_the_kind_only(self):
        frame = FramingDraft.table()
        result = draft.Framer(
            request=FramingDraft.request(
                frame, "What is the effect of discounts on churn?"
            ),
            sample=frame,
        ).frame()
        assert result.charter.estimand.kind == "causal"

    def test_cost_question_is_raised_only_when_it_changes_the_verdict(self):
        # Enforces website/src/pages/docs/causal-decision.astro:44.
        assert framing_certify.omission_asks(10_000, True, False)
        assert not framing_certify.omission_asks(10_000, False, False)
        assert not framing_certify.omission_asks(10_000, True, True)

    def test_artifacts_are_written(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:85.
        # Enforces website/src/pages/docs/artifacts.astro:51.
        frame = FramingDraft.table()
        result = draft.Framer(
            request=FramingDraft.request(frame),
            sample=frame,
            cost=MODEL,
            column="current_rule",
        ).frame()
        names = result.emit(tmp_path)
        assert {
            "framing_draft.json",
            "decision_cost_model.json",
            "baseline_report.json",
            "framing_questions.json",
        } <= set(names)
        stored = json.loads((tmp_path / "framing_draft.json").read_text())
        assert stored["charter_hash"] == result.charter.digest
        refused = draft.Framer(
            request=FramingDraft.request(frame, "Predict `nope`."), sample=frame
        ).frame()
        assert "framing_refusal.json" in refused.emit(tmp_path / "r")

    def test_link_report_is_descriptive(self):
        # Enforces docs/ARTIFACTS.md:51.
        frame = FramingDraft.table()
        result = draft.Framer(
            request=FramingDraft.request(frame), sample=frame
        ).frame()
        link = draft.Request.linkage(result.charter, list(frame.columns))
        assert link["fields"]["target"]["status"] == "resolved"
        assert link["gating"] is False
        other = draft.Request.linkage(result.charter, ["x"])
        assert other["fields"]["target"]["status"] == "unresolved"

    def test_llm_path_fills_slots_as_llm_and_replay_is_hash_identical(
        self, monkeypatch
    ):
        def no_network(*args, **kwargs):
            raise AssertionError("network used")

        monkeypatch.setattr(socket.socket, "connect", no_network)
        frame = FramingDraft.table()
        plain = FramingDraft.request(frame, "Who leaves?")
        first = draft.Framer(
            request=plain,
            sample=frame,
            sampler=FramingDraft.replay([SAMPLE] * 10),
            tau=0.1,
            human={"question": "Who leaves?"},
        ).frame()
        second = draft.Framer(
            request=plain,
            sample=frame,
            sampler=FramingDraft.replay([SAMPLE] * 10),
            tau=0.1,
            human={"question": "Who leaves?"},
        ).frame()
        assert first.status != draft.REFUSED
        assert first.fields["target"] is provenance.Filling.LLM
        assert first.charter.digest == second.charter.digest
        assert first.sha == second.sha
        assert first.llm["samples_hash"] == second.llm["samples_hash"]

    def test_disagreement_or_missing_tau_refuses(self):
        # Enforces docs/ARTIFACTS.md:85 and docs/ARTIFACTS.md:87.
        # Enforces website/src/pages/docs/artifacts.astro:119.
        # Enforces website/src/pages/docs/artifacts.astro:51.
        # Enforces website/src/pages/docs/causal-decision.astro:33.
        # Enforces website/src/pages/docs/causal-decision.astro:46.
        frame = FramingDraft.table()
        mixed = [SAMPLE] * 6 + [{**SAMPLE, "target": "region"}] * 4
        result = draft.Framer(
            request=FramingDraft.request(frame),
            sample=frame,
            sampler=FramingDraft.replay(mixed),
            tau=0.1,
        ).frame()
        assert result.status == draft.REFUSED
        assert "target" in result.refusal["conflicts"]
        unset = draft.Framer(
            request=FramingDraft.request(frame),
            sample=frame,
            sampler=FramingDraft.replay([SAMPLE] * 10),
        ).frame()
        assert unset.status == draft.REFUSED

    def test_llm_proposal_naming_a_missing_column_is_discarded(self):
        frame = FramingDraft.table()
        bad = {**SAMPLE, "prediction_moment": "not_a_column"}
        result = draft.Framer(
            request=FramingDraft.request(frame),
            sample=frame,
            sampler=FramingDraft.replay([bad] * 10),
            tau=0.1,
        ).frame()
        assert result.status != draft.REFUSED
        assert result.discarded
        assert provenance.Filling.LLM not in result.fields.values()

    def test_consensus_scores_population_by_jaccard(self):
        frame = FramingDraft.table()
        samples = [{**SAMPLE, "population": "region == 'n'"}] * 5 + [
            {**SAMPLE, "population": "region == 's'"}
        ] * 5
        agreed = refusal.Consensus.reach(frame, samples)
        assert agreed.agreement["population"] < 0.6
        assert "population" in agreed.conflicts

    def test_refusal_follows_the_calibrated_tau_and_the_cp_bound(self):
        assert refusal.Consensus(
            values={}, agreement={}, ambiguity=0.0, conflicts=()
        ).refuse(None) and not refusal.Consensus(
            values={}, agreement={}, ambiguity=0.0, conflicts=()
        ).refuse(0.0)
        assert refusal.Calibration.ceiling(0, 59) == pytest.approx(
            1 - 0.05 ** (1 / 59), rel=1e-6
        )

    def test_replay_sampler_runs_out(self):
        with pytest.raises(Exception, match="no recorded"):
            FramingDraft.replay([]).sample("p", 0)

    def test_schema_gate_rejects_malformed_charter_records(self):
        found = framing_certify.fuzz_rows(1000)
        assert found["accepted"] == 0
        assert contracts.Charter.template()["unit"] == ""
