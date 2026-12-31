"""Unit tests of the framing draft submodules, each by its full name."""

import json

import numpy
import pandas

from scmle.assurance.framing import costs
from scmle.assurance.framing import provenance
from scmle.assurance.framing.draft import filling
from scmle.assurance.framing.draft import framer
from scmle.assurance.framing.draft import records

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


class TestUnitFramingdraft:
    """The unit framingdraft tests."""

    @staticmethod
    def table(n=40):
        rng = numpy.random.default_rng(0)
        return pandas.DataFrame(
            {
                "customer_id": numpy.arange(n),
                "as_of": pandas.date_range("2024-01-01", periods=n, freq="h"),
                "resolved_at": pandas.date_range(
                    "2024-03-01", periods=n, freq="h"
                ),
                "region": rng.choice(["n", "s"], n),
                "churn": numpy.arange(n) % 2,
            }
        )

    @staticmethod
    def offer(frame, key=("customer_id",), time="resolved_at"):
        return records.Offer(
            uri="db://x", columns=tuple(frame.columns), key=key, time=time
        )

    @staticmethod
    def ask(frame, text="Predict churn for each customer.", **kw):
        return records.Request(
            text=text, source=TestUnitFramingdraft.offer(frame, **kw)
        )

    # ---- records ---------------------------------------------------------------

    def test_the_draft_constants_have_their_values(self):
        assert (records.ISSUED, records.WITH_QUESTIONS, records.REFUSED) == (
            "issued",
            "issued_with_questions",
            "refused",
        )
        assert records.MAX_TARGET_MISSING == 0.2
        assert records.MIN_DISTINCT_VALUES == 2
        assert records.MIN_SUBSTRING_CHARS == 4
        assert records.MIN_POPULATION_SHARE == 0.01
        assert records.UNIT_DUPLICATE_TOLERANCE == 0.01
        assert records.CRITICAL_FIELDS == (
            "target",
            "prediction_moment",
            "unit",
        )
        assert records.MAX_MOMENT_VIOLATIONS == 0
        assert records.COST_RANGE == (0.05, 0.5)
        assert records.UNSPECIFIED == "unspecified (open question)"

    def test_causal_words_and_backticks_are_found(self):
        assert records.CAUSAL_WORDS.search("the Effect of price")
        assert records.CAUSAL_WORDS.search("predict churn") is None
        assert records.CAUSAL_WORDS.search("causality") is None
        assert records.BACKTICKED.findall("use `a` and `b c`") == ["a", "b c"]

    def test_a_probe_serializes_every_field(self):
        probe = records.Probe(name="n", ok=True, blocking=False, detail="d")
        assert probe.encode() == {
            "name": "n",
            "ok": True,
            "blocking": False,
            "detail": "d",
        }

    def test_a_refused_draft_document_and_digest(self):
        draft = records.Draft.refused("why", {"x": 1}, discarded=("gone",))
        document = draft.encode()
        assert document["schema_version"] == 2
        assert document["status"] == "refused"
        assert document["charter"] is None
        assert document["charter_hash"] is None
        assert document["pending"] == []
        assert document["discarded"] == ["gone"]
        assert document["label"].startswith("a drafted charter is a draft")
        assert len(draft.sha) == 64
        assert (
            draft.sha
            == records.Draft.refused("why", {"x": 1}, discarded=("gone",)).sha
        )
        assert draft.sha != records.Draft.refused("other", {"x": 1}).sha

    # ---- filling ---------------------------------------------------------------

    def test_normalise_lowercases_and_drops_separators(self):
        assert records.Request.normalise("Customer_ID-2 x") == "customerid2x"

    def test_mentioned_finds_words_and_long_substrings(self):
        columns = ["churn", "id", "region_code", "abcd"]
        assert records.Request(
            text="predict churn by region code",
            source=records.Offer(uri="u", columns=tuple(columns)),
        ).mentioned() == [
            "churn",
            "region_code",
        ]
        assert (
            records.Request(
                text="theid",
                source=records.Offer(uri="u", columns=tuple(columns)),
            ).mentioned()
            == []
        )
        assert (
            records.Request(
                text="xabcdx",
                source=records.Offer(uri="u", columns=tuple(columns)),
            ).mentioned()
            == []
        )
        assert records.Request(
            text="x abcd", source=records.Offer(uri="u", columns=tuple(columns))
        ).mentioned() == ["abcd"]

    def test_prefill_reads_an_explicit_target(self):
        frame = self.table()
        slots = self.ask(frame, "Target: `churn`, by region").prefill(frame)
        assert slots["target"] == "churn"
        assert slots["prediction_moment"] == "as_of"
        assert slots["unit"] == ["customer_id"]
        assert slots["question"] == "Target: `churn`, by region"

    def test_prefill_falls_back_to_a_conventional_target_name(self):
        frame = pandas.DataFrame({"label": [0, 1], "a": [1, 2], "b": [3, 4]})
        request = records.Request(
            text="  what of a and b?  ",
            source=records.Offer(uri="u", columns=("label", "a", "b")),
        )
        slots = request.prefill(frame)
        assert slots["target"] == "label"
        assert "unit" not in slots
        assert "prediction_moment" not in slots
        assert slots["question"] == "what of a and b?"

    def test_prefill_leaves_the_target_open_when_ambiguous(self):
        frame = pandas.DataFrame({"a": [1], "b": [2]})
        request = records.Request(
            text="a or b", source=records.Offer(uri="u", columns=("a", "b"))
        )
        assert "target" not in request.prefill(frame)

    def test_prefill_needs_a_single_datetime_column(self):
        frame = self.table()
        frame["other"] = frame["as_of"]
        slots = self.ask(frame).prefill(frame)
        assert "prediction_moment" not in slots

    def test_audit_reports_a_missing_target_as_blocking(self):
        probe = filling.Sample(
            frame=self.table(), source=records.Offer(uri="u", columns=())
        ).audit("nope")
        assert probe == records.Probe(
            name="target_exists", ok=False, blocking=True, detail="nope missing"
        )

    def test_audit_fails_a_sparse_or_constant_target_without_blocking(self):
        frame = pandas.DataFrame({"y": [0, 1, 0, 1, None], "c": [1] * 5})
        probe = filling.Sample(
            frame=frame, source=records.Offer(uri="u", columns=())
        ).audit("y")
        assert probe.ok is True
        assert probe.detail == "missing share 0.200; constant=False"
        sparse = pandas.DataFrame({"y": [0, 1, None, None]})
        assert (
            filling.Sample(
                frame=sparse, source=records.Offer(uri="u", columns=())
            )
            .audit("y")
            .ok
            is False
        )
        constant = filling.Sample(
            frame=frame, source=records.Offer(uri="u", columns=())
        ).audit("c")
        assert constant.ok is False
        assert constant.blocking is False
        assert constant.detail.endswith("constant=True")

    def test_order_checks_the_moment_precedes_the_target_time(self):
        frame = self.table()
        good = filling.Sample(frame=frame, source=self.offer(frame)).order(
            "as_of"
        )
        assert good == records.Probe(
            name="moment_before_target",
            ok=True,
            blocking=True,
            detail="0 rows have the moment at or after the target time",
        )
        frame.loc[0, "as_of"] = frame.loc[0, "resolved_at"]
        bad = filling.Sample(frame=frame, source=self.offer(frame)).order(
            "as_of"
        )
        assert bad.ok is False
        assert bad.detail.startswith("1 rows")
        assert (
            filling.Sample(frame=frame, source=self.offer(frame))
            .order("nope")
            .name
            == "moment_exists"
        )
        assert (
            filling.Sample(
                frame=frame, source=self.offer(frame, time="zz")
            ).order("as_of")
            is None
        )

    def test_vet_checks_unit_uniqueness_and_existence(self):
        frame = self.table()
        found = filling.Sample(frame=frame, source=self.offer(frame)).vet(
            {"unit": "customer_id"}
        )
        assert found == (
            records.Probe(
                name="unit_unique",
                ok=True,
                blocking=False,
                detail="duplicate share 0.0000",
            ),
        )
        dup = pandas.concat([frame, frame.iloc[:1]], ignore_index=True)
        assert (
            filling.Sample(frame=dup, source=self.offer(dup))
            .vet({"unit": ["customer_id"]})[0]
            .ok
            is False
        )
        missing = filling.Sample(frame=frame, source=self.offer(frame)).vet(
            {"unit": ["x", "customer_id"]}
        )
        assert missing[0].name == "unit_exists"
        assert missing[0].blocking is True
        assert missing[0].detail == "['x', 'customer_id'] missing"

    def test_vet_checks_population_coverage(self):
        frame = self.table()
        some = filling.Sample(frame=frame, source=self.offer(frame)).vet(
            {"population": "churn == 1"}
        )
        assert some[0].name == "population_coverage"
        assert some[0].ok is True
        assert some[0].detail == "selects 0.500 of the rows"
        everyone = filling.Sample(frame=frame, source=self.offer(frame)).vet(
            {"population": "all"}
        )
        assert everyone[0].ok is False
        assert everyone[0].blocking is False
        garbled = filling.Sample(frame=frame, source=self.offer(frame)).vet(
            {"population": "nope >"}
        )
        assert garbled[0].ok is False
        assert garbled[0].blocking is True
        assert garbled[0].detail == "predicate not understood"

    def test_vet_orders_checks_and_skips_absent_slots(self):
        frame = self.table()
        slots = {
            "target": "churn",
            "prediction_moment": "as_of",
            "unit": ["customer_id"],
        }
        names = [
            p.name
            for p in filling.Sample(frame=frame, source=self.offer(frame)).vet(
                slots
            )
        ]
        assert names == [
            "target_complete",
            "moment_before_target",
            "unit_unique",
        ]
        assert (
            filling.Sample(frame=frame, source=self.offer(frame)).vet({}) == ()
        )

    def test_assemble_fills_placeholders_and_lists_open_items(self):
        frame = self.table()
        slots = {
            "target": "churn",
            "prediction_moment": "as_of",
            "unit": ["customer_id", "region"],
        }
        charter, items = self.ask(frame).assemble(slots, None)
        assert charter.unit == "customer_id-region"
        assert charter.question == records.UNSPECIFIED
        assert charter.estimand.kind == "predictive"
        assert charter.estimand.population == "all rows of db://x"
        assert charter.population == "same as db://x"
        assert charter.estimand.summary == records.UNSPECIFIED
        assert items == [
            "population",
            "summary_measure",
            "deployment_population",
            "intercurrent_events",
            "cost_model",
        ]

    def test_assemble_with_costs_states_the_net_benefit_range(self):
        frame = self.table()
        slots = {
            "target": "churn",
            "prediction_moment": "as_of",
            "unit": "customer_id",
            "question": "q",
            "population": "everyone",
            "deployment_population": "same",
        }
        charter, items = self.ask(frame, "the effect of price").assemble(
            slots, MODEL
        )
        assert charter.estimand.kind == "causal"
        assert (
            charter.estimand.summary
            == "net benefit over thresholds [0.05, 0.5]"
        )
        assert charter.costs == MODEL
        assert items == ["intercurrent_events"]

    def test_linkage_resolves_words_to_columns_without_gating(self):
        frame = self.table()
        charter = self.ask(frame).assemble(
            {
                "target": "churn",
                "prediction_moment": "as_of",
                "unit": ["Customer_ID"],
            },
            None,
        )[0]
        out = records.Request.linkage(charter, list(frame.columns))
        assert out["gating"] is False
        assert out["schema_version"] == 1
        assert out["fields"]["target"] == {
            "text": "churn",
            "columns": ["churn"],
            "status": "resolved",
        }
        assert out["fields"]["unit"]["columns"] == ["customer_id"]
        assert records.Request.linkage(charter, ["zzz"])["fields"]["target"][
            "status"
        ] == ("unresolved")

    # ---- framer ----------------------------------------------------------------

    def test_refused_keeps_the_reason_checks_and_record(self):
        probe = records.Probe(name="p", ok=False, blocking=True, detail="d")
        draft = records.Draft.refused("r", {"a": 1}, [probe], {"m": 1}, ["x"])
        assert draft.status == records.REFUSED
        assert draft.refusal == {"reason": "r", "a": 1}
        assert draft.checks == (probe,)
        assert draft.llm == {"m": 1}
        assert draft.discarded == ("x",)
        assert draft.fields == {}

    def test_mismatch_refuses_named_columns_the_source_lacks(self):
        frame = self.table()
        out = framer.Framer(
            request=self.ask(frame, "use `nope` and `two words`"), sample=frame
        ).mismatch()
        assert out.refusal == {
            "reason": "request names columns the source does not have",
            "missing_columns": ["nope"],
        }

    def test_mismatch_refuses_a_sample_lacking_declared_columns(self):
        frame = self.table()
        out = framer.Framer(
            request=self.ask(frame), sample=frame.drop(columns=["region"])
        ).mismatch()
        assert out.refusal["missing_columns"] == ["region"]
        assert (
            framer.Framer(
                request=self.ask(frame, "use `churn`"), sample=frame
            ).mismatch()
            is None
        )

    def test_consult_without_a_sampler_does_nothing(self):
        slots, sources = {}, {}
        assert framer.Framer(
            request=self.ask(self.table()),
            sample=self.table(),
            sampler=None,
            tau=0.1,
            k=3,
        ).consult(slots, sources) == (
            None,
            [],
            None,
        )
        assert slots == sources == {}

    def test_screen_reports_blocking_checks_before_unfilled_slots(self):
        blocked = records.Probe(name="b", ok=False, blocking=True, detail="")
        soft = records.Probe(name="s", ok=False, blocking=False, detail="")
        reason, detail = framer.Framer.screen({}, [blocked, soft])
        assert reason == "a blocking data-side check failed"
        assert detail == {"failed": ["b"]}
        reason, detail = framer.Framer.screen(
            {"target": "y", "unit": ""}, [soft]
        )
        assert reason.startswith("critical slots cannot be filled")
        assert detail["unfilled"] == ["prediction_moment", "unit"]
        assert detail["ask"] == {
            "prediction_moment": "name the column",
            "unit": "name the column",
        }
        full = {"target": "y", "prediction_moment": "t", "unit": "u"}
        assert framer.Framer.screen(full, [soft]) is None

    def test_attribute_adds_template_sources_for_open_items(self):
        out = provenance.Filling.attribute(
            {"a": provenance.Filling.HUMAN}, ["a", "b"]
        )
        assert out == {
            "a": provenance.Filling.HUMAN,
            "b": provenance.Filling.TEMPLATE,
        }

    def test_interview_without_baseline_asks_for_its_column(self):
        items = ["cost_model"]
        profile, asked, robust = framer.Framer(
            request=records.Request(
                text="", source=records.Offer(uri="u", columns=())
            ),
            sample=self.table(),
            cost=None,
            column=None,
            pilot=None,
        ).interview("churn", items)
        assert (profile, asked, robust) == (None, [], [])
        assert items == ["cost_model", "baseline_decision_column"]

    def test_frame_issues_a_draft_with_questions(self):
        frame = self.table()
        draft = framer.Framer(
            request=self.ask(frame), sample=frame, cost=MODEL
        ).frame()
        assert draft.status == records.WITH_QUESTIONS
        assert draft.charter.estimand.target == "churn"
        assert draft.charter.estimand.moment == "as_of"
        assert draft.charter.unit == "customer_id"
        assert draft.fields["target"] is provenance.Filling.TEMPLATE
        assert (
            draft.fields["deployment_population"] is provenance.Filling.TEMPLATE
        )
        assert "baseline_decision_column" in draft.pending

    def test_frame_takes_human_slots_over_the_rules(self):
        frame = self.table()
        draft = framer.Framer(
            request=self.ask(frame),
            sample=frame,
            cost=MODEL,
            human={"target": "region"},
        ).frame()
        assert draft.charter.estimand.target == "region"
        assert draft.fields["target"] is provenance.Filling.HUMAN

    def test_frame_refuses_on_a_blocking_check(self):
        frame = self.table()
        draft = framer.Framer(
            request=self.ask(frame), sample=frame, human={"target": "nope"}
        ).frame()
        assert draft.status == records.REFUSED
        assert draft.refusal["failed"] == ["target_exists"]

    def test_frame_refuses_a_slot_set_the_charter_rejects(self):
        frame = self.table()
        draft = framer.Framer(
            request=self.ask(frame), sample=frame, human={"question": "   "}
        ).frame()
        assert draft.status == records.REFUSED
        assert (
            draft.refusal["reason"] == "the draft does not form a valid charter"
        )

    def test_frame_refuses_a_mismatched_request(self):
        frame = self.table()
        assert (
            framer.Framer(request=self.ask(frame, "`zz`"), sample=frame)
            .frame()
            .status
            == records.REFUSED
        )

    def test_emit_writes_the_documents_that_exist(self, tmp_path):
        frame = self.table()
        draft = framer.Framer(
            request=self.ask(frame), sample=frame, cost=MODEL
        ).frame()
        names = draft.emit(tmp_path / "out")
        assert names == [
            "decision_cost_model.json",
            "framing_draft.json",
            "framing_questions.json",
        ]
        stored = json.loads(
            (tmp_path / "out" / "framing_draft.json").read_text()
        )
        assert stored["status"] == "issued_with_questions"
        refused = records.Draft.refused("r", {})
        assert refused.emit(tmp_path / "r") == [
            "framing_draft.json",
            "framing_questions.json",
            "framing_refusal.json",
        ]
