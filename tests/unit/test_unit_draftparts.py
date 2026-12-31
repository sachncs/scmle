"""Behavioural tests of the framing draft records, filling and framer modules."""

import json

import pandas
import pytest

from scmle.assurance.framing import costs
from scmle.assurance.framing import provenance
from scmle.assurance.framing.draft import filling
from scmle.assurance.framing.draft import framer
from scmle.assurance.framing.draft import records

HUMAN = (costs.Basis.HUMAN,) * 4


class Replay:
    model = "replay"

    def __init__(self, proposal):
        self.proposal = proposal

    def sample(self, prompt, index):
        del prompt, index
        return dict(self.proposal)


class TestUnitDraftparts:
    """The unit draftparts tests."""

    @staticmethod
    def tariff():
        return costs.Tariff(
            c_00=0.0,
            c_01=5.0,
            c_10=1.0,
            c_11=0.0,
            low=0.05,
            high=0.5,
            sources=HUMAN,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def offer(**changes):
        values = {
            "uri": "data.csv",
            "columns": ("customer", "churned", "asof", "closed_at"),
            "key": ("customer",),
            "time": "closed_at",
        }
        values.update(changes)
        return records.Offer(**values)

    @staticmethod
    def sample(rows=10):
        return pandas.DataFrame(
            {
                "customer": range(rows),
                "churned": [0, 1] * (rows // 2),
                "asof": pandas.date_range("2024-01-01", periods=rows),
                "closed_at": pandas.date_range("2024-02-01", periods=rows),
            }
        )

    @staticmethod
    def request(text="Predict `churned` for each customer"):
        return records.Request(text=text, source=TestUnitDraftparts.offer())

    # ---- records ----------------------------------------------------------------

    def test_the_record_constants_hold_their_values(self):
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

    def test_the_causal_pattern_matches_whole_words_only(self):
        assert records.CAUSAL_WORDS.search("the Effect of price")
        assert records.CAUSAL_WORDS.search("what CAUSED it") is None
        assert records.CAUSAL_WORDS.search("because of rain")
        assert records.BACKTICKED.findall("`a` and `b c`") == ["a", "b c"]

    def test_an_offer_reads_its_stored_layout(self):
        current = records.Offer.decode(
            {"uri": 3, "columns": ["a", "b"], "key": ["a"], "time": "b"}
        )
        assert current == records.Offer(
            uri="3", columns=("a", "b"), key=("a",), time="b"
        )
        bare = records.Offer.decode({"uri": "u", "columns": []})
        assert (bare.key, bare.time) == ((), None)
        with pytest.raises(KeyError):
            records.Offer.decode({"uri": "u"})

    def test_a_probe_serialises_every_field(self):
        probe = records.Probe(name="name", ok=True, blocking=False, detail="d")
        assert probe.encode() == {
            "name": "name",
            "ok": True,
            "blocking": False,
            "detail": "d",
        }

    def test_a_refused_draft_document_has_no_charter(self):
        draft = records.Draft.refused("why", {"x": 1}, discarded=("a",))
        document = draft.encode()
        assert document["schema_version"] == 2
        assert document["status"] == "refused"
        assert document["charter"] is None and document["charter_hash"] is None
        assert document["pending"] == []
        assert document["discarded"] == ["a"]
        assert document["label"].startswith("a drafted charter is a draft")
        assert draft.refusal == {"reason": "why", "x": 1}
        assert len(draft.sha) == 64

    def test_the_draft_digest_covers_the_charter_anchor(self):
        draft = framer.Framer(
            request=self.request(), sample=self.sample()
        ).frame()
        assert draft.charter is not None
        document = draft.encode()
        assert document["charter_hash"] == draft.charter.digest
        assert document["fields"] == dict(sorted(document["fields"].items()))
        other = framer.Framer(
            request=self.request("Predict `churned` per customer"),
            sample=self.sample(),
        ).frame()
        assert other.sha != draft.sha

    # ---- filling ----------------------------------------------------------------

    def test_normalise_lowers_and_removes_separators(self):
        assert records.Request.normalise("Churn_Date-2") == "churndate2"
        assert records.Request.normalise("a b") == "ab"

    def test_mentioned_finds_words_and_long_substrings(self):
        columns = ["churned", "id", "age", "region_code"]
        assert records.Request(
            text="predict churned by age",
            source=records.Offer(uri="u", columns=tuple(columns)),
        ).mentioned() == [
            "churned",
            "age",
        ]
        assert records.Request(
            text="the regioncode field",
            source=records.Offer(uri="u", columns=tuple(columns)),
        ).mentioned() == ["region_code"]
        # "age" is short, so a substring match does not count.
        assert (
            records.Request(
                text="the average",
                source=records.Offer(uri="u", columns=tuple(columns)),
            ).mentioned()
            == []
        )
        assert records.Request(
            text="about churnedness",
            source=records.Offer(uri="u", columns=tuple(columns)),
        ).mentioned() == ["churned"]

    def test_prefill_reads_an_explicit_target_and_the_schema(self):
        slots = self.request("target: churned, please  ").prefill(self.sample())
        assert slots == {
            "target": "churned",
            "prediction_moment": "asof",
            "unit": ["customer"],
            "question": "target: churned, please",
        }

    def test_prefill_falls_back_to_a_conventional_target_name(self):
        source = records.Offer(uri="u", columns=("a", "label", "b"))
        frame = pandas.DataFrame({"a": [1], "label": [0], "b": [2]})
        slots = records.Request(
            text="nothing named here", source=source
        ).prefill(frame)
        assert slots == {"target": "label", "question": "nothing named here"}
        two = records.Request(text="a and b", source=source)
        assert two.prefill(frame)["target"] == "label"
        both = records.Offer(uri="u", columns=("y", "label"))
        frame = pandas.DataFrame({"y": [1], "label": [0]})
        assert "target" not in records.Request(
            text="none", source=both
        ).prefill(frame)

    def test_prefill_skips_the_moment_when_two_stamps_are_present(self):
        frame = self.sample()
        frame["other"] = frame["asof"]
        source = self.offer(columns=(*self.offer().columns, "other"))
        slots = records.Request(text="churned", source=source).prefill(frame)
        assert "prediction_moment" not in slots

    def test_audit_checks_presence_completeness_and_variation(self):
        frame = pandas.DataFrame({"y": [0, 1, None, 1, 0], "c": [1] * 5})
        assert filling.Sample(
            frame=frame, source=records.Offer(uri="u", columns=())
        ).audit("z") == records.Probe(
            name="target_exists", ok=False, blocking=True, detail="z missing"
        )
        ok = filling.Sample(
            frame=frame, source=records.Offer(uri="u", columns=())
        ).audit("y")
        assert ok == records.Probe(
            name="target_complete",
            ok=True,
            blocking=False,
            detail="missing share 0.200; constant=False",
        )
        assert (
            not filling.Sample(
                frame=frame, source=records.Offer(uri="u", columns=())
            )
            .audit("c")
            .ok
        )
        gappy = pandas.DataFrame({"y": [0, 1, None, None, 1]})
        assert (
            not filling.Sample(
                frame=gappy, source=records.Offer(uri="u", columns=())
            )
            .audit("y")
            .ok
        )

    def test_order_checks_the_moment_precedes_the_target_time(self):
        frame = self.sample(4)
        assert (
            filling.Sample(frame=frame, source=self.offer()).order("nope").name
            == "moment_exists"
        )
        good = filling.Sample(frame=frame, source=self.offer()).order("asof")
        assert good.ok and good.blocking
        assert (
            good.detail == "0 rows have the moment at or after the target time"
        )
        frame.loc[0, "closed_at"] = frame.loc[0, "asof"]
        bad = filling.Sample(frame=frame, source=self.offer()).order("asof")
        assert not bad.ok
        assert bad.detail.startswith("1 rows")
        assert (
            filling.Sample(frame=frame, source=self.offer(time=None)).order(
                "asof"
            )
            is None
        )

    def test_vet_runs_the_checks_in_order_for_present_slots(self):
        frame = self.sample()
        slots = {
            "target": "churned",
            "prediction_moment": "asof",
            "unit": "customer",
            "population": "churned == 1",
        }
        checks = filling.Sample(frame=frame, source=self.offer()).vet(slots)
        assert [c.name for c in checks] == [
            "target_complete",
            "moment_before_target",
            "unit_unique",
            "population_coverage",
        ]
        assert checks[2].detail == "duplicate share 0.0000"
        assert checks[3].ok and checks[3].detail == "selects 0.500 of the rows"
        assert filling.Sample(frame=frame, source=self.offer()).vet({}) == ()

    def test_vet_flags_missing_keys_duplicates_and_bad_populations(self):
        frame = self.sample()
        frame["dup"] = 1
        missing = filling.Sample(frame=frame, source=self.offer()).vet(
            {"unit": ["customer", "nope"]}
        )
        assert missing[0] == records.Probe(
            name="unit_exists",
            ok=False,
            blocking=True,
            detail="['customer', 'nope'] missing",
        )
        dup = filling.Sample(frame=frame, source=self.offer()).vet(
            {"unit": "dup"}
        )
        assert dup[0].ok is False and dup[0].blocking is False
        assert dup[0].detail == "duplicate share 0.9000"
        garbled = filling.Sample(frame=frame, source=self.offer()).vet(
            {"population": "nonsense words"}
        )
        assert garbled[0].blocking and not garbled[0].ok
        assert garbled[0].detail == "predicate not understood"
        everyone = filling.Sample(frame=frame, source=self.offer()).vet(
            {"population": "all"}
        )
        assert not everyone[0].ok and not everyone[0].blocking

    def test_assemble_fills_placeholders_and_lists_open_items(self):
        slots = {
            "target": "churned",
            "prediction_moment": "asof",
            "unit": ["customer", "month"],
        }
        charter, open_items = self.request("effect of price").assemble(
            slots, None
        )
        assert charter.question == records.UNSPECIFIED
        assert charter.estimand.kind == "causal"
        assert charter.unit == "customer-month"
        assert charter.estimand.population == "all rows of data.csv"
        assert charter.population == "same as data.csv"
        assert charter.estimand.summary == records.UNSPECIFIED
        assert open_items == [
            "population",
            "summary_measure",
            "deployment_population",
            "intercurrent_events",
            "cost_model",
        ]

    def test_assemble_uses_the_costs_for_the_summary(self):
        slots = {
            "target": "churned",
            "prediction_moment": "asof",
            "unit": "customer",
            "question": "Q",
            "population": "p",
            "deployment_population": "d",
        }
        charter, open_items = self.request().assemble(slots, self.tariff())
        assert charter.estimand.kind == "predictive"
        assert (
            charter.estimand.summary
            == "net benefit over thresholds [0.05, 0.5]"
        )
        assert charter.costs == self.tariff()
        assert open_items == ["intercurrent_events"]

    def test_linkage_resolves_words_to_columns_descriptively(self):
        charter = self.request().assemble(
            {
                "target": "Churned",
                "prediction_moment": "the as-of",
                "unit": "customer",
            },
            None,
        )[0]
        report = records.Request.linkage(
            charter, ["churned", "customer", "asof"]
        )
        assert report["gating"] is False
        assert report["schema_version"] == 1
        assert report["fields"]["target"] == {
            "text": "Churned",
            "columns": ["churned"],
            "status": "resolved",
        }
        assert report["fields"]["prediction_moment"]["status"] == "unresolved"
        assert report["fields"]["unit"]["columns"] == ["customer"]

    # ---- framer -----------------------------------------------------------------

    def test_mismatch_refuses_unknown_named_columns_and_absent_sample_columns(
        self,
    ):
        stopped = framer.Framer(
            request=self.request("Predict `nope` and `two words`"),
            sample=self.sample(),
        ).mismatch()
        assert stopped.status == "refused"
        assert stopped.refusal == {
            "reason": "request names columns the source does not have",
            "missing_columns": ["nope"],
        }
        lacking = framer.Framer(
            request=self.request(), sample=self.sample().drop(columns="asof")
        ).mismatch()
        assert lacking.refusal["missing_columns"] == ["asof"]
        assert (
            framer.Framer(
                request=self.request(), sample=self.sample()
            ).mismatch()
            is None
        )

    def test_screen_reports_blocking_failures_before_unfilled_slots(self):
        bad = records.Probe(name="x", ok=False, blocking=True, detail="")
        soft = records.Probe(name="y", ok=False, blocking=False, detail="")
        assert framer.Framer.screen({}, [bad, soft]) == (
            "a blocking data-side check failed",
            {"failed": ["x"]},
        )
        reason, detail = framer.Framer.screen({"target": "t"}, [soft])
        assert reason.startswith("critical slots cannot be filled")
        assert detail["unfilled"] == ["prediction_moment", "unit"]
        assert detail["ask"] == {
            "prediction_moment": "name the column",
            "unit": "name the column",
        }
        full = {"target": "t", "prediction_moment": "m", "unit": "u"}
        assert framer.Framer.screen(full, [soft]) is None

    def test_attribute_marks_open_items_without_a_source_as_template(self):
        sources = {"target": provenance.Filling.HUMAN}
        assert provenance.Filling.attribute(
            sources, ["target", "cost_model"]
        ) == {
            "target": provenance.Filling.HUMAN,
            "cost_model": provenance.Filling.TEMPLATE,
        }

    def test_frame_issues_a_draft_with_questions_from_the_template(self):
        draft = framer.Framer(
            request=self.request(), sample=self.sample()
        ).frame()
        assert draft.status == "issued_with_questions"
        assert draft.charter.estimand.target == "churned"
        assert draft.fields["target"] is provenance.Filling.TEMPLATE
        assert draft.fields["cost_model"] is provenance.Filling.TEMPLATE
        assert "baseline_decision_column" in draft.pending
        assert draft.llm is None and draft.refusal is None

    def test_frame_lets_a_person_override_and_refuses_a_bad_override(self):
        human = framer.Framer(
            request=self.request(),
            sample=self.sample(),
            human={"target": "customer"},
        ).frame()
        assert human.charter.estimand.target == "customer"
        assert human.fields["target"] is provenance.Filling.HUMAN
        refused = framer.Framer(
            request=self.request(),
            sample=self.sample(),
            human={"target": "absent"},
        ).frame()
        assert refused.status == "refused"
        assert refused.refusal["failed"] == ["target_exists"]

    def test_frame_refuses_when_critical_slots_are_unfilled(self):
        source = self.offer(key=())
        draft = framer.Framer(
            request=records.Request(text="Predict `churned`", source=source),
            sample=self.sample(),
        ).frame()
        assert draft.refusal["unfilled"] == ["unit"]

    def test_consult_without_a_sampler_does_nothing(self):
        assert framer.Framer(
            request=self.request(),
            sample=self.sample(),
            sampler=None,
            tau=0.5,
            k=3,
        ).consult({}, {}) == (
            None,
            [],
            None,
        )

    def test_consult_refuses_without_a_calibrated_tau(self):
        llm, discarded, stopped = framer.Framer(
            request=self.request(),
            sample=self.sample(),
            sampler=Replay({"target": "churned"}),
            tau=None,
            k=2,
        ).consult({}, {})
        assert stopped.status == "refused"
        assert stopped.refusal["tau"] is None
        assert llm["model_id"] == "replay" and llm["tier"] == "unverified"
        assert discarded == []

    def test_consult_fills_only_empty_slots_from_an_agreed_proposal(self):
        slots = {"target": "churned"}
        sources = {"target": provenance.Filling.TEMPLATE}
        proposal = {"target": "customer", "unit": "customer"}
        llm, discarded, stopped = framer.Framer(
            request=self.request(),
            sample=self.sample(),
            sampler=Replay(proposal),
            tau=1.0,
            k=2,
        ).consult(slots, sources)
        assert stopped is None and discarded == []
        assert slots == {"target": "churned", "unit": "customer"}
        assert sources["unit"] is provenance.Filling.LLM
        assert llm["tau"] == 1.0

    def test_consult_discards_a_proposal_that_fails_a_blocking_check(self):
        slots = {}
        llm, discarded, stopped = framer.Framer(
            request=self.request(),
            sample=self.sample(),
            sampler=Replay({"target": "absent"}),
            tau=1.0,
            k=2,
        ).consult(slots, {})
        assert discarded == ["llm draft failed a blocking data-side check"]
        assert slots == {} and stopped is None
        assert llm is not None

    def test_interview_asks_for_a_baseline_column_when_none_is_named(self):
        open_items = ["cost_model"]
        profile, asked, robust = framer.Framer(
            request=records.Request(
                text="", source=records.Offer(uri="u", columns=())
            ),
            sample=self.sample(),
            cost=None,
            column=None,
            pilot=None,
        ).interview("churned", open_items)
        assert (profile, asked, robust) == (None, [], [])
        assert open_items == ["cost_model", "baseline_decision_column"]

    def test_interview_profiles_the_baseline_with_costs(self):
        frame = self.sample()
        frame["policy"] = [1, 0] * 5
        open_items = []
        profile, asked, robust = framer.Framer(
            request=records.Request(
                text="", source=records.Offer(uri="u", columns=())
            ),
            sample=frame,
            cost=self.tariff(),
            column="policy",
            pilot=None,
        ).interview("churned", open_items)
        assert profile is not None
        assert open_items == []
        assert asked == [] and robust == []

    def test_emit_writes_the_draft_and_its_companions(self, tmp_path):
        issued = framer.Framer(
            request=self.request(), sample=self.sample(), cost=self.tariff()
        ).frame()
        names = issued.emit(tmp_path / "out")
        assert names == [
            "decision_cost_model.json",
            "framing_draft.json",
            "framing_questions.json",
        ]
        written = json.loads(
            (tmp_path / "out" / "framing_draft.json").read_text()
        )
        assert written["status"] == issued.status
        questions = json.loads(
            (tmp_path / "out" / "framing_questions.json").read_text()
        )
        assert questions["open_items"] == list(issued.pending)
        refused = records.Draft.refused("why", {})
        assert refused.emit(tmp_path / "r") == [
            "framing_draft.json",
            "framing_questions.json",
            "framing_refusal.json",
        ]
