"""Pins the slot sampler, the canonical forms, the consensus and the cut-off."""

import dataclasses
import hashlib
import json

import pandas
import pytest

from scmle.assurance.framing import draft
from scmle.assurance.framing import refusal
from scmle.contracts import errors


class Recorder:
    model = "m"

    def __init__(self):
        self.calls = []

    def sample(self, prompt, index):
        self.calls.append((prompt, index))
        return {"target": "t", "junk": 1, "unit": ["a"]}


class TestFramingRefusalMutants:
    """The framing refusal mutants tests."""

    @staticmethod
    def modal(result):
        return dataclasses.asdict(result)["values"]

    @staticmethod
    def frame():
        return pandas.DataFrame(
            {
                "region": ["n", "s", "n", "e", "s"],
                "age": [10, 20, 30, 40, 50],
            }
        )

    def test_the_constants_are_the_documented_ones(self):
        assert refusal.CRITICAL_SLOTS == (
            "target",
            "prediction_moment",
            "unit",
            "population",
        )
        assert refusal.SLOT_NAMES == (
            "question",
            "target",
            "prediction_moment",
            "unit",
            "population",
            "deployment_population",
            "summary_measure",
        )
        assert refusal.DEFAULT_K == 10
        assert refusal.DEFAULT_EPSILON == 0.05

    def test_the_prompt_lists_slots_columns_and_request_in_order(self):
        assert refusal.Poll.instruct(
            refusal.Replayer("m", []), "Who leaves?", ["a", "b"]
        ).prompt == (
            "Fill these charter slots as JSON: question, target, "
            "prediction_moment, unit, population, deployment_population, "
            "summary_measure. Columns: a, b. Request: Who leaves?"
        )

    def test_the_replay_sampler_copies_and_serves_by_index(self):
        original = [{"target": "x"}, {"target": "y"}]
        sampler = refusal.Replayer("model", original)
        original[0]["target"] = "changed"
        original.append({"target": "z"})
        assert sampler.model == "model"
        assert sampler.recorded == [{"target": "x"}, {"target": "y"}]
        assert sampler.sample("p", 0) == {"target": "x"}
        assert sampler.sample("p", 1) == {"target": "y"}
        with pytest.raises(errors.ConfigError) as caught:
            sampler.sample("p", 2)
        assert str(caught.value) == "no recorded sample for this draw"

    def test_draw_asks_k_times_with_the_index_and_keeps_known_slots(self):
        sampler = Recorder()
        out = refusal.Poll(sampler=sampler, prompt="prompt").draw(3)
        assert out == [{"target": "t", "unit": ["a"]}] * 3
        assert sampler.calls == [("prompt", 0), ("prompt", 1), ("prompt", 2)]
        assert len(refusal.Poll(sampler=Recorder(), prompt="p").draw()) == 10

    def test_the_samples_hash_covers_model_prompt_and_samples(self):
        body = {"model": "m", "prompt": "p", "samples": [{"a": 1}]}
        expected = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert (
            refusal.Poll(sampler=refusal.Replayer("m", []), prompt="p").digest(
                [{"a": 1}]
            )
            == expected
        )
        assert (
            refusal.Poll(sampler=refusal.Replayer("m2", []), prompt="p").digest(
                [{"a": 1}]
            )
            != expected
        )
        assert (
            refusal.Poll(sampler=refusal.Replayer("m", []), prompt="p2").digest(
                [{"a": 1}]
            )
            != expected
        )
        assert (
            refusal.Poll(sampler=refusal.Replayer("m", []), prompt="p").digest(
                [{"a": 2}]
            )
            != expected
        )

    def test_population_predicates_select_row_positions_for_each_operator(self):
        data = self.frame()
        cases = {
            "age == 30": {2},
            "age != 30": {0, 1, 3, 4},
            "age < 30": {0, 1},
            "age <= 30": {0, 1, 2},
            "age > 30": {3, 4},
            "age >= 30": {2, 3, 4},
            "age > -5": {0, 1, 2, 3, 4},
            "age < 20.5": {0, 1},
            "region == 'n'": {0, 2},
            'region == "s"': {1, 4},
            "region != 'n'": {1, 3, 4},
            "  age>=30  ": {2, 3, 4},
        }
        for text, expected in cases.items():
            assert refusal.Population(data).members(text) == frozenset(
                expected
            ), text
        assert isinstance(
            refusal.Population(data).members("age == 30"), frozenset
        )

    def test_population_predicates_join_with_and_and_reject_everything_else(
        self,
    ):
        data = self.frame()
        assert refusal.Population(data).members(
            "age > 10 and region == 's'"
        ) == (frozenset({1, 4}))
        assert (
            refusal.Population(data).members("age > 10  AND region == 's'")
            is None
        )
        assert refusal.Population(data).members(
            "age > 10 and age < 40 and age != 20"
        ) == (frozenset({2}))
        for bad in (
            "age > 10 and",
            "nope == 1",
            "age ~ 1",
            "__import__('os')",
            "age == 1 or age == 2",
            "region > 5",
            "age == 'x' and region == 'n'",
        ):
            assert refusal.Population(data).members(bad) is None, bad

    def test_empty_and_all_like_predicates_select_every_row(self):
        data = self.frame()
        everything = frozenset(range(5))
        for text in ("", None, "true", "TRUE", " All ", "all", False):
            assert refusal.Population(data).members(text) == everything, text
        assert refusal.Population(data.iloc[0:0]).members("") == frozenset()

    def test_a_type_mismatch_in_an_ordering_is_invalid_not_an_error(self):
        assert refusal.Population(self.frame()).members("region < 5") is None
        assert refusal.Population(self.frame()).members("region <= 5") is None
        assert refusal.Population(self.frame()).members("region >= 5") is None
        assert refusal.Population(self.frame()).members("region > 5") is None

    def test_canonical_forms_by_slot(self):
        data = self.frame()
        assert refusal.Slot.named("unit", data).canonical("b") == ("b",)
        assert refusal.Slot.named("unit", data).canonical("ab") == ("ab",)
        assert refusal.Slot.named("unit", data).canonical(["b", "a"]) == (
            "a",
            "b",
        )
        assert refusal.Slot.named("unit", data).canonical(None) == ()
        assert refusal.Slot.named("unit", data).canonical([3, 1]) == ("1", "3")
        assert refusal.Slot.named("population", data).canonical(
            "age > 30"
        ) == frozenset({3, 4})
        assert refusal.Slot.named("population", data).canonical("zzz") is None
        assert refusal.Slot.named("target", data).canonical(None) is None
        assert refusal.Slot.named("target", data).canonical(5) == "5"
        assert refusal.Slot.named("target", data).canonical("") == ""

    def test_jaccard_is_intersection_over_union(self):
        assert refusal.Population.jaccard(
            frozenset({1, 2}), frozenset({2, 3})
        ) == (pytest.approx(1 / 3))
        assert refusal.Population.jaccard(frozenset(), frozenset()) == 1.0
        assert refusal.Population.jaccard(frozenset({1}), frozenset()) == 0.0
        assert refusal.Population.jaccard(frozenset({1}), frozenset({1})) == 1.0

    @staticmethod
    def sample(**changes):
        base = {
            "question": "q",
            "target": "t",
            "prediction_moment": "m",
            "unit": ["u"],
            "population": "age > 10",
            "deployment_population": "d",
            "summary_measure": "s",
        }
        base.update(changes)
        return base

    def test_consensus_needs_a_sample(self):
        with pytest.raises(ValueError) as caught:
            refusal.Consensus.reach(self.frame(), [])
        assert str(caught.value) == "at least one sample is needed"

    def test_full_agreement_has_no_ambiguity_and_no_conflict(self):
        result = refusal.Consensus.reach(self.frame(), [self.sample()] * 4)
        assert result.agreement == {
            "target": 1.0,
            "prediction_moment": 1.0,
            "unit": 1.0,
            "population": 1.0,
        }
        assert result.ambiguity == 0.0
        assert result.conflicts == ()
        assert self.modal(result) == self.sample()

    def test_modal_values_agreement_and_conflicts_follow_the_counts(self):
        samples = [
            self.sample(target="a", question="x"),
            self.sample(target="b", question="y"),
            self.sample(target="b", question="y"),
            self.sample(target="b", question="z", unit=["v"]),
        ]
        result = refusal.Consensus.reach(self.frame(), samples)
        assert self.modal(result)["target"] == "b"
        assert self.modal(result)["question"] == "y"
        assert self.modal(result)["unit"] == ["u"]
        assert result.agreement["target"] == 0.75
        assert result.agreement["unit"] == 0.75
        assert result.agreement["prediction_moment"] == 1.0
        assert result.ambiguity == 0.25
        assert result.conflicts == ("target", "unit")

    def test_ties_take_the_first_seen_value_and_its_raw_form(self):
        samples = [
            self.sample(unit="a"),
            self.sample(unit=["a"]),
            self.sample(unit=["b"]),
        ]
        result = refusal.Consensus.reach(self.frame(), samples)
        assert self.modal(result)["unit"] == "a"
        assert result.agreement["unit"] == pytest.approx(2 / 3)
        ordered = [self.sample(target="z"), self.sample(target="y")]
        assert (
            self.modal(refusal.Consensus.reach(self.frame(), ordered))["target"]
            == "z"
        )

    def test_a_missing_slot_counts_as_one_shared_value(self):
        samples = [{"target": "t"}, {"target": "t"}]
        result = refusal.Consensus.reach(self.frame(), samples)
        assert self.modal(result)["question"] is None
        assert result.agreement["target"] == 1.0
        assert result.agreement["prediction_moment"] == 1.0

    def test_population_agreement_is_mean_jaccard_scaled_by_valid_share(self):
        data = self.frame()
        same = [self.sample(population="age > 10")] * 2
        assert (
            refusal.Consensus.reach(data, same).agreement["population"] == 1.0
        )
        disjoint = [
            self.sample(population="age < 30"),
            self.sample(population="age > 30"),
        ]
        assert (
            refusal.Consensus.reach(data, disjoint).agreement["population"]
            == 0.0
        )
        overlap = [
            self.sample(population="age < 40"),
            self.sample(population="age > 10"),
        ]
        # {0,1,2} vs {1,2,3,4}: 2 / 5
        assert refusal.Consensus.reach(data, overlap).agreement[
            "population"
        ] == (pytest.approx(0.4))
        three = [
            self.sample(population="age > 10"),
            self.sample(population="age > 10"),
            self.sample(population="age > 30"),
        ]
        # pairs: 1, 0.5, 0.5 -> mean 2/3
        assert refusal.Consensus.reach(data, three).agreement["population"] == (
            pytest.approx(2 / 3)
        )

    def test_invalid_population_proposals_lower_the_agreement(self):
        data = self.frame()
        one_bad = [
            self.sample(population="age > 10"),
            self.sample(population="age > 10"),
            self.sample(population="zzz"),
            self.sample(population="age > 10"),
        ]
        result = refusal.Consensus.reach(data, one_bad)
        assert result.agreement["population"] == pytest.approx(0.75)
        assert self.modal(result)["population"] == "age > 10"
        lone = [
            self.sample(population="age > 10"),
            self.sample(population="zzz"),
        ]
        assert (
            refusal.Consensus.reach(data, lone).agreement["population"] == 0.5
        )
        leading_bad = [
            self.sample(population="zzz"),
            self.sample(population="age > 10"),
        ]
        assert self.modal(refusal.Consensus.reach(data, leading_bad))[
            "population"
        ] == ("age > 10")
        all_bad = [self.sample(population="zzz")] * 3
        result = refusal.Consensus.reach(data, all_bad)
        assert result.agreement["population"] == 0.0
        assert self.modal(result)["population"] is None
        assert "population" in result.conflicts
        assert result.ambiguity == 1.0

    def test_clopper_pearson_upper_edges_and_level(self):
        assert refusal.Calibration.ceiling(0, 0) == 1.0
        assert refusal.Calibration.ceiling(3, 3) == 1.0
        assert refusal.Calibration.ceiling(4, 3) == 1.0
        assert refusal.Calibration.ceiling(2, 3) < 1.0
        assert refusal.Calibration.ceiling(0, 1) == pytest.approx(0.95)
        assert refusal.Calibration.ceiling(1, 10) == pytest.approx(
            0.3941, abs=1e-4
        )
        assert refusal.Calibration.ceiling(1, 10, 0.9) == pytest.approx(
            0.3368, abs=1e-4
        )
        assert refusal.Calibration.ceiling(0, 59) == pytest.approx(
            1 - 0.05 ** (1 / 59)
        )
        assert isinstance(refusal.Calibration.ceiling(1, 10), float)

    def test_the_calibration_record_lists_its_curve_as_lists(self):
        calibration = refusal.Calibration(
            tau=0.2, epsilon=0.05, calibration=40, curve=((0.1, 0.5, 0.0, 0.1),)
        )
        assert calibration.encode() == {
            "tau": 0.2,
            "epsilon": 0.05,
            "calibration": 40,
            "risk_coverage": [[0.1, 0.5, 0.0, 0.1]],
        }

    def test_refusal_is_strictly_above_tau_and_always_without_one(self):
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:274.
        # Enforces website/src/learn/what-scmle-cannot-do.html:70-71.
        # Enforces website/src/pages/docs/artifacts.astro:119.
        assert (
            refusal.Consensus(
                values={}, agreement={}, ambiguity=0.3, conflicts=()
            ).refuse(0.2)
            is True
        )
        assert (
            refusal.Consensus(
                values={}, agreement={}, ambiguity=0.2, conflicts=()
            ).refuse(0.2)
            is False
        )
        assert (
            refusal.Consensus(
                values={}, agreement={}, ambiguity=0.1, conflicts=()
            ).refuse(0.2)
            is False
        )
        assert (
            refusal.Consensus(
                values={}, agreement={}, ambiguity=0.0, conflicts=()
            ).refuse(None)
            is True
        )

    def test_dump_is_indented_sorted_json_with_sets_as_lists(self):
        assert draft.Draft.dump({"b": 1, "a": 2}) == '{\n  "a": 2,\n  "b": 1\n}'
        assert json.loads(draft.Draft.dump({"s": frozenset({1})})) == {"s": [1]}
