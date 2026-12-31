"""Tests added to kill surviving mutants in the charter and attestations.

Messages are compared whole: a mutant that wraps a message in extra
characters still contains the original as a substring.
"""

from functools import partial
import json

import pytest

from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import provenance
from scmle.assurance.charter import contracts
from scmle.assurance.framing import costs
from tests.unit.test_admissibility_attestations import AdmissibilityAttestations
from tests.unit.test_charter_contracts import CharterContracts

HUMAN = (costs.Basis.HUMAN,) * 4


ESTIMAND = {
    "kind": "predictive",
    "population": "p",
    "target": "t",
    "moment": "m",
    "intercurrent": (contracts.Event(event="e", strategy="s"),),
    "summary": "auc",
}


class TestCharterMutants:
    """The charter mutants tests."""

    @staticmethod
    def message(call):
        with pytest.raises(ValueError) as caught:
            call()
        return str(caught.value)

    @staticmethod
    def cost_model():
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

    @pytest.mark.parametrize("field", ["event", "strategy"])
    def test_intercurrent_event_fields_are_named(self, field):
        values = {"event": "e", "strategy": "s", field: " "}
        assert self.message(partial(contracts.Event, **values)) == (
            f"{field} must not be empty"
        )

    @pytest.mark.parametrize(
        "field", ["population", "target", "moment", "summary"]
    )
    def test_estimand_text_fields_are_named(self, field):
        values = {**ESTIMAND, field: ""}
        assert self.message(partial(contracts.Estimand, **values)) == (
            f"{field} must not be empty"
        )

    def test_estimand_events_must_be_a_non_empty_tuple(self):
        assert (
            self.message(
                partial(
                    contracts.Estimand,
                    **{**ESTIMAND, "intercurrent": []},
                )
            )
            == "intercurrent must be a tuple"
        )
        assert self.message(
            partial(
                contracts.Estimand,
                **{**ESTIMAND, "intercurrent": ()},
            )
        ) == (
            "intercurrent must not be empty: state a strategy "
            "for each event, or declare 'none' as not applicable"
        )

    @pytest.mark.parametrize("field", ["check", "trigger"])
    def test_decision_row_fields_are_named(self, field):
        values = {
            "check": "leakage.skill",
            "trigger": "t",
            "action": contracts.Edict.QUARANTINE_COLUMN,
            field: " ",
        }
        assert self.message(partial(contracts.Trigger, **values)) == (
            f"{field} must not be empty"
        )

    def test_set_sizes_bounds_and_messages(self):
        contracts.Sizes(confirmation=contracts.MAX_CONFIRMATION_FRACTION)
        bound = (
            "confirmation must be in (0, "
            f"{contracts.MAX_CONFIRMATION_FRACTION}] so exploration keeps a majority"
        )
        for bad in (0.0, contracts.MAX_CONFIRMATION_FRACTION + 0.01, -0.1):
            assert (
                self.message(partial(contracts.Sizes, confirmation=bad))
                == bound
            )
        assert self.message(
            partial(contracts.Sizes, confirmation=float("nan"))
        ) == ("confirmation must be a finite number")
        assert self.message(
            partial(contracts.Sizes, confirmation=0.25, embargo=-1)
        ) == ("embargo must be non-negative")

    def test_choice_messages(self):
        assert self.message(
            partial(contracts.Choice, name=" ", options=("a",), default="a")
        ) == ("name must not be empty")
        assert self.message(
            partial(contracts.Choice, name="n", options=["a"], default="a")
        ) == ("options must be a tuple")
        assert self.message(
            partial(contracts.Choice, name="n", options=(), default="a")
        ) == ("options must be non-empty and distinct")
        assert self.message(
            partial(contracts.Choice, name="n", options=("a", "a"), default="a")
        ) == ("options must be non-empty and distinct")
        assert self.message(
            partial(contracts.Choice, name="n", options=("a", "b"), default="z")
        ) == ("default must be one of the options")
        contracts.Choice(name="n", options=("a", "b"), default="b")

    @pytest.mark.parametrize(
        ("field", "bad", "expected"),
        [
            ("question", " ", "question must not be empty"),
            ("unit", " ", "unit must not be empty"),
            (
                "population",
                " ",
                "population must not be empty",
            ),
            ("gates", [], "gates must be a tuple"),
            ("triggers", [], "triggers must be a tuple"),
            ("multiverse", [], "multiverse must be a tuple"),
            ("effect", 0, "effect must be greater than 0"),
            ("quota", 0, "quota must be at least 1"),
            ("power", 1.0, "power must be strictly between 0 and 1"),
            ("power", 0.0, "power must be strictly between 0 and 1"),
            ("seed", -1, "seed must be non-negative"),
        ],
    )
    def test_charter_fields_are_named_in_their_errors(
        self, field, bad, expected
    ):
        assert (
            self.message(partial(CharterContracts.make_charter, **{field: bad}))
            == expected
        )

    def test_a_single_trial_and_a_seed_of_zero_are_allowed(self):
        charter = CharterContracts.make_charter(quota=1, seed=0)
        assert charter.quota == 1 and charter.seed == 0

    def test_the_template_is_pinned(self):
        template = contracts.Charter.template()
        assert json.loads(json.dumps(template)) == template
        assert template["estimand"]["kind"] == "predictive"
        assert template["sets"] == {
            "confirmation": 0.25,
            "embargo": 0,
        }
        assert (template["effect"], template["quota"]) == (0.2, 10)
        assert (template["power"], template["seed"]) == (0.8, 0)
        assert template["question"] == ""
        assert template["unit"] == ""
        assert template["population"] == ""
        assert template["gates"] == []
        assert template["triggers"] == []
        assert template["multiverse"] == []
        assert set(template) >= {
            "question",
            "estimand",
            "unit",
            "population",
            "gates",
            "triggers",
            "sets",
            "effect",
            "quota",
            "power",
            "budget",
            "multiverse",
            "seed",
        }
        assert set(template["estimand"]) == {
            "kind",
            "population",
            "target",
            "moment",
            "intercurrent",
            "summary",
        }
        assert template["estimand"]["population"] == ""
        assert template["estimand"]["intercurrent"] == []

    def test_a_charter_with_and_without_a_cost_model_round_trips(self):
        plain = CharterContracts.make_charter()
        assert plain.costs is None
        assert contracts.Charter.decode(plain.encode()).costs is None
        priced = CharterContracts.make_charter(costs=self.cost_model())
        again = contracts.Charter.decode(priced.encode())
        assert again.costs == self.cost_model()
        assert again == priced

    # attestations -----------------------------------------------------------

    def test_an_attestation_needs_a_column_and_a_finite_lead(self):
        good = AdmissibilityAttestations.attest().attestation
        assert (
            self.message(
                partial(
                    attestations.Affidavit,
                    column="",
                    attestation=good,
                    seconds=1.0,
                )
            )
            == "column must be a non-empty string"
        )
        assert (
            self.message(
                partial(
                    attestations.Affidavit,
                    column=3,
                    attestation=good,
                    seconds=1.0,
                )
            )
            == "column must be a non-empty string"
        )
        assert (
            self.message(
                partial(
                    attestations.Affidavit,
                    column="c",
                    attestation=good,
                    seconds=float("inf"),
                )
            )
            == "seconds must be a finite number"
        )

    def test_the_provenance_record_of_an_attestation_is_exact(self):
        item = AdmissibilityAttestations.attest("copy")
        field = item.field()
        assert field.name == "copy"
        assert field.origin is provenance.Origin.DERIVED
        assert field.writer == attestations.WRITER
        assert field.stamp is provenance.Stamp.UNKNOWN
        assert field.overwritten is provenance.Overwritten.UNKNOWN
        assert field.definitions == ()
        assert field.lead == provenance.Lead(
            kind=provenance.Cutoff.LAG, seconds=3600.0
        )
        assert field.provenance is provenance.Provenance.ATTESTED
        assert field.availability is provenance.Availability.YES
        assert field.attestation == item.attestation

    def test_a_missing_own_field_is_reported_by_name(self):
        record = AdmissibilityAttestations.attest().encode()
        del record["seconds"]
        assert self.message(partial(attestations.Affidavit.decode, record)) == (
            "missing field(s): ['seconds']"
        )

    def test_apply_returns_valid_ones_and_a_reason_for_each_rejected_one(self):
        good = AdmissibilityAttestations.attest("a", scope="S")
        other = AdmissibilityAttestations.attest("b", scope="T")
        stale = AdmissibilityAttestations.attest(
            "c", scope="S", expires="2026-02-01"
        )
        applied = attestations.Applied.apply(
            (good, other, stale), "S", "2026-06-01"
        )
        assert applied.valid == {"a": good}
        assert applied.rejected == {
            "b": "scope 'T' is not this charter ('S')",
            "c": "valid 2026-01-01 to 2026-02-01, not on 2026-06-01",
        }
        assert (
            self.message(
                partial(attestations.Applied.apply, (), "S", "not-a-date")
            )
            != ""
        )

    def test_load_errors_are_whole_messages(self, tmp_path):
        path = tmp_path / "a.json"
        path.write_text("[]")
        assert self.message(partial(attestations.Affidavit.load, path)) == (
            "attestations must be an object with schema_version 2"
        )
        path.write_text(json.dumps({"schema_version": 2, "attestations": {}}))
        assert self.message(partial(attestations.Affidavit.load, path)) == (
            "attestations must hold a list under 'attestations'"
        )
        one = AdmissibilityAttestations.attest("a").encode()
        path.write_text(
            json.dumps({"schema_version": 2, "attestations": [one, one]})
        )
        assert self.message(partial(attestations.Affidavit.load, path)) == (
            "at most one attestation per column"
        )
        assert self.message(
            partial(attestations.Affidavit.load, tmp_path / "none.json")
        ).startswith(f"cannot read attestations {tmp_path / 'none.json'}: ")

    def test_every_text_slot_of_the_template_is_empty_and_named(self):
        estimand = contracts.Charter.template()["estimand"]
        for key in ("population", "target", "moment", "summary"):
            assert estimand[key] == "", key

    def test_apply_names_the_date_argument_in_its_error(self):
        assert self.message(
            partial(attestations.Applied.apply, (), "S", "not-a-date")
        ) == ("today must be an ISO date (YYYY-MM-DD)")
