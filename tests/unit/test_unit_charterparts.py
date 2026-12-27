"""Behavioural tests of the charter parts and specification modules."""

import dataclasses
import json

import pytest

from scmle.assurance.charter import rules
from scmle.assurance.charter import sealing
from scmle.assurance.charter import uncertainty
from scmle.assurance.charter.contracts import parts
from scmle.assurance.charter.contracts import specification
from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records


def make_estimand(**changes):
    values = {
        "kind": "predictive",
        "population": "active subscribers",
        "target": "churn in 30 days",
        "moment": "first of the month",
        "intercurrent": (
            parts.Event(event="closed", strategy="treat as outcome"),
        ),
        "summary": "ROC AUC",
    }
    values.update(changes)
    return parts.Estimand(**values)


def make_trigger(check="leakage.skill", certificate="cert"):
    return parts.Trigger(
        check=check,
        trigger="lower bound above floor",
        action=parts.Edict.QUARANTINE_COLUMN,
        certificate=certificate,
    )


def make_charter(**changes):
    values = {
        "question": "Who churns?",
        "estimand": make_estimand(),
        "unit": "customer-month",
        "population": "all subscribers",
        "gates": ("leakage.skill",),
        "triggers": (make_trigger(),),
        "sets": parts.Sizes(confirmation=0.25),
        "effect": 0.2,
        "quota": 10,
        "power": 0.8,
        "budget": budget.Alpha.create(0.05, 0.1),
        "multiverse": (
            parts.Choice(
                name="imputation", options=("median", "mice"), default="median"
            ),
        ),
        "seed": 7,
    }
    values.update(changes)
    return specification.Charter(**values)


# ---- parts ------------------------------------------------------------------


def test_the_part_constants_hold_their_values():
    assert parts.FORMAT_VERSION == 12
    assert parts.ESTIMAND_KINDS == ("predictive", "causal")
    assert parts.MAX_CONFIRMATION_FRACTION == 0.5
    assert parts.UNITS_OF_PREDICTION == ("new_entity", "known_entity_future")
    assert parts.Edict("block_run") is parts.Edict.BLOCK_RUN
    assert len(parts.Edict) == 7


def test_texts_strips_each_value_and_refuses_a_blank():
    assert qualification.Field(name="names").texts([" a ", 3]) == ("a", "3")
    with pytest.raises(errors.InputError, match="names must not be empty"):
        qualification.Field(name="names").texts(["a", "  "])


def test_an_event_round_trips_and_refuses_blanks():
    event = parts.Event(event="closed", strategy="censor")
    assert event.encode() == {"event": "closed", "strategy": "censor"}
    assert parts.Event.decode(event.encode()) == event
    with pytest.raises(errors.InputError, match="event must not be empty"):
        parts.Event(event=" ", strategy="censor")
    with pytest.raises(errors.InputError, match="strategy must not be empty"):
        parts.Event(event="closed", strategy="")
    with pytest.raises(ValueError):
        parts.Event.decode({"event": "closed"})


def test_an_estimand_serialises_without_an_absent_causal_block():
    estimand = make_estimand()
    record = estimand.encode()
    assert record == {
        "kind": "predictive",
        "population": "active subscribers",
        "target": "churn in 30 days",
        "moment": "first of the month",
        "intercurrent": [{"event": "closed", "strategy": "treat as outcome"}],
        "summary": "ROC AUC",
    }
    assert parts.Estimand.decode(record) == estimand


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "descriptive"}, "kind must be one of"),
        ({"population": " "}, "population must not be empty"),
        ({"target": ""}, "target must not be empty"),
        ({"moment": ""}, "moment must not be empty"),
        ({"summary": ""}, "summary must not be empty"),
        (
            {"intercurrent": [parts.Event(event="e", strategy="s")]},
            "intercurrent must be a tuple",
        ),
        ({"intercurrent": ()}, "intercurrent must not be empty"),
        ({"causal": object()}, "a causal block needs kind='causal'"),
    ],
)
def test_an_invalid_estimand_is_refused(changes, message):
    with pytest.raises(errors.InputError, match=message):
        make_estimand(**changes)


def test_a_trigger_round_trips_with_its_action_value():
    trigger = make_trigger()
    assert trigger.encode() == {
        "check": "leakage.skill",
        "trigger": "lower bound above floor",
        "action": "quarantine_column",
        "certificate": "cert",
    }
    assert parts.Trigger.decode(trigger.encode()) == trigger
    assert (
        parts.Trigger(
            check="c", trigger="t", action=parts.Edict.REWEIGHT
        ).certificate
        == ""
    )


def test_an_invalid_trigger_is_refused():
    with pytest.raises(errors.InputError, match="check must not be empty"):
        parts.Trigger(check=" ", trigger="t", action=parts.Edict.REWEIGHT)
    with pytest.raises(errors.InputError, match="trigger must not be empty"):
        parts.Trigger(check="c", trigger=" ", action=parts.Edict.REWEIGHT)
    with pytest.raises(errors.InputError, match="action must be an Edict"):
        parts.Trigger(check="c", trigger="t", action="reweight")
    with pytest.raises(ValueError):
        parts.Trigger.decode(
            {
                "check": "c",
                "trigger": "t",
                "action": "explode",
                "certificate": "",
            }
        )


def test_set_sizes_accept_the_half_and_refuse_beyond():
    assert parts.Sizes(confirmation=0.5).encode() == {
        "confirmation": 0.5,
        "embargo": 0,
    }
    assert parts.Sizes.decode({"confirmation": 0.1, "embargo": 3}) == (
        parts.Sizes(confirmation=0.1, embargo=3)
    )
    for bad in (0.0, 0.5000001, -0.1):
        with pytest.raises(
            errors.InputError, match=r"confirmation must be in \(0, 0.5\]"
        ):
            parts.Sizes(confirmation=bad)
    with pytest.raises(errors.InputError, match="embargo must be non-negative"):
        parts.Sizes(confirmation=0.2, embargo=-1)
    with pytest.raises(errors.InputError, match="finite number"):
        parts.Sizes(confirmation=float("nan"))


def test_a_choice_round_trips_and_validates_its_options():
    choice = parts.Choice(
        name="imputation", options=("median", "mice"), default="mice"
    )
    assert choice.encode() == {
        "name": "imputation",
        "options": ["median", "mice"],
        "default": "mice",
    }
    assert parts.Choice.decode(choice.encode()) == choice
    with pytest.raises(errors.InputError, match="name must not be empty"):
        parts.Choice(name="", options=("a",), default="a")
    with pytest.raises(errors.InputError, match="options must be a tuple"):
        parts.Choice(name="n", options=["a"], default="a")
    with pytest.raises(errors.InputError, match="non-empty and distinct"):
        parts.Choice(name="n", options=(), default="a")
    with pytest.raises(errors.InputError, match="non-empty and distinct"):
        parts.Choice(name="n", options=("a", "a"), default="a")
    with pytest.raises(errors.InputError, match="default must be one of"):
        parts.Choice(name="n", options=("a", "b"), default="c")


def test_positive_accepts_only_finite_numbers_above_zero():
    assert qualification.Field(name="x").positive(2) == 2.0
    assert qualification.Field(name="x").positive(1e-300) == 1e-300
    with pytest.raises(errors.InputError, match="x must be greater than 0"):
        qualification.Field(name="x").positive(0)
    with pytest.raises(errors.InputError, match="x must be greater than 0"):
        qualification.Field(name="x").positive(-1.5)
    with pytest.raises(errors.InputError, match="x must be a finite number"):
        qualification.Field(name="x").positive(True)


# ---- specification ----------------------------------------------------------


def test_a_charter_round_trips_through_json():
    charter = make_charter()
    record = json.loads(json.dumps(charter.encode()))
    assert record[records.KEY] == 2
    assert specification.Charter.decode(record) == charter
    assert set(record) == {
        records.KEY,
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


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"question": " "}, "question must not be empty"),
        ({"unit": ""}, "unit must not be empty"),
        ({"population": ""}, "population must not be empty"),
        ({"gates": ["leakage.skill"]}, "gates must be a tuple"),
        ({"triggers": []}, "triggers must be a tuple"),
        ({"multiverse": []}, "multiverse must be a tuple"),
        ({"effect": 0.0}, "effect must be greater than 0"),
        ({"quota": 0}, "quota must be at least 1"),
        ({"power": 1.0}, "power must be strictly between 0 and 1"),
        ({"power": 0.0}, "power must be strictly between 0 and 1"),
        ({"seed": -1}, "seed must be non-negative"),
        ({"purpose": "everyone"}, "purpose must be one of"),
        ({"decision": object()}, "a decision layer needs costs"),
    ],
)
def test_an_invalid_charter_is_refused(changes, message):
    with pytest.raises(errors.InputError, match=message):
        make_charter(**changes)


def test_a_repeated_multiverse_name_is_refused():
    choice = parts.Choice(name="imputation", options=("a",), default="a")
    with pytest.raises(errors.InputError, match="duplicate name in multiverse"):
        make_charter(multiverse=(choice, choice))


def test_cover_requires_one_certified_row_per_gate():
    with pytest.raises(
        errors.InputError, match=r"duplicate decision row for leakage\.skill"
    ):
        make_charter(triggers=(make_trigger(), make_trigger()))
    with pytest.raises(
        errors.InputError, match="gating check other has no decision row"
    ):
        make_charter(gates=("other",))
    with pytest.raises(
        errors.InputError,
        match=r"gating check leakage\.skill needs a certificate",
    ):
        make_charter(triggers=(make_trigger(certificate="  "),))
    ungated = make_charter(gates=(), triggers=(make_trigger(certificate=""),))
    assert ungated.gates == ()


def test_lint_rejects_unknown_rows_and_gates():
    charter = make_charter()
    charter.lint(["leakage.skill", "other"])
    with pytest.raises(
        errors.InputError, match=r"unknown check leakage\.skill in the charter"
    ):
        charter.lint(["other"])


def test_the_format_version_follows_the_optional_blocks():
    assert make_charter().edition == 2
    assert make_charter(rules=rules.Procedure()).edition == 3
    assert make_charter(purpose=parts.NEW_ENTITY).edition == 6
    assert make_charter(uncertainty=uncertainty.Uncertainty()).edition == 10
    confirmatory = dataclasses.replace(
        uncertainty.Uncertainty(), confirmatory=True
    )
    assert make_charter(uncertainty=confirmatory).edition == 11
    both = make_charter(
        rules=rules.Procedure(), purpose=parts.KNOWN_ENTITY_FUTURE
    )
    assert both.edition == 6


def test_optional_blocks_serialise_only_when_set():
    charter = make_charter(
        rules=rules.Procedure(),
        purpose=parts.NEW_ENTITY,
        uncertainty=uncertainty.Uncertainty(),
    )
    record = charter.encode()
    assert record["purpose"] == "new_entity"
    assert "rules" in record and "uncertainty" in record
    assert "costs" not in record and "decision" not in record
    assert specification.Charter.decode(record) == charter


def test_decode_skips_an_absent_block():
    record = make_charter(rules=rules.Procedure()).encode()
    assert specification.Charter.decode(record).rules == rules.Procedure()
    assert specification.Charter.decode(make_charter().encode()).rules is None


def test_the_template_is_a_current_skeleton_that_fails_validation():
    record = specification.Charter.template()
    assert record[records.KEY] == 2
    assert record["sets"] == {"confirmation": 0.25, "embargo": 0}
    assert (
        record["effect"],
        record["quota"],
        record["power"],
        record["seed"],
    ) == (
        0.2,
        10,
        0.8,
        0,
    )
    assert record["estimand"]["kind"] == "predictive"
    assert record["budget"] == budget.Alpha.create(0.05, 0.1).encode()
    with pytest.raises(errors.ConfigError, match="invalid analysis charter"):
        specification.Charter.parse(record)


def test_parse_wraps_missing_keys_and_type_errors():
    record = make_charter().encode()
    del record["seed"]
    with pytest.raises(errors.ConfigError, match="invalid analysis charter"):
        specification.Charter.parse(record)
    assert (
        specification.Charter.parse(make_charter().encode()) == make_charter()
    )


def test_deserialize_reads_an_object_and_refuses_anything_else(tmp_path):
    good = tmp_path / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    assert sealing.File(path=good).deserialize() == {"a": 1}
    listed = tmp_path / "list.json"
    listed.write_text("[1]", encoding="utf-8")
    with pytest.raises(errors.ConfigError, match="is not a JSON object"):
        sealing.File(path=listed).deserialize()
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(errors.ConfigError, match="cannot read charter"):
        sealing.File(path=broken).deserialize()
    with pytest.raises(errors.ConfigError, match="cannot read charter"):
        sealing.File(path=tmp_path / "absent.json").deserialize()


def test_peek_reads_a_bare_or_a_wrapped_charter(tmp_path):
    charter = make_charter()
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(charter.encode()), encoding="utf-8")
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"charter": charter.encode(), "signature": "x"}),
        encoding="utf-8",
    )
    assert sealing.File(path=bare).peek() == charter
    assert sealing.File(path=wrapped).peek() == charter
