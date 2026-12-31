"""The causal block of the charter: validation, hashing and versioning."""

import dataclasses
import json

import pytest

from scmle.assurance.charter import causal
from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_charter_rules import FROZEN_HASH

KEY = "causal-key"


class CharterCausal:
    """Fixtures and helpers the charter causal tests share."""

    @staticmethod
    def spec(**changes) -> causal.Question:
        values = {
            "treatment": "coupon",
            "outcome": "spend",
            "estimand": "ATE",
            "assumptions": (
                "unconfoundedness_given:age,region",
                "positivity",
                "no_interference",
            ),
            "strategies": ("backdoor_aipw",),
            "controls": (causal.Outcome(variable="prior"),),
            "strata": ("region",),
            "sensitivity": causal.Confounding(
                benchmark="strongest_observed", strength=1.0
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def causal_charter(**changes):
        base = CharterContracts.make_charter()
        estimand = dataclasses.replace(
            base.estimand, kind="causal", causal=CharterCausal.spec(**changes)
        )
        return CharterContracts.make_charter(estimand=estimand)


# Hash and signature (key "k") of a format 4 causal charter written before
# subgroups and attestors existed; both must survive the new fields.
FORMAT_FOUR_HASH = (
    "579aa1363cf36003bb3cd1fc7c01deb57cc85e01a20f308f23f326c60b04827f"
)
FORMAT_FOUR_SIGNATURE = (
    "5aae11b57cf38b7bfe9b561d068227bf645b89f4412ee547691ef8a4d61f0996"
)


SUBGROUPS = (
    causal.Subgroup(column="region", values=("n", "s")),
    causal.Subgroup(column="tier", values=("a",)),
)


ATTESTORS = (
    causal.Attestor(
        name="Dr. A. Rivera",
        role="study statistician",
        assumptions=("positivity", "no_interference"),
    ),
)


class TestCharterCausal:
    """The charter causal tests."""

    def test_a_charter_without_the_block_keeps_its_hash(self):
        # Enforces docs/API_STABILITY.md:174.
        # Enforces website/src/pages/docs/api-stability.astro:73.
        # Enforces website/src/pages/docs/qualification.astro:67.
        charter = CharterContracts.make_charter()
        assert charter.digest == FROZEN_HASH
        assert "causal" not in charter.estimand.encode()
        assert charter.edition == 2

    def test_the_block_round_trips_and_needs_format_four(self):
        # Enforces docs/API_STABILITY.md:174.
        # Enforces website/src/pages/docs/causal-decision.astro:55.
        charter = CharterCausal.causal_charter()
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter
        assert charter.edition == 4

    @pytest.mark.parametrize(
        "changes",
        [
            {"treatment": "other"},
            {"estimand": "ATT"},
            {"cutoff": 3.0},
            {"trim": 0.05},
            {"assumptions": ("positivity",)},
            {"strategies": ("did", "backdoor_aipw")},
            {"strata": ("period",)},
            {
                "sensitivity": causal.Confounding(
                    benchmark="fixed", strength=0.1
                )
            },
            {"controls": ()},
        ],
    )
    def test_the_hash_changes_with_any_causal_field(self, changes):
        assert (
            CharterCausal.causal_charter(**changes).digest
            != CharterCausal.causal_charter().digest
        )

    def test_a_causal_block_needs_a_causal_kind(self):
        with pytest.raises(ValueError, match="kind='causal'"):
            dataclasses.replace(
                CharterContracts.make_charter().estimand,
                causal=CharterCausal.spec(),
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"estimand": "ATX"}, "estimand"),
            ({"assumptions": ("magic",)}, "unknown assumption"),
            ({"assumptions": ("unconfoundedness_given:",)}, "needs covariates"),
            ({"assumptions": ("positivity", "positivity")}, "duplicate"),
            ({"strategies": ("did", "did")}, "duplicate"),
            ({"trim": 0.5}, "trim"),
            ({"retained": 0.0}, "retained"),
            ({"assumptions": ["positivity"]}, "tuple"),
        ],
    )
    def test_invalid_blocks_are_refused(self, changes, message):
        with pytest.raises(ValueError, match=message):
            CharterCausal.spec(**changes)

    def test_covariates_are_read_from_the_attestation(self):
        for item, expected in (
            ("positivity", None),
            ("unconfoundedness_given:a, b", ("a", "b")),
            ("unconfoundedness_given:none", ()),
        ):
            question = causal.Question(
                treatment="t", outcome="y", estimand="ATE", assumptions=(item,)
            )
            assert question.adjusters == expected

    def test_m_max_is_part_of_the_hash_and_must_not_be_negative(self):
        one = CharterCausal.causal_charter(
            sensitivity=causal.Confounding(multiple=1.0)
        )
        two = CharterCausal.causal_charter(
            sensitivity=causal.Confounding(multiple=2.0)
        )
        assert one.digest != two.digest
        with pytest.raises(ValueError, match="multiple"):
            causal.Confounding(multiple=-1.0)

    def test_a_fixed_benchmark_is_a_partial_r2(self):
        with pytest.raises(ValueError, match="below 1"):
            causal.Confounding(benchmark="fixed", strength=1.5)
        with pytest.raises(ValueError, match="benchmark"):
            causal.Confounding(benchmark="odd", strength=0.5)

    def test_a_causal_block_in_an_older_format_is_refused(self, tmp_path):
        # Enforces docs/API_STABILITY.md:174.
        path = tmp_path / "charter.json"
        wrapper = sealing.File.envelope(CharterCausal.causal_charter(), KEY)
        assert wrapper["format"] == 4
        wrapper["format"] = 3
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="causal"):
            sealing.File(path=path).read(signing_key=KEY)

    @staticmethod
    def format_four_charter():
        return CharterCausal.causal_charter(
            assumptions=("positivity",),
            strategies=("backdoor_aipw",),
            strata=("region",),
            controls=(),
            sensitivity=None,
            treatment="t",
            outcome="y",
        )

    def test_a_format_four_causal_charter_keeps_hash_and_signature(self):
        # Enforces docs/API_STABILITY.md:92.
        # Enforces website/src/pages/docs/api-stability.astro:73.
        charter = self.format_four_charter()
        assert charter.digest == FORMAT_FOUR_HASH
        assert charter.edition == 4
        block = charter.estimand.encode()["causal"]
        assert "subgroups" not in block and "attestors" not in block
        assert (
            sealing.File.envelope(charter, "k")["signature"]
            == FORMAT_FOUR_SIGNATURE
        )

    def test_subgroups_need_format_nine_and_round_trip(self):
        # Enforces docs/API_STABILITY.md:92.
        charter = CharterCausal.causal_charter(subgroups=SUBGROUPS)
        assert charter.edition == 9
        assert charter.digest != CharterCausal.causal_charter().digest
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter

    def test_subgroups_in_an_older_format_are_refused(self, tmp_path):
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterCausal.causal_charter(subgroups=SUBGROUPS), signing_key=KEY
        )
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 8
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="subgroups"):
            sealing.File(path=path).read(signing_key=KEY)

    @pytest.mark.parametrize(
        "build",
        [
            lambda: causal.Subgroup(column="", values=("a",)),
            lambda: causal.Subgroup(column="region", values=()),
            lambda: causal.Subgroup(column="region", values=("a", "a")),
            lambda: CharterCausal.spec(subgroups=(SUBGROUPS[0], SUBGROUPS[0])),
            lambda: CharterCausal.spec(
                subgroups=(causal.Subgroup(column="coupon", values=("1",)),)
            ),
        ],
    )
    def test_invalid_subgroups_are_refused(self, build):
        with pytest.raises(ValueError):
            build()

    def test_attestors_need_format_nine_and_round_trip(self):
        # Enforces docs/API_STABILITY.md:92.
        # Enforces website/src/pages/docs/qualification.astro:71.
        charter = CharterCausal.causal_charter(
            attestors=ATTESTORS, attestations="signed.json"
        )
        assert charter.edition == 9
        assert charter.digest != CharterCausal.causal_charter().digest
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter
        block = charter.estimand.encode()["causal"]
        assert block["attestations"] == "signed.json"

    @pytest.mark.parametrize("field", ["attestors", "attestations"])
    def test_attestors_in_an_older_format_are_refused(self, tmp_path, field):
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterCausal.causal_charter(
                attestors=ATTESTORS, attestations="signed.json"
            ),
            signing_key=KEY,
        )
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 8
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match=field):
            sealing.File(path=path).read(signing_key=KEY)

    @pytest.mark.parametrize(
        "build",
        [
            lambda: causal.Attestor(
                name="", role="role", assumptions=("positivity",)
            ),
            lambda: causal.Attestor(
                name="A", role="", assumptions=("positivity",)
            ),
            lambda: causal.Attestor(name="A", role="role", assumptions=()),
            lambda: causal.Attestor(
                name="A", role="role", assumptions=("not_an_assumption",)
            ),
            lambda: CharterCausal.spec(attestors=ATTESTORS),
            lambda: CharterCausal.spec(
                attestors=(
                    causal.Attestor(
                        name="A", role="r", assumptions=("positivity",)
                    ),
                    causal.Attestor(
                        name="A", role="r", assumptions=("no_interference",)
                    ),
                ),
                attestations="f.json",
            ),
            lambda: CharterCausal.spec(
                attestors=(
                    causal.Attestor(
                        name="A", role="r", assumptions=("exclusion",)
                    ),
                ),
                attestations="f.json",
            ),
        ],
    )
    def test_invalid_attestors_are_refused(self, build):
        with pytest.raises(ValueError):
            build()

    def test_a_stored_control_decodes_to_the_subclass_its_kind_names(self):
        for kind, subclass in (
            ("outcome", causal.Outcome),
            ("exposure", causal.Exposure),
        ):
            stored = {"kind": kind, "variable": "v"}
            control = causal.Control.decode(stored)
            assert type(control) is subclass
            assert control.encode() == stored
            assert list(control.encode()) == ["kind", "variable"]
        assert causal.Outcome(variable="v").predetermined is True
        assert causal.Exposure(variable="v").predetermined is False

    def test_a_control_of_an_unknown_kind_or_no_kind_is_refused(self):
        with pytest.raises(ValueError, match="kind must be one of"):
            causal.Control.decode({"kind": "mediator", "variable": "v"})
        with pytest.raises(ValueError, match="kind must be one of"):
            causal.Control.decode({"variable": "v"})
        with pytest.raises(ValueError, match="unexpected field"):
            causal.Control.decode({"kind": "outcome", "variable": "v", "x": 1})
        with pytest.raises(TypeError):
            causal.Control(variable="v")
