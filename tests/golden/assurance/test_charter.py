"""Golden behaviour of the analysis charter and its blocks."""

import dataclasses
import json

from scmle.assurance.charter import causal
from scmle.assurance.charter import contracts
from scmle.assurance.charter import decision
from scmle.assurance.charter import feasibility
from scmle.assurance.charter import ingest
from scmle.assurance.charter import rules
from scmle.assurance.charter import sealing
from scmle.assurance.charter import uncertainty
from scmle.assurance.ledger import budget
from scmle.contracts import qualification
from tests.golden.assurance.worlds import Worlds

KEY = "golden-key"


class TestContracts:
    def test_records(self, golden, tmp_path):
        bare = Worlds.charter()
        full = Worlds.full()
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(full.encode()), encoding="utf-8")
        broken = tmp_path / "broken.json"
        broken.write_text("{", encoding="utf-8")
        golden.check(
            "charter_contracts",
            {
                "template": contracts.Charter.template(),
                "bare": bare.encode(),
                "bare_digest": bare.digest,
                "bare_edition": bare.edition,
                "full": full.encode(),
                "full_digest": full.digest,
                "full_edition": full.edition,
                "roundtrip": contracts.Charter.decode(full.encode()) == full,
                "parse": contracts.Charter.parse(full.encode()).digest,
                "parse_template": golden.outcome(
                    contracts.Charter.parse, contracts.Charter.template()
                ),
                "deserialize": sealing.File(path=path).deserialize(),
                "deserialize_broken": golden.outcome(
                    sealing.File(path=broken).deserialize
                ),
                "peek": sealing.File(path=path).peek().digest,
                "cover": golden.outcome(full.cover),
                "lint": golden.outcome(full.lint, ["leakage.skill"]),
                "lint_unknown": golden.outcome(bare.lint, ["other"]),
                "revive": [
                    contracts.Charter.decode(bare.encode()).rules,
                    contracts.Charter.decode(
                        dataclasses.replace(
                            bare, rules=rules.Procedure()
                        ).encode()
                    ).rules,
                ],
                "texts": [
                    qualification.Field(name="n").texts(["a", " b "]),
                    golden.outcome(
                        qualification.Field(name="n").texts, ["", 3]
                    ),
                ],
                "positive": [
                    qualification.Field(name="n").positive(2),
                    golden.outcome(qualification.Field(name="n").positive, 0),
                    golden.outcome(
                        qualification.Field(name="n").positive, True
                    ),
                ],
                "parts": [
                    contracts.Event.decode({"event": "e", "strategy": "s"}),
                    contracts.Trigger.decode(bare.triggers[0].encode()),
                    golden.outcome(
                        contracts.Sizes.decode, {"confirmation": 0.3}
                    ),
                    contracts.Choice.decode(bare.multiverse[0].encode()),
                    contracts.Estimand.decode(full.estimand.encode()),
                ],
                "bad_sizes": golden.outcome(contracts.Sizes, confirmation=0.9),
                "bad_choice": golden.outcome(
                    contracts.Choice, name="c", options=("a",), default="b"
                ),
                "constants": [
                    contracts.ESTIMAND_KINDS,
                    contracts.FORMAT_VERSION,
                    contracts.UNITS_OF_PREDICTION,
                    contracts.MAX_CONFIRMATION_FRACTION,
                ],
                "bad_kind": golden.outcome(
                    dataclasses.replace, bare.estimand, kind="descriptive"
                ),
            },
        )


class TestCausal:
    def test_question(self, golden):
        spec = Worlds.question()
        golden.check(
            "charter_causal",
            {
                "question": spec.encode(),
                "roundtrip": causal.Question.decode(spec.encode()) == spec,
                "check": golden.outcome(spec.check),
                "reconcile": golden.outcome(spec.reconcile),
                "adjusters": [
                    spec.adjusters,
                    dataclasses.replace(
                        spec,
                        assumptions=("positivity",),
                        attestors=(),
                        attestations=None,
                    ).adjusters,
                ],
                "vet": [
                    golden.outcome(causal.Question.vet, "positivity"),
                    golden.outcome(causal.Question.vet, "magic"),
                ],
                "bad": golden.outcome(Worlds.question, estimand="nonsense"),
                "parts": [
                    causal.Control.decode({"kind": "outcome", "variable": "x"}),
                    causal.Subgroup.decode(
                        {"column": "region", "values": ["n", "s"]}
                    ),
                    causal.Attestor(
                        name="A", role="owner", assumptions=("positivity",)
                    ).encode(),
                    causal.Confounding().encode(),
                ],
                "iv": golden.outcome(
                    Worlds.question,
                    estimand="LATE",
                    instrument="z",
                    strategies=("iv_2sls",),
                ),
            },
        )


class TestDecision:
    def test_blocks(self, golden):
        layer = Worlds.layer()
        golden.check(
            "charter_decision",
            {
                "layer": layer.encode(),
                "roundtrip": decision.Layer.decode(layer.encode()) == layer,
                "budget": layer.rollout.budget(),
                "check": [
                    qualification.Field(name="x").positive(0.5),
                    golden.outcome(qualification.Field(name="x").positive, 1.5),
                ],
                "confine": [
                    decision.Share(name="x").check(0.5),
                    golden.outcome(decision.Share(name="x").check, -1),
                ],
                "constraint": golden.outcome(
                    decision.Constraint,
                    attribute="s",
                    criterion="equal_opportunity",
                    gap=0.05,
                    mechanism="group_thresholds",
                ),
                "guardrail": decision.Guardrail.decode(
                    layer.rollout.guardrails[0].encode()
                ),
                "gates": decision.Gates().encode(),
                "policy": golden.outcome(
                    decision.Policy.decode, {"unit": "EUR"}
                ),
            },
        )


class TestFeasibility:
    def test_power(self, golden):
        common = {"alpha": 0.05, "k_max": 10, "power": 0.8}
        design = feasibility.Design(alpha=0.05, quota=10, power=0.8)
        golden.check(
            "charter_feasibility",
            {
                "confine": [
                    feasibility.Number(name="x").confine(0.5),
                    golden.outcome(feasibility.Number(name="x").confine, -1.0),
                ],
                "require": [
                    feasibility.Number(name="x").require(0.3),
                    golden.outcome(feasibility.Number(name="x").require, 0.0),
                ],
                "countable": [
                    feasibility.Number(name="k_max").countable(3),
                    golden.outcome(
                        feasibility.Number(name="k_max").countable, 0
                    ),
                ],
                "combine": feasibility.Design(
                    alpha=0.05, quota=10, power=0.8
                ).combine(),
                "n_required_mean": design.means(0.2),
                "detect": design.detect(400),
                "detectability": feasibility.Design(
                    alpha=0.05, quota=10
                ).detectability(0.2, 400),
                "n_required_correlation": design.correlations(0.1),
                "resolution": design.resolution(400),
                "n_required_two_proportions": design.proportions(0.1, 0.15),
                "halfwidth": [
                    feasibility.Feasibility.halfwidth(0.3, 200),
                    feasibility.Feasibility.halfwidth(0.5, 50, 0.9),
                ],
                "assess": [
                    feasibility.Feasibility.assess(
                        n_confirmation=400, min_effect=0.2, **common
                    ),
                    feasibility.Feasibility.assess(
                        n_confirmation=50, min_effect=0.2, **common
                    ),
                    feasibility.Feasibility.assess(
                        n_confirmation=5, min_effect=0.05, **common
                    ),
                    feasibility.Feasibility.assess(
                        n_confirmation=400,
                        min_effect=0.2,
                        n_minority=20,
                        max_half_width=0.05,
                        **common,
                    ),
                ],
                "roundtrip": feasibility.Feasibility.decode(
                    feasibility.Feasibility.assess(
                        n_confirmation=400, min_effect=0.2, **common
                    ).encode()
                ),
            },
        )


class TestIngest:
    def test_blocks(self, golden):
        block = Worlds.ingestion()
        layout = block.encode()
        golden.check(
            "charter_ingest",
            {
                "ingestion": layout,
                "roundtrip": ingest.Ingestion.decode(layout) == block,
                "nonnegative": [
                    ingest.Tolerances.nonnegative(0, "x"),
                    golden.outcome(ingest.Tolerances.nonnegative, -1, "x"),
                ],
                "tolerances": ingest.Tolerances(),
                "totals": golden.outcome(
                    ingest.Totals.decode, {"view": "v", "rows": 3}
                ),
                "bad_pass": golden.outcome(
                    ingest.Pass, field="zip", kind="magic"
                ),
            },
        )


class TestRulesUncertainty:
    def test_blocks(self, golden):
        procedure = rules.Procedure(stability=True)
        limit = uncertainty.Uncertainty(limit=5, slices=("region",))
        golden.check(
            "charter_rules",
            {
                "procedure": procedure.encode(),
                "procedure_roundtrip": rules.Procedure.decode(
                    procedure.encode()
                ),
                "bad_procedure": golden.outcome(
                    rules.Procedure, ledger="magic"
                ),
                "uncertainty": limit.encode(),
                "uncertainty_roundtrip": uncertainty.Uncertainty.decode(
                    limit.encode()
                ),
                "bad_uncertainty": golden.outcome(
                    uncertainty.Uncertainty, limit=-1
                ),
            },
        )


class TestSealing:
    def test_seal(self, golden, tmp_path):
        bare = Worlds.charter()
        full = Worlds.full()
        signed = sealing.File(path=tmp_path / "signed.json").inscribe(full, KEY)
        plain = sealing.File(path=tmp_path / "plain.json").inscribe(bare)
        record = json.loads(signed.read_text(encoding="utf-8"))
        tampered = dict(record)
        tampered["charter"] = dict(record["charter"], question="Other?")
        forged = tmp_path / "tampered.json"
        forged.write_text(json.dumps(tampered), encoding="utf-8")
        looser = dataclasses.replace(bare, power=0.5)
        tighter = dataclasses.replace(bare, power=0.9)
        smaller = dataclasses.replace(
            bare, budget=budget.Alpha.create(0.01, 0.1)
        )
        golden.check(
            "charter_sealing",
            {
                "envelope_signed": sealing.File.envelope(full, KEY),
                "envelope_plain": sealing.File.envelope(bare, None),
                "inscribe": [signed, plain],
                "written": record,
                "read_signed": sealing.File(path=signed).read(
                    KEY, require_signature=True
                ),
                "read_plain": sealing.File(path=plain).read(),
                "read_unsigned_required": golden.outcome(
                    sealing.File(path=plain).read, KEY, require_signature=True
                ),
                "read_wrong_key": golden.outcome(
                    sealing.File(path=signed).read, "other"
                ),
                "read_tampered": golden.outcome(
                    sealing.File(path=forged).read, KEY
                ),
                "lift": sealing.File(path=signed).lift(record["charter"]),
                "check": [
                    golden.outcome(sealing.File(path=signed).check, record),
                    golden.outcome(sealing.File(path=signed).check, {"x": 1}),
                ],
                "tighter": [
                    sealing.Amendment.tighter(0.05, 0.01),
                    sealing.Amendment.tighter(0.01, 0.05),
                    golden.outcome(sealing.Amendment.tighter, None, 1),
                    golden.outcome(sealing.Amendment.tighter, 1, None),
                ],
                "permit_same": golden.outcome(
                    sealing.Amendment(signed=bare, amended=bare).permit
                ),
                "permit_looser": golden.outcome(
                    sealing.Amendment(signed=bare, amended=looser).permit
                ),
                "permit_tighter": golden.outcome(
                    sealing.Amendment(signed=bare, amended=tighter).permit
                ),
                "permit_budget": golden.outcome(
                    sealing.Amendment(signed=bare, amended=smaller).permit
                ),
            },
        )
