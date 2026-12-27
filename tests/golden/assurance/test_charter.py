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
from scmle.assurance.charter.contracts import specification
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
                "template": contracts.template(),
                "bare": bare.encode(),
                "bare_digest": bare.digest,
                "bare_edition": bare.edition,
                "full": full.encode(),
                "full_digest": full.digest,
                "full_edition": full.edition,
                "roundtrip": contracts.Charter.decode(full.encode()) == full,
                "parse": contracts.parse(full.encode()).digest,
                "parse_template": golden.outcome(
                    contracts.parse, contracts.template()
                ),
                "deserialize": contracts.deserialize(path),
                "deserialize_broken": golden.outcome(
                    contracts.deserialize, broken
                ),
                "peek": contracts.peek(path).digest,
                "cover": golden.outcome(full.cover),
                "lint": golden.outcome(full.lint, ["leakage.skill"]),
                "lint_unknown": golden.outcome(bare.lint, ["other"]),
                "revive": [
                    specification.revive(None, rules.Procedure.decode),
                    specification.revive(
                        rules.Procedure().encode(), rules.Procedure.decode
                    ),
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
                "bad_sizes": golden.outcome(contracts.Sizes, 0.9),
                "bad_choice": golden.outcome(
                    contracts.Choice, "c", ("a",), "b"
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
                    causal.adjusters(spec.assumptions),
                    causal.adjusters(["positivity"]),
                ],
                "vet": [
                    golden.outcome(causal.vet, "positivity"),
                    golden.outcome(causal.vet, "magic"),
                ],
                "bad": golden.outcome(Worlds.question, estimand="nonsense"),
                "parts": [
                    causal.Control.decode({"kind": "outcome", "variable": "x"}),
                    causal.Subgroup.decode(
                        {"column": "region", "values": ["n", "s"]}
                    ),
                    causal.Attestor("A", "owner", ("positivity",)).encode(),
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
                    decision.check(0.5, "x"),
                    golden.outcome(decision.check, 1.5, "x"),
                ],
                "confine": [
                    decision.confine(0.5, "x"),
                    golden.outcome(decision.confine, -1, "x"),
                ],
                "constraint": golden.outcome(
                    decision.Constraint,
                    "s",
                    "equal_opportunity",
                    0.05,
                    "group_thresholds",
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
        golden.check(
            "charter_feasibility",
            {
                "confine": [
                    feasibility.confine(0.5, "x"),
                    golden.outcome(feasibility.confine, -1.0, "x"),
                ],
                "require": [
                    feasibility.require(0.3, "x"),
                    golden.outcome(feasibility.require, 0.0, "x"),
                ],
                "countable": [
                    feasibility.countable(3),
                    golden.outcome(feasibility.countable, 0),
                ],
                "combine": feasibility.combine(0.05, 10, 0.8),
                "n_required_mean": feasibility.n_required_mean(0.2, **common),
                "detect": feasibility.detect(400, **common),
                "detectability": feasibility.detectability(
                    0.2, 400, alpha=0.05, k_max=10
                ),
                "n_required_correlation": feasibility.n_required_correlation(
                    0.1, **common
                ),
                "resolution": feasibility.resolution(400, **common),
                "n_required_two_proportions": feasibility.n_required_two_proportions(
                    0.1, 0.15, **common
                ),
                "halfwidth": [
                    feasibility.halfwidth(0.3, 200),
                    feasibility.halfwidth(0.5, 50, 0.9),
                ],
                "assess": [
                    feasibility.assess(
                        n_confirmation=400, min_effect=0.2, **common
                    ),
                    feasibility.assess(
                        n_confirmation=50, min_effect=0.2, **common
                    ),
                    feasibility.assess(
                        n_confirmation=5, min_effect=0.05, **common
                    ),
                    feasibility.assess(
                        n_confirmation=400,
                        min_effect=0.2,
                        n_minority=20,
                        max_half_width=0.05,
                        **common,
                    ),
                ],
                "roundtrip": feasibility.Feasibility.decode(
                    feasibility.assess(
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
                    ingest.nonnegative(0, "x"),
                    golden.outcome(ingest.nonnegative, -1, "x"),
                ],
                "tolerances": ingest.Tolerances(),
                "totals": golden.outcome(
                    ingest.Totals.decode, {"view": "v", "rows": 3}
                ),
                "bad_pass": golden.outcome(ingest.Pass, "zip", "magic"),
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
        signed = sealing.inscribe(tmp_path / "signed.json", full, KEY)
        plain = sealing.inscribe(tmp_path / "plain.json", bare)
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
                "envelope_signed": sealing.envelope(full, KEY),
                "envelope_plain": sealing.envelope(bare, None),
                "inscribe": [signed, plain],
                "written": record,
                "read_signed": sealing.read(
                    signed, KEY, require_signature=True
                ),
                "read_plain": sealing.read(plain),
                "read_unsigned_required": golden.outcome(
                    sealing.read, plain, KEY, require_signature=True
                ),
                "read_wrong_key": golden.outcome(sealing.read, signed, "other"),
                "read_tampered": golden.outcome(sealing.read, forged, KEY),
                "lift": sealing.lift(signed, record["charter"]),
                "check": [
                    golden.outcome(sealing.check, signed, record),
                    golden.outcome(sealing.check, signed, {"x": 1}),
                ],
                "tighter": [
                    sealing.tighter(0.05, 0.01),
                    sealing.tighter(0.01, 0.05),
                    golden.outcome(sealing.tighter, None, 1),
                    golden.outcome(sealing.tighter, 1, None),
                ],
                "permit_same": golden.outcome(sealing.permit, bare, bare),
                "permit_looser": golden.outcome(sealing.permit, bare, looser),
                "permit_tighter": golden.outcome(sealing.permit, bare, tighter),
                "permit_budget": golden.outcome(sealing.permit, bare, smaller),
            },
        )
