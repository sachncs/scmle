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
from tests.golden.assurance.worlds import Worlds

KEY = "golden-key"


class TestContracts:
    def test_records(self, golden, tmp_path):
        bare = Worlds.charter()
        full = Worlds.full()
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(full.to_dict()), encoding="utf-8")
        broken = tmp_path / "broken.json"
        broken.write_text("{", encoding="utf-8")
        golden.check(
            "charter_contracts",
            {
                "template": contracts.template(),
                "bare": bare.to_dict(),
                "bare_digest": bare.digest,
                "bare_edition": bare.edition,
                "bare_anchor": bare.anchor(),
                "full": full.to_dict(),
                "full_digest": full.digest,
                "full_edition": full.edition,
                "full_anchor": full.anchor(),
                "roundtrip": contracts.Charter.from_dict(full.to_dict())
                == full,
                "parse": contracts.parse(full.to_dict()).digest,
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
                    specification.revive(None, rules.Procedure.from_dict),
                    specification.revive(
                        rules.Procedure().to_dict(), rules.Procedure.from_dict
                    ),
                ],
                "texts": [
                    contracts.texts(["a", " b "], "n"),
                    golden.outcome(contracts.texts, ["", 3], "n"),
                ],
                "positive": [
                    contracts.positive(2, "n"),
                    golden.outcome(contracts.positive, 0, "n"),
                    golden.outcome(contracts.positive, True, "n"),
                ],
                "parts": [
                    contracts.Event.from_dict({"event": "e", "strategy": "s"}),
                    contracts.Trigger.from_dict(bare.triggers[0].to_dict()),
                    golden.outcome(
                        contracts.Sizes.from_dict, {"confirmation": 0.3}
                    ),
                    contracts.Choice.from_dict(bare.multiverse[0].to_dict()),
                    contracts.Estimand.from_dict(full.estimand.to_dict()),
                ],
                "bad_sizes": golden.outcome(contracts.Sizes, 0.9),
                "bad_choice": golden.outcome(
                    contracts.Choice, "c", ("a",), "b"
                ),
                "constants": [
                    contracts.ESTIMAND_KINDS,
                    contracts.FORMAT_VERSION,
                    contracts.OLDEST_READABLE_FORMAT,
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
                "question": spec.to_dict(),
                "roundtrip": causal.Question.from_dict(spec.to_dict()) == spec,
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
                    causal.Control.from_dict(
                        {"kind": "outcome", "variable": "x"}
                    ),
                    causal.Subgroup.from_dict(
                        {"column": "region", "values": ["n", "s"]}
                    ),
                    causal.Attestor("A", "owner", ("positivity",)).to_dict(),
                    causal.Confounding().to_dict(),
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
                "layer": layer.to_dict(),
                "roundtrip": decision.Layer.from_dict(layer.to_dict()) == layer,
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
                "guardrail": decision.Guardrail.from_dict(
                    layer.rollout.guardrails[0].to_dict()
                ),
                "gates": decision.Gates().to_dict(),
                "policy": golden.outcome(
                    decision.Policy.from_dict, {"unit": "EUR"}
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
                "roundtrip": feasibility.Feasibility.from_dict(
                    feasibility.assess(
                        n_confirmation=400, min_effect=0.2, **common
                    ).to_dict()
                ),
            },
        )


class TestIngest:
    def test_blocks(self, golden):
        block = Worlds.ingestion()
        layout = block.to_dict()
        golden.check(
            "charter_ingest",
            {
                "ingestion": layout,
                "roundtrip": ingest.Ingestion.from_dict(layout) == block,
                "nonnegative": [
                    ingest.nonnegative(0, "x"),
                    golden.outcome(ingest.nonnegative, -1, "x"),
                ],
                "fold": ingest.fold(dict(layout)),
                "unfold": ingest.unfold(dict(layout)),
                "tolerances": ingest.Tolerances(),
                "totals": golden.outcome(
                    ingest.Totals.from_dict, {"view": "v", "rows": 3}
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
                "procedure": procedure.to_dict(),
                "procedure_roundtrip": rules.Procedure.from_dict(
                    procedure.to_dict()
                ),
                "bad_procedure": golden.outcome(
                    rules.Procedure, ledger="magic"
                ),
                "uncertainty": limit.to_dict(),
                "uncertainty_roundtrip": uncertainty.Uncertainty.from_dict(
                    limit.to_dict()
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
