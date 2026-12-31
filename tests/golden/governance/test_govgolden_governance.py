"""Characterisation of the governance package.

Attestations, the deployment ledger and its grants, the envelope and
never-list guards, escalation thresholds, the keyring, the data-access
ledger, the closed loop's terms and a short loop run, the model card, the
registry, independent review and the SBOM are each called on small fixed
inputs and compared with `data/*.json`.
"""

import dataclasses
import datetime
import types

import numpy
import pandas
import pytest

from benchmarks.qualification import streams
from scmle.contracts import experiments
from scmle.contracts import signing
import scmle.contracts.reliability
from scmle.evaluation.holistic import verdict
from scmle.governance import attestation
from scmle.governance import deployment_ledger
from scmle.governance import envelope
from scmle.governance import escalation
from scmle.governance import findings
from scmle.governance import keyring
from scmle.governance import ledger
from scmle.governance import model_card
from scmle.governance import never_list
from scmle.governance import registry
from scmle.governance import review
from scmle.governance import sbom
from scmle.governance import uncertainty_feed
from scmle.governance.deployment_ledger import grants
from scmle.governance.deployment_ledger import kinds
from scmle.governance.loop import memory
from scmle.governance.loop import terms
from scmle.governance.loop import warrant
import scmle.governance.reliability
from tests.unit import test_loop

KEY = "person-key"
SYSTEM_KEY = "system-key"
TODAY = datetime.date(2026, 11, 10)
NOW = "2026-11-05T10:00:00+00:00"


class Book:
    """Deployment ledgers and the signed grants they accept."""

    def open(self, path=None):
        return deployment_ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            policy={"r": 1},
            alpha_promo="1/20",
            system_keys=[grants.Grant.thumbprint(SYSTEM_KEY)],
        )

    def reply(self, key=KEY, **changes):
        fields = {
            "escalation": "esc-1",
            "digests": {"question": "d" * 64},
            "decision": "approve",
            "statement": "reviewed",
            "evidence": "ticket-1",
            "role": "owner",
            "attestor": "A. Person",
            "date": "2026-11-01",
            "scope": "v1:s",
            "expires": "2026-12-01",
        }
        fields.update(changes)
        return grants.Attestation.create(key, **fields)

    def grant(self, key=KEY, **changes):
        fields = {
            "identifier": "e1",
            "limits": {"train_challenger": 2},
            "statement": "retrain twice",
            "role": "owner",
            "attestor": "A. Person",
            "date": "2026-11-01",
            "scope": "v1:s",
            "expires": "2026-11-30",
        }
        fields.update(changes)
        return grants.Envelope.create(key, **fields)

    def rows(self, book):
        return [{"kind": r["kind"], "body": r["body"]} for r in book.rows]


class TestAttestation:
    """The run attestation binding manifest, provenance and SBOM."""

    def test_attestation(self, golden):
        provenance = {
            "run_id": "run-1",
            "model": {"manifest_sha256": "m" * 64},
            "signature": {"present": True},
        }
        made = attestation.Attestation.assemble(provenance, {"c": [1]}, KEY)
        unsigned = attestation.Attestation.assemble(provenance, {}, None)
        record = made.encode()
        golden.check(
            "governance_attestation",
            {
                "checksum": attestation.Attestation.checksum(
                    {"b": 1, "a": [1, "é"]}
                ),
                "mandatory": [
                    golden.attempt(
                        attestation.Attestation.mandatory, provenance, p
                    )
                    for p in ["run_id", "model.manifest_sha256", "x.y"]
                ]
                + [
                    golden.attempt(
                        attestation.Attestation.mandatory, {"a": " "}, "a"
                    )
                ],
                "signed": record,
                "unsigned": unsigned.encode(),
                "preimage": made.preimage(),
                "verify": [
                    made.verify(provenance, {"c": [1]}, KEY),
                    made.verify(provenance, {"c": [1]}, "other"),
                    made.verify(provenance, {"c": [2]}, KEY),
                ],
                "roundtrip": attestation.Attestation.decode(record) == made,
                "bad": golden.attempt(
                    attestation.Attestation.assemble, {"run_id": "r"}, {}, KEY
                ),
            },
        )


class TestDeploymentLedger:
    """The hash-chained deployment ledger, its grants and its rules."""

    def test_kinds(self, golden):
        golden.check(
            "governance_ledger_kinds",
            {
                "kinds": list(kinds.KINDS),
                "replies": [r.value for r in kinds.Reply],
                "thumbprint": [
                    grants.Grant.thumbprint("k"),
                    grants.Grant.thumbprint(b"k"),
                ],
                "parse": [
                    golden.attempt(grants.Grant.parse, v, "d")
                    for v in ["2026-01-02", "02/01/2026", None]
                ],
                "mapped": [
                    golden.attempt(deployment_ledger.Ledger.mapped, {}),
                    golden.attempt(deployment_ledger.Ledger.mapped, []),
                ],
            },
        )

    def test_grants(self, golden):
        book = Book()
        reply = book.reply()
        grant = book.grant()
        golden.check(
            "governance_ledger_grants",
            {
                "reply": reply.encode(),
                "replyverify": [reply.verify(KEY), reply.verify("x")],
                "old": golden.attempt(book.reply, schema_version=1),
                "grant": grant.encode(),
                "grantverify": [grant.verify(KEY), grant.verify(SYSTEM_KEY)],
                "refusals": [
                    golden.attempt(book.reply, role=" "),
                    golden.attempt(book.reply, digests={}),
                    golden.attempt(book.reply, expires="2026-10-31"),
                    golden.attempt(book.grant, limits={}),
                    golden.attempt(book.grant, limits={"promote": 1}),
                ],
            },
        )

    def test_chain(self, golden, tmp_path):
        helper = Book()
        path = tmp_path / kinds.FILE_NAME
        book = helper.open(path)
        question = {"action": "promote"}
        digest = signing.Signer.digest(question)
        book.commit(
            kinds.ESCALATION,
            {
                "phase": kinds.PHASE_OPEN,
                "id": "esc-1",
                "question": question,
                "question_hash": digest,
                "evidence": [],
                "proposed_default": "keep",
            },
        )
        pending = [row["id"] for row in book.pending()]
        book.commit(
            kinds.ATTESTATION,
            helper.reply(digests={"question": digest}).encode(),
        )
        book.commit(kinds.ATTESTATION_USED, {"escalation_id": "esc-1"})
        book.commit(kinds.ENVELOPE, helper.grant().encode())
        use = {
            "envelope_id": "e1",
            "action": "train_challenger",
            "scope": "v1:s",
        }
        book.commit(kinds.ENVELOPE_USED, use)
        book.commit(kinds.HALT, {"phase": "enter"})
        book.commit(kinds.HALT, {"phase": "release", "recalibration": {"a": 1}})
        book.commit(
            kinds.CONTROLLER,
            {"phase": "intent", "digest": "d" * 64, "what": "batch"},
        )
        book.commit(
            kinds.CONTROLLER,
            {"phase": "applied", "digest": "d" * 64, "what": "batch"},
        )
        book.commit(
            kinds.ROLLOUT_EXPERIMENT, {"experiment_id": "x", "level": "1/20"}
        )
        book.verify()
        again = deployment_ledger.Ledger.load(path, expected_head=book.head)
        golden.check(
            "governance_ledger_chain",
            {
                "rows": book.rows,
                "head": book.head,
                "pending": pending,
                "closed": book.closed,
                "uses": book.uses,
                "halted": book.halted,
                "consumed": sorted(book.consumed),
                "reloaded": again.rows == book.rows,
                "refusals": [
                    golden.attempt(book.commit, "nonsense", {}),
                    golden.attempt(book.commit, kinds.ENVELOPE_USED, use),
                    golden.attempt(book.commit, kinds.HALT, {"phase": "pause"}),
                    golden.attempt(
                        deployment_ledger.Ledger.load, path, expected_head="x"
                    ),
                    golden.attempt(helper.open, path),
                ],
            },
        )


class TestEnvelope:
    """The guard that spends signed envelopes."""

    def test_guard(self, golden):
        helper = Book()
        keeper = envelope.Guard(
            helper.open(),
            today=lambda: TODAY,
            keys={grants.Grant.thumbprint(KEY): KEY},
        )
        refused = golden.attempt(
            keeper.authorize, envelope.Action.TRAIN_CHALLENGER, "v1:s"
        )
        keeper.grant(helper.grant(limits={"train_challenger": 1}))
        stranger = golden.attempt(
            keeper.grant, helper.grant(key="x", identifier="e2")
        )
        grant = keeper.ledger.envelopes["e1"]
        first = keeper.authorize(
            envelope.Action.TRAIN_CHALLENGER, "v1:s", {"b": 7}
        )
        spent = golden.attempt(
            keeper.authorize, envelope.Action.TRAIN_CHALLENGER, "v1:s"
        )
        reasons = [
            keeper.refusal("e1", grant, "train_challenger", "v2:s"),
            keeper.refusal("e1", grant, "promote", "v1:s"),
            keeper.invalidity(grant),
        ]
        keeper.revoke("e1", "retired")
        golden.check(
            "governance_envelope_guard",
            {
                "actions": [a.value for a in envelope.Action],
                "refused": refused,
                "stranger": stranger,
                "first": first,
                "spent": spent,
                "reasons": reasons,
                "remaining": keeper.remaining("e1"),
                "rows": helper.rows(keeper.ledger),
            },
        )


class TestNeverList:
    """The never list: questions, refusals and attested actions."""

    def test_guard(self, golden):
        helper = Book()
        book = helper.open()
        guard = never_list.Guard(
            book, today=lambda: TODAY, keys={grants.Grant.thumbprint(KEY): KEY}
        )
        action = never_list.Forbidden.CHAMPION
        detail = {"model": "churn", "version": 2}
        question = action.question(detail, "v1:s")
        first = golden.attempt(guard.require, action, detail, "v1:s")
        waiting = guard.outstanding(question)
        digest = signing.Signer.digest(question)
        reply = helper.reply(escalation=waiting, digests={"question": digest})
        accepted = guard.accepts(reply, "v1:s")
        book.commit(kinds.ATTESTATION, reply.encode())
        performed = golden.attempt(
            guard.perform, action, detail, "v1:s", lambda: "moved"
        )
        golden.check(
            "governance_neverlist_guard",
            {
                "forbidden": [f.value for f in never_list.Forbidden],
                "question": question,
                "first": first,
                "waiting": waiting,
                "accepted": accepted,
                "performed": performed,
                "rows": helper.rows(book),
            },
        )


class TestEscalation:
    """Risk-controlled escalation thresholds and routing."""

    def test_scores(self, golden):
        golden.check(
            "governance_escalation_scores",
            {
                "ambiguity": escalation.Routing.ambiguity(
                    [1, 2, 4, 0, numpy.inf, numpy.nan, 1],
                    [False, False, False, False, False, False, True],
                ),
                "mismatch": golden.attempt(
                    escalation.Routing.ambiguity, [1, 2], [True]
                ),
                "binomial": [
                    escalation.Step.binomial(0, 10, 0.5),
                    escalation.Step.binomial(3, 40, 0.05),
                    escalation.Step.binomial(0, 0, 0.5),
                ],
                "temper": dataclasses.astuple(
                    escalation.Calibration.temper(
                        [0.2, 0.9], [0, 1], [1.0, 2.0]
                    )
                ),
                "space": [
                    escalation.Calibration.space(None)[:5],
                    escalation.Calibration.space([0.5, 0.1]),
                ],
            },
        )

    def test_select(self, golden):
        data = streams.draw_calibration(2000, 0.05, seed=1)
        few = streams.draw_calibration(20, 0.05, seed=2)
        weights = numpy.full(2000, 2.0)
        chosen = escalation.Threshold.select(
            data["score"], data["loss"], 0.05, 0.1
        )
        weighted = escalation.Threshold.select(
            data["score"], data["loss"], 0.05, 0.1, weights=weights
        )
        calibration = escalation.Calibration.temper(data["score"], data["loss"])
        golden.check(
            "governance_escalation_select",
            {
                "chosen": chosen.encode(),
                "weighted": weighted.encode(),
                "saturated": escalation.Threshold.select(
                    few["score"], few["loss"], 0.05, 0.1
                ).encode(),
                "probe": calibration.probe(0.7, 10, 0.05, 0.1),
                "invalid": golden.attempt(
                    escalation.Threshold.select, [0.1, 0.9], [0, 1], 0.0, 0.1
                ),
            },
        )

    def test_sweep(self, golden):
        data = streams.draw_calibration(500, 0.05, seed=4)
        curve = escalation.Curve.sweep(data["score"], data["loss"], points=11)
        golden.check(
            "governance_escalation_sweep",
            {
                "curve": curve.encode(),
                "adjudicate": escalation.Comparison.adjudicate(
                    data["score"], data["score"], 0.6, 1.0, 5.0
                ),
                "route": escalation.Routing.route(
                    numpy.array([0.1, 0.5, 0.7, 0.9, 0.95]), 0.6, 0.4
                ),
                "halted": escalation.Routing.route(
                    numpy.array([0.1, 0.9]), 0.6, 1.0, halted=True
                ),
                "blocked": escalation.Routing.route(
                    numpy.array([0.8, 0.9]),
                    0.6,
                    1.0,
                    blocked=numpy.array([True, False]),
                ),
            },
        )


class TestKeyring:
    """Signing-key lifecycle and signature envelopes."""

    def test_keyring(self, golden, tmp_path):
        def credential(key_id="release-1", **changes):
            return keyring.Credential(
                key_id=key_id,
                owner="release-engineering",
                created="2026-10-20T00:00:00+00:00",
                **changes,
            )

        ring = keyring.Keyring((credential(), credential("release-2")))
        payload = {"release": "candidate-1"}
        seen = "2026-10-21T01:00:00+00:00"
        wrapped = ring.sign(payload, "release-1", "secret", seen)
        keys = {"release-1": "secret"}
        fresh = ring.verify(payload, wrapped, keys, seen)
        ring.retire(
            "release-1",
            "2026-10-22T00:00:00+00:00",
            "rotation",
            replacement_key_id="release-2",
        )
        later = "2026-10-23T00:00:00+00:00"
        retired = [
            ring.verify(payload, wrapped, keys, later),
            ring.verify(payload, wrapped, keys, later, historical=True),
            golden.attempt(ring.sign, payload, "release-1", "secret", later),
        ]
        ring.revoke("release-1", later, "compromise")
        revoked = ring.verify(payload, wrapped, keys, later, historical=True)
        path = tmp_path / "keys.json"
        ring.write(path)
        golden.check(
            "governance_keyring",
            {
                "states": [s.value for s in keyring.State],
                "wrapped": wrapped.encode(),
                "fresh": fresh,
                "retired": retired,
                "revoked": revoked,
                "dict": ring.encode(),
                "json": ring.canonize(),
                "file": path.read_text(),
                "reread": keyring.Keyring.read(path).encode() == ring.encode(),
                "require": [
                    golden.attempt(keyring.Credential.require, v, "f")
                    for v in ["a", " ", 3]
                ],
                "parse": [
                    golden.attempt(keyring.Credential.parse, v, "t")
                    for v in ["2026-10-21T00:00:00Z", seen, "2026-10-21"]
                ],
                "naive": golden.attempt(
                    keyring.Credential,
                    key_id="k",
                    owner="o",
                    created="2026-10-20",
                ),
            },
        )


class TestLedger:
    """The data-access ledger of a run."""

    def manifest(self, folds=(((0, 1), (2,)), ((1, 2), (0,))), test=(13,)):
        return types.SimpleNamespace(
            folds=[(list(a), list(b)) for a, b in folds],
            training=[10, 11, 12],
            test=list(test),
            fingerprint="fp",
            strategy="random",
        )

    def test_compose(self, golden):
        split = types.SimpleNamespace(manifest=self.manifest())
        seen = [
            {
                "fit": ledger.Access.distill(list(a)),
                "evaluate": ledger.Access.distill(list(b)),
            }
            for a, b in split.manifest.folds
        ]
        good = types.SimpleNamespace(
            access=seen, status=experiments.Termination.OK
        )
        broken = types.SimpleNamespace(
            manifest=self.manifest(folds=(((0, 5), (1,)),), test=(12,))
        )
        golden.check(
            "governance_ledger_compose",
            {
                "distill": [
                    ledger.Access.distill([3, 1, 2]),
                    ledger.Access.distill([]),
                ],
                "access": ledger.Access(split=split, trials=[good]).observe(),
                "itemize": ledger.Access(
                    split=split, trials=[good] * 5, opens=1, threshold=True
                ).itemize(),
                "clean": ledger.Access(
                    split=split, trials=[good], opens=1, threshold=False
                ).compose(),
                "broken": ledger.Access(
                    split=broken, trials=[], opens=2, threshold=True
                ).compose(),
            },
        )


class TestTerms:
    """The loop's preregistration and its records."""

    def test_terms(self, golden):
        policy = terms.Preregistration(reference=0.1, scope="v1:s", tau=0.5)
        record = policy.encode()
        golden.check(
            "governance_loop_terms",
            {
                "policy": record,
                "alpha": policy.alpha,
                "scale": policy.scale,
                "roundtrip": terms.Preregistration.decode(record) == policy,
                "admit": terms.Preregistration.admit(record),
                "jsonify": memory.Memory.jsonify(
                    {"a": numpy.float64(0.5), "b": (1, 2), "c": numpy.arange(3)}
                ),
                "invalid": [
                    golden.attempt(terms.Preregistration, reference=2.0),
                    golden.attempt(
                        terms.Preregistration, reference=0.1, tolerance=-1
                    ),
                ],
            },
        )


@pytest.mark.usefixtures("certified")
class TestLoop:
    """A short closed-loop run on a simulated stream."""

    def test_stable(self, golden, tmp_path):
        loop = test_loop.Loop.open_loop(tmp_path)
        result = test_loop.Loop.feed(
            loop,
            streams.simulate(
                test_loop.Loop.spec(batches=12, seed=3, base=0.10)
            ),
        )
        golden.check(
            "governance_loop_stable",
            {
                "status": result.status,
                "events": result.events,
                "rows": Book().rows(loop.ledger),
                "tau": loop.tau,
                "halted": loop.halted,
                "amend": terms.Preregistration.amended(loop.ledger),
            },
        )


class TestModelCard:
    """Limitations stated on a model card."""

    def test_caveat(self, golden):
        empty = findings.Findings.empty()
        ruling = findings.Judgement(
            gate="fairness",
            status=verdict.Status.FAIL,
            measured=verdict.Status.FAIL,
            blocking=True,
        )
        golden.check(
            "governance_modelcard_caveat",
            {
                "missing": model_card.Card.caveat(empty),
                "blocked": model_card.Card.caveat(
                    dataclasses.replace(empty, blocked=True, rulings=(ruling,))
                ),
                "clear": model_card.Card.caveat(
                    dataclasses.replace(empty, blocked=False)
                ),
            },
        )


class TestRegistry:
    """Versioned storage, aliases and signed approvals."""

    def sanction(self, version=1, **changes):
        values = {
            "model": "churn",
            "version": version,
            "content": "9" * 64,
            "reviewer": "reviewer-1",
            "decision": registry.Verdict.APPROVED,
            "reason": "evidence reviewed",
            "evidence": ("ticket-17",),
            "approved": NOW,
        }
        values.update(changes)
        return registry.Sanction(**values)

    def test_store(self, golden, tmp_path):
        folder = tmp_path / "bundle"
        folder.mkdir()
        (folder / "model_manifest.json").write_text('{"files": 1}')
        content = registry.Store.identify(folder)
        store = registry.Registry(tmp_path / "registry")
        first = store.enroll(
            "churn", folder, content, True, {"auc": 0.8}, {}, "r1"
        )
        same = store.enroll("churn", folder, content, True, {}, {}, "r1")
        (folder / "model_manifest.json").write_text('{"files": 2}')
        second = store.enroll(
            "churn", folder, registry.Store.identify(folder), True, {}, {}, "r2"
        )
        approval = self.sanction(content=content).sign(KEY)
        unapproved = golden.attempt(store.promote, "churn", 1)
        store.promote("churn", 1, approval=approval, signing_key=KEY)
        store.promote("churn", 2, alias="shadow")
        golden.check(
            "governance_registry_store",
            {
                "content": content,
                "first": first,
                "same": same == first,
                "second": second,
                "versions": store.versions("churn"),
                "aliases": store.aliases("churn"),
                "resolve": [
                    store.resolve("churn"),
                    store.resolve("churn", "2"),
                    golden.attempt(store.resolve, "churn", "nope"),
                    golden.attempt(store.resolve, "churn", 9),
                ],
                "unknown": golden.attempt(store.versions, "other"),
                "unapproved": unapproved,
                "index": store.read(),
            },
            masks=("registered_at", "timestamp", "at"),
        )

    def test_sanction(self, golden):
        signed = self.sanction().sign(KEY)
        golden.check(
            "governance_registry_sanction",
            {
                "verdicts": [v.value for v in registry.Verdict],
                "dict": signed.encode(),
                "preimage": signed.preimage(),
                "verify": [signed.verify(KEY), signed.verify("x")],
                "load": registry.Sanction.decode(signed.encode()) == signed,
                "rejected": golden.attempt(
                    self.sanction, decision=registry.Verdict.REJECTED
                ),
                "noevidence": golden.attempt(self.sanction, evidence=()),
                "validate": [
                    golden.attempt(signed.validate, "churn", 1, "9" * 64, KEY),
                    golden.attempt(signed.validate, "churn", 2, "9" * 64, KEY),
                    golden.attempt(signed.validate, "churn", 1, "8" * 64, KEY),
                    golden.attempt(signed.validate, "churn", 1, "9" * 64, "x"),
                    golden.attempt(
                        self.sanction(
                            decision=registry.Verdict.REJECTED
                        ).validate,
                        "churn",
                        1,
                        "9" * 64,
                        None,
                    ),
                ],
            },
        )


class TestReview:
    """Independent release review evidence."""

    def claim(self, kind, criterion, passed=True):
        return review.Recomputation(
            criterion=criterion,
            kind=kind,
            passed=passed,
            observed="0.91",
            reference=">=0.90",
            uri=f"evidence/{criterion}.json",
            notes="Recomputed from the clean checkout.",
        )

    def signoff(self, **changes):
        values = {
            "release": "beta-2026-10-20",
            "commit": "abc1234",
            "digests": {
                "clone": "sha256:clone",
                "environment": "sha256:environment",
                "artifacts": {"wheel": "sha256:wheel"},
            },
            "reviewer": "reviewer@example.com",
            "implementers": ("engineer@example.com",),
            "commands": ("uv run pytest -q",),
            "claims": (
                self.claim(review.Kind.METRIC, "metric.roc_auc"),
                self.claim(review.Kind.SECURITY, "security.provenance"),
            ),
            "observed": "2026-10-20T12:00:00+00:00",
            "decision": review.Verdict.APPROVED,
        }
        values.update(changes)
        return review.Signoff(**values)

    def test_signoff(self, golden, tmp_path):
        signed = self.signoff().sign("release-key")
        path = tmp_path / "review.json"
        signed.write(path)
        kinds = (review.Kind.METRIC,)
        golden.check(
            "governance_review_signoff",
            {
                "verdicts": [v.value for v in review.Verdict],
                "kinds": [k.value for k in review.Kind],
                "dict": signed.encode(),
                "canonize": signed.canonize(),
                "file": path.read_text(),
                "verify": [signed.verify("release-key"), signed.verify("x")],
                "accepted": [
                    signed.accepted("abc1234", kinds, "release-key"),
                    signed.accepted("other", kinds, "release-key"),
                    signed.accepted(
                        "abc1234", (review.Kind.FAIRNESS,), "release-key"
                    ),
                ],
                "conflicted": golden.attempt(
                    self.signoff, implementers=("reviewer@example.com",)
                ),
                "failed": golden.attempt(
                    self.signoff,
                    claims=(self.claim(review.Kind.METRIC, "m", passed=False),),
                ),
                "require": [
                    golden.attempt(review.Recomputation.require, v, "f")
                    for v in ["a", "", 1]
                ],
                "separation": [
                    golden.attempt(review.Signoff.separation, "a", ("b",)),
                    golden.attempt(review.Signoff.separation, "a", ("A",)),
                ],
                "vet": golden.attempt(review.Recomputation.vet, ()),
                "enforce": [
                    golden.attempt(review.Signoff.enforce, {}),
                    golden.attempt(review.Signoff.enforce, {"clone": "x"}),
                ],
            },
        )


class TestSbom:
    """The CycloneDX software bill of materials."""

    def test_sbom(self, golden):
        distributions = {"numpy": "2.0.0", "Scikit_Learn": "1.5.0"}
        inventory = sbom.Sbom(
            distributions=distributions, software="1.2.3", observed=NOW
        )
        golden.check(
            "governance_sbom",
            {
                "component": sbom.Sbom.componentize("Scikit_Learn", "1.5.0"),
                "build": inventory.build("run-1"),
                "catalogue": inventory.catalogue(
                    model="churn",
                    version="3",
                    digest="sha256:" + "b" * 64,
                    image="python@sha256:" + "a" * 64,
                ),
            },
            masks=("serialNumber",),
        )


class TestCard:
    """A model card built field by field and its stored layout."""

    def test_card(self, golden):
        stated = dataclasses.replace(findings.Findings.empty(), blocked=False)
        card = model_card.Card(
            model="churn",
            version="3",
            fingerprint="sha256:" + "f" * 64,
            task="binary",
            metric="roc_auc",
            dataset="ds-1",
            snapshot="snap-1",
            use="scoring",
            excluded=("credit decisions",),
            limitations=model_card.Card.caveat(stated),
            features=("age", "plan"),
            artifacts=("model_card.json",),
            support="supported",
            evidence=stated,
            provenance=model_card.Lineage(
                run="run-1",
                software="1.2.3",
                configuration="sha256:" + "c" * 64,
                dataset="ds-1",
                snapshot="snap-1",
                data="sha256:" + "d" * 64,
                source=None,
                python="3.14.0",
                platform="linux",
                signed=False,
            ),
            reporting=model_card.Reporting.answer({}, {}),
            generated=NOW,
        )
        golden.check(
            "governance_modelcard_card",
            {
                "dict": card.encode(),
                "empty": golden.attempt(dataclasses.replace, card, model=""),
            },
        )


@pytest.mark.usefixtures("certified")
class TestWarrant:
    """Whether the L1 alarm may retrain, from the loop's certificate."""

    def test_warrant(self, golden, tmp_path):
        policy = terms.Preregistration(
            reference=0.1, tolerance=0.05, scope="v1:s", retrain=True
        )
        other = terms.Preregistration(
            reference=0.2, tolerance=0.05, scope="v1:s", retrain=True
        )
        golden.check(
            "governance_loop_warrant",
            {
                "fingerprint": len(warrant.Retraining.fingerprint()),
                "certified": warrant.Retraining(policy=policy).refusal(),
                "mismatched": warrant.Retraining(policy=other).refusal(),
                "absent": warrant.Retraining(
                    policy=policy, directory=tmp_path
                ).refusal(),
                "examine": golden.attempt(
                    warrant.Retraining(
                        policy=policy, directory=tmp_path
                    ).examine
                ),
            },
        )


class StubBundle:
    """A served bundle whose prediction sets hold one label, or two."""

    novelty = None

    def sets(self, features, coverage):
        return [["a", "b"] if w else ["a"] for w in features["wide"]]


@pytest.mark.usefixtures("certified")
class TestFeed:
    """Coverage violations of a served bundle reach the loop."""

    def test_feed(self, golden, tmp_path):
        loop = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(coverage=0.9, retrain=False)
        )
        feed = uncertainty_feed.Feed(loop, StubBundle(), 0.9)
        rng = numpy.random.default_rng(0)
        counts = []
        for index in range(6):
            ids = [f"b{index}-{i}" for i in range(20)]
            frame = pandas.DataFrame({"wide": rng.random(20) < 0.3})
            feed.observe(frame, numpy.zeros(20), ["approve"] * 20, ids)
            label = "a" if index % 2 else "z"
            counts.append(
                feed.mature(dict.fromkeys(ids, label), dict.fromkeys(ids, 0.0))
            )
            loop.step()
        golden.check(
            "governance_uncertainty_feed",
            {
                "violations": counts,
                "rows": Book().rows(loop.ledger),
                "unserved": golden.attempt(feed.mature, {"x": "a"}, {"x": 0.0}),
                "nominal": golden.attempt(
                    uncertainty_feed.Feed, loop, StubBundle(), 1.5
                ),
            },
        )


class TestReliability:
    """Durable fault-injection evidence."""

    def test_harness(self, golden, tmp_path):
        runner = scmle.governance.reliability.Harness(
            scmle.contracts.reliability.Registry.prerelease(),
            tmp_path,
            execution="fault-run-001",
            reviewer="reliability-reviewer",
            recorded="2026-10-20T10:00:00+00:00",
        )
        scenario = scmle.contracts.reliability.Contingency.PARTIAL_WRITE
        requirements = runner.registry.plans[scenario].requirements

        def emit(current):
            return tuple(
                scmle.governance.reliability.Emission(
                    kind=kind,
                    content=f"observed:{kind}".encode(),
                    outcome=scmle.contracts.reliability.Outcome.SAFE_OUTCOME_OBSERVED,
                    observation="safe outcome observed",
                )
                for kind in requirements
            )

        plan = runner.run(scenario, emit)
        partial = runner.run(
            scmle.contracts.reliability.Contingency.PARTIAL_WRITE,
            lambda current: emit(current)[:1],
        )
        golden.check(
            "governance_reliability",
            {
                "plan": plan,
                "partial": partial,
                "files": sorted(p.name for p in tmp_path.iterdir()),
            },
        )
