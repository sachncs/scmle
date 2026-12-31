"""A loop, a stream of cases and a release world for continuous-evaluation."""

import datetime
import types

import numpy
import pandas

from scmle.deploy import release_state
from scmle.governance import deployment_ledger
import scmle.governance.loop.cycle
import scmle.governance.loop.terms
from scmle.operations import continuous
from scmle.operations import signals
from tests import support_release
from tests import support_runtime

HUMAN_KEY = "human-key"
SYSTEM_KEY = "system-key"
TODAY = datetime.date(2026, 11, 4)
CHARTER = types.SimpleNamespace(charter_hash="b" * 64)
SCOPE = "model-v1:stream-a"
MODEL = "churn"


class SupportContinuous:
    """The support continuous helpers."""

    @staticmethod
    def make_loop(tmp_path, **changes):
        values = {
            "reference": 0.10,
            "tolerance": 0.10,
            "scope": SCOPE,
            "tau": 0.5,
            "matured": 5,
            "target": 0.6,
            "maturity": 0,
            "retrain": False,
            "budget": 100,
            "timeout": 10_000,
            "promotion": {"alpha": "1/20", "delta": 0.0},
        }
        values.update(changes)
        return scmle.governance.loop.cycle.Loop.open(
            tmp_path / "deploy",
            CHARTER,
            scmle.governance.loop.terms.Preregistration(**values),
            verification_keys={
                deployment_ledger.Grant.thumbprint(HUMAN_KEY): HUMAN_KEY
            },
            system_keys=[SYSTEM_KEY],
            today=lambda: TODAY,
        )

    @staticmethod
    def reply_to(escalation, decision="approve"):
        return deployment_ledger.Attestation.create(
            HUMAN_KEY,
            escalation=escalation.id,
            digests={"question": escalation.digest},
            decision=decision,
            statement="reviewed the evidence",
            evidence="ticket-9",
            role="owner",
            attestor="P. Owner",
            date="2026-11-01",
            scope=SCOPE,
            expires="2026-12-01",
        )

    @staticmethod
    def loss_signals(value, samples=200):
        return [
            signals.Signal(
                name="windowed_loss",
                category=signals.Category.MODEL_PERFORMANCE,
                status=signals.Status.BREACHED
                if value > 0.2
                else signals.Status.OK,
                value=value,
                threshold=0.2,
                direction="max",
                samples=samples,
            )
        ]

    @staticmethod
    def kinds(loop, kind):
        return [r for r in loop.ledger.rows if r["kind"] == kind]

    @staticmethod
    def evaluation(tmp_path, loop, **kwargs):
        policy = kwargs.pop("policy", continuous.Policy())
        return continuous.Evaluation(
            loop, tmp_path / "ops", policy, clock=lambda: 1000.0, **kwargs
        )

    # ---- the controlled degradation ----------------------------------------

    @staticmethod
    def degraded(tmp_path, **kwargs):
        loop = SupportContinuous.make_loop(tmp_path)
        called = []

        def retrain():
            called.append(1)
            return "challenger-1"

        ev = SupportContinuous.evaluation(
            tmp_path, loop, retrain=retrain, **kwargs
        )
        stream = Stream(loop, ev, seed=3)
        stream.run(15, 0.05)
        assert not SupportContinuous.kinds(loop, deployment_ledger.ALARM)
        stream.run(25, 0.40)
        return loop, ev, stream, called

    @staticmethod
    def winning_challenger(tmp_path):
        loop, ev, stream, ignored = SupportContinuous.degraded(tmp_path)
        decision = ev.review(SupportContinuous.loss_signals(0.4))
        target = next(e for e in loop.survey() if e.id == decision.escalation)
        loop.reply(target.id, SupportContinuous.reply_to(target))
        ev.execute(target.id)
        stream.run(60, 0.40, challengers={"challenger-1": 0.05})
        return loop, ev

    @staticmethod
    def release_world(tmp_path):
        store = support_runtime.SupportRuntime.make_registry(
            tmp_path / "registry"
        )
        release = release_state.Registry(store, None, support_runtime.NO_WAIT)
        release.approve(
            MODEL,
            1,
            support_runtime.SupportRuntime.sanction(1),
            support_release.KEY,
        )
        release.approve(
            MODEL,
            2,
            support_runtime.SupportRuntime.sanction(2),
            support_release.KEY,
        )
        plane = support_runtime.MemoryPlane()
        return release, plane, store

    @staticmethod
    def candidate_for(store, version=2, **changes):
        values = {
            "model": store.resolve(MODEL, version),
            "approval": support_runtime.SupportRuntime.sanction(version),
        }
        values.update(changes)
        return support_release.SupportRelease.candidate("staging", **values)


class Stream:
    """Batches of cases whose predictions are wrong with a given rate."""

    def __init__(self, loop, evaluation, seed=0, size=100):
        self.loop = loop
        self.evaluation = evaluation
        self.rng = numpy.random.default_rng(seed)
        self.size = size
        self.index = 0

    def batch(self, champion_error, challengers=None):
        challengers = challengers or {}
        ids = [f"b{self.index}-{i}" for i in range(self.size)]
        truth = self.rng.integers(0, 2, self.size)

        def predict(error):
            wrong = self.rng.random(self.size) < error
            return numpy.where(wrong, 1 - truth, truth)

        frame = pandas.DataFrame({"case_id": ids})
        self.loop.observe(
            frame, numpy.zeros(self.size), ["approve"] * self.size
        )
        made = dict(zip(ids, predict(champion_error), strict=True))
        theirs = {
            name: dict(zip(ids, predict(error), strict=True))
            for name, error in challengers.items()
        }
        self.evaluation.absorb(
            made, dict(zip(ids, truth, strict=True)), theirs or None
        )
        self.index += 1
        return self.evaluation.advance()

    def run(self, count, champion_error, challengers=None):
        for ignored in range(count):
            self.batch(champion_error, challengers)
