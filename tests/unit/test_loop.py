import datetime
import json
import math
import os
import types

import numpy
import pandas
import pytest

from benchmarks.qualification import streams
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.governance import deployment_ledger
from scmle.governance import never_list
import scmle.governance.loop.cycle
import scmle.governance.loop.terms

pytestmark = pytest.mark.usefixtures("certified")

HUMAN_KEY = "human-key"
SYSTEM_KEY = "system-key"
TODAY = datetime.date(2026, 11, 4)
CHARTER = types.SimpleNamespace(charter_hash="a" * 64)
SCOPE = "model-v1:stream-a"


class Loop:
    """Fixtures and helpers the loop tests share."""

    @staticmethod
    def spec(**changes):
        return streams.StreamSpec(**{"window": 0, **changes})

    @staticmethod
    def make_policy(**changes):
        values = {
            "reference": 0.10,
            "tolerance": 0.05,
            "scope": SCOPE,
            "tau": 0.5,
            "matured": 5,
            "target": 0.6,
            "retrain": True,
            "maturity": 0,
        }
        values.update(changes)
        return scmle.governance.loop.terms.Preregistration(**values)

    @staticmethod
    def open_loop(tmp_path, policy=None, hooks=None, **kwargs):
        return scmle.governance.loop.cycle.Loop.open(
            tmp_path / "deploy",
            CHARTER,
            policy or Loop.make_policy(),
            hooks=hooks,
            verification_keys={
                deployment_ledger.Grant.thumbprint(HUMAN_KEY): HUMAN_KEY
            },
            system_keys=[SYSTEM_KEY],
            today=lambda: TODAY,
            **kwargs,
        )

    @staticmethod
    def batch_frame(stream, index, **extra):
        size = stream.loss.shape[1]
        frame = pandas.DataFrame(
            {
                "case_id": [f"b{index}-{i}" for i in range(size)],
                "propensity": stream.pi[index],
                "audit": stream.audit[index],
            }
        )
        for name, value in extra.items():
            frame[name] = value
        return frame

    @staticmethod
    def feed(loop, stream, first=0, last=None, challengers=None, **extra):
        """Observes, matures arrived labels and steps for each batch."""
        last = stream.spec.batches if last is None else last
        result = None
        for index in range(first, last):
            frame = Loop.batch_frame(stream, index, **extra)
            size = len(frame)
            loop.observe(frame, numpy.zeros(size), ["approve"] * size)
            arrived = {}
            losses = {}
            for batch in range(index + 1):
                hit = (stream.arrival[batch] == index) & stream.selected[batch]
                for position in numpy.flatnonzero(hit):
                    losses[f"b{batch}-{position}"] = stream.loss[
                        batch, position
                    ]
            arrived = losses
            paired = {}
            if challengers:
                for name, matrix in challengers.items():
                    paired[name] = {
                        key: matrix[
                            int(key[1:].split("-")[0]), int(key.split("-")[1])
                        ]
                        for key in arrived
                    }
            loop.mature(arrived, challengers=paired or None)
            result = loop.step()
        return result

    @staticmethod
    def rows(loop, kind):
        return [r for r in loop.ledger.rows if r["kind"] == kind]

    @staticmethod
    def reply_to(pending, key=HUMAN_KEY, **changes):
        fields = {
            "escalation": pending.id,
            "digests": {"question": pending.digest},
            "decision": "approve",
            "statement": "reviewed",
            "evidence": "ticket-1",
            "role": "owner",
            "attestor": "P. Owner",
            "date": "2026-11-01",
            "scope": SCOPE,
            "expires": "2026-12-01",
        }
        fields.update(changes)
        return deployment_ledger.Attestation.create(key, **fields)

    # ---------------------------------------------------------------- L2, L3

    @staticmethod
    def paired(advantages, seed=1):
        sequence = streams.challenger_sequence(advantages, 120, 100, 0.2, seed)
        stream = streams.simulate(Loop.spec(batches=120, size=100, seed=seed))
        object.__setattr__(stream, "loss", sequence.champion)
        return stream, sequence


NEVER_CASES = {
    "move_champion": lambda loop, calls: loop.move(
        types.SimpleNamespace(promote=lambda *a, **k: calls.append("promote")),
        "m",
        2,
        None,
    ),
    "rollback": lambda loop, calls: loop.revert(
        lambda: calls.append("rb"), {"to": 1}
    ),
    "reopen_sealed": lambda loop, calls: loop.reopen(
        lambda: calls.append("c"), {"set": "C"}
    ),
    "change_charter": lambda loop, calls: loop.amend(fallback="approve"),
    "rewrite_ledger": lambda loop, calls: loop.rewrite(
        lambda: calls.append("x"), {"op": "rm"}
    ),
    "relax_threshold": lambda loop, calls: loop.amend(target=0.9),
    "act_on_unverified": lambda loop, calls: loop.act(
        "retrain", lambda: calls.append("r")
    ),
    "silence_alert": lambda loop, calls: loop.silence(
        "slo", lambda: calls.append("s")
    ),
    "change_label_policy": lambda loop, calls: loop.relabel(
        {"epsilon": 0.0}, lambda: calls.append("l")
    ),
    "delete_or_send": lambda loop, calls: loop.expel(
        "bundle", lambda: calls.append("d")
    ),
}


class TestLoop:
    """The loop tests."""

    # ---------------------------------------------------------------- opening

    def test_open_creates_the_ledger_and_reopens_the_same_loop(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        assert (tmp_path / "deploy" / deployment_ledger.FILE_NAME).exists()
        again = Loop.open_loop(tmp_path)
        assert again.ledger.head == loop.ledger.head

    def test_a_different_charter_or_policy_is_refused(self, tmp_path):
        Loop.open_loop(tmp_path)
        other = types.SimpleNamespace(charter_hash="b" * 64)
        with pytest.raises(deployment_ledger.MisuseError, match="charter"):
            scmle.governance.loop.cycle.Loop.open(
                tmp_path / "deploy", other, Loop.make_policy()
            )
        with pytest.raises(deployment_ledger.MisuseError, match="policy"):
            Loop.open_loop(tmp_path, Loop.make_policy(target=0.04))

    def test_policy_validation(self):
        with pytest.raises(ValueError):
            Loop.make_policy(target=1.5)
        with pytest.raises(ValueError):
            Loop.make_policy(reference=0.99, tolerance=0.5)
        with pytest.raises(ValueError, match="fallback"):
            Loop.make_policy(fallback=" ")

    def test_state_that_does_not_match_the_ledger_starts_halted(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(Loop.spec(batches=3, seed=1))
        Loop.feed(loop, stream, 0, 2)
        state = tmp_path / "deploy" / scmle.governance.loop.terms.STATE_FILE
        saved = state.read_text()
        Loop.feed(loop, stream, 2, 3)
        state.write_text(saved)
        again = Loop.open_loop(tmp_path)
        assert again.halted
        assert again.reason == scmle.governance.loop.terms.HALT_STATE
        routed = again.observe(
            Loop.batch_frame(stream, 0), numpy.zeros(50), ["approve"] * 50
        )
        assert routed.routing.coverage == 0.0

    def test_state_at_another_version_is_refused(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(Loop.spec(batches=1, seed=1))
        Loop.feed(loop, stream, 0, 1)
        state = tmp_path / "deploy" / scmle.governance.loop.terms.STATE_FILE
        record = json.loads(state.read_text())
        record["version"] = scmle.governance.loop.terms.STATE_VERSION + 1
        state.write_text(json.dumps(record))
        with pytest.raises(errors.ArtifactError, match="version"):
            Loop.open_loop(tmp_path)

    # ---------------------------------------------------------------- routing

    def test_cases_are_routed_by_score_and_capacity(self, tmp_path):
        loop = Loop.open_loop(tmp_path, Loop.make_policy(escalation=0.2))
        stream = streams.simulate(Loop.spec(batches=1, seed=2))
        sizes = numpy.where(numpy.arange(50) < 20, 3, 1)
        outcome = loop.observe(
            Loop.batch_frame(stream, 0, set_size=sizes),
            numpy.zeros(50),
            ["approve"] * 50,
        )
        status = outcome.routing.status.tolist()
        assert status.count("answered") == 30
        assert status.count("escalated") == 10
        assert status.count("safe_default") == 10
        assert outcome.actions.count("defer") == 10
        assert outcome.actions.count("escalate") == 10
        summary = Loop.rows(loop, deployment_ledger.OBSERVE_SUMMARY)[-1]["body"]
        assert (summary["answered"], summary["safe_default"]) == (30, 10)

    def test_everything_escalates_until_the_first_calibration(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path, Loop.make_policy(tau=None, escalation=1.0)
        )
        stream = streams.simulate(Loop.spec(batches=1, seed=2))
        outcome = loop.observe(
            Loop.batch_frame(stream, 0), numpy.zeros(50), ["a"] * 50
        )
        assert outcome.routing.coverage == 0.0
        data = streams.draw_calibration(3000, 0.05, seed=1)
        result = loop.calibrate(data["score"], data["loss"])
        assert not result.saturated
        assert (
            tmp_path / "deploy" / scmle.governance.loop.terms.RISK_COVERAGE_FILE
        ).exists()
        assert loop.tau == result.tau

    def test_observe_validates_alignment(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(Loop.spec(batches=1, seed=2))
        with pytest.raises(ValueError, match="align"):
            loop.observe(
                Loop.batch_frame(stream, 0), numpy.zeros(3), ["a"] * 50
            )

    def test_out_of_support_high_impact_cases_are_not_answered(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path, Loop.make_policy(critical=("deny",), escalation=1.0)
        )
        stream = streams.simulate(Loop.spec(batches=1, seed=2))
        novel = numpy.arange(50) < 5
        decisions = ["deny"] * 25 + ["approve"] * 25
        outcome = loop.observe(
            Loop.batch_frame(stream, 0, novel=novel), numpy.zeros(50), decisions
        )
        assert outcome.routing.status[:5].tolist() == ["escalated"] * 5
        assert outcome.routing.status[5:].tolist() == ["answered"] * 45
        assert outcome.actions[:5] == ("escalate",) * 5
        assert (
            Loop.rows(loop, deployment_ledger.OBSERVE_SUMMARY)[-1]["body"][
                "blocked_high_impact"
            ]
            == 5
        )

    # ---------------------------------------------------------------- L1

    def test_a_stable_stream_raises_no_alarm_and_no_retrain(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(Loop.spec(batches=60, seed=3, base=0.10))
        result = Loop.feed(loop, stream)
        assert result.status != scmle.governance.loop.terms.HALTED
        assert loop.mechanism.value == "complete"
        assert not Loop.rows(loop, deployment_ledger.ALARM) and not Loop.rows(
            loop, deployment_ledger.RETRAIN
        )

    def test_an_abrupt_rise_alarms_retrains_and_registers_the_challenger(
        self, tmp_path
    ):
        calls = []

        def retrain():
            calls.append(1)
            return "challenger-1"

        loop = Loop.open_loop(
            tmp_path, hooks=scmle.governance.loop.terms.Hooks(retrain=retrain)
        )
        stream = streams.simulate(
            Loop.spec(kind="abrupt", batches=80, change=30, delta=0.25, seed=4)
        )
        Loop.feed(loop, stream)
        alarms = [
            r
            for r in Loop.rows(loop, deployment_ledger.ALARM)
            if r["body"]["rule"] == "L1"
        ]
        assert alarms and alarms[0]["body"]["batch"] >= 30
        assert calls
        assert (
            Loop.rows(loop, deployment_ledger.RETRAIN)[0]["body"]["challenger"]
            == "challenger-1"
        )
        registered = [
            r
            for r in Loop.rows(loop, deployment_ledger.CHALLENGER_RESULT)
            if r["body"]["phase"] == deployment_ledger.REGISTERED
        ]
        assert registered[0]["body"]["name"] == "challenger-1"

    def test_covariate_drift_alone_does_not_retrain(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(
            Loop.spec(kind="covariate", batches=80, change=30, seed=5)
        )
        Loop.feed(loop, stream)
        assert not Loop.rows(loop, deployment_ledger.RETRAIN)

    def test_mnar_without_an_audit_slice_never_retrains_and_halts_on_an_alarm(
        self,
        tmp_path,
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:763.
        # Enforces website/src/learn/when-things-go-wrong.html:341.
        loop = Loop.open_loop(
            tmp_path,
            hooks=scmle.governance.loop.terms.Hooks(retrain=lambda: "x"),
        )
        config = Loop.spec(
            kind="abrupt",
            labels="mnar",
            batches=80,
            change=20,
            delta=0.3,
            epsilon=0.0,
            seed=6,
        )
        stream = streams.simulate(config)
        result = None
        for index in range(config.batches):
            frame = Loop.batch_frame(stream, index).drop(
                columns=["propensity", "audit"]
            )
            loop.observe(frame, numpy.zeros(50), ["a"] * 50)
            arrived = {
                f"b{b}-{p}": stream.loss[b, p]
                for b in range(index + 1)
                for p in numpy.flatnonzero(
                    (stream.arrival[b] == index) & stream.selected[b]
                )
            }
            loop.mature(arrived)
            result = loop.step()
        assert not Loop.rows(loop, deployment_ledger.RETRAIN)
        assert not Loop.rows(loop, deployment_ledger.CHALLENGER_RESULT)
        assert loop.mechanism.value == "unverified"
        assert result.mechanism.value == "unverified"
        assert loop.ledger.halted
        assert any(
            e.question["action"] == "l1_alarm_unverified_label_mechanism"
            for e in loop.survey()
        )
        label_file = json.loads(
            (
                tmp_path
                / "deploy"
                / scmle.governance.loop.terms.LABEL_MECHANISM_FILE
            ).read_text()
        )
        assert label_file["actions_permitted"] is False

    def test_mar_with_logged_propensity_still_acts(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(epsilon=0.1),
            hooks=scmle.governance.loop.terms.Hooks(retrain=lambda: "c"),
        )
        config = Loop.spec(
            kind="abrupt",
            labels="mar",
            batches=300,
            change=60,
            delta=0.3,
            floor=0.1,
            seed=7,
        )
        Loop.feed(loop, streams.simulate(config))
        assert Loop.rows(loop, deployment_ledger.RETRAIN)
        assert loop.mechanism.value == "logged_propensity"

    def test_a_better_challenger_yields_a_promotion_proposal_in_order(
        self, tmp_path
    ):
        # Enforces docs/GLOSSARY.md:543.
        # Enforces website/src/learn/glossary.html:269.
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(
                reference=0.2,
                tolerance=0.3,
                budget=100,
                timeout=1000,
            ),
        )
        stream, sequence = Loop.paired([0.0, 0.12])
        loop.enroll("null")
        loop.enroll("better")
        Loop.feed(
            loop,
            stream,
            challengers={
                "null": sequence.challengers[0],
                "better": sequence.challengers[1],
            },
        )
        decided = {
            r["body"]["name"]: r["body"]
            for r in Loop.rows(loop, deployment_ledger.CHALLENGER_RESULT)
            if r["body"]["phase"] == deployment_ledger.DECIDED
        }
        assert decided["better"]["rejected"] is True
        assert decided["null"]["rejected"] is False
        proposals = Loop.rows(loop, deployment_ledger.PROMOTION_PROPOSAL)
        assert [p["body"]["name"] for p in proposals] == ["better"]
        order = [
            r["body"]["name"]
            for r in Loop.rows(loop, deployment_ledger.CHALLENGER_RESULT)
            if r["body"]["phase"] == deployment_ledger.DECIDED
        ]
        assert order == ["null", "better"]
        loop.ledger.verify()

    def test_a_challenger_without_evidence_escalates_at_the_label_budget(
        self, tmp_path
    ):
        # Enforces docs/GLOSSARY.md:543.
        # Enforces website/src/learn/glossary.html:269.
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(
                reference=0.2,
                tolerance=0.3,
                budget=20,
                timeout=1000,
            ),
        )
        stream, sequence = Loop.paired([0.0])
        loop.enroll("same")
        Loop.feed(loop, stream, challengers={"same": sequence.challengers[0]})
        assert not Loop.rows(loop, deployment_ledger.PROMOTION_PROPOSAL)
        assert any(
            e.question["action"] == "challenger_evidence_insufficient"
            for e in loop.survey()
        )

    def test_a_worse_new_champion_creates_a_rollback_proposal_and_tightens_tau(
        self,
        tmp_path,
    ):
        loop = Loop.open_loop(
            tmp_path, Loop.make_policy(reference=0.2, tolerance=0.3)
        )
        stream, sequence = Loop.paired([0.12])
        loop.surveil("previous")
        Loop.feed(
            loop, stream, challengers={"previous": sequence.challengers[0]}
        )
        assert len(Loop.rows(loop, deployment_ledger.ROLLBACK_PROPOSAL)) == 1
        assert loop.tau == pytest.approx(0.55)
        assert loop.watch is None

    def test_two_consecutive_rollbacks_escalate(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path, Loop.make_policy(reference=0.2, tolerance=0.3)
        )
        for seed in (1, 2):
            stream, sequence = Loop.paired([0.12], seed=seed)
            loop.surveil("previous")
            loop.batches = []
            loop.batch = 0
            Loop.feed(
                loop, stream, challengers={"previous": sequence.challengers[0]}
            )
        assert any(
            e.question["action"] == "two_consecutive_rollbacks"
            for e in loop.survey()
        )

    # ------------------------------------------------------------------- halt

    def test_selective_risk_above_target_halts_and_coverage_goes_to_zero(
        self, tmp_path
    ):
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(reference=0.5, tolerance=0.4, target=0.05),
        )
        stream = streams.simulate(Loop.spec(base=0.3, batches=60, seed=8))
        Loop.feed(loop, stream)
        assert loop.ledger.halted
        assert loop.reason == scmle.governance.loop.terms.HALT_SELECTIVE
        after = loop.observe(
            Loop.batch_frame(stream, 0), numpy.zeros(50), ["a"] * 50
        )
        assert after.routing.coverage == 0.0
        assert any(
            e.question["action"] == "halt_selective_risk" for e in loop.survey()
        )

    def test_halt_is_released_only_by_a_passing_recalibration(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(reference=0.5, tolerance=0.4, target=0.05),
        )
        stream = streams.simulate(Loop.spec(base=0.3, batches=60, seed=8))
        Loop.feed(loop, stream)
        bad = streams.draw_calibration(30, 0.05, seed=1)
        assert loop.calibrate(bad["score"], bad["loss"]).saturated
        assert loop.ledger.halted
        good = streams.draw_calibration(3000, 0.05, seed=2)
        result = loop.calibrate(good["score"], good["loss"])
        assert not loop.ledger.halted and loop.tau == result.tau

    def test_lowering_tau_after_the_first_calibration_needs_an_attestation(
        self,
        tmp_path,
    ):
        loop = Loop.open_loop(tmp_path, Loop.make_policy(tau=None))
        data = streams.draw_calibration(3000, 0.05, seed=1)
        first = loop.calibrate(data["score"], data["loss"])
        loop.tau = min(1.0, first.tau + 0.2)
        with pytest.raises(never_list.UnattestedError):
            loop.calibrate(data["score"], data["loss"])

    def test_coverage_and_novelty_triggers_escalate(self, tmp_path):
        loop = Loop.open_loop(
            tmp_path, Loop.make_policy(coverage=0.9, novelty=0.05)
        )
        stream = streams.simulate(Loop.spec(batches=40, seed=9))
        for index in range(40):
            frame = Loop.batch_frame(stream, index, novel=numpy.arange(50) < 20)
            loop.observe(frame, numpy.zeros(50), ["a"] * 50)
            ids = list(frame["case_id"])
            loop.mature(
                dict.fromkeys(ids, 0.0),
                covered={i: float(n % 2) for n, i in enumerate(ids)},
            )
            loop.step()
        actions = {e.question["action"] for e in loop.survey()}
        assert {
            "coverage_below_nominal",
            "out_of_support_rate_above_bound",
        } <= actions

    # ---------------------------------------------------------------- reply

    @staticmethod
    def pending_one(tmp_path):
        loop = Loop.open_loop(tmp_path)
        with pytest.raises(never_list.UnattestedError):
            loop.move(
                types.SimpleNamespace(promote=lambda *a, **k: "moved"),
                "m",
                3,
                None,
            )
        return loop, loop.survey()[0]

    def test_a_valid_reply_is_recorded_and_attests_the_decision(self, tmp_path):
        loop, esc = self.pending_one(tmp_path)
        outcome = loop.reply(esc.id, Loop.reply_to(esc))
        assert outcome.tier is qualification.Tier.ATTESTED
        assert loop.survey() == []
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        assert loop.move(registry, "m", 3, None) == "moved"

    def test_rejecting_or_undecided_replies_apply_the_safe_default(
        self, tmp_path
    ):
        loop, esc = self.pending_one(tmp_path)
        outcome = loop.reply(
            esc.id, Loop.reply_to(esc, decision="cannot_decide")
        )
        assert outcome.tier is qualification.Tier.UNVERIFIED
        assert outcome.safe_default_applies
        with pytest.raises(never_list.UnattestedError):
            loop.move(
                types.SimpleNamespace(promote=lambda *a, **k: 1), "m", 3, None
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"digests": {"question": "f" * 64}}, "different question"),
            ({"scope": "other"}, "scope"),
            ({"expires": "2026-11-02"}, "expired"),
            ({"date": "2026-11-10", "expires": "2026-12-10"}, "future"),
            ({"escalation": "esc-99"}, "different escalation"),
        ],
    )
    def test_replies_that_do_not_fit_are_refused(
        self, tmp_path, changes, message
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:750.
        # Enforces website/src/learn/when-things-go-wrong.html:337.
        loop, esc = self.pending_one(tmp_path)
        with pytest.raises(
            scmle.governance.loop.terms.RefusalError, match=message
        ):
            loop.reply(esc.id, Loop.reply_to(esc, **changes))
        assert len(loop.survey()) == 1

    def test_signature_key_and_system_key_checks(self, tmp_path):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:750.
        # Enforces website/src/learn/when-things-go-wrong.html:337.
        loop, esc = self.pending_one(tmp_path)
        with pytest.raises(
            scmle.governance.loop.terms.RefusalError, match="system holds"
        ):
            loop.reply(esc.id, Loop.reply_to(esc, key=SYSTEM_KEY))
        with pytest.raises(
            scmle.governance.loop.terms.RefusalError,
            match="no verification key",
        ):
            loop.reply(esc.id, Loop.reply_to(esc, key="unknown-person-key"))
        forged = Loop.reply_to(esc).encode()
        forged["statement"] = "changed after signing"
        with pytest.raises(
            scmle.governance.loop.terms.RefusalError, match="signature"
        ):
            loop.reply(esc.id, deployment_ledger.Attestation.decode(forged))
        with pytest.raises(
            scmle.governance.loop.terms.RefusalError, match="not a pending"
        ):
            loop.reply("esc-0", Loop.reply_to(esc))

    def test_unanswered_escalations_time_out_with_the_safe_default(
        self, tmp_path
    ):
        loop = Loop.open_loop(tmp_path, Loop.make_policy(timeout=3))
        with pytest.raises(never_list.UnattestedError):
            loop.rewrite(lambda: None, {"op": "truncate"})
        stream = streams.simulate(Loop.spec(batches=6, seed=1))
        Loop.feed(loop, stream, 0, 6)
        assert loop.survey() == []
        closing = [
            r
            for r in Loop.rows(loop, deployment_ledger.ESCALATION)
            if r["body"]["phase"] == deployment_ledger.PHASE_TIMEOUT
        ]
        assert closing and closing[0]["body"]["tier"] == "unverified"

    def test_a_tampered_ledger_halts_the_loop(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        stream = streams.simulate(Loop.spec(batches=4, seed=1))
        Loop.feed(loop, stream, 0, 3)
        path = tmp_path / "deploy" / deployment_ledger.FILE_NAME
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
        result = loop.step()
        assert result.status == scmle.governance.loop.terms.HALTED
        assert loop.reason == scmle.governance.loop.terms.HALT_LEDGER
        assert (
            loop.observe(
                Loop.batch_frame(stream, 0), numpy.zeros(50), ["a"] * 50
            ).routing.coverage
            == 0.0
        )

    # ---------------------------------------------------------------- never list

    @staticmethod
    def attested_loop(tmp_path):
        return Loop.open_loop(tmp_path)

    @pytest.mark.parametrize("name", sorted(NEVER_CASES))
    def test_never_list_action_without_attestation_raises_and_escalates(
        self, tmp_path, name
    ):
        # Enforces docs/AUTONOMY.md:47.
        # Enforces docs/GLOSSARY.md:560.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:767.
        # Enforces website/src/learn/glossary.html:277.
        # Enforces website/src/learn/when-things-go-wrong.html:345.
        loop = self.attested_loop(tmp_path)
        calls = []
        before = len(Loop.rows(loop, deployment_ledger.ESCALATION))
        with pytest.raises(never_list.UnattestedError) as caught:
            NEVER_CASES[name](loop, calls)
        assert calls == []
        assert len(Loop.rows(loop, deployment_ledger.ESCALATION)) == before + 1
        assert caught.value.escalation == loop.survey()[-1].id
        # asking again does not pile up a second identical escalation
        with pytest.raises(never_list.UnattestedError):
            NEVER_CASES[name](loop, calls)
        assert len(Loop.rows(loop, deployment_ledger.ESCALATION)) == before + 1

    def test_high_impact_answer_is_blocked_in_routing_and_guarded_as_an_action(
        self,
        tmp_path,
    ):
        # Enforces docs/AUTONOMY.md:47.
        loop = self.attested_loop(tmp_path)
        with pytest.raises(never_list.UnattestedError):
            loop.perform(
                never_list.Forbidden.IMPACT,
                {"case": "c1"},
                lambda: "answered",
            )

    def test_the_system_cannot_attest_for_itself(self, tmp_path):
        # Enforces docs/AUTONOMY.md:47.
        # Enforces docs/GLOSSARY.md:384.
        # Enforces website/src/learn/glossary.html:191.
        # Enforces website/src/pages/docs/qualification.astro:118.
        loop, esc = self.pending_one(tmp_path)
        assert not hasattr(loop, "sign") and not hasattr(loop, "attest")
        with pytest.raises(scmle.governance.loop.terms.RefusalError):
            loop.reply(esc.id, Loop.reply_to(esc, key=SYSTEM_KEY))
        environment_key = "env-key"
        os.environ["SCMLE_SIGNING_KEY"] = environment_key
        try:
            other = Loop.open_loop(tmp_path / "second")
            with pytest.raises(never_list.UnattestedError):
                other.move(
                    types.SimpleNamespace(promote=lambda *a, **k: 1),
                    "m",
                    3,
                    None,
                )
            esc2 = other.survey()[0]
            with pytest.raises(scmle.governance.loop.terms.RefusalError):
                other.reply(
                    esc2.id,
                    Loop.reply_to(esc2, key=environment_key),
                    key=environment_key,
                )
        finally:
            del os.environ["SCMLE_SIGNING_KEY"]

    def test_tightening_is_free_and_loosening_is_not(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        updated = loop.amend(target=0.03, promotion={"delta": 0.01})
        assert updated.target == 0.03
        with pytest.raises(never_list.UnattestedError):
            loop.amend(target=0.9)
        esc = loop.survey()[-1]
        loop.reply(esc.id, Loop.reply_to(esc))
        assert loop.amend(target=0.9).target == 0.9
        again = Loop.open_loop(tmp_path, loop.policy)
        assert again.policy.target == 0.9
        with pytest.raises(ValueError, match="unknown"):
            loop.amend(nothing=1)

    def test_attestation_is_specific_to_its_exact_request(self, tmp_path):
        loop, esc = self.pending_one(tmp_path)
        loop.reply(esc.id, Loop.reply_to(esc))
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        assert loop.move(registry, "m", 3, None) == "moved"
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 4, None)

    def test_an_expired_attestation_no_longer_allows(self, tmp_path):
        clock = {"today": TODAY}
        loop = scmle.governance.loop.cycle.Loop.open(
            tmp_path / "d",
            CHARTER,
            Loop.make_policy(),
            verification_keys={
                deployment_ledger.Grant.thumbprint(HUMAN_KEY): HUMAN_KEY
            },
            system_keys=[SYSTEM_KEY],
            today=lambda: clock["today"],
        )
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 3, None)
        esc = loop.survey()[0]
        loop.reply(esc.id, Loop.reply_to(esc))
        assert loop.move(registry, "m", 3, None) == "moved"
        clock["today"] = datetime.date(2027, 1, 1)
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 3, None)

    @staticmethod
    def single_use_loop(tmp_path):
        return scmle.governance.loop.cycle.Loop.open(
            tmp_path / "d",
            CHARTER,
            Loop.make_policy(),
            verification_keys={
                deployment_ledger.Grant.thumbprint(HUMAN_KEY): HUMAN_KEY
            },
            system_keys=[SYSTEM_KEY],
            today=lambda: TODAY,
            single_use_attestations=True,
        )

    def test_a_single_use_attestation_allows_one_action_and_is_ledgered(
        self, tmp_path
    ):
        # Enforces website/src/pages/docs/operating-loop.astro:49.
        loop = self.single_use_loop(tmp_path)
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 3, None)
        esc = loop.survey()[0]
        loop.reply(esc.id, Loop.reply_to(esc))
        assert loop.move(registry, "m", 3, None) == "moved"
        assert len(Loop.rows(loop, deployment_ledger.ATTESTATION_USED)) == 1
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 3, None)
        # asking again needs a new escalation and a new reply
        assert len(loop.survey()) == 1

    def test_the_default_keeps_an_attestation_valid_until_it_expires(
        self, tmp_path
    ):
        loop, esc = self.pending_one(tmp_path)
        loop.reply(esc.id, Loop.reply_to(esc))
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        assert loop.move(registry, "m", 3, None) == "moved"
        assert loop.move(registry, "m", 3, None) == "moved"
        assert Loop.rows(loop, deployment_ledger.ATTESTATION_USED) == []

    def test_a_used_marker_survives_reopening_the_ledger(self, tmp_path):
        loop = self.single_use_loop(tmp_path)
        registry = types.SimpleNamespace(promote=lambda *a, **k: "moved")
        with pytest.raises(never_list.UnattestedError):
            loop.move(registry, "m", 3, None)
        loop.reply(
            loop.survey()[0].id,
            Loop.reply_to(loop.survey()[0]),
        )
        loop.move(registry, "m", 3, None)
        again = self.single_use_loop(tmp_path)
        with pytest.raises(never_list.UnattestedError):
            again.move(registry, "m", 3, None)

    def test_a_used_marker_for_an_unanswered_escalation_is_refused(
        self, tmp_path
    ):
        loop = self.single_use_loop(tmp_path)
        with pytest.raises(deployment_ledger.MisuseError):
            loop.ledger.commit(
                deployment_ledger.ATTESTATION_USED, {"escalation_id": "esc-9"}
            )

    def test_an_uncertified_alarm_escalates_instead_of_retraining(
        self, tmp_path
    ):
        calls = []
        loop = Loop.open_loop(
            tmp_path,
            Loop.make_policy(retrain=False),
            hooks=scmle.governance.loop.terms.Hooks(
                retrain=lambda: calls.append(1)
            ),
        )
        stream = streams.simulate(
            Loop.spec(kind="abrupt", batches=80, change=30, delta=0.25, seed=4)
        )
        Loop.feed(loop, stream)
        assert (
            Loop.rows(loop, deployment_ledger.ALARM)
            and not Loop.rows(loop, deployment_ledger.RETRAIN)
            and not calls
        )
        assert any(
            e.question["action"] == "l1_alarm_investigate"
            for e in loop.survey()
        )

    def test_a_rollback_proposal_never_lowers_an_infinite_tau(self, tmp_path):
        loop = Loop.open_loop(tmp_path)
        loop.tau = math.inf
        loop.watch = {
            "previous": "v1",
            "process": types.SimpleNamespace(crossed=True, evidence=50.0),
        }
        loop.propose()
        assert math.isinf(loop.tau)
