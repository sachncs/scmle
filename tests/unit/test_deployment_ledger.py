import json

import pytest

from scmle.contracts import signing
from scmle.governance import deployment_ledger
from scmle.monitoring import spending

KEY = "human-key-not-held-by-the-system"
SYSTEM_KEY = "system-key"


class TestDeploymentLedger:
    """The deployment ledger tests."""

    @staticmethod
    def make(path=None):
        return deployment_ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            policy={"r_star": 0.05},
            alpha_promo="1/20",
            system_keys=[deployment_ledger.Grant.thumbprint(SYSTEM_KEY)],
        )

    @staticmethod
    def escalate(ledger, action="promote"):
        question = {"action": action, "detail": {"version": 3}}
        number = len(ledger.rows)
        ledger.commit(
            deployment_ledger.ESCALATION,
            {
                "phase": deployment_ledger.PHASE_OPEN,
                "id": f"esc-{number}",
                "question": question,
                "question_hash": signing.Signer.digest(question),
                "evidence": ["alarm-1"],
                "proposed_default": "keep_champion",
            },
        )
        return f"esc-{number}", signing.Signer.digest(question)

    @staticmethod
    def reply(identity, digest, key=KEY, **changes):
        fields = {
            "escalation": identity,
            "digests": {"question": digest},
            "decision": "approve",
            "statement": "reviewed the evidence",
            "evidence": "ticket-17",
            "role": "model owner",
            "attestor": "A. Person",
            "date": "2026-11-01",
            "scope": "v3:stream-a",
            "expires": "2026-12-01",
        }
        fields.update(changes)
        return deployment_ledger.Attestation.create(key, **fields)

    @staticmethod
    def filled(tmp_path):
        ledger = TestDeploymentLedger.make(
            tmp_path / deployment_ledger.FILE_NAME
        )
        ledger.commit(deployment_ledger.OBSERVE_SUMMARY, {"batch": 0})
        ledger.commit(deployment_ledger.ALARM, {"batch": 1})
        TestDeploymentLedger.escalate(ledger)
        ledger.commit(deployment_ledger.OBSERVE_SUMMARY, {"batch": 2})
        return ledger

    def test_a_valid_ledger_loads_and_has_the_open_row_first(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:95.
        ledger = self.filled(tmp_path)
        again = deployment_ledger.Ledger.load(
            tmp_path / deployment_ledger.FILE_NAME
        )
        assert again.head == ledger.head
        assert again.rows[0]["kind"] == deployment_ledger.OPEN
        assert len(again.pending()) == 1

    @staticmethod
    def rewrite(tmp_path, change):
        path = tmp_path / deployment_ledger.FILE_NAME
        lines = path.read_text().splitlines()
        path.write_text("\n".join(change(lines)) + "\n")

    def test_deleting_a_middle_row_fails_verification(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:95.
        self.filled(tmp_path)
        self.rewrite(tmp_path, lambda lines: lines[:2] + lines[3:])
        with pytest.raises(deployment_ledger.MisuseError, match="chain broken"):
            deployment_ledger.Ledger.load(
                tmp_path / deployment_ledger.FILE_NAME
            )

    def test_reordering_rows_fails_verification(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:95.
        self.filled(tmp_path)
        self.rewrite(
            tmp_path, lambda lines: [lines[0], lines[2], lines[1], *lines[3:]]
        )
        with pytest.raises(deployment_ledger.MisuseError, match="chain broken"):
            deployment_ledger.Ledger.load(
                tmp_path / deployment_ledger.FILE_NAME
            )

    def test_editing_a_row_fails_verification(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:95.
        self.filled(tmp_path)

        def edit(lines):
            row = json.loads(lines[1])
            row["body"]["batch"] = 99
            return [lines[0], json.dumps(row, sort_keys=True), *lines[2:]]

        self.rewrite(tmp_path, edit)
        with pytest.raises(deployment_ledger.MisuseError, match="chain broken"):
            deployment_ledger.Ledger.load(
                tmp_path / deployment_ledger.FILE_NAME
            )

    def test_tail_truncation_is_caught_with_the_recorded_head(self, tmp_path):
        # Enforces docs/ARTIFACTS.md:95.
        ledger = self.filled(tmp_path)
        head = ledger.head
        self.rewrite(tmp_path, lambda lines: lines[:-1])
        assert deployment_ledger.Ledger.load(
            tmp_path / deployment_ledger.FILE_NAME
        )
        with pytest.raises(
            deployment_ledger.MisuseError, match="recorded head"
        ):
            deployment_ledger.Ledger.load(
                tmp_path / deployment_ledger.FILE_NAME, head
            )

    def test_unknown_kinds_and_a_second_open_are_refused(self):
        ledger = self.make()
        with pytest.raises(deployment_ledger.MisuseError, match="unknown"):
            ledger.commit("confirmation", {})
        with pytest.raises(deployment_ledger.MisuseError, match="exactly one"):
            ledger.commit(deployment_ledger.OPEN, {})

    def test_a_challenger_must_be_registered_before_it_is_scored(self):
        # Enforces docs/ARTIFACTS.md:95.
        # Enforces website/src/pages/docs/artifacts.astro:54.
        ledger = self.make()
        body = {
            "name": "c1",
            "phase": deployment_ledger.DECIDED,
            "e_value": 100.0,
            "level": "1/40",
            "rejected": True,
            "wealth_after": "1/40",
        }
        with pytest.raises(
            deployment_ledger.MisuseError, match="not registered"
        ):
            ledger.commit(deployment_ledger.CHALLENGER_RESULT, body)

    def test_challenger_decisions_are_replayed_exactly(self):
        # Enforces docs/ARTIFACTS.md:95.
        ledger = self.make()
        ledger.commit(
            deployment_ledger.CHALLENGER_RESULT,
            {"name": "c1", "phase": deployment_ledger.REGISTERED},
        )
        step = ledger.sequence().rule.step(
            ledger.sequence().state,
            spending.online_fdr.Evidence(e=100.0),
        )
        good = {
            "name": "c1",
            "phase": deployment_ledger.DECIDED,
            "e_value": 100.0,
            "level": str(step.level),
            "rejected": step.rejected,
            "wealth_after": str(step.wealth_after),
        }
        bad = {**good, "rejected": not step.rejected}
        with pytest.raises(deployment_ledger.MisuseError, match="replay"):
            self.make_with_registered(bad)
        row = self.make_with_registered(good)
        assert row["kind"] == deployment_ledger.CHALLENGER_RESULT

    @staticmethod
    def make_with_registered(body):
        ledger = TestDeploymentLedger.make()
        ledger.commit(
            deployment_ledger.CHALLENGER_RESULT,
            {"name": "c1", "phase": deployment_ledger.REGISTERED},
        )
        return ledger.commit(deployment_ledger.CHALLENGER_RESULT, body)

    def test_an_attestation_is_bound_to_its_question_hash(self):
        # Enforces docs/ARTIFACTS.md:95.
        # Enforces website/src/pages/docs/artifacts.astro:54.
        # Enforces website/src/pages/docs/qualification.astro:118.
        ledger = self.make()
        identity, digest = self.escalate(ledger)
        wrong = self.reply(identity, "0" * 64)
        with pytest.raises(
            deployment_ledger.MisuseError, match="different question"
        ):
            ledger.commit(deployment_ledger.ATTESTATION, wrong.encode())
        ledger.commit(
            deployment_ledger.ATTESTATION, self.reply(identity, digest).encode()
        )
        assert ledger.pending() == []

    def test_an_attestation_signed_with_a_system_key_is_refused(self):
        # Enforces docs/GLOSSARY.md:384.
        # Enforces docs/ARTIFACTS.md:95.
        # Enforces website/src/learn/glossary.html:191.
        # Enforces website/src/pages/docs/artifacts.astro:54.
        # Enforces website/src/pages/docs/qualification.astro:118.
        ledger = self.make()
        identity, digest = self.escalate(ledger)
        with pytest.raises(deployment_ledger.MisuseError, match="system holds"):
            ledger.commit(
                deployment_ledger.ATTESTATION,
                self.reply(identity, digest, key=SYSTEM_KEY).encode(),
            )

    def test_an_escalation_is_answered_once_and_timeouts_close_it(self):
        ledger = self.make()
        identity, digest = self.escalate(ledger)
        ledger.commit(
            deployment_ledger.ATTESTATION, self.reply(identity, digest).encode()
        )
        with pytest.raises(
            deployment_ledger.MisuseError, match="already closed"
        ):
            ledger.commit(
                deployment_ledger.ATTESTATION,
                self.reply(identity, digest).encode(),
            )
        other, ignored = self.escalate(ledger, "rollback")
        ledger.commit(
            deployment_ledger.ESCALATION,
            {"phase": deployment_ledger.PHASE_TIMEOUT, "id": other},
        )
        assert ledger.pending() == []
        with pytest.raises(deployment_ledger.MisuseError, match="not pending"):
            ledger.commit(
                deployment_ledger.ESCALATION,
                {"phase": deployment_ledger.PHASE_TIMEOUT, "id": other},
            )

    def test_escalation_needs_a_matching_hash_id_and_evidence(self):
        ledger = self.make()
        question = {"action": "x"}
        body = {
            "phase": deployment_ledger.PHASE_OPEN,
            "id": "esc-1",
            "question": question,
            "question_hash": signing.Signer.digest(question),
            "evidence": [],
            "proposed_default": "d",
        }
        with pytest.raises(deployment_ledger.MisuseError, match="hash"):
            ledger.commit(
                deployment_ledger.ESCALATION,
                {**body, "question_hash": "1" * 64},
            )
        with pytest.raises(deployment_ledger.MisuseError, match="id"):
            ledger.commit(deployment_ledger.ESCALATION, {**body, "id": "esc-7"})
        del body["proposed_default"]
        with pytest.raises(
            deployment_ledger.MisuseError, match="proposed_default"
        ):
            ledger.commit(deployment_ledger.ESCALATION, body)

    def test_attestation_signature_and_fields(self):
        # Enforces docs/ARTIFACTS.md:95.
        answer = self.reply("esc-1", "a" * 64)
        assert answer.verify(KEY)
        assert not answer.verify("another key")
        assert not deployment_ledger.Attestation.decode(
            {**answer.encode(), "statement": "changed"}
        ).verify(KEY)
        with pytest.raises(deployment_ledger.MisuseError, match="expires"):
            self.reply("esc-1", "a" * 64, expires="2026-01-01")
        with pytest.raises(deployment_ledger.MisuseError, match="YYYY-MM-DD"):
            self.reply("esc-1", "a" * 64, date="11/01/2026")
        with pytest.raises(deployment_ledger.MisuseError, match="statement"):
            self.reply("esc-1", "a" * 64, statement=" ")
        with pytest.raises(deployment_ledger.MisuseError, match="unexpected"):
            deployment_ledger.Attestation.decode({"escalation_id": "x"})

    def test_halt_is_released_only_with_a_recalibration(self):
        ledger = self.make()
        with pytest.raises(
            deployment_ledger.MisuseError, match="without a halt"
        ):
            ledger.commit(
                deployment_ledger.HALT,
                {"phase": deployment_ledger.RELEASE, "recalibration": {"p": 0}},
            )
        ledger.commit(
            deployment_ledger.HALT,
            {"phase": deployment_ledger.ENTER, "reason": "risk"},
        )
        assert ledger.halted
        with pytest.raises(
            deployment_ledger.MisuseError, match="recalibration"
        ):
            ledger.commit(
                deployment_ledger.HALT, {"phase": deployment_ledger.RELEASE}
            )
        ledger.commit(
            deployment_ledger.HALT,
            {"phase": deployment_ledger.RELEASE, "recalibration": {"tau": 0.5}},
        )
        assert not ledger.halted

    def test_in_memory_verify_replays_the_rows(self):
        ledger = self.make()
        ledger.commit(deployment_ledger.ALARM, {"batch": 1})
        ledger.verify()
        ledger.rows[1]["body"]["batch"] = 2
        with pytest.raises(deployment_ledger.MisuseError):
            ledger.verify()

    def test_replay_is_deterministic_across_loads(self, tmp_path):
        ledger = self.filled(tmp_path)
        first = deployment_ledger.Ledger.load(
            tmp_path / deployment_ledger.FILE_NAME
        )
        second = deployment_ledger.Ledger.load(
            tmp_path / deployment_ledger.FILE_NAME
        )
        assert first.head == second.head == ledger.head

    def test_an_experiment_level_with_a_zero_denominator_is_a_ledger_error(
        self,
    ):
        ledger = self.make()
        with pytest.raises(deployment_ledger.MisuseError, match="malformed"):
            ledger.commit(
                deployment_ledger.ROLLOUT_EXPERIMENT,
                {"experiment_id": "e1", "level": "1/0"},
            )
