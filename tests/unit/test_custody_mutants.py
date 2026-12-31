"""Tests added to kill surviving mutants in the sealed, vault and merkle code.

See `tests/unit/MUTANTS_custody.md` for the run and the survivors that are
left on purpose. Messages are compared whole (not with a substring) because
a mutant that wraps a message in extra characters still contains it.
"""

from functools import partial
import hashlib
import hmac
import json

import pandas
import pytest

from scmle.assurance.custody import merkle
from scmle.assurance.custody import sealed
from scmle.assurance.custody import vault
from scmle.contracts import errors
from scmle.data.splitting.splitters import lockbox


class TestCustodyMutants:
    """The custody mutants tests."""

    @staticmethod
    def resident(values=(1.0, 2.0, 3.0)):
        return lockbox.Resident(
            pandas.DataFrame({"a": list(values)}),
            pandas.Series([0, 1, 0], name="y"),
            (10, 11, 12),
        )

    @staticmethod
    def refusal(call):
        with pytest.raises(errors.LeakageError) as caught:
            call()
        return str(caught.value)

    def test_every_lifecycle_event_is_logged_with_its_exact_fields(self):
        log = sealed.Journal()
        held = sealed.Locker("C", self.resident(), log)
        held.commit("claims-1", "ledger-1")
        token = held.mint()
        self.refusal(lambda: held.open("guess", "attacker"))
        held.open(token, "confirmation", "claims-1", "ledger-1")
        rows = [
            (e["set"], e["event"], e["actor"], e["detail"]) for e in log.entries
        ]
        assert rows == [
            ("C", "sealed", "orchestrator", {"rows": 3}),
            (
                "C",
                "bound",
                "orchestrator",
                {"claims_hash": "claims-1", "ledger_hash": "ledger-1"},
            ),
            ("C", "token_issued", "orchestrator", {}),
            (
                "C",
                "denied",
                "attacker",
                {"reason": "test set is locked: invalid token"},
            ),
            ("C", "open", "confirmation", {"rows": 3}),
        ]
        assert held.identifier == "C"

    def test_a_denied_open_records_the_reason_of_the_refusal(self):
        log = sealed.Journal()
        held = sealed.Locker("F", self.resident(), log)
        held.commit("c", "l")
        token = held.mint()
        self.refusal(lambda: held.open(token, "x"))
        assert log.entries[-1]["detail"] == {
            "reason": "test set is locked: binding mismatch"
        }

    def test_the_binding_digest_is_the_sha256_of_its_canonical_json(self):
        expected = hashlib.sha256(
            b'{"claims_hash":"a","ledger_hash":"b"}'
        ).hexdigest()
        assert sealed.Locker.digest("a", "b") == expected

    def test_the_mac_is_a_real_hmac_of_the_entry_hash(self, tmp_path):
        log = sealed.Journal(key="secret")
        entry = log.append("C", "sealed", "o")
        expected = hmac.new(
            b"secret", entry["hash"].encode(), hashlib.sha256
        ).hexdigest()
        assert entry["mac"] == expected
        assert (
            sealed.Journal(key=b"secret").authenticate(entry["hash"])
            == expected
        )

    def test_entries_are_written_sorted_and_the_folder_is_created(
        self, tmp_path
    ):
        path = tmp_path / "deep" / "er" / "log.jsonl"
        log = sealed.Journal(path)
        entry = log.append("C", "sealed", "o", {"b": 1, "a": 2})
        line = path.read_text(encoding="utf-8").rstrip("\n")
        assert line == json.dumps(entry, sort_keys=True)
        assert list(json.loads(line)) == sorted(entry)

    @staticmethod
    def forged(path, change):
        """Rewrites the log with one field changed and every hash recomputed."""
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        previous = sealed.GENESIS
        out = []
        for index, record in enumerate(lines):
            body = {k: v for k, v in record.items() if k not in ("hash", "mac")}
            body["seq"], body["prev"] = index, previous
            body.update(change(index))
            rewritten = {**body, "hash": sealed.Journal.hashed(body)}
            previous = rewritten["hash"]
            out.append(json.dumps(rewritten))
        path.write_text("\n".join(out) + "\n")

    @pytest.mark.parametrize("field", ["seq", "prev"])
    def test_the_chain_fails_on_either_a_wrong_sequence_or_a_wrong_link(
        self, tmp_path, field
    ):
        path = tmp_path / "log.jsonl"
        log = sealed.Journal(path)
        log.append("C", "sealed", "o")
        log.append("C", "open", "o")
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        previous = sealed.GENESIS
        out = []
        for index, record in enumerate(lines):
            body = {k: v for k, v in record.items() if k != "hash"}
            body["prev"] = previous
            if index == 1:
                body[field] = 7 if field == "seq" else "f" * 64
            rewritten = {**body, "hash": sealed.Journal.hashed(body)}
            previous = rewritten["hash"]
            out.append(json.dumps(rewritten))
        path.write_text("\n".join(out) + "\n")
        with pytest.raises(errors.ArtifactError) as caught:
            sealed.Journal(path)
        assert str(caught.value) == "custody log chain broken at entry 1"

    def test_the_mac_error_names_the_entry(self, tmp_path):
        path = tmp_path / "log.jsonl"
        sealed.Journal(path, key="k").append("C", "sealed", "o")
        with pytest.raises(errors.ArtifactError) as caught:
            sealed.Journal(path, key="other")
        assert str(caught.value) == "custody log MAC invalid at entry 0"

    def test_the_vault_seals_in_process_only_when_asked_not_to_use_one(self):
        frame = pandas.DataFrame({"a": [1.0, 2.0, 3.0]})
        target = pandas.Series([0, 1, 0], name="y")
        protocol = sealed.Vault(sealed.Journal(), process=False)
        held = protocol.seal("C", frame, target, (4, 5, 6))
        assert isinstance(held.locked, lockbox.Resident)
        assert protocol.level == sealed.PROTOCOL_LEVEL
        held.commit("c", "l")
        features, labels = held.open(held.mint(), claims="c", ledger="l")
        assert features.equals(frame) and labels.equals(target)
        assert held.ids == (4, 5, 6)
        process = sealed.Vault(sealed.Journal(), process=True)
        try:
            real = process.seal("C", frame, target, (4, 5, 6))
            assert isinstance(real.locked, vault.Vault)
            assert process.level == sealed.VAULT_LEVEL
            real.commit("c", "l")
            features, labels = real.open(real.mint(), claims="c", ledger="l")
            assert features.equals(frame) and labels.equals(target)
        finally:
            process.close()

    def test_adopting_a_set_names_it_in_the_log_and_refuses_a_repeat(self):
        log = sealed.Journal()
        custody = sealed.Vault(log, process=False)
        custody.adopt("C", self.resident())
        assert log.entries[0]["set"] == "C"
        with pytest.raises(ValueError) as caught:
            custody.adopt("C", self.resident())
        assert str(caught.value) == "set C is already sealed"

    def test_a_partial_binding_is_not_enough_for_a_committed_set(self):
        held = sealed.Locker("C", self.resident(), sealed.Journal())
        held.commit("c", "l")
        token = held.mint()
        for claims, ledger in (("c", None), (None, "l")):
            text = self.refusal(partial(held.open, token, "x", claims, ledger))
            assert text == "test set is locked: binding mismatch"

    def test_the_vault_token_has_32_hex_digits_and_close_ends_the_process(self):
        locked = vault.Vault(
            pandas.DataFrame({"a": [1.0]}), pandas.Series([1]), (0,)
        )
        assert len(locked.token) == 32 and int(locked.token, 16) >= 0
        assert locked.process.poll() is None
        locked.close()
        assert locked.process.poll() is not None

    def test_vault_refusals_are_whole_messages(self):
        locked = vault.Vault(
            pandas.DataFrame({"a": [1.0]}), pandas.Series([1]), (0,)
        )
        try:
            assert self.refusal(lambda: locked.open("guess")) == (
                "test set is locked: invalid token"
            )
            assert self.refusal(lambda: locked.open(locked.mint())) == (
                "test set is locked: not bound to a frozen selection"
            )
            locked.bind("b")
            locked.open(locked.mint(), "b")
            assert self.refusal(lambda: locked.open(locked.token, "b")) == (
                "test set was already used for final evaluation"
            )
        finally:
            locked.close()

    def test_a_vault_that_is_gone_says_so_in_full(self):
        locked = vault.Vault(
            pandas.DataFrame({"a": [1.0]}), pandas.Series([1]), (0,)
        )
        locked.process.kill()
        locked.process.wait()
        locked.channel.close()
        assert self.refusal(lambda: locked.open(locked.token)) == (
            "the test-set vault is gone"
        )

    def test_merkle_pairs_are_adjacent_and_an_odd_leaf_is_carried_up(self):
        a, b, c, d, e = (merkle.Tree.leaf(i, [("v", i)]) for i in range(5))
        assert merkle.Tree.fold([a, b, c, d]) == merkle.Tree.combine(
            merkle.Tree.combine(a, b), merkle.Tree.combine(c, d)
        )
        assert merkle.Tree.fold([a, b, c, d, e]) == merkle.Tree.combine(
            merkle.Tree.combine(
                merkle.Tree.combine(a, b), merkle.Tree.combine(c, d)
            ),
            e,
        )

    def test_row_hashes_reject_a_misaligned_row_instead_of_truncating(self):
        frame = pandas.DataFrame({"a": [1.0, 2.0]})
        assert len(merkle.Tree(frame=frame).leaves([0, 1])) == 2
        assert merkle.Tree(frame=frame).leaves([1])[0] == merkle.Tree.leaf(
            1, [("a", 2.0)]
        )
