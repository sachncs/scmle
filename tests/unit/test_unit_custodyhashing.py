"""Behavioural tests of the custody journal and the detector hashes."""

import hashlib
import json

import pytest

from scmle.assurance.custody import custodian
from scmle.assurance.custody import journal
from scmle.assurance.detectors import hashing
from scmle.contracts import errors


class Box:
    def __init__(self):
        self.ids = (1, 2)
        self.opened = False
        self.calls = []

    def mint(self):
        return "token"

    def bind(self, binding):
        self.calls.append(("bind", binding))

    def open(self, token, binding=None):
        self.calls.append(("open", token, binding))
        self.opened = True
        return "frame", "labels"

    def close(self):
        self.calls.append(("close",))


class TestUnitCustodyhashing:
    """The unit custodyhashing tests."""

    # ---- custody journal --------------------------------------------------------

    @staticmethod
    def make_journal(tmp_path):
        return journal.Journal.locate(tmp_path / "runs" / "r1")

    def test_the_genesis_is_the_hash_of_the_journal_name(self):
        assert (
            hashlib.sha256(b"scmle.custody.journal").hexdigest()
            == journal.GENESIS
        )
        assert journal.FOLDER == "custody"

    def test_digest_hashes_canonical_json_regardless_of_key_order(self):
        first = journal.Sealer(key=None, run="r").digest(
            {"kind": "opened", "run": "r"}
        )
        second = journal.Sealer(key=None, run="r").digest(
            {"run": "r", "kind": "opened"}
        )
        expected = hashlib.sha256(b'{"kind":"opened","run":"r"}').hexdigest()
        assert first == second == expected

    def test_the_journal_lives_beside_the_run_directory(self, tmp_path):
        book = self.make_journal(tmp_path)
        assert book.path == tmp_path / "runs" / "custody" / "r1.jsonl"
        assert book.run == "r1"
        assert book.read() == []
        assert book.current() == []

    def test_entries_are_chained_from_the_genesis(self, tmp_path):
        book = self.make_journal(tmp_path)
        book.start("cfg")
        book.decide("gate", False, "ann", "too risky")
        book.witness()
        entries = book.read()
        assert [e["kind"] for e in entries] == ["started", "decided", "opened"]
        assert entries[0]["previous"] == journal.GENESIS
        assert entries[0]["config"] == "cfg"
        assert entries[1]["previous"] == journal.Sealer(
            key=None, run="r"
        ).digest(entries[0])
        assert entries[2]["previous"] == journal.Sealer(
            key=None, run="r"
        ).digest(entries[1])
        assert all(e["run"] == "r1" for e in entries)
        assert "digest" not in entries[0]
        assert entries[1]["approved"] is False
        assert (entries[1]["reviewer"], entries[1]["reason"]) == (
            "ann",
            "too risky",
        )
        lines = book.path.read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[2])["digest"] == journal.Sealer(
            key=None, run="r"
        ).digest(entries[2])

    def test_an_edited_entry_is_refused(self, tmp_path):
        book = self.make_journal(tmp_path)
        book.start("cfg")
        book.witness()
        lines = book.path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        record["config"] = "other"
        lines[0] = json.dumps(record)
        book.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="r1 cannot be resumed"):
            book.read()

    def test_a_removed_entry_breaks_the_chain(self, tmp_path):
        book = self.make_journal(tmp_path)
        book.start("cfg")
        book.witness()
        book.witness()
        lines = book.path.read_text(encoding="utf-8").splitlines()
        book.path.write_text(
            lines[0] + "\n" + lines[2] + "\n", encoding="utf-8"
        )
        with pytest.raises(errors.BlockedError, match="was edited"):
            book.read()

    def test_current_starts_at_the_latest_start(self, tmp_path):
        book = self.make_journal(tmp_path)
        book.witness()
        assert book.current() == []
        book.start("a")
        book.witness()
        book.start("b")
        book.decide("g", True, "r", "ok")
        current = book.current()
        # Both openings before the later start are kept: a start never hides
        # them.
        assert [e["kind"] for e in current] == [
            "opened",
            "opened",
            "started",
            "decided",
        ]
        assert current[2]["config"] == "b"

    def test_rejected_keeps_only_the_latest_verdict_of_each_gate(
        self, tmp_path
    ):
        book = self.make_journal(tmp_path)
        book.start("cfg")
        book.decide("a", False, "ann", "no")
        book.decide("b", False, "bob", "no")
        book.decide("a", True, "cat", "fixed")
        book.decide("c", True, "dan", "fine")
        book.witness()
        # A later approval does not lift a rejection.
        assert book.rejected() == {"a": "ann", "b": "bob"}

    def test_admit_refuses_a_run_without_a_record_or_with_an_opened_test_set(
        self,
        tmp_path,
    ):
        book = self.make_journal(tmp_path)
        with pytest.raises(
            errors.BlockedError, match="run r1 has no custody record"
        ):
            book.admit()
        book.start("cfg")
        book.decide("g", True, "r", "ok")
        book.admit()
        book.witness()
        with pytest.raises(
            errors.BlockedError, match="test set of run r1 was already opened"
        ):
            book.admit()
        book.start("cfg")
        with pytest.raises(errors.BlockedError, match="already opened"):
            book.admit()

    def test_the_custodian_records_the_opening_before_releasing(self, tmp_path):
        book = self.make_journal(tmp_path)
        book.start("cfg")
        inner = Box()
        guard = custodian.Custodian(inner, book)
        assert guard.ids == (1, 2)
        guard.ids = (3,)
        assert inner.ids == (3,)
        assert guard.opened is False
        assert guard.mint() == "token"
        guard.bind("sel")
        assert guard.open("token", "sel") == ("frame", "labels")
        assert guard.opened is True
        guard.opened = False
        assert inner.opened is False
        guard.close()
        assert inner.calls == [
            ("bind", "sel"),
            ("open", "token", "sel"),
            ("close",),
        ]
        assert [e["kind"] for e in book.read()] == ["started", "opened"]

    # ---- detector hashing -------------------------------------------------------

    def test_documentation_finds_lines_held_only_by_docstrings(self):
        source = '"""Module."""\n\n\ndef f():\n    """Doc\n    more."""\n    return 1\n'
        assert hashing.Source(text=source).documentation() == {1, 5, 6}
        shared = 'def g(): "doc"; return 1\n'
        assert hashing.Source(text=shared).documentation() == set()
        plain = "def h():\n    return 'x'\n"
        assert hashing.Source(text=plain).documentation() == set()

    def test_hash_source_ignores_comments_docstrings_and_blank_lines(self):
        bare = "def f(x):\n    return x + 1\n"
        noisy = (
            "def f(x):  # a comment\n"
            '    """Adds one."""\n'
            "\n"
            "    # another\n"
            "    return x + 1   \n"
        )
        assert (
            hashing.Source(text=bare).digest()
            == hashing.Source(text=noisy).digest()
        )
        expected = hashlib.sha256(b"def f(x):\n    return x + 1").hexdigest()
        assert hashing.Source(text=bare).digest() == expected
        assert (
            hashing.Source(text=bare).digest()
            != hashing.Source(text=bare.replace("1", "2")).digest()
        )

    def test_hash_source_dedents_and_refuses_invalid_python(self):
        assert (
            hashing.Source(text="    x = 1\n").digest()
            == hashing.Source(text="x = 1\n").digest()
        )
        with pytest.raises(SyntaxError):
            hashing.Source(text="def (:\n").digest()

    @staticmethod
    def sample_one():
        return 1

    @staticmethod
    def sample_two():
        return 2

    def test_code_hash_combines_sources_in_order(self):
        first = hashing.Code(
            objects=(self.sample_one, self.sample_two)
        ).digest()
        second = hashing.Code(
            objects=(self.sample_two, self.sample_one)
        ).digest()
        assert first != second
        parts = [
            hashing.Source(
                text="@staticmethod\ndef sample_one():\n    return 1\n"
            ).digest(),
            hashing.Source(
                text="@staticmethod\ndef sample_two():\n    return 2\n"
            ).digest(),
        ]
        assert (
            first
            == hashlib.sha256("\n".join(parts).encode("ascii")).hexdigest()
        )
        with pytest.raises(
            errors.InputError, match="code_hash needs at least one object"
        ):
            hashing.Code(objects=()).digest()

    def test_corpus_hash_ignores_order_and_checks_each_part(self):
        a, b = "a" * 64, "b" * 64
        assert (
            hashing.Corpus(parts=(a, b)).digest()
            == hashing.Corpus(parts=(b, a)).digest()
        )
        expected = hashlib.sha256(f"{a}\n{b}".encode("ascii")).hexdigest()
        assert hashing.Corpus(parts=(b, a)).digest() == expected
        with pytest.raises(
            errors.InputError, match="corpus_hash needs at least one part"
        ):
            hashing.Corpus(parts=()).digest()
        with pytest.raises(
            errors.InputError, match="corpus part must be a 64-character"
        ):
            hashing.Corpus(parts=(a, "A" * 64)).digest()

    @pytest.mark.parametrize(
        "value", ["a" * 63, "a" * 65, "g" * 64, "A" * 64, 7, None]
    )
    def test_require_digest_refuses_anything_but_a_lowercase_sha256(
        self, value
    ):
        with pytest.raises(
            errors.InputError, match="name must be a 64-character"
        ):
            hashing.Sha(name="name").require(value)

    def test_require_digest_returns_a_valid_digest_unchanged(self):
        value = "0123456789abcdef" * 4
        assert hashing.Sha(name="name").require(value) is value
