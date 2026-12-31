"""The custody journal is keyed, anchored and never forgets (defect JOURNAL).

The red-team attempts `journal_truncated`, `journal_rechained`,
`journal_restarted`, `checkpoint_approved`, `checkpoint_rechained` and
`checkpoint_restarted` (benchmarks/evidence/bypass.py) each reduce to one of
the cases here.
"""

import hashlib
import hmac
import json
import pathlib

import pytest

from scmle import durability
from scmle.assurance.custody import journal
from scmle.assurance.ledger import usage
from scmle.contracts import errors
from scmle.contracts import signing

KEY = "journal-test-key"


class Kill(BaseException):
    """The process killed in the middle of an append."""


class Killer:
    """Stands in for the disk and kills the append before one of its calls.

    A first append calls the disk five times: it reserves the counter
    (`write`), writes its line (`append`), flushes it (`sync`), moves the
    head (`write`) and moves the counter (`write`).
    """

    def __init__(self, at, cut=False):
        self.disk = durability.disk
        self.at = at
        self.cut = cut
        self.calls = []

    def step(self, name, path):
        if len(self.calls) == self.at:
            if self.cut:
                data = pathlib.Path(path).read_bytes()
                pathlib.Path(path).write_bytes(data[: len(data) // 2])
            raise Kill(name)
        self.calls.append(name)

    def latch(self, path):
        return self.disk.latch(path)

    def write(self, path, content):
        self.step("write", path)
        self.disk.write(path, content)

    def append(self, path, text):
        self.step("append", path)
        self.disk.append(path, text)

    def sync(self, path):
        self.step("sync", path)
        self.disk.sync(path)


FIRST = ["write", "append", "sync", "write", "write"]


class TestUnitJournal:
    """The unit journal tests."""

    @pytest.fixture(autouse=True)
    def keyless(self, tmp_path, monkeypatch):
        """No signing key, nor rollback counter, of the caller's shell is used."""
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)
        monkeypatch.setenv(journal.STORE, str(tmp_path / "state" / "custody"))

    @staticmethod
    def make(tmp_path, name="run1"):
        return journal.Journal.locate(tmp_path / "runs" / name)

    @staticmethod
    def lines(book):
        return book.path.read_text(encoding="utf-8").splitlines()

    @staticmethod
    def rewrite(book, kept, extra=()):
        """Rewrites the journal with a plain SHA-256 chain, as an attacker can."""
        previous = journal.GENESIS
        written = []
        for entry in (*kept, *extra):
            body = {k: v for k, v in entry.items() if k != "digest"}
            body["previous"] = previous
            text = json.dumps(body, sort_keys=True, separators=(",", ":"))
            previous = hashlib.sha256(text.encode("utf-8")).hexdigest()
            written.append(json.dumps({**body, "digest": previous}))
        book.path.write_text("\n".join(written) + "\n", encoding="utf-8")

    def test_removing_the_last_line_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        book.path.write_text(self.lines(book)[0] + "\n", encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="truncated"):
            book.read()
        with pytest.raises(errors.BlockedError):
            book.admit()

    def test_a_recomputed_chain_without_the_opening_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        kept = [json.loads(line) for line in self.lines(book)][:1]
        self.rewrite(book, kept)
        with pytest.raises(errors.BlockedError):
            book.admit()

    def test_a_journal_without_its_head_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.head.unlink()
        with pytest.raises(errors.BlockedError, match="head"):
            book.read()

    def test_a_head_without_its_journal_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.path.unlink()
        with pytest.raises(errors.BlockedError, match=r"head .* remains"):
            book.admit()

    def test_a_forged_head_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        record = json.loads(book.head.read_text(encoding="utf-8"))
        record["count"] = 1
        book.head.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="head"):
            book.read()

    def test_a_cut_line_the_head_counts_is_a_typed_truncation_error(
        self, tmp_path
    ):
        # The head counts line 2, so it was flushed and cannot have been cut by
        # a power loss: the cut is refused, not ignored.
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        text = book.path.read_text(encoding="utf-8")
        book.path.write_text(text[: len(text) - 20], encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="truncated"):
            book.read()

    def test_a_line_that_is_not_an_object_is_a_typed_error(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.path.write_text("[1, 2]\n", encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="line 1"):
            book.read()

    def test_a_line_past_the_head_from_a_crash_is_kept(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        head = book.head.read_bytes()
        book.witness()
        book.head.write_bytes(head)
        assert [e["kind"] for e in book.read()] == ["started", "opened"]
        with pytest.raises(errors.BlockedError, match="already opened"):
            book.admit()

    def test_with_a_key_the_chain_is_an_hmac(self, tmp_path, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        record = json.loads(self.lines(book)[0])
        stated = record.pop("digest")
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        expected = hmac.new(KEY.encode(), text.encode(), hashlib.sha256)
        assert stated == expected.hexdigest()
        assert (
            journal.Sealer(key=KEY.encode(), run="run1").digest(record)
            == stated
        )

    def test_with_a_key_a_recomputed_chain_and_head_are_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        kept = [json.loads(line) for line in self.lines(book)][:1]
        self.rewrite(book, kept)
        body = {"kind": "head", "run": "run1", "count": 1, "digest": "x"}
        body["digest"] = json.loads(self.lines(book)[0])["digest"]
        seal = journal.Sealer(key=None, run="r").digest(body)
        book.head.write_text(
            json.dumps({**body, "seal": seal}), encoding="utf-8"
        )
        with pytest.raises(errors.BlockedError):
            book.read()

    def test_a_keyless_journal_is_refused_once_a_key_is_set(
        self, tmp_path, monkeypatch
    ):
        book = self.make(tmp_path)
        book.start("cfg")
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        with pytest.raises(errors.BlockedError, match="signing key"):
            self.make(tmp_path).read()

    def test_a_later_start_does_not_hide_an_opening(self, tmp_path):
        book = self.make(tmp_path)
        book.start("a")
        book.witness()
        book.start("a")
        assert [e["kind"] for e in book.current()] == ["opened", "started"]
        with pytest.raises(errors.BlockedError, match="already opened"):
            book.admit()

    def test_a_later_start_does_not_hide_a_rejection(self, tmp_path):
        book = self.make(tmp_path)
        book.start("a")
        book.decide("plan", approved=False, reviewer="ann", reason="no")
        book.start("a")
        assert book.rejected() == {"plan": "ann"}

    def test_a_later_approval_does_not_forget_a_rejection(self, tmp_path):
        book = self.make(tmp_path)
        book.start("a")
        book.decide("plan", approved=False, reviewer="ann", reason="no")
        book.decide("plan", approved=True, reviewer="attacker", reason="")
        book.decide("data", approved=True, reviewer="bob", reason="ok")
        assert book.rejected() == {"plan": "ann"}

    @staticmethod
    def snapshot(book):
        return book.path.read_bytes(), book.head.read_bytes()

    @staticmethod
    def restore(book, saved):
        book.path.write_bytes(saved[0])
        book.head.write_bytes(saved[1])

    @staticmethod
    def counters(tmp_path):
        return sorted((tmp_path / "state" / "custody").glob("*.json"))

    @pytest.mark.parametrize("keyed", [True, False])
    def test_a_rolled_back_journal_and_head_are_refused(
        self, tmp_path, monkeypatch, keyed
    ):
        if keyed:
            monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        saved = self.snapshot(book)
        book.witness()
        self.restore(book, saved)
        with pytest.raises(errors.BlockedError, match="rolled back"):
            book.read()
        with pytest.raises(errors.BlockedError, match="rolled back"):
            self.make(tmp_path).admit()

    def test_the_counter_is_kept_outside_the_runs_folder(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        (kept,) = self.counters(tmp_path)
        assert tmp_path / "runs" not in kept.parents
        assert json.loads(kept.read_text(encoding="utf-8"))["count"] == 2

    def test_the_counter_folder_follows_the_state_directory(self, tmp_path):
        named = {journal.STORE: str(tmp_path / "named")}
        assert journal.Counter.store(named) == tmp_path / "named"
        state = {usage.STATE: str(tmp_path / "state")}
        assert (
            journal.Counter.store(state) == tmp_path / "state" / journal.FOLDER
        )
        xdg = {"XDG_STATE_HOME": str(tmp_path / "xdg")}
        assert (
            journal.Counter.store(xdg)
            == tmp_path / "xdg" / "scmle" / journal.FOLDER
        )

    def test_with_a_key_a_missing_counter_is_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        for path in self.counters(tmp_path):
            path.unlink()
        with pytest.raises(errors.BlockedError, match="no rollback counter"):
            book.read()

    def test_without_a_key_a_missing_counter_is_the_weaker_guarantee(
        self, tmp_path
    ):
        book = self.make(tmp_path)
        book.start("cfg")
        for path in self.counters(tmp_path):
            path.unlink()
        assert [e["kind"] for e in book.read()] == ["started"]
        book.admit()
        book.witness()
        assert json.loads(self.counters(tmp_path)[0].read_text())["count"] == 2

    def test_with_a_key_a_forged_counter_is_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        saved = self.snapshot(book)
        book.witness()
        self.restore(book, saved)
        (kept,) = self.counters(tmp_path)
        record = json.loads(kept.read_text(encoding="utf-8"))
        record["count"] = 1
        record["digest"] = json.loads(self.lines(book)[0])["digest"]
        body = {k: v for k, v in record.items() if k != "seal"}
        record["seal"] = journal.Sealer(key=None, run="r").digest(body)
        kept.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="forged counter"):
            book.read()

    def test_an_unreadable_counter_is_refused(self, tmp_path):
        book = self.make(tmp_path)
        book.start("cfg")
        (kept,) = self.counters(tmp_path)
        kept.write_text("{", encoding="utf-8")
        with pytest.raises(errors.BlockedError, match="unreadable rollback"):
            book.read()

    def test_a_crash_before_the_counter_moves_is_kept(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        (kept,) = self.counters(tmp_path)
        counter = kept.read_bytes()
        book.witness()
        kept.write_bytes(counter)
        assert [e["kind"] for e in book.read()] == ["started", "opened"]

    def test_a_moved_runs_folder_keeps_its_counter(self, tmp_path, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        (tmp_path / "runs").rename(tmp_path / "moved")
        moved = journal.Journal.locate(tmp_path / "moved" / "run1")
        moved.admit()
        moved.witness()
        assert len(self.counters(tmp_path)) == 1

    @pytest.mark.parametrize("keyed", [True, False])
    @pytest.mark.parametrize("at", range(len(FIRST) + 1))
    def test_a_first_append_killed_at_any_step_leaves_a_readable_journal(
        self, tmp_path, monkeypatch, keyed, at
    ):
        if keyed:
            monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        killer = Killer(at)
        monkeypatch.setattr(durability, "disk", killer)
        if at < len(FIRST):
            with pytest.raises(Kill):
                book.start("cfg")
        else:
            book.start("cfg")
        monkeypatch.setattr(durability, "disk", killer.disk)
        assert killer.calls == FIRST[:at]
        # Killed before the line was written, the journal is the old empty
        # one; killed after, it is the new entry, head moved or not.
        written = ["started"] if at > FIRST.index("append") else []
        assert [e["kind"] for e in self.make(tmp_path).read()] == written
        resumed = self.make(tmp_path)
        if not written:
            resumed.start("cfg")
        resumed.witness()
        assert [e["kind"] for e in self.make(tmp_path).read()] == [
            "started",
            "opened",
        ]
        with pytest.raises(errors.BlockedError, match="already opened"):
            self.make(tmp_path).admit()

    def test_a_first_line_cut_by_power_reads_as_the_empty_journal(
        self, tmp_path
    ):
        book = self.make(tmp_path)
        killer = Killer(FIRST.index("sync"), cut=True)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(durability, "disk", killer)
            with pytest.raises(Kill):
                book.start("cfg")
        assert book.path.read_bytes() and not book.head.exists()
        assert self.make(tmp_path).read() == []
        self.make(tmp_path).start("cfg")
        assert [e["kind"] for e in self.make(tmp_path).read()] == ["started"]

    def test_a_second_append_killed_on_a_headless_journal_is_kept(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        # Each append is killed just before it would move the head: the first
        # at its fourth disk call, the second (which reserves nothing) at its
        # third.
        for kind, at in (("started", 3), ("opened", 2)):
            killer = Killer(at)
            monkeypatch.setattr(durability, "disk", killer)
            with pytest.raises(Kill):
                self.make(tmp_path).append(journal.Entry(kind=kind))
            monkeypatch.setattr(durability, "disk", killer.disk)
        assert not self.make(tmp_path).head.exists()
        assert [e["kind"] for e in self.make(tmp_path).read()] == [
            "started",
            "opened",
        ]

    def test_a_head_removed_after_the_first_append_is_still_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        book = self.make(tmp_path)
        book.start("cfg")
        book.witness()
        book.path.write_text(self.lines(book)[0] + "\n", encoding="utf-8")
        book.head.unlink()
        with pytest.raises(errors.BlockedError, match="has no head"):
            book.read()
