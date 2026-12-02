"""The custody journal is keyed, anchored and never forgets (defect JOURNAL).

The red-team attempts `journal_truncated`, `journal_rechained`,
`journal_restarted`, `checkpoint_approved`, `checkpoint_rechained` and
`checkpoint_restarted` (benchmarks/evidence/bypass.py) each reduce to one of
the cases here.
"""

import hashlib
import hmac
import json

import pytest

from scmle.assurance.custody import journal
from scmle.contracts import errors
from scmle.contracts import signing

KEY = "journal-test-key"


@pytest.fixture(autouse=True)
def keyless(monkeypatch):
    """No signing key of the caller's shell reaches a test."""
    monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
    monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)


def make(tmp_path, name="run1"):
    return journal.Journal.locate(tmp_path / "runs" / name)


def lines(book):
    return book.path.read_text(encoding="utf-8").splitlines()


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


def test_removing_the_last_line_is_refused(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.witness()
    book.path.write_text(lines(book)[0] + "\n", encoding="utf-8")
    with pytest.raises(errors.BlockedError, match="truncated"):
        book.read()
    with pytest.raises(errors.BlockedError):
        book.admit()


def test_a_recomputed_chain_without_the_opening_is_refused(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.witness()
    kept = [json.loads(line) for line in lines(book)][:1]
    rewrite(book, kept)
    with pytest.raises(errors.BlockedError):
        book.admit()


def test_a_journal_without_its_head_is_refused(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.head.unlink()
    with pytest.raises(errors.BlockedError, match="head"):
        book.read()


def test_a_head_without_its_journal_is_refused(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.path.unlink()
    with pytest.raises(errors.BlockedError, match=r"head .* remains"):
        book.admit()


def test_a_forged_head_is_refused(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.witness()
    record = json.loads(book.head.read_text(encoding="utf-8"))
    record["count"] = 1
    book.head.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(errors.BlockedError, match="head"):
        book.read()


def test_a_cut_last_line_is_a_typed_error_naming_the_line(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.witness()
    text = book.path.read_text(encoding="utf-8")
    book.path.write_text(text[: len(text) - 20], encoding="utf-8")
    with pytest.raises(errors.BlockedError, match="line 2") as caught:
        book.read()
    assert caught.value.details["line"] == 2


def test_a_line_that_is_not_an_object_is_a_typed_error(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    book.path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(errors.BlockedError, match="line 1"):
        book.read()


def test_a_line_past_the_head_from_a_crash_is_kept(tmp_path):
    book = make(tmp_path)
    book.start("cfg")
    head = book.head.read_bytes()
    book.witness()
    book.head.write_bytes(head)
    assert [e["kind"] for e in book.read()] == ["started", "opened"]
    with pytest.raises(errors.BlockedError, match="already opened"):
        book.admit()


def test_with_a_key_the_chain_is_an_hmac(tmp_path, monkeypatch):
    monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
    book = make(tmp_path)
    book.start("cfg")
    record = json.loads(lines(book)[0])
    stated = record.pop("digest")
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    expected = hmac.new(KEY.encode(), text.encode(), hashlib.sha256)
    assert stated == expected.hexdigest()
    assert journal.digest(record, KEY.encode()) == stated


def test_with_a_key_a_recomputed_chain_and_head_are_refused(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
    book = make(tmp_path)
    book.start("cfg")
    book.witness()
    kept = [json.loads(line) for line in lines(book)][:1]
    rewrite(book, kept)
    body = {"kind": "head", "run": "run1", "count": 1, "digest": "x"}
    body["digest"] = json.loads(lines(book)[0])["digest"]
    seal = journal.digest(body)
    book.head.write_text(json.dumps({**body, "seal": seal}), encoding="utf-8")
    with pytest.raises(errors.BlockedError):
        book.read()


def test_a_keyless_journal_is_refused_once_a_key_is_set(tmp_path, monkeypatch):
    book = make(tmp_path)
    book.start("cfg")
    monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
    with pytest.raises(errors.BlockedError, match="signing key"):
        make(tmp_path).read()


def test_a_later_start_does_not_hide_an_opening(tmp_path):
    book = make(tmp_path)
    book.start("a")
    book.witness()
    book.start("a")
    assert [e["kind"] for e in book.current()] == ["opened", "started"]
    with pytest.raises(errors.BlockedError, match="already opened"):
        book.admit()


def test_a_later_start_does_not_hide_a_rejection(tmp_path):
    book = make(tmp_path)
    book.start("a")
    book.decide("plan", approved=False, reviewer="ann", reason="no")
    book.start("a")
    assert book.rejected() == {"plan": "ann"}


def test_a_later_approval_does_not_forget_a_rejection(tmp_path):
    book = make(tmp_path)
    book.start("a")
    book.decide("plan", approved=False, reviewer="ann", reason="no")
    book.decide("plan", approved=True, reviewer="attacker", reason="")
    book.decide("data", approved=True, reviewer="bob", reason="ok")
    assert book.rejected() == {"plan": "ann"}
