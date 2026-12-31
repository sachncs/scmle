"""The custody journal: what a run did that its own files cannot unsay.

A run records its start, every checkpoint verdict and the opening of its
locked test set in `<runs>/custody/<run id>.jsonl`, outside the run
directory. Deleting `evaluation.json` or editing `config.json` (with its
hashes recomputed) therefore cannot make a resumed run open the same test
rows again, and deleting `events.jsonl` cannot forget a rejection.

The lines are chained: each states the digest of the one before and its own.
With a signing key set (`SCMLE_SIGNING_KEY`, `scmle.contracts.signing`) a
digest is an HMAC-SHA256, so nobody without the key can recompute the chain
after an edit. The head of the chain (the line count and the last digest,
sealed the same way) is kept beside it in `<run id>.head`, so removing the
last lines, or the whole chain recomputed without its head, is refused too.
A later `started` entry, or a later approval, never hides an opening or a
rejection recorded before it.

Rollback: every append also moves a monotonic counter (the line count and
last digest, sealed the same way) kept outside the runs folder, in the
folder `Counter.store` names: `$SCMLE_CUSTODY`, else ``custody`` under the scmle
state directory (`$SCMLE_STATE`, else ``$XDG_STATE_HOME/scmle``, else
``~/.local/state/scmle``), as the confirmation register does
(`scmle.assurance.ledger.usage`). A counter is filed under the digest of the
journal's first line, so it follows a journal whose runs folder is moved.
Putting back an older `.jsonl` and `.head` pair, both consistent, leaves the
chain shorter than its counter, and the journal is refused as rolled back.

This is tamper-evident custody on one machine. Without a key the chain, its
head and its counter are plain SHA-256, which a process that can write the
files can recompute together; only the key makes that detectable. The
guarantees therefore differ:

* With a key, an edited, truncated, recomputed or rolled-back journal is
  refused, and so is one whose counter is missing (fail closed: a counter
  folder that moved, or a journal written before counters existed, is
  refused on resume).
* Without a key, a plain restore of older files is still refused while the
  counter remains, but a missing counter is accepted (so journals written
  before counters existed keep working), and recomputing the chain gives it
  a new first digest and so a fresh counter.

Even with a key, a process with the user's privileges can delete the
journal and the run together (which leaves nothing to resume), or roll back
the journal and its counter together; nothing off the machine anchors them.

Power loss: an append writes its line, flushes it and only then moves the
head. A power cut before the flush can keep a prefix of the line with no
newline. That line was never flushed or counted by the head, so nothing
acknowledged it: `Journal.read` ignores it (and still refuses when the head
counts it, since a counted line was flushed and cannot be cut), and the
next `Journal.append` truncates the file to its last newline before writing,
so the new line never joins the fragment.

First append: before the first line exists there is no head to move, so a
crash after the line is written and before its head moves would leave lines
with no head, which reads as a deleted head. The first append therefore
reserves its counter before it writes: a sealed counter record with count 0
naming the first line's digest (`Counter.reserve`). A journal with no head
is read only while its counter is that reservation (`Counter.reserved`); no
append on it ever returned, since a returning append moves the head and then
the counter past the reservation. A crash at any step of the first append so
leaves either the old empty journal or the new entry, never a lost journal.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
import os
import pathlib
from typing import cast
from typing import Required
from typing import Self
from typing import TypedDict

from scmle import durability
from scmle.assurance.ledger import usage
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import signing

logger = logging.getLogger(__name__)
FOLDER = "custody"
GENESIS = hashlib.sha256(b"scmle.custody.journal").hexdigest()
# The kind of the sealed head record; no journal line has it, so a line's
# digest can never stand in for a head's seal.
HEAD = "head"
# The kind of a sealed rollback counter, which neither a line nor a head has.
COUNTER = "counter"
# Environment variable naming the rollback counters' folder itself.
STORE = "SCMLE_CUSTODY"


class Entry(TypedDict, total=False):
    """One journal line.

    Attributes:
        kind: `started`, `decided`, `opened` or `refused`, where
            `refused` records an enrolled stage's attempt to mint, bind
            or open the locked test set, with its `reason`.
        run: The run id.
        time: When, as ISO 8601 UTC.
        previous: The digest of the line before, or `GENESIS`.
        digest: This line's digest (absent while it is hashed).
        config: The configuration hash a run started with.
        gate: The state a checkpoint reviewed.
        approved: Whether the checkpoint approved.
        reviewer: Who decided.
        reason: Why.
    """

    kind: Required[str]
    run: str
    time: str
    previous: str
    digest: str
    config: str
    gate: str
    approved: bool
    reviewer: str
    reason: str


class Record(TypedDict, total=False):
    """A sealed head or rollback counter.

    Attributes:
        kind: `HEAD` or `COUNTER`.
        run: The run id.
        journal: The digest of the journal's first line (counters only).
        count: How many lines the chain had.
        digest: The digest of its last line.
        seal: The digest of the other fields.
    """

    kind: str
    run: str
    journal: str
    count: int
    digest: str
    seal: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sealer:
    """Digests journal lines and seals heads and counters under one key.

    Attributes:
        key: The signing key; with one a digest is an HMAC-SHA256, which
            cannot be recomputed without it. None for plain SHA-256.
        run: The run id the heads and counters belong to.
    """

    key: bytes | None = dataclasses.field(repr=False)
    run: str

    def digest(self, entry: Entry | Record) -> str:
        """Hashes one entry, or a head record, as canonical JSON.

        Args:
            entry: The entry without its `digest`.

        Returns:
            The 64-character hex digest.
        """
        text = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        if self.key is None:
            return hashlib.sha256(text.encode("utf-8")).hexdigest()
        return hmac.new(
            self.key, text.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    def seal(self, body: Record) -> Record:
        """Seals a head or counter record with its digest.

        Args:
            body: The record without its `seal`.

        Returns:
            The record, with its `seal`.
        """
        return body | Record(seal=self.digest(body))

    def head(self, count: int, last: str) -> Record:
        """The sealed head record of a chain.

        Args:
            count: How many lines the chain has.
            last: The digest of its last line.

        Returns:
            The record, with its `seal`.
        """
        return self.seal(
            Record(kind=HEAD, run=self.run, count=count, digest=last)
        )

    def counter(self, first: str, count: int, last: str) -> Record:
        """The sealed rollback counter record of a chain.

        Args:
            first: The digest of its first line.
            count: How many lines it has.
            last: The digest of its last line.

        Returns:
            The record, with its `seal`.
        """
        body = Record(
            kind=COUNTER, run=self.run, journal=first, count=count, digest=last
        )
        return self.seal(body)


class Counter:
    """The monotonic line count of one journal, kept outside its runs folder.

    Attributes:
        folder: The folder holding the counters (`store`).
        sealer: What the counter is sealed with, naming the run.
    """

    def __init__(self, folder: pathlib.Path, sealer: Sealer) -> None:
        """Names the counters of a run.

        Args:
            folder: The folder holding the counters.
            sealer: What the counter is sealed with, naming the run.
        """
        self.folder = folder
        self.sealer = sealer

    @classmethod
    def place(cls, location: str | pathlib.Path | None, sealer: Sealer) -> Self:
        """Names the counters of a run in a folder, or in `store()`.

        Args:
            location: The counters' folder; `store()` when None.
            sealer: What the counter is sealed with, naming the run.

        Returns:
            The counter.
        """
        folder = cls.store() if location is None else pathlib.Path(location)
        return cls(folder, sealer)

    @staticmethod
    def store(environ: Mapping[str, str] | None = None) -> pathlib.Path:
        """Locates the rollback counters (module docstring, "Rollback").

        Args:
            environ: The environment variables; `os.environ` when omitted.

        Returns:
            `$SCMLE_CUSTODY`, else `FOLDER` under `$SCMLE_STATE`, else under
            ``$XDG_STATE_HOME/scmle``, else under ``~/.local/state/scmle``.
        """
        variables = os.environ if environ is None else environ
        if variables.get(STORE):
            return pathlib.Path(variables[STORE]).expanduser()
        if variables.get(usage.STATE):
            return pathlib.Path(variables[usage.STATE]).expanduser() / FOLDER
        if variables.get("XDG_STATE_HOME"):
            base = pathlib.Path(variables["XDG_STATE_HOME"]).expanduser()
        else:
            base = pathlib.Path.home() / ".local" / "state"
        return base / "scmle" / FOLDER

    def path(self, first: str) -> pathlib.Path:
        """The counter of the journal whose first line has a digest.

        Args:
            first: The digest of the journal's first line.

        Returns:
            The counter file.
        """
        return self.folder / f"{first}.json"

    def check(self, digests: list[str]) -> str | None:
        """Says why a chain is behind its counter (module docstring).

        Args:
            digests: The digest of every line, oldest first; not empty.

        Returns:
            None when the chain reaches its counter, or the counter is
            missing and there is no key; otherwise what is wrong.
        """
        path = self.path(digests[0])
        if not path.exists():
            return self.missing(path)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            # handled: returned as the reason the rollback counter fails
            return f"has an unreadable rollback counter at {path} ({error})"
        count = record.get("count") if isinstance(record, dict) else None
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            return f"has a malformed rollback counter at {path}"
        if record != self.sealer.counter(
            digests[0], count, str(record.get("digest"))
        ):
            return (
                f"has a forged counter at {path}, or one sealed under "
                "another signing key"
            )
        # A count of 0 is the first append's reservation: it was cut after
        # its head moved and before its counter did, so the head anchors.
        if count and (
            count > len(digests) or digests[count - 1] != record["digest"]
        ):
            return (
                f"was rolled back below its counter at {path} ({count} "
                f"lines recorded, {len(digests)} present)"
            )
        return None

    def missing(self, path: pathlib.Path) -> str | None:
        """Says why a missing counter is refused: only with a key.

        Args:
            path: Where the counter should be.

        Returns:
            None without a key (the weaker guarantee), else the reason.
        """
        if self.sealer.key is None:
            return None
        return (
            f"has no rollback counter at {path} (set {STORE} to the folder "
            "that holds it)"
        )

    def reserve(self, first: str) -> None:
        """Reserves the counter of a journal before its first line is written.

        Args:
            first: The digest of the first line about to be written.
        """
        self.move(first, 0, first)

    def reserved(self, digests: list[str]) -> bool:
        """Whether the counter is still the first append's reservation.

        Only then may a journal with lines have no head (module docstring,
        "First append"): no append on it has returned.

        Args:
            digests: The digest of every line, oldest first.

        Returns:
            True when the counter of the first line is its sealed
            reservation, False when it is missing, unreadable or anything
            else.
        """
        if not digests:
            return False
        path = self.path(digests[0])
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            logger.debug("no reserved counter at %s (%s)", path, error)
            return False
        return bool(record == self.sealer.counter(digests[0], 0, digests[0]))

    def move(self, first: str, count: int, last: str) -> None:
        """Moves the counter forward to a chain that `check` accepted.

        Args:
            first: The digest of its first line.
            count: How many lines it now has.
            last: The digest of its last line.
        """
        record = json.dumps(self.sealer.counter(first, count, last))
        durability.disk.write(self.path(first), record.encode("utf-8"))


class Lines:
    """The newline-ended lines of a journal file.

    A power loss can cut the last append before its flush, leaving a line
    with no newline that the sealed head never counted.

    Attributes:
        path: The journal file.
    """

    def __init__(self, path: pathlib.Path) -> None:
        """Initializes the lines over an existing journal file.

        Args:
            path: The journal file.
        """
        self.path = path

    def read(self) -> list[str]:
        """Every newline-ended line, ignoring a cut last line.

        Returns:
            The lines, oldest first, without their newlines.
        """
        text = self.path.read_text(encoding="utf-8")
        whole = text.rfind("\n") + 1
        if whole < len(text):
            logger.warning(
                "custody journal %s ends in a cut line after character %d, "
                "never flushed; it is ignored",
                self.path,
                whole,
            )
            text = text[:whole]
        return text.splitlines()

    def trim(self) -> None:
        """Cuts a line left without its newline, and flushes the cut.

        `Journal.append` calls it under the latch after `read` accepted the
        journal, so the cut line is one the head never counted. Without it
        the next line would be written after the fragment and read as one
        line that is not JSON.
        """
        if not self.path.exists():
            return
        with self.path.open("r+b") as handle:
            data = handle.read()
            whole = data.rfind(b"\n") + 1
            if whole == len(data):
                return
            logger.warning(
                "custody journal %s: truncating a cut line after byte %d "
                "before appending",
                self.path,
                whole,
            )
            handle.truncate(whole)
            handle.flush()
            os.fsync(handle.fileno())


class Chain:
    """Where a run's custody chain lives and how it is refused.

    Attributes:
        path: The journal file.
        head: The file holding the sealed head of the chain.
        run: The run id the entries belong to.
        sealer: What the chain is keyed and its head sealed with.
        counter: Its rollback counter, outside the runs folder.
    """

    def __init__(
        self,
        path: pathlib.Path,
        run: str,
        key: str | bytes | None = None,
        location: str | pathlib.Path | None = None,
    ) -> None:
        """Initializes the journal over a file that may not exist yet.

        Args:
            path: The journal file.
            run: The run id.
            key: The signing key; the configured one when None.
            location: The counters' folder; `store()` when None.
        """
        self.path = path
        self.head = path.with_suffix(".head")
        self.run = run
        self.sealer = Sealer(key=signing.Signer.keying(key), run=run)
        self.counter = Counter.place(location, self.sealer)

    @classmethod
    def locate(cls, directory: str | pathlib.Path) -> Self:
        """The journal of a run directory, kept beside it, not inside.

        Args:
            directory: The run directory.

        Returns:
            Its journal, keyed with the configured signing key.
        """
        run = pathlib.Path(directory)
        return cls(run.parent / FOLDER / f"{run.name}.jsonl", run.name)

    def refuse(
        self, why: str, line: int | None = None, note: str = ""
    ) -> errors.BlockedError:
        """The error for a journal that cannot be trusted.

        Args:
            why: What is wrong with it.
            line: The 1-based line at fault, if one is.
            note: Text added after the verdict.

        Returns:
            The error, naming the journal, the run and the line.
        """
        details: dict[str, str | int] = {"journal": str(self.path)}
        where = ""
        if line is not None:
            details["line"] = line
            where = f" line {line}"
        return errors.BlockedError(
            f"custody journal {self.path}{where} {why}; run {self.run} "
            f"cannot be resumed{note}",
            details,
        )


class Journal(Chain):
    """The keyed, anchored, hash-chained custody record of one run."""

    def anchor(self, digests: list[str]) -> None:
        """Checks the chain against its sealed head and rollback counter.

        Lines past the head are allowed: a crash between appending a line
        and moving the head leaves one, and it is chained like the rest. A
        journal with no head is read only while its counter is the first
        append's reservation (`Counter.reserved`).

        Args:
            digests: The digest of every line, oldest first.

        Raises:
            BlockedError: If the head is missing, unreadable or forged, the
                chain is shorter than it or does not reach its digest, or
                `Counter.check` finds the chain rolled back.
        """
        if not self.head.exists():
            if self.counter.reserved(digests):
                logger.warning(
                    "custody journal %s has no head; its first append was cut "
                    "before the head moved, and its reserved counter vouches",
                    self.path,
                )
                return
            raise self.refuse(f"has no head at {self.head}")
        try:
            record = json.loads(self.head.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise self.refuse(f"has an unreadable head ({error})") from error
        count = record.get("count") if isinstance(record, dict) else None
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise self.refuse("has a malformed head")
        if record != self.sealer.head(count, str(record.get("digest"))):
            raise self.refuse(
                "has a forged head, or one sealed under another signing key"
            )
        if count > len(digests) or digests[count - 1] != record["digest"]:
            raise self.refuse("was truncated or recomputed below its head")
        behind = self.counter.check(digests)
        if behind is not None:
            raise self.refuse(behind)

    def parse(self, number: int, line: str) -> Entry:
        """Parses one newline-ended line of the journal.

        Args:
            number: Its 1-based line number.
            line: Its text.

        Returns:
            The entry, with its `digest`.

        Raises:
            BlockedError: If the line is not a JSON object.
        """
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise self.refuse(
                "holds a line that is not JSON", number
            ) from error
        if not isinstance(entry, dict) or not isinstance(
            entry.get("kind"), str
        ):
            raise self.refuse("holds a line that is not an entry", number)
        return cast("Entry", entry)

    def read(self) -> list[Entry]:
        """Reads every entry and checks the chain and its head.

        A last line with no newline is ignored: an append cut by a power
        loss before its flush leaves one, and the head never counted it.
        `anchor` still refuses when the head counts that line, because a
        counted line was flushed and cannot have been cut.

        Returns:
            The entries, oldest first; empty when there is no journal, or
            when it holds only a cut first line and no head (the first
            append was cut before its flush). `admit` refuses an empty
            journal (whether or not its head remains).

        Raises:
            BlockedError: If an entry was edited, removed or reordered, the
                chain was truncated or recomputed below its head (a cut line
                the head counts included) or rolled back below its counter,
                the head or counter is forged (or, with a key, missing), or
                the journal was written under another signing key.
        """
        if not self.path.exists():
            return []
        rows = Lines(self.path).read()
        if not rows and not self.head.exists():
            return []
        entries: list[Entry] = []
        digests: list[str] = []
        previous = GENESIS
        for number, line in enumerate(rows, start=1):
            entry = self.parse(number, line)
            stated = entry.pop("digest", "")
            if (
                entry.get("previous") != previous
                or self.sealer.digest(entry) != stated
            ):
                raise self.refuse(
                    "was edited",
                    number,
                    " (a journal written under another signing key reads as "
                    "edited)",
                )
            entries.append(entry)
            digests.append(stated)
            previous = stated
        self.anchor(digests)
        return entries

    def append(self, entry: Entry) -> None:
        """Adds one chained entry, flushes it, then moves the head to it.

        The first entry reserves its counter before it is written (module
        docstring, "First append").

        Args:
            entry: Its kind and data; the run, time and chain are added.
        """
        with durability.disk.latch(self.path):
            entries = self.read()
            Lines(self.path).trim()
            previous = self.sealer.digest(entries[-1]) if entries else GENESIS
            entry = entry.copy()
            entry["run"] = self.run
            entry["time"] = events.Event.stamp()
            entry["previous"] = previous
            stated = self.sealer.digest(entry)
            first = self.sealer.digest(entries[0]) if entries else stated
            if not entries:
                self.counter.reserve(first)
            sealed = entry.copy()
            sealed["digest"] = stated
            line = json.dumps(sealed)
            durability.disk.append(self.path, line + "\n")
            durability.disk.sync(self.path)
            head = json.dumps(self.sealer.head(len(entries) + 1, stated))
            durability.disk.write(self.head, head.encode("utf-8"))
            self.counter.move(first, len(entries) + 1, stated)

    def current(self) -> list[Entry]:
        """The entries that bind the run now.

        These are the latest `started` entry and every entry after it,
        preceded by every opening and rejection before it: a later start
        never forgets them, so a run id reused, or a start appended to the
        journal, cannot reopen the test set or lift a rejection.

        Returns:
            Those entries, oldest first, or an empty list when the run never
            started.
        """
        entries = self.read()
        starts = [i for i, e in enumerate(entries) if e["kind"] == "started"]
        if not starts:
            return []
        latest = starts[-1]
        kept = [
            e
            for e in entries[:latest]
            if e["kind"] == "opened"
            or (e["kind"] == "decided" and not e.get("approved", False))
        ]
        return kept + entries[latest:]

    def start(self, config: str) -> None:
        """Records that the run was created.

        Args:
            config: The configuration hash it was created with.
        """
        self.append(Entry(kind="started", config=config))

    def decide(
        self, gate: str, approved: bool, reviewer: str, reason: str
    ) -> None:
        """Records a checkpoint verdict.

        Args:
            gate: The state the checkpoint reviewed.
            approved: Whether it approved.
            reviewer: Who decided.
            reason: Why.
        """
        self.append(
            Entry(
                kind="decided",
                gate=gate,
                approved=approved,
                reviewer=reviewer,
                reason=reason,
            )
        )

    def witness(self) -> None:
        """Records that the locked test set is being opened."""
        self.append(Entry(kind="opened"))

    def rejected(self) -> dict[str, str]:
        """The gates the run's checkpoints ever rejected.

        A later approval does not lift a rejection here: without a key an
        approval line can be forged, so a rejected gate needs a checkpoint
        that reviews it on every resume.

        Returns:
            Each rejected gate mapped to the reviewer of its latest
            rejection.

        Raises:
            ArtifactError: If a `decided` line lacks its gate, verdict or
                reviewer, which `decide` always writes.
        """
        verdicts: dict[str, str] = {}
        for entry in self.current():
            if entry["kind"] != "decided":
                continue
            gate = entry.get("gate")
            approved = entry.get("approved")
            reviewer = entry.get("reviewer")
            if gate is None or approved is None or reviewer is None:
                logger.error("a decided custody line lacks a field")
                raise errors.ArtifactError(
                    "a decided custody journal line lacks its gate, verdict "
                    "or reviewer"
                )
            if not approved:
                verdicts[gate] = str(reviewer)
        return verdicts

    def admit(self) -> None:
        """Refuses to resume a run whose test set may have been opened.

        Raises:
            BlockedError: If the run has no custody record (it was copied,
                predates the journal, or the journal was deleted), the
                journal was edited or truncated, or the test set was ever
                opened under this run id.
        """
        entries = self.current()
        if not entries:
            left = (
                f" (its head {self.head} remains)" if self.head.exists() else ""
            )
            raise errors.BlockedError(
                f"run {self.run} has no custody record at {self.path}{left}; "
                "it cannot show its test set is still locked, so start a new "
                "run",
                {"journal": str(self.path)},
            )
        if any(entry["kind"] == "opened" for entry in entries):
            raise errors.BlockedError(
                f"the test set of run {self.run} was already opened; a "
                "resumed or edited run cannot score it again, so start a "
                "new run",
                {"journal": str(self.path)},
            )
