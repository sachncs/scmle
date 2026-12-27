"""The ledger head of a data identity, kept in the ledger home (STAT-3).

A hash chain cannot show that its last rows were never deleted: a prefix of
a valid chain is valid, and an empty run directory holds no chain at all. So
deleting the tail of ``hypothesis_ledger.jsonl``, or starting an analysis of
the same data in a new run directory, would hand the analyst the full
exploration wealth again, and the online rule's guarantee would hold per
attempt only.

The anchor closes that gap. After every row the ledger writes its head, its
row count, its rule and the rule's state to ``head.json`` in the identity's
folder of the ledger home (`home.Home`: a per-user folder outside every
output folder), keyed by the data identity (`Anchor.identify`): the custody
content hash of the registered dataset, the target and the task. The key
holds nothing the analyst chooses per attempt. The charter, its seed (which
also moves the carve, so the exploration rows themselves change), the run
directory and the output folder are left out, so every analysis of the same
data on the same question spends one exploration budget.

The identity's ledger is a chain of run ledgers, one per run directory. The
anchor names the current one and lists the earlier ones (``segments``):

- a run directory with no ledger, on an identity already anchored,
  continues the budget: its ledger's ``open`` row carries the rule's state
  at the anchored head and that head's hash (``carried``), so its first
  hypothesis gets the level and wealth the last one left (`carry`). A new
  seed or charter on the same data continues it the same way. A rule or
  level other than the anchored one is refused, since a state carried into
  another rule bounds nothing;
- the current ledger reopened with a chain shorter than the anchored head (a
  truncated file, or the file deleted from its own run directory) is
  refused and the refusal logged;
- a chain whose row at the anchored position carries another hash (a
  replaced file) is refused and logged;
- an earlier ledger reopened after a later run continued the budget, or a
  ledger that does not carry the anchored head, the rule's state there and
  the anchored rule (one written by hand with a fresher state), is refused
  and logged, so the chain never forks;
- a chain longer than the anchored head by rows that extend it is accepted
  and re-anchored: the ledger writes the row before the anchor, so an
  interrupted write leaves the file ahead of its anchor, never behind.

Threat model: an adaptive analyst who uses the product's API (and only it)
with the configured ledger home, and who may edit, truncate or delete any
file inside a run directory or an output folder, start new run directories
and output folders, reseed or rewrite the charter. Someone who also rewrites
the ledger home can still forge a fresh budget; the anchor is
tamper-evidence across runs on one machine, not protection from an
adversary with write access to every copy of the head.
"""

import json
import logging
from pathlib import Path
from typing import Any

from scmle import durability
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import chain
from scmle.assurance.ledger.ledger import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

# The anchor file in the identity's folder of the ledger home.
HEAD = "head.json"


class Identity:
    """The data identity that keys a ledger anchor.

    A base without state of its own; `Anchor` holds the anchored ledger.
    """

    __slots__ = ()

    @classmethod
    def identify(cls, data: str, target: str, task: str) -> str:
        """Builds the data identity that keys the anchor.

        Args:
            data: Content hash of the registered dataset, as custody
                records it (`custody.manifest.Digests.data`); it covers
                every row before the carve, so it does not move with the
                seed.
            target: Name of the target column.
            task: The resolved task's value (``regression``,
                ``binary_classification`` ...).

        Returns:
            The SHA-256 digest of the three, the same for every charter,
            seed, run directory and output folder that analyses this data.
        """
        return signing.Signer.digest(
            {"data": data, "target": target, "task": task}
        )


class Anchor(Identity):
    """The anchored head of the chain of ledgers kept for a data identity.

    Attributes:
        path: The anchor file.
        ledger: The ledger file the anchor belongs to, named in refusals.
        segments: The earlier ledgers of the identity, oldest first, each
            with its head, row count and charter.
    """

    @classmethod
    def place(
        cls,
        registry: str | Path,
        run_dir: str | Path,
        identity: str | None,
    ) -> "Anchor":
        """Builds the anchor of a run, outside its run directory.

        Args:
            registry: The ledger home (`home.Home.locate`), outside every
                run directory.
            run_dir: The run directory.
            identity: The data identity (`identify`); None is refused.

        Returns:
            The anchor in ``<registry>/<identity>/head.json``.

        Raises:
            LedgerError: If the identity is missing, since a head kept under
                any per-attempt key would let a new attempt start with the
                full budget (the refusal is logged), or if the anchor folder
                lies inside the run directory, where deleting the run
                directory would delete it too.
        """
        if not identity:
            logger.error(
                "refusing to anchor the ledger of %s without a data identity",
                run_dir,
            )
            raise records.LedgerError(
                "anchoring the ledger head needs the data identity "
                "(Anchor.identify: the custody content hash of the registered "
                "data, the target and the task)"
            )
        folder = Path(registry).resolve() / identity
        run = Path(run_dir).resolve()
        if folder == run or run in folder.parents:
            raise records.LedgerError(
                f"the ledger head must be anchored outside the run directory "
                f"{run}, not in {folder}"
            )
        return cls(folder / HEAD, run / records.FILE_NAME)

    def __init__(self, path: Path, ledger: Path) -> None:
        """Binds the anchor file; use `place` to build one.

        Args:
            path: The anchor file.
            ledger: The run's ledger file.
        """
        self.path = path
        self.ledger = ledger
        self.segments: list[dict[str, Any]] = []

    def read(self) -> dict[str, Any] | None:
        """Reads the anchored head.

        Returns:
            The stored record (``head``, ``rows``, ``ledger``, ``charter``,
            ``rule``, ``state``, ``segments``), or None before any anchor.

        Raises:
            LedgerError: If the anchor file is unreadable or malformed; the
                budget is then not reset.
        """
        if not self.path.exists():
            return None
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            record = {
                "head": str(stored["head"]),
                "rows": int(stored["rows"]),
                "ledger": str(stored["ledger"]),
                "charter": stored["charter"],
                "rule": dict(stored["rule"]),
                "state": dict(stored["state"]),
                "segments": [dict(part) for part in stored["segments"]],
            }
            online_fdr.State.decode(record["state"])
        except (OSError, ValueError, KeyError, TypeError) as failure:
            logger.exception(
                "the ledger anchor %s is unreadable; refusing to open the "
                "ledger",
                self.path,
            )
            raise records.LedgerError(
                f"the ledger anchor {self.path} is unreadable ({failure}); "
                "the exploration budget is not reset"
            ) from failure
        return record

    def write(self, ledger: chain.Chain) -> None:
        """Records the chain's head, rows, charter, rule and state, atomically.

        Args:
            ledger: The chain whose head is recorded.
        """
        if not ledger.rows or ledger.config is None:
            return
        record = {
            "head": ledger.head,
            "rows": len(ledger.rows),
            "ledger": str(self.ledger),
            "charter": ledger.header.get("charter_hash"),
            "rule": ledger.config.encode(),
            "state": ledger.state.encode(),
            "segments": self.segments,
        }
        text = json.dumps(record, sort_keys=True) + "\n"
        durability.disk.write(self.path, text.encode("utf-8"))

    def carry(self, config: online_fdr.Settings) -> dict[str, Any] | None:
        """Gives what a new ledger of this identity continues from.

        Args:
            config: The rule the new ledger is opened with.

        Returns:
            None when nothing is anchored yet (the ledger starts with the
            full budget), otherwise the anchored head's hash (``previous``)
            and the rule's state there (``state``), for its ``open`` row.

        Raises:
            LedgerError: If the anchored ledger is this run's own, so its
                file was deleted from the run directory, or it was opened
                with another rule or level; either refusal is logged.
        """
        stored = self.read()
        if stored is None:
            return None
        if stored["ledger"] == str(self.ledger):
            self.shorter(0, stored)
        if stored["rule"] != config.encode():
            logger.error(
                "refusing the ledger %s: this data identity's budget runs "
                "under the rule %s, not %s",
                self.ledger,
                stored["rule"],
                config.encode(),
            )
            raise records.LedgerError(
                f"this data identity's exploration budget runs under the rule "
                f"{stored['rule']}; a ledger under {config.encode()} cannot "
                "continue it, and the budget is not reset"
            )
        return {"previous": stored["head"], "state": stored["state"]}

    def shorter(self, rows: int, stored: dict[str, Any]) -> None:
        """Refuses a chain shorter than the anchored head, and logs it.

        Args:
            rows: Rows of the chain read from the run directory.
            stored: The anchored record.

        Raises:
            LedgerError: Always.
        """
        count = stored["rows"]
        logger.error(
            "refusing the ledger %s: its chain has %d rows, shorter than "
            "the head anchored at row %d for this data identity by %s "
            "under charter %s",
            self.ledger,
            rows,
            count,
            stored["ledger"],
            stored["charter"],
        )
        raise records.LedgerError(
            f"the ledger chain has {rows} rows, shorter than the head "
            f"anchored at row {count} for this data identity (ledger "
            f"{stored['ledger']}, charter {stored['charter']}): rows were "
            "removed; the exploration budget is not reset"
        )

    def verify(self, ledger: chain.Chain) -> None:
        """Requires the chain to pass through, or continue, the anchored head.

        With nothing anchored yet the chain's head is anchored now. A chain
        that continues the anchored head of another ledger (its ``open``
        row carries that head) becomes the identity's current ledger, the
        other one a segment. A chain that extends the anchored head is
        re-anchored at its own head.

        Args:
            ledger: The chain as loaded from the run directory, or as just
                created there.

        Raises:
            LedgerError: If the chain is shorter than the anchored head of
                its own ledger, does not carry the anchored hash at its
                anchored position, or belongs to another ledger that does
                not continue the anchored head; the refusal is logged.
        """
        stored = self.read()
        if stored is None:
            self.write(ledger)
            return
        self.segments = stored["segments"]
        if stored["ledger"] != str(self.ledger):
            self.follow(ledger, stored)
            return
        count = stored["rows"]
        if len(ledger.rows) < count:
            self.shorter(len(ledger.rows), stored)
        expected = stored["head"]
        if ledger.rows[count - 1]["hash"] != expected:
            logger.error(
                "refusing the ledger %s: row %d does not carry the anchored "
                "head %s",
                self.ledger,
                count - 1,
                expected,
            )
            raise records.LedgerError(
                f"the ledger chain does not pass through the head anchored "
                f"at row {count}: the file was replaced"
            )
        if len(ledger.rows) > count:
            logger.warning(
                "the ledger %s extends %d rows past its anchored head (an "
                "interrupted write); re-anchoring it",
                self.ledger,
                len(ledger.rows) - count,
            )
            self.write(ledger)

    def follow(self, ledger: chain.Chain, stored: dict[str, Any]) -> None:
        """Makes a ledger that continues the anchored head the current one.

        Args:
            ledger: A chain of another ledger than the anchored one.
            stored: The anchored record.

        Raises:
            LedgerError: If its ``open`` row does not carry the anchored
                head, the rule's state at that head and the anchored rule
                (an earlier ledger reopened after a later run continued the
                budget, one started apart from it, or one written by hand
                with a fresher state); logged.
        """
        carried = ledger.header.get("carried")
        if (
            not isinstance(carried, dict)
            or carried.get("previous") != stored["head"]
            or carried.get("state") != stored["state"]
            or ledger.header.get("rule") != stored["rule"]
        ):
            logger.error(
                "refusing the ledger %s: this data identity's budget "
                "continues in %s, and this ledger does not carry its head",
                self.ledger,
                stored["ledger"],
            )
            raise records.LedgerError(
                f"this data identity's exploration budget continues in "
                f"{stored['ledger']}; the ledger {self.ledger} does not carry "
                "its head, so it cannot add to the budget"
            )
        self.segments = [
            *stored["segments"],
            {key: stored[key] for key in ("ledger", "head", "rows", "charter")},
        ]
        logger.info(
            "the ledger %s continues this data identity's budget from %s",
            self.ledger,
            stored["ledger"],
        )
        self.write(ledger)
