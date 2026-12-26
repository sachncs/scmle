"""The ledger head kept outside the run directory (STAT-3).

A hash chain cannot show that its last rows were never deleted: a prefix of
a valid chain is valid, and an empty run directory holds no chain at all. So
deleting the tail of ``hypothesis_ledger.jsonl``, or starting the same
charter on the same data in a new run directory, would hand the analyst the
full exploration wealth again, and the online rule's guarantee would hold per
attempt only.

The anchor closes that gap. After every row the ledger writes its head and
row count to a file in a folder outside the run directory (the folder that
holds the run directories, beside the record of spent confirmation sets in
`usage`), keyed by the charter hash and the exploration data. When the run's
ledger is opened again its chain must pass through the anchored head:

- a chain shorter than the anchored head (a truncated file, a deleted file
  or a new run directory) is refused and the refusal logged;
- a chain whose row at the anchored position carries another hash (a
  replaced file) is refused and logged;
- a chain longer than the anchored head by rows that extend it is accepted
  and re-anchored: the ledger writes the row before the anchor, so an
  interrupted write leaves the file ahead of its anchor, never behind.

Threat model: an adaptive analyst who uses only the ledger API, or who edits
or deletes files inside the run directory. Someone who also rewrites the
anchor folder can still forge a fresh budget; the anchor is tamper-evidence
across run directories on one machine, not protection from an adversary
with write access to every copy of the head.
"""

import json
import logging
from pathlib import Path
from typing import Any

from scmle import durability
from scmle.assurance.ledger.ledger import chain
from scmle.assurance.ledger.ledger import records

logger = logging.getLogger(__name__)


class Anchor:
    """The anchored head of one charter's ledger on one exploration set.

    Attributes:
        path: The anchor file.
        ledger: The ledger file the anchor belongs to, named in refusals.
    """

    FOLDER = ".ledger_heads"

    def __init__(self, path: Path, ledger: Path) -> None:
        """Binds the anchor file; use `place` to build one.

        Args:
            path: The anchor file.
            ledger: The run's ledger file.
        """
        self.path = path
        self.ledger = ledger

    @classmethod
    def place(
        cls,
        registry: str | Path,
        run_dir: str | Path,
        charter_hash: str,
        data: str,
    ) -> "Anchor":
        """Builds the anchor of a run, outside its run directory.

        Args:
            registry: Folder outside the run directory that keeps the heads
                (the pipeline passes the folder holding its run
                directories).
            run_dir: The run directory.
            charter_hash: Hash of the governing charter.
            data: Fingerprint of the exploration rows (`usage.fingerprint`).

        Returns:
            The anchor in ``<registry>/.ledger_heads/<key>.json``, keyed by
            the charter hash and the data.

        Raises:
            LedgerError: If the anchor folder lies inside the run directory,
                where deleting the run directory would delete it too.
        """
        folder = Path(registry).resolve() / cls.FOLDER
        run = Path(run_dir).resolve()
        if folder == run or run in folder.parents:
            raise records.LedgerError(
                f"the ledger head must be anchored outside the run directory "
                f"{run}, not in {folder}"
            )
        key = records.digest({"charter_hash": charter_hash, "data": data})
        return cls(folder / f"{key}.json", run / records.FILE_NAME)

    def read(self) -> dict[str, Any] | None:
        """Reads the anchored head.

        Returns:
            The stored record (``head``, ``rows``, ``ledger``), or None when
            nothing was anchored yet.

        Raises:
            LedgerError: If the anchor file is unreadable or malformed; the
                budget is then not reset.
        """
        if not self.path.exists():
            return None
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            head = str(stored["head"])
            rows = int(stored["rows"])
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
        return {"head": head, "rows": rows, "ledger": stored.get("ledger")}

    def write(self, ledger: chain.Chain) -> None:
        """Records the chain's head and row count, atomically.

        Args:
            ledger: The chain whose head is recorded.
        """
        if not ledger.rows:
            return
        record = {
            "head": ledger.head,
            "rows": len(ledger.rows),
            "ledger": str(self.ledger),
        }
        text = json.dumps(record, sort_keys=True) + "\n"
        durability.write(self.path, text.encode("utf-8"))

    def verify(self, ledger: chain.Chain) -> None:
        """Requires the chain to pass through the anchored head.

        With nothing anchored yet the chain's head is anchored now. A chain
        that extends the anchored head is re-anchored at its own head.

        Args:
            ledger: The chain as loaded from the run directory (empty when
                the run directory holds no ledger).

        Raises:
            LedgerError: If the chain is shorter than the anchored head or
                does not carry the anchored hash at its anchored position;
                the refusal is logged.
        """
        stored = self.read()
        if stored is None:
            self.write(ledger)
            return
        expected, count = stored["head"], stored["rows"]
        if len(ledger.rows) < count:
            logger.error(
                "refusing the ledger %s: its chain has %d rows, shorter than "
                "the head anchored at row %d by %s",
                self.ledger,
                len(ledger.rows),
                count,
                stored["ledger"],
            )
            raise records.LedgerError(
                f"the ledger chain has {len(ledger.rows)} rows, shorter than "
                f"the head anchored at row {count} for this charter and data "
                f"(ledger {stored['ledger']}): rows were removed or a new run "
                "directory was used; the exploration budget is not reset"
            )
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
