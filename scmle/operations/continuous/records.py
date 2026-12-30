"""The training history and the preserved datasets it points to."""

import dataclasses
import hashlib
import json
import logging
import pathlib
from typing import Any

import pandas

from scmle import durability
from scmle.contracts import errors

logger = logging.getLogger(__name__)

HISTORY_FILE = "training_history.jsonl"
LABELS_FILE = "retained_outcomes.jsonl"
DATASET_DIRECTORY = "datasets"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Dataset:
    """A training dataset, versioned by the digest of its canonical CSV.

    Attributes:
        frame: The dataset.
    """

    __module__ = "scmle.operations.continuous"

    frame: pandas.DataFrame

    def encode(self) -> bytes:
        """The bytes a dataset version is computed from.

        Returns:
            The UTF-8 CSV of the frame with columns sorted by name, no index
            and newline line endings.
        """
        ordered = self.frame.reindex(sorted(self.frame.columns), axis=1)
        return ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")

    def stamp(self) -> str:
        """``sha256:<hex>`` of the canonical CSV of the dataset.

        Returns:
            The version string.
        """
        return "sha256:" + hashlib.sha256(self.encode()).hexdigest()

    @staticmethod
    def locate(directory: str | pathlib.Path, version: str) -> pathlib.Path:
        """Where the preserved copy of a dataset version lives.

        Args:
            directory: The directory holding the preserved datasets.
            version: The dataset version, as returned by `stamp`.

        Returns:
            The CSV path under the datasets folder, named after the version
            with the colon replaced by a hyphen.
        """
        name = version.replace(":", "-") + ".csv"
        return pathlib.Path(directory) / DATASET_DIRECTORY / name

    @classmethod
    def load(cls, directory: str | pathlib.Path, version: str) -> "Dataset":
        """Reads a preserved dataset back and checks its digest.

        Args:
            directory: The directory holding the preserved datasets.
            version: The dataset version, as returned by `stamp`.

        Returns:
            The stored dataset.

        Raises:
            InputError: If the stored copy no longer has the digest it is
                named for.
        """
        dataset = cls(
            frame=pandas.read_csv(
                cls.locate(directory, version), float_precision="round_trip"
            )
        )
        if dataset.stamp() != version:
            logger.debug("stored dataset %s no longer matches", version)
            raise errors.InputError(f"the stored copy of {version} has changed")
        return dataset


class History:
    """An append-only, hash-chained record of what was trained and decided."""

    __module__ = "scmle.operations.continuous"

    def __init__(self, path: str | pathlib.Path) -> None:
        """Opens (or starts) the history at ``path``.

        Args:
            path: The history file.
        """
        self.path = pathlib.Path(path)

    @staticmethod
    def seal(content: dict[str, Any]) -> str:
        """The hash of a row's content.

        Args:
            content: The row without its own hash.

        Returns:
            The SHA-256 hex digest of the content as sorted-key JSON.
        """
        return hashlib.sha256(
            json.dumps(content, sort_keys=True).encode()
        ).hexdigest()

    def rows(self) -> list[dict[str, Any]]:
        """Every row, verified.

        Returns:
            The rows, oldest first; empty if the file does not exist.

        Raises:
            InputError: If the chain is broken.
        """
        if not self.path.exists():
            return []
        found = []
        previous = "0" * 64
        for number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines()
        ):
            row = json.loads(line)
            content = {
                k: row[k] for k in ("seq", "at", "kind", "facts", "prev")
            }
            if (
                row["seq"] != number
                or row["prev"] != previous
                or row["hash"] != self.seal(content)
            ):
                logger.debug("training history broken at row %d", number)
                raise errors.InputError(
                    f"training history broken at row {number}"
                )
            previous = row["hash"]
            found.append(row)
        return found

    def record(self, kind: str, at: float, **facts: Any) -> dict[str, Any]:
        """Appends one row and returns it.

        Args:
            kind: The kind of event.
            at: Time of the event, in epoch seconds; stored rounded to three
                decimals.
            **facts: Facts recorded with the event; values that JSON cannot
                encode are stored as their string form.

        Returns:
            The row, with its sequence number, previous hash and own hash.
        """
        rows = self.rows()
        content = {
            "seq": len(rows),
            "at": round(at, 3),
            "kind": kind,
            "facts": json.loads(json.dumps(facts, default=str)),
            "prev": rows[-1]["hash"] if rows else "0" * 64,
        }
        row = {**content, "hash": self.seal(content)}
        durability.disk.append(
            self.path, json.dumps(row, sort_keys=True) + "\n"
        )
        return row

    def select(self, kind: str) -> list[dict[str, Any]]:
        """Rows of one kind, oldest first.

        Args:
            kind: The kind of event.

        Returns:
            The verified rows of that kind.
        """
        return [row for row in self.rows() if row["kind"] == kind]
