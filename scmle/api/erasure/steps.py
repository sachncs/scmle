"""The steps an erasure is made of, each one idempotent.

A plan is a list of steps written to disk before the first one runs. Each
step names its target and carries the evidence measured when it was planned
(file count, bytes and a SHA-256 over the files), so the receipt can say what
was removed after it is gone. `perform` may be called again after an
interruption: removing what is already gone, marking what is already marked
and purging rows that are already purged change nothing.
"""

import abc
import dataclasses
import hashlib
import io
import logging
import os
import pathlib
import shutil
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle import durability
from scmle.artifacts.bundle import layout
from scmle.artifacts.bundle import seal
from scmle.artifacts.bundle import tombstone
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import records
from scmle.contracts import signing
from scmle.data.readers import tabular
from scmle.deploy import release_state
from scmle.governance import registry
import scmle.pipeline.orchestrator
from scmle.storage import stores

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Order:
    """Who asked for an erasure and with what authority.

    Attributes:
        identifier: The erasure's id, written into every mark and audit row.
        reason: Why it was asked for.
        key: The signing key of the receipt and of retirement marks.
    """

    identifier: str
    reason: str
    key: bytes

    @staticmethod
    def text(value: object, name: str) -> str:
        """Checks a required text field of a request.

        Args:
            value: The field's value.
            name: Its name, for the error.

        Returns:
            The stripped text.

        Raises:
            InputError: If it is not text or is blank.
        """
        if not isinstance(value, str) or not value.strip():
            logger.debug("refused a blank request field: %s", name)
            raise errors.InputError(f"{name} must be non-empty text")
        return value.strip()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step(abc.ABC):
    """One idempotent action of an erasure plan.

    Each subclass registers itself under its `action`, so a stored plan
    names the class that rebuilds each step.

    Attributes:
        action: The name a stored plan gives the step's class.
        kinds: Every step class by its action.
        target: The absolute path the step acts on.
        evidence: What the target held when the step was planned.
    """

    action: ClassVar[str]
    kinds: ClassVar[dict[str, type["Step"]]] = {}
    target: str
    evidence: records.Layout = dataclasses.field(default_factory=dict)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a step class under its action.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        object.__init_subclass__(**kwargs)
        Step.kinds[cls.action] = cls

    @staticmethod
    def inventory(path: pathlib.Path) -> records.Layout:
        """Measures a file or a directory tree before it is erased.

        Args:
            path: The file or directory.

        Returns:
            `files`, `bytes` and `sha256`: for a file its own digest; for a
            directory a digest over each file's relative path and digest, in
            sorted order. A missing path measures as zero files.
        """
        if path.is_file():
            return {
                "files": 1,
                "bytes": path.stat().st_size,
                "sha256": tabular.Location.parse(path).digest(),
            }
        digest = hashlib.sha256()
        count = size = 0
        if path.is_dir():
            for found in sorted(p for p in path.rglob("*") if p.is_file()):
                relative = found.relative_to(path).as_posix()
                line = f"{relative}\0{tabular.Location.parse(found).digest()}\n"
                digest.update(line.encode("utf-8"))
                count += 1
                size += found.stat().st_size
        return {"files": count, "bytes": size, "sha256": digest.hexdigest()}

    @classmethod
    def of(cls, path: pathlib.Path, **fields: Any) -> Self:
        """Plans the step on a path, measuring the path first.

        Args:
            path: The file or directory.
            **fields: The step's own further fields.

        Returns:
            The step, with the path's `inventory` as its evidence.
        """
        return cls(
            target=str(path.resolve()), evidence=cls.inventory(path), **fields
        )

    def encloses(self, path: pathlib.Path) -> bool:
        """Says whether carrying the step out removes a path.

        Args:
            path: A path that must survive the erasure.

        Returns:
            False: only a removal takes anything away.
        """
        del path
        return False

    @abc.abstractmethod
    def perform(self, order: Order) -> records.Layout:
        """Carries the step out; calling it again changes nothing.

        Args:
            order: The erasure's id, reason and key.

        Returns:
            What the step did, for the receipt.
        """

    def encode(self) -> records.Layout:
        """Returns the stored form of the step.

        Returns:
            The step's fields with its `action`.
        """
        return {"action": self.action, **dataclasses.asdict(self)}

    @classmethod
    def decode(cls, stored: records.Layout) -> "Step":
        """Rebuilds a step from its stored form.

        Args:
            stored: A record from `encode`.

        Returns:
            The step, of the class its `action` names.

        Raises:
            ArtifactError: If no step class has that action.
        """
        fields = dict(stored)
        action = fields.pop("action", None)
        kind = cls.kinds.get(action) if isinstance(action, str) else None
        if kind is None:
            raise errors.ArtifactError(f"unknown erasure step '{action}'")
        return kind(**fields)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Removal(Step):
    """Deletes a file or a directory tree."""

    action: ClassVar[str] = "remove"

    def encloses(self, path: pathlib.Path) -> bool:
        """Says whether removing the target takes a path with it.

        Args:
            path: A path that must survive the erasure.

        Returns:
            Whether the path lies inside the target.
        """
        return path.is_relative_to(self.target)

    def perform(self, order: Order) -> records.Layout:  # noqa: ARG002 -- Step.perform interface
        """Deletes the target; a target already gone is not an error.

        Args:
            order: Unused; part of the step interface.

        Returns:
            `removed`: whether anything was there to delete.
        """
        path = pathlib.Path(self.target)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            durability.disk.flush(path.parent)
            return {"removed": True}
        if path.exists() or path.is_symlink():
            path.unlink()
            durability.disk.flush(path.parent)
            return {"removed": True}
        return {"removed": False}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Custody(Step):
    """Keeps a record the law requires; the receipt lists its digest."""

    action: ClassVar[str] = "keep"

    def perform(self, order: Order) -> records.Layout:  # noqa: ARG002 -- Step.perform interface
        """Checks the record is still there.

        Args:
            order: Unused; part of the step interface.

        Returns:
            `kept`: whether the record exists.
        """
        return {"kept": pathlib.Path(self.target).exists()}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mark(Step):
    """Retires a model: its bundle is refused and its registry state moves.

    Attributes:
        registry: The registry root holding the bundle as a version, or
            empty when the bundle is not registered.
        model: The registered model name, or empty.
        version: The registered version, or 0.
    """

    action: ClassVar[str] = "retire"
    registry: str = ""
    model: str = ""
    version: int = 0

    def perform(self, order: Order) -> records.Layout:
        """Writes the retirement mark and retires the registry version.

        An existing mark is kept, so the first retirement's reason stands.

        Args:
            order: The erasure's id, reason and key, written into the mark.

        Returns:
            `marked` and the registry `state` (empty when not registered).
        """
        mark = tombstone.Tombstone(directory=pathlib.Path(self.target))
        if mark.read() is None:
            record = {
                "reason": order.reason,
                "retired": events.Event.stamp(),
                "operation": order.identifier,
                "content": self.evidence.get("content", ""),
            }
            record["signature"] = signing.Signer(key=order.key).mac(record)
            mark.mark(record)
        state = ""
        if self.registry:
            store = registry.Registry(self.registry)
            machine = release_state.Registry(store)
            retired = release_state.State.RETIRED
            if machine.lookup(self.model, self.version) is not retired:
                machine.transition(
                    self.model,
                    self.version,
                    retired,
                    f"{order.reason} ({order.identifier})",
                )
            state = retired.value
        return {"marked": True, "state": state}


class Table:
    """A source file read and written as text, so it round-trips.

    The base class reads CSV; each subclass registers itself as a further
    format.

    Attributes:
        suffixes: The file suffixes this format reads.
        separator: The field separator of a delimited format.
        formats: The registered formats besides CSV.
    """

    suffixes: ClassVar[tuple[str, ...]] = (".csv",)
    separator: ClassVar[str] = ","
    formats: ClassVar[list[type["Table"]]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a format.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        Table.formats.append(cls)

    def read(self, path: pathlib.Path) -> pandas.DataFrame:
        """Reads every cell as text, keeping empty cells empty.

        Args:
            path: The file.

        Returns:
            The table.
        """
        return pandas.read_csv(
            path, dtype=str, keep_default_na=False, sep=self.separator
        )

    def write(self, frame: pandas.DataFrame) -> bytes:
        """Renders a table in this format.

        Args:
            frame: The table.

        Returns:
            The file's bytes.
        """
        text = frame.to_csv(index=False, sep=self.separator)
        return text.encode("utf-8")

    @classmethod
    def find(cls, path: pathlib.Path) -> "Table":
        """Returns the format of a file by its suffix.

        Args:
            path: The file.

        Returns:
            The format.

        Raises:
            InputError: If no format reads the suffix.
        """
        kinds: list[type[Table]] = [Table, *cls.formats]
        for kind in kinds:
            if path.name.lower().endswith(kind.suffixes):
                return kind()
        logger.debug("refused a source of unknown format: %s", path.suffix)
        raise errors.InputError(
            f"cannot rewrite {path.name}: a subject is purged from CSV, TSV, "
            "Parquet or JSON Lines files"
        )


class Tabs(Table):
    """A tab-separated file."""

    suffixes = (".tsv", ".tab")
    separator = "\t"


class Columns(Table):
    """A Parquet file."""

    suffixes = (".parquet", ".pq")

    def read(self, path: pathlib.Path) -> pandas.DataFrame:
        """Reads the file with its stored types.

        Args:
            path: The file.

        Returns:
            The table.
        """
        return pandas.read_parquet(path)

    def write(self, frame: pandas.DataFrame) -> bytes:
        """Renders a table as Parquet.

        Args:
            frame: The table.

        Returns:
            The file's bytes.
        """
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        return buffer.getvalue()


class Lines(Table):
    """A JSON Lines file."""

    suffixes = (".jsonl", ".ndjson")

    def read(self, path: pathlib.Path) -> pandas.DataFrame:
        """Reads one record per line without converting types.

        Args:
            path: The file.

        Returns:
            The table.
        """
        return pandas.read_json(path, lines=True, dtype=False)

    def write(self, frame: pandas.DataFrame) -> bytes:
        """Renders a table as JSON Lines.

        Args:
            frame: The table.

        Returns:
            The file's bytes.
        """
        text = frame.to_json(orient="records", lines=True, force_ascii=False)
        return (text or "").encode("utf-8")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Purge(Step):
    """Removes a subject's rows from a source file, rewriting it atomically.

    Attributes:
        column: The identifying column.
        hashes: `fingerprint`s of the identifiers; the values themselves are
            never written anywhere.
    """

    action: ClassVar[str] = "purge"
    column: str = ""
    hashes: tuple[str, ...] = ()

    @staticmethod
    def fingerprint(value: object) -> str:
        """Hashes a value as text, so a subject's identifiers are never stored.

        Args:
            value: An identifier as given or as read from a table.

        Returns:
            The hex SHA-256 of `str(value)`.
        """
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()

    def matches(self, frame: pandas.DataFrame) -> "pandas.Series[bool]":
        """Flags the rows whose `column` value hashes to one of `hashes`.

        Args:
            frame: The table.

        Returns:
            A boolean Series aligned with `frame`.

        Raises:
            InputError: If the column is missing.
        """
        if self.column not in frame.columns:
            logger.debug("refused a source without the identifying column")
            raise errors.InputError(
                f"the source has no column '{self.column}'; columns: "
                f"{list(frame.columns)[:20]}"
            )
        wanted = frozenset(self.hashes)
        return frame[self.column].astype(str).map(self.fingerprint).isin(wanted)

    def perform(self, order: Order) -> records.Layout:  # noqa: ARG002 -- Step.perform interface
        """Rewrites the source without the subject's rows.

        Args:
            order: Unused; part of the step interface.

        Returns:
            `rows` removed and the source's `sha256` afterwards.
        """
        path = pathlib.Path(self.target)
        table = Table.find(path)
        frame = table.read(path)
        flagged = self.matches(frame)
        removed = int(flagged.sum())
        if removed:
            durability.disk.write(path, table.write(frame[~flagged]))
        logger.debug("purged %d rows from %s", removed, path.name)
        return {
            "rows": removed,
            "sha256": tabular.Location.parse(path).digest(),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Retraining(Step):
    """Trains a run's configuration again on its purged source.

    Attributes:
        source: The purged source file the new run reads.
    """

    action: ClassVar[str] = "retrain"
    source: str = ""

    def perform(self, order: Order) -> records.Layout:  # noqa: ARG002 -- Step.perform interface
        """Runs the stored configuration in a new run beside the old one.

        Args:
            order: Unused; part of the step interface.

        Returns:
            `run`: the new run directory.
        """
        frame = tabular.Loader().load(self.source)
        run = pathlib.Path(self.target)
        orchestrator = scmle.pipeline.orchestrator.Orchestrator.reload(
            run, frame=frame
        )
        result = orchestrator.run(run.parent)
        return {"run": os.fspath(result.directory)}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unlisting(Step):
    """Deletes a run's rows from the tracking database beside it.

    Attributes:
        run: The run id.
    """

    action: ClassVar[str] = "unlist"
    run: str = ""

    def perform(self, order: Order) -> records.Layout:  # noqa: ARG002 -- Step.perform interface
        """Deletes the run's trial and run rows in one transaction.

        Args:
            order: Unused; part of the step interface.

        Returns:
            `rows`: how many rows were deleted.
        """
        path = pathlib.Path(self.target)
        if not path.is_file():
            return {"rows": 0}
        database = stores.Sqlite(path)
        with database.session() as connection:
            trials = connection.execute(
                "DELETE FROM trials WHERE run_id = ?", (self.run,)
            ).rowcount
            runs = connection.execute(
                "DELETE FROM runs WHERE run_id = ?", (self.run,)
            ).rowcount
        return {"rows": trials + runs}


# The bundle files kept when a model is retired by an erasure: the manifest
# (checksums, versions and the training data's digest, no row values), its
# signature and the retirement mark. Every other member is fitted on the
# data and is removed.
KEPT = frozenset({layout.MANIFEST_FILE, seal.SIGNATURE_FILE, tombstone.FILE})
