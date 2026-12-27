"""Tables read batch by batch, one reader per file format."""

import abc
from collections.abc import Iterator
import logging
import pathlib
from typing import ClassVar

import pandas
import pyarrow.parquet

from scmle.contracts import errors
from scmle.data.readers import connectors
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import progress

logger = logging.getLogger(__name__)

BATCH_ROWS = 50_000
CSV_EXPANSION = 4
BYTES_PER_CELL = 8


class Origin:
    """The identity and raw snapshot digest of the file a feed reads.

    A base without state of its own; the file is `Feed.path`.
    """

    __slots__ = ()

    path: pathlib.Path

    def identify(self) -> str:
        """Returns the stable identity of this source URI.

        Returns:
            The string "src_" followed by the SHA-256 hex digest of the
            canonical URI of the file.
        """
        return connectors.Locator.canonicalize(self.path).identify()

    def digest(self) -> str:
        """Returns the digest of the raw source snapshot.

        The digest is intentionally over the source bytes, not the decoded
        frame. A resumed stream must therefore observe the same exact file,
        including formatting and metadata that a decoder might otherwise
        discard.

        Returns:
            The SHA-256 hex digest of the file's bytes.

        Raises:
            StreamingError: With code "source_unreadable" if the file cannot be
                read.
        """
        try:
            return connectors.Filesystem(self.path).digest()
        except OSError as error:
            logger.debug("cannot fingerprint the stream source", exc_info=True)
            raise failure.StreamingError(
                "source_unreadable",
                f"cannot fingerprint streaming source: {self.path}",
                self.identify(),
                {"path": str(self.path)},
            ) from error


class Feed(Origin, abc.ABC):
    """A table that can be read batch by batch.

    A subclass that declares its own `suffixes` registers itself in
    `kinds`, in definition order, so `locate` finds it.

    Attributes:
        suffixes: File suffixes the source handles.
        kinds: The registered readers, consulted in order by `locate`.
        path: The file.
    """

    suffixes: ClassVar[tuple[str, ...]]
    kinds: ClassVar[list[type["Feed"]]] = []

    def __init_subclass__(cls, **keywords: object) -> None:
        """Registers a reader that declares its own suffixes.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        if "suffixes" in cls.__dict__:
            Feed.kinds.append(cls)

    @classmethod
    def locate(cls, uri: str | pathlib.Path) -> "Feed":
        """Returns the chunked reader for a file.

        Args:
            uri: Path of the file to stream.

        Returns:
            A reader of the kind whose suffixes match the end of the file
            name (case-insensitive), bound to the file.

        Raises:
            DataError: For a missing file or a format that cannot be
                streamed.
        """
        path = pathlib.Path(uri)
        if not path.exists():
            logger.debug("refused a missing stream source")
            raise errors.DataError(f"dataset not found: {path}")
        name = path.name.lower()
        for kind in cls.kinds:
            if any(name.endswith(suffix) for suffix in kind.suffixes):
                logger.debug("streaming %s with %s", path.name, kind.__name__)
                return kind(path)
        logger.debug("refused a stream source of an unsupported format")
        raise errors.DataError(
            f"cannot stream '{path.suffix}' files; use Parquet, CSV or JSONL"
        )

    def __init__(self, path: pathlib.Path) -> None:
        """Binds the source to a file.

        Args:
            path: The file to read.
        """
        self.path = path

    @abc.abstractmethod
    def batches(self, rows: int = BATCH_ROWS) -> Iterator[pandas.DataFrame]:
        """Yields the table in consecutive frames of about `rows` rows.

        Args:
            rows: Target number of rows per frame.

        Yields:
            Consecutive frames in file order that together cover the table.
        """

    @abc.abstractmethod
    def shape(self) -> tuple[int | None, int]:
        """Reports the row count and column count of the table.

        Returns:
            A pair of the row count and the column count. The row count is None
            when it cannot be known without reading the whole file.
        """

    def footprint(self) -> int:
        """Estimates the in-memory size of the whole table.

        The estimate is rows x columns x 8 bytes when the row count is known.
        Otherwise (CSV, JSON lines) it is the file size on disk times 4.

        Returns:
            The estimated size in bytes.
        """
        rows, columns = self.shape()
        if rows is None:
            return self.path.stat().st_size * CSV_EXPANSION
        return rows * columns * BYTES_PER_CELL

    def read(
        self,
        checkpoint: progress.Checkpoint | None = None,
        rows: int = BATCH_ROWS,
        column: str | None = None,
    ) -> progress.Batch:
        """Reads one bounded batch bound to an immutable source snapshot.

        The source is re-opened from row zero for each call because file
        readers do not share a transport cursor. The durable checkpoint makes
        that replay safe; the raw digest prevents a changed file from being
        silently appended to an old run.

        Args:
            checkpoint: Position to resume from. None starts at row zero.
            rows: Maximum number of rows in the batch; must be positive.
            column: Column whose greatest timestamp is tracked as the
                watermark. When resuming from a checkpoint that is past row
                zero it must equal the checkpoint's own watermark column; a
                differing value is rejected.

        Returns:
            The next batch of at most `rows` rows after the checkpoint's
            offset, the checkpoint that follows it, and whether more rows
            remain.

        Raises:
            InputError: If `rows` is not positive.
            StreamingError: If the checkpoint belongs to another source or
                snapshot, the watermark column differs from the checkpoint's,
                the source yields something other than a DataFrame, no rows
                remain after the checkpoint, the file changes while it is
                read, or the watermark column is missing or holds invalid
                timestamps.
        """
        if rows <= 0:
            logger.debug("refused a read of %d rows", rows)
            raise errors.InputError("rows must be positive")
        snapshot = self.digest()
        current = self.rebind(checkpoint, snapshot)
        tracked = current.align(column)
        selected, more = self.pick(current, rows)
        final = self.digest()
        if final != snapshot:
            logger.debug("the stream source changed while it was read")
            raise failure.StreamingError(
                "source_snapshot_changed",
                "streaming source changed while it was being read",
                current.source,
                {
                    "initial_snapshot_sha256": snapshot,
                    "final_snapshot_sha256": final,
                },
            )
        following = progress.Checkpoint(
            source=current.source,
            digests={"snapshot": snapshot},
            offset=current.offset + len(selected),
            watermark=current.advance(selected, tracked),
            column=tracked,
        )
        logger.debug(
            "read %d rows from offset %d", len(selected), current.offset
        )
        return progress.Batch(
            identity=current.source,
            snapshot=snapshot,
            offset=current.offset,
            frame=selected,
            checkpoint=following,
            more=more,
        )

    def pick(
        self, checkpoint: progress.Checkpoint, rows: int
    ) -> tuple[pandas.DataFrame, bool]:
        """Takes the rows after a checkpoint from consecutive frames.

        Args:
            checkpoint: The position to read from; its source names the
                failure.
            rows: Maximum number of rows to take; positive.

        Returns:
            At most `rows` rows starting at the checkpoint's offset, taken
            from as many consecutive frames as needed, and whether rows
            remain after them.

        Raises:
            StreamingError: If a frame is not a DataFrame, or no rows remain
                after the checkpoint.
        """
        position = checkpoint.offset
        parts: list[pandas.DataFrame] = []
        taken = 0
        offset = 0
        more = False
        for batch in self.batches(rows):
            if not isinstance(batch, pandas.DataFrame):
                logger.debug("the stream source yielded a non-frame batch")
                raise failure.StreamingError(
                    "invalid_batch",
                    "chunk source yielded a non-DataFrame batch",
                    checkpoint.source,
                    {"type": type(batch).__name__},
                )
            start = offset
            offset += len(batch)
            if offset <= position or batch.empty:
                continue
            if taken == rows:
                more = True
                break
            candidate = batch.iloc[max(0, position - start) :]
            take = min(rows - taken, len(candidate))
            parts.append(candidate.iloc[:take])
            taken += take
            if len(candidate) > take:
                more = True
                break
        selected = pandas.concat(parts).copy() if parts else None
        if selected is None or selected.empty:
            logger.debug("no rows remain after offset %d", position)
            raise failure.StreamingError(
                "end_of_source",
                "streaming source has no rows after the checkpoint",
                checkpoint.source,
                {"offset": position},
            )
        return selected, more

    def rebind(
        self, checkpoint: progress.Checkpoint | None, snapshot: str
    ) -> progress.Checkpoint:
        """Binds a checkpoint to this source and current raw snapshot.

        Args:
            checkpoint: The checkpoint to check, or None for a new run.
            snapshot: The SHA-256 hex digest of the file as currently observed.

        Returns:
            `checkpoint` itself, or a new checkpoint at offset zero for this
            source and snapshot when `checkpoint` is None.

        Raises:
            StreamingError: If the checkpoint belongs to another source or was
                taken on a different snapshot of the file.
        """
        identity = self.identify()
        if checkpoint is None:
            return progress.Checkpoint(
                source=identity, digests={"snapshot": snapshot}
            )
        if checkpoint.source != identity:
            logger.debug("refused a checkpoint of another source")
            raise failure.StreamingError(
                "checkpoint_source_mismatch",
                "checkpoint belongs to another streaming source",
                identity,
                {"checkpoint_source_identity": checkpoint.source},
            )
        if checkpoint.digests["snapshot"] != snapshot:
            logger.debug("refused a checkpoint of another snapshot")
            raise failure.StreamingError(
                "source_snapshot_changed",
                "source snapshot does not match the checkpoint",
                identity,
                {
                    "checkpoint_snapshot_sha256": checkpoint.digests[
                        "snapshot"
                    ],
                    "observed_snapshot_sha256": snapshot,
                },
            )
        return checkpoint


class Chunked(Feed):
    """Parquet read by row group."""

    suffixes = (".parquet", ".pq")

    def batches(self, rows: int = BATCH_ROWS) -> Iterator[pandas.DataFrame]:
        """Yields Arrow record batches as frames.

        Pre-buffering and threads are off: with them Arrow keeps decoded
        pages of many row groups alive and the reader's memory grows with
        the file instead of staying at one row group.

        Args:
            rows: Maximum rows per Arrow record batch.

        Yields:
            One frame per Arrow record batch, in file order.
        """
        reader = pyarrow.parquet.ParquetFile(self.path, pre_buffer=False)
        for batch in reader.iter_batches(batch_size=rows, use_threads=False):
            yield batch.to_pandas()

    def shape(self) -> tuple[int | None, int]:
        """Reports both counts from the file's metadata.

        Returns:
            The row count and the column count recorded in the Parquet
            metadata.
        """
        meta = pyarrow.parquet.ParquetFile(self.path).metadata
        return meta.num_rows, meta.num_columns


class Csv(Feed):
    """CSV read in chunks (types are inferred per chunk)."""

    suffixes = (".csv", ".csv.gz", ".csv.bz2", ".csv.xz", ".csv.zip")

    def batches(self, rows: int = BATCH_ROWS) -> Iterator[pandas.DataFrame]:
        """Yields consecutive chunks.

        Args:
            rows: Rows per chunk.

        Yields:
            Frames of `rows` rows each, except possibly the last.
        """
        yield from pandas.read_csv(self.path, chunksize=rows)

    def shape(self) -> tuple[int | None, int]:
        """Reports the column count; the row count is unknown without a pass.

        Returns:
            None for the row count and the number of columns in the header.
        """
        return None, len(pandas.read_csv(self.path, nrows=1).columns)


class Ndjson(Feed):
    """Newline-delimited JSON read in bounded chunks."""

    suffixes = (".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz")

    def batches(self, rows: int = BATCH_ROWS) -> Iterator[pandas.DataFrame]:
        """Yields JSON records in bounded batches.

        Args:
            rows: Records per chunk.

        Yields:
            Frames of `rows` records each, except possibly the last.
        """
        yield from pandas.read_json(self.path, lines=True, chunksize=rows)

    def shape(self) -> tuple[int | None, int]:
        """Reports the column count; the row count is unknown without a pass.

        Returns:
            None for the row count, and the number of columns of the first
            record (0 if the file has no records).
        """
        first = next(iter(self.batches(rows=1)), None)
        return None, 0 if first is None else len(first.columns)
