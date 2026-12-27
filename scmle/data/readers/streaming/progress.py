"""Durable row positions, watermarks and the batches that advance them."""

from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers.streaming import failure

logger = logging.getLogger(__name__)

SHA256_HEX_LENGTH = 64


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Checkpoint:
    """A durable row position bound to a source and exact raw snapshot.

    A checkpoint carries no version of its own: the record that holds it is
    versioned and applies `migrations` to it.

    Attributes:
        source: Identity of the source the position belongs to.
        digests: Digests keyed by the hashed thing; ``snapshot`` is the
            SHA-256 hex digest of the file the position was taken on.
        offset: Number of rows already consumed, so the next row to read
            is the one at this zero-based position.
        watermark: Greatest timestamp seen so far as an ISO-8601 UTC
            string; empty when none has been seen.
        column: Column the watermark is taken from, or None.
        migrations: The checkpoint's layout steps, applied by its holder.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={"source_identity": "source", "watermark_column": "column"},
            groups={"digests": {"snapshot_sha256": "snapshot"}},
        ),
    )

    source: str
    digests: Mapping[str, str]
    offset: int = 0
    watermark: str = ""
    column: str | None = None

    def __post_init__(self) -> None:
        """Validates source, snapshot, offset, and optional watermark.

        Raises:
            InputError: If the source identity is blank, the digests are not
                exactly a SHA-256 hex ``snapshot`` digest, the offset is
                negative, the watermark column is an empty string, or the
                watermark is not a timezone-aware ISO-8601 timestamp.
            KindError: If the offset is not an integer.
        """
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if set(self.digests) != {"snapshot"}:
            logger.debug("digests must hold the snapshot digest")
            raise errors.InputError("digests must hold the snapshot digest")
        self.assay(self.digests["snapshot"], "snapshot digest")
        object.__setattr__(self, "digests", dict(self.digests))
        if isinstance(self.offset, bool) or not isinstance(self.offset, int):
            logger.debug("offset must be an integer")
            raise errors.KindError("offset must be an integer")
        if self.offset < 0:
            logger.debug("offset must be non-negative")
            raise errors.InputError("offset must be non-negative")
        if self.column is not None and not self.column:
            logger.debug("column must not be empty")
            raise errors.InputError("column must not be empty")
        if self.watermark:
            self.parse(self.watermark, "watermark")

    @staticmethod
    def assay(value: str, name: str) -> None:
        """Validates a SHA-256 digest used as durable source evidence.

        Args:
            value: The candidate digest.
            name: Name used in the error message.

        Raises:
            InputError: If `value` is not 64 lower-case hexadecimal
                characters.
        """
        if len(value) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in value
        ):
            logger.debug("refused a malformed %s", name)
            raise errors.InputError(f"{name} must be a SHA-256 hex digest")

    @staticmethod
    def parse(value: str, name: str) -> datetime.datetime:
        """Parses a timezone-aware watermark timestamp.

        Args:
            value: ISO-8601 timestamp; a trailing "Z" means UTC.
            name: Name used in the error message.

        Returns:
            The timestamp converted to UTC.

        Raises:
            InputError: If `value` is not ISO-8601 or carries no timezone.
        """
        try:
            parsed = datetime.datetime.fromisoformat(value)
        except ValueError as error:
            logger.debug(
                "refused a %s that is not ISO-8601", name, exc_info=True
            )
            raise errors.InputError(f"{name} must be ISO-8601") from error
        if parsed.tzinfo is None:
            logger.debug("refused a %s without a timezone", name)
            raise errors.InputError(f"{name} must include a timezone")
        return parsed.astimezone(datetime.UTC)

    def align(self, column: str | None) -> str | None:
        """Chooses the watermark column a read from this checkpoint tracks.

        Args:
            column: The column the caller asked to track.

        Returns:
            The checkpoint's own column when it is past row zero, otherwise
            `column`.

        Raises:
            StreamingError: If a resumed read asks for a different column
                than the checkpoint's.
        """
        if self.offset == 0:
            return column
        if self.column != column:
            logger.debug("refused a resumed read on another watermark column")
            raise failure.StreamingError(
                "watermark_mismatch",
                "watermark column does not match the checkpoint",
                self.source,
                {
                    "checkpoint_watermark_column": self.column,
                    "requested_watermark_column": column,
                },
            )
        return self.column

    def advance(self, frame: pandas.DataFrame, column: str | None) -> str:
        """Returns the greatest timezone-aware timestamp seen after a batch.

        Args:
            frame: The batch of rows.
            column: Column holding timestamps, or None to disable tracking.

        Returns:
            The later of the checkpoint's watermark and the greatest
            timestamp in `column`, as an ISO-8601 UTC string. The watermark
            is returned unchanged when `column` is None or every value in
            the column is null.

        Raises:
            StreamingError: If `column` is not in the frame or its values
                cannot be parsed as timestamps.
        """
        if column is None:
            return self.watermark
        if column not in frame.columns:
            logger.debug("the watermark column is missing from the batch")
            raise failure.StreamingError(
                "watermark_column_missing",
                f"watermark column '{column}' is not present in the batch",
                self.source,
                {"column": column},
            )
        try:
            values = pandas.to_datetime(frame[column], utc=True, errors="raise")
        except (TypeError, ValueError) as error:
            logger.debug(
                "the watermark column holds invalid timestamps", exc_info=True
            )
            raise failure.StreamingError(
                "invalid_watermark",
                f"watermark column '{column}' contains invalid timestamps",
                self.source,
                {"column": column},
            ) from error
        observed = values.dropna()
        if observed.empty:
            return self.watermark
        candidate = observed.max().to_pydatetime().astimezone(datetime.UTC)
        if not self.watermark:
            return candidate.isoformat()
        latest = self.parse(self.watermark, "watermark")
        return max(latest, candidate).isoformat()

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible checkpoint evidence.

        Returns:
            A dictionary with the five checkpoint fields.
        """
        return {
            "source": self.source,
            "digests": dict(self.digests),
            "offset": self.offset,
            "watermark": self.watermark,
            "column": self.column,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a checkpoint from durable JSON.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The checkpoint described by `record`.
        """
        return cls(
            source=str(record["source"]),
            digests={"snapshot": str(record["digests"]["snapshot"])},
            offset=int(record["offset"]),
            watermark=str(record.get("watermark", "")),
            column=(
                str(record["column"])
                if record.get("column") is not None
                else None
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Batch:
    """A bounded frame plus the checkpoint it may advance.

    Attributes:
        identity: Identity of the source the rows came from.
        snapshot: Digest of the file snapshot the rows came from.
        offset: Zero-based position of the frame's first row in the
            source.
        frame: The rows; never empty.
        checkpoint: The checkpoint to persist once the batch is
            committed.
        more: Whether rows remain after this batch.
        key: Idempotency key derived from the source, snapshot and
            row range; set on construction.
    """

    identity: str
    snapshot: str
    offset: int
    frame: pandas.DataFrame = dataclasses.field(repr=False)
    checkpoint: Checkpoint
    more: bool = False
    key: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Validates the batch and derives its deterministic idempotency key.

        Raises:
            InputError: If the checkpoint's source or snapshot differs from the
                batch's, the start offset is negative, the frame is empty or
                not a DataFrame, or the checkpoint does not advance past the
                start offset.
        """
        if self.checkpoint.source != self.identity:
            logger.debug("batch and checkpoint sources differ")
            raise errors.InputError("batch and checkpoint sources differ")
        if self.checkpoint.digests["snapshot"] != self.snapshot:
            logger.debug("batch and checkpoint snapshots differ")
            raise errors.InputError("batch and checkpoint snapshots differ")
        if self.offset < 0:
            logger.debug("start_offset must be non-negative")
            raise errors.InputError("start_offset must be non-negative")
        frame: object = self.frame
        if not isinstance(frame, pandas.DataFrame) or frame.empty:
            logger.debug("frame must contain at least one row")
            raise errors.InputError("frame must contain at least one row")
        if self.checkpoint.offset <= self.offset:
            logger.debug("checkpoint must advance past the batch start")
            raise errors.InputError(
                "checkpoint must advance past the batch start"
            )
        # The key is stable for one source row range: it hashes the source,
        # the snapshot and both offsets.
        payload = (
            f"{self.identity}:{self.snapshot}:"
            f"{self.offset}:{self.checkpoint.offset}"
        ).encode()
        object.__setattr__(
            self, "key", f"batch_{hashlib.sha256(payload).hexdigest()}"
        )
