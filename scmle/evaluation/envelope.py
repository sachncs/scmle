"""Digest-bound JSON persistence shared by the causal estimation reports.

A report is written as an envelope of a schema version, the report's
`encode` record and the SHA-256 digest of that record's canonical JSON. The
parameter, sequential and longitudinal estimations all persist this way;
each names its kind in `label`, which the read errors carry.

The digest names the report's content across runs: it is computed over the
stored report. Version 3 is the only layout read: the row, subject and
contrast fields and the input digest nested (`rows.{received, used,
dropped}`, `digests.frame`), and the estimand, the policy and the
per-period, per-regime and per-parameter records in single-word keys.
"""

import abc
from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any
from typing import Self

from scmle import durability
from scmle.contracts import errors

logger = logging.getLogger(__name__)

VERSION = 3


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Counts:
    """Units supplied to an estimation, analysed, and removed.

    Attributes:
        received: Number of units in the supplied input.
        used: Number of units analysed.
        dropped: Number of units removed by the missingness policy.
    """

    received: int
    used: int
    dropped: int

    def __post_init__(self) -> None:
        """Checks the counts and that used plus dropped units add up.

        Raises:
            InputError: If a count is not a non-negative integer, or the
                used and dropped units do not sum to the received units.
        """
        for name in ("received", "used", "dropped"):
            count: object = getattr(self, name)
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
            ):
                logger.debug("refused counts: %s is not a count", name)
                raise errors.InputError(
                    f"{name} must be a non-negative integer"
                )
        if self.used + self.dropped != self.received:
            logger.debug("refused counts: used and dropped do not reconcile")
            raise errors.InputError(
                "used and dropped units must reconcile to received units"
            )


class Envelope(abc.ABC):
    """A report that writes and reads itself as a digest-bound envelope.

    Subclasses are frozen dataclasses that define `label`, `encode` and
    `decode`.

    Attributes:
        label: The kind of report, named in the read errors.
    """

    __slots__ = ()
    label = ""

    @staticmethod
    def canon(record: Mapping[str, Any]) -> str:
        """Returns the SHA-256 digest of a record's sorted compact JSON.

        Args:
            record: The JSON-compatible record.

        Returns:
            The hexadecimal digest.
        """
        content = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def lowercase(digest: object, name: str) -> None:
        """Checks that a value is a lowercase SHA-256 hex digest.

        Args:
            digest: The value to check.
            name: The value's name, given in the error.

        Raises:
            InputError: If the value is not 64 lowercase hex characters.
        """
        if (
            not isinstance(digest, str)
            or len(digest) != hashlib.sha256().digest_size * 2
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            logger.debug("refused %s: not a lowercase SHA-256 digest", name)
            raise errors.InputError(
                f"{name} must be a lowercase SHA-256 digest"
            )

    @staticmethod
    def require(temporary: Path | None) -> Path:
        """Returns the temporary report file, which must have been created.

        Args:
            temporary: The path of the temporary file, or None if none was
                made.

        Returns:
            `temporary`.

        Raises:
            errors.ScmleError: If no temporary file was created (an internal
                defect).
        """
        if temporary is None:
            logger.error("temporary report was not created")
            raise errors.ScmleError("temporary report was not created")
        return temporary

    @abc.abstractmethod
    def encode(self) -> Mapping[str, Any]:
        """Returns the JSON-compatible report.

        Raises:
            NotImplementedError: Always, in the base class; subclasses
                override it.
        """
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a report from its JSON-compatible representation.

        Args:
            record: Mapping in the form produced by `encode`.

        Raises:
            NotImplementedError: Always, in the base class; subclasses
                override it.
        """
        raise NotImplementedError

    def digest(self) -> str:
        """Returns the digest of the canonical report content.

        Returns:
            The hexadecimal SHA-256 digest of the stored report, serialized
            as sorted-key compact JSON.
        """
        return self.canon(self.encode())

    def write(self, path: str | Path) -> str:
        """Atomically writes a digest-bound report.

        The envelope holds `schema_version` 3, the `encode` report and its
        `digest`. It is written as sorted-key JSON to a temporary file in the
        destination directory, flushed, renamed over the destination, and the
        directory is then synced. On any failure the temporary file is
        removed and the exception propagates.

        Args:
            path: Destination file; missing parent directories are created.

        Returns:
            The report digest stored in the envelope.

        Raises:
            RuntimeError: If the temporary file path was not recorded
                (not reachable in practice, since it is set on entering
                the file context).
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema_version": VERSION,
            "report": self.encode(),
            "digest": self.digest(),
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(envelope, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.require(temporary).replace(destination)
            durability.disk.flush(destination.parent)
        except BaseException:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise
        return self.digest()

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Reads and verifies an atomic report envelope.

        The stored digest is checked before the report is rebuilt. An
        unreadable or malformed file raises the underlying OS or JSON error;
        a missing key raises `KeyError`, and invalid fields raise the
        validation errors of the result classes.

        Args:
            path: File previously written by `write`.

        Returns:
            The result rebuilt from the stored report.

        Raises:
            ValueError: If the schema version is not 3, the report is not a
                mapping, the stored digest does not match the report,
                or the rebuilt result serializes to a different digest.
        """
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
        version = envelope.get("schema_version")
        if isinstance(version, bool) or version != VERSION:
            logger.debug("refused %s report: schema %r", cls.label, version)
            raise errors.InputError(
                f"unsupported {cls.label} report schema {version!r}; this "
                f"build reads only version {VERSION}"
            )
        record = envelope.get("report")
        if not isinstance(record, Mapping):
            logger.debug("refused %s report: not a mapping", cls.label)
            raise errors.InputError(
                f"{cls.label} report must contain a mapping"
            )
        stored = dict(record)
        digest = cls.canon(stored)
        if envelope.get("digest") != digest:
            logger.debug("refused %s report: digest mismatch", cls.label)
            raise errors.InputError(f"{cls.label} report digest mismatch")
        result = cls.decode(stored)
        if result.digest() != digest:
            raise errors.InputError(
                f"{cls.label} report canonicalization mismatch"
            )
        return result
