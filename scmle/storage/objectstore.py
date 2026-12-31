"""The object-store interface and its local backend.

Every backend stores opaque bytes under a key and reports the same metadata:
the SHA-256 of the content (computed by this code, not trusted from the
service), the size and the modification time. Backends differ only in how
they reach the storage. The behaviour all of them must show is defined by
the shared conformance suite in `tests/unit/test_object_store_conformance.py`.

Delivery semantics: `put` replaces atomically (a reader sees the old or the
new object, never a mix); `put(..., exclusive=True)` creates only if no
object exists and otherwise raises `ExistsError`, which is the
building block for locks and for idempotent writers; `put(...,
expected=v)` and `delete(..., expected=v)` act only if the object's
current version is `v` and otherwise raise `ConflictError`, which is the
compare-and-swap leases need (CON-1).
"""

import abc
from collections.abc import Generator
import contextlib
import dataclasses
import datetime
import hashlib
import logging
import os
import pathlib
import re
import sys
import tempfile
import time

from scmle import durability
from scmle.contracts import errors
from scmle.runtime import retry

logger = logging.getLogger(__name__)

MAX_KEY_LENGTH = 1024
KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._=+@ -]*")
EXTENDED = "\\\\?\\"
"""Windows' extended-length path prefix, which `os.path.realpath` can keep.

On Windows `realpath` strips this prefix only if a second lookup of the
file fails the same way the first did; a concurrent writer that creates,
locks or deletes the file between the two lookups leaves it on, so the
same path comes back with the prefix in front.
"""
UNC = "\\\\?\\UNC\\"
"""The extended-length prefix of a network path, in place of its `//`."""


class StoreError(errors.DataError):
    """An object-store operation failed."""

    category = "store"


class AbsentError(StoreError):
    """No object exists under the key."""

    category = "store_not_found"


class ExistsError(StoreError):
    """An object already exists and the write was conditional."""

    category = "store_exists"


class ConflictError(StoreError):
    """A conditional write found another version than the one expected."""

    category = "conflict"


class MismatchError(StoreError):
    """The bytes read do not match the recorded SHA-256."""

    category = "store_corrupt"


class EscapeError(StoreError):
    """A key's path leaves the root or passes through a symbolic link."""

    category = "store_escape"


class TransientError(retry.TransientError, StoreError):
    """Throttling, a timeout or a 5xx: the operation may be retried."""

    category = "store_transient"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metadata:
    """What a store knows about one object.

    Attributes:
        key: The key.
        size: Length in bytes.
        sha256: Hex SHA-256 of the content.
        modified: ISO 8601 UTC modification time.
        version: The backend's version or generation id, if it has one.
    """

    key: str
    size: int
    sha256: str
    modified: str
    version: str | None = None

    @staticmethod
    def stamp(moment: float | datetime.datetime) -> str:
        """Formats a moment as an ISO 8601 UTC time, to the second.

        Args:
            moment: Seconds since the Unix epoch, or a datetime. A naive
                datetime is taken to be in local time.

        Returns:
            The time in UTC with a `+00:00` offset, for example
            `2024-05-01T12:30:00+00:00`.
        """
        if isinstance(moment, int | float):
            moment = datetime.datetime.fromtimestamp(moment, datetime.UTC)
        return moment.astimezone(datetime.UTC).isoformat(timespec="seconds")


class Depot(abc.ABC):
    """Bytes under keys, with the same behaviour on every backend.

    Attributes:
        scheme: The backend's URI scheme.
        location: Human-readable root of the store, without a trailing `/`.
    """

    scheme = "memory"

    def __init__(self, location: str) -> None:
        """Initializes the store.

        Args:
            location: Human-readable root, for lineage (`file:///data/prefix`).
        """
        self.location = location.rstrip("/")

    @staticmethod
    def checksum(data: bytes) -> str:
        """Computes the SHA-256 of some bytes.

        Args:
            data: The content to hash.

        Returns:
            The digest as 64 lowercase hexadecimal characters.
        """
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def validate(key: str) -> str:
        """Checks that a key is a safe relative key.

        A key is `/`-separated segments; no empty segment, no `.` or `..`, no
        leading or trailing `/`, at most 1024 characters, and a conservative
        character set, so the same key is valid on every backend and cannot
        escape a root directory.

        Args:
            key: The candidate key.

        Returns:
            `key`, unchanged.

        Raises:
            StoreError: If the key is not a non-empty string of at most 1024
                characters, or a segment is empty, `.`, `..` or uses a character
                outside the allowed set.
        """
        candidate: object = key
        if (
            not isinstance(candidate, str)
            or not candidate
            or len(candidate) > MAX_KEY_LENGTH
        ):
            raise StoreError("a key must be a non-empty string of at most 1024")
        for segment in key.split("/"):
            if (
                segment in ("", ".", "..")
                or KEY_PATTERN.fullmatch(segment) is None
            ):
                raise StoreError(f"invalid key segment {segment!r} in {key!r}")
        return key

    def uri(self, key: str) -> str:
        """Builds the URI of an object, for lineage records.

        Args:
            key: The object key.

        Returns:
            The store's location, `/` and the key. `validate` raises
            `StoreError` if the key is not valid.
        """
        return f"{self.location}/{self.validate(key)}"

    @abc.abstractmethod
    def put(
        self,
        key: str,
        data: bytes,
        *,
        exclusive: bool = False,
        expected: str | None = None,
    ) -> Metadata:
        """Stores `data`, replacing any object unless a condition fails.

        Args:
            key: The object key.
            data: The content to store.
            exclusive: Create the object only if none exists.
            expected: Replace the object only if its current version is
                this one (compare-and-swap).

        Returns:
            The metadata of the stored object.

        Raises:
            ExistsError: With `exclusive` and an existing object.
            ConflictError: With `expected` and a missing object or another
                version.
            TransientError: On a retryable service failure.
        """

    @abc.abstractmethod
    def get(self, key: str) -> tuple[bytes, Metadata]:
        """Reads an object.

        Args:
            key: The object key.

        Returns:
            The content and the object's metadata.

        Raises:
            AbsentError: If there is no such object.
            MismatchError: If the bytes do not match the recorded hash.
        """

    @abc.abstractmethod
    def head(self, key: str) -> Metadata:
        """Reads an object's metadata without its content.

        Args:
            key: The object key.

        Returns:
            The object's metadata.

        Raises:
            AbsentError: If there is no such object.
        """

    @abc.abstractmethod
    def catalog(self, prefix: str = "") -> list[Metadata]:
        """Lists the objects whose key starts with a prefix.

        Args:
            prefix: Key prefix; empty for every object.

        Returns:
            The metadata of each matching object, sorted by key.
        """

    @abc.abstractmethod
    def delete(self, key: str, *, expected: str | None = None) -> None:
        """Removes an object; removing a missing object is not an error.

        Args:
            key: The object key.
            expected: Remove the object only if its current version is
                this one; a missing object or another version raises
                `ConflictError`.
        """

    def exists(self, key: str) -> bool:
        """Checks whether an object exists.

        Args:
            key: The object key.

        Returns:
            True if `head` finds the object, False if it reports it missing.
        """
        try:
            self.head(key)
        except AbsentError:
            # handled: AbsentError mapped to False, documented
            return False
        return True


# Windows error codes for a link onto a path another writer holds: access
# denied, sharing violation, file exists and already exists.
EXISTING_WINERRORS = frozenset({5, 32, 80, 183})
RETRY_ATTEMPTS = 20
EXISTS_ATTEMPTS = 6


class Claim:
    """One exclusive create of a file: a temp file linked into place.

    Attributes:
        path: The destination file; its directory must exist.
    """

    def __init__(self, path: pathlib.Path) -> None:
        """Initializes the claim.

        Args:
            path: The destination file; its directory must exist.
        """
        self.path = path

    def link(self, data: bytes) -> None:
        """Writes a temp file, then links it into place only if absent.

        Args:
            data: The content to write.

        Raises:
            ExistsError: If the destination already exists.
            OSError: If linking fails for a reason other than the
                destination existing.
        """
        descriptor, name = tempfile.mkstemp(
            dir=self.path.parent, prefix=".put-"
        )
        temporary = pathlib.Path(name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, self.path)
            except OSError as error:
                # Windows reports a link onto a file that another writer is
                # creating at that moment as PermissionError or a sharing
                # violation, not FileExistsError; either way the object is
                # not ours.
                if not self.occupied(error):
                    raise
                raise ExistsError(
                    f"{self.path.name} already exists", {"key": self.path.name}
                ) from error
        finally:
            self.discard(temporary)

    def occupied(self, error: OSError) -> bool:
        """Whether a failed exclusive link means the target is already taken.

        Args:
            error: What `os.link` raised.

        Returns:
            True for FileExistsError. Also True for a PermissionError or an
            error whose Windows code is in `EXISTING_WINERRORS` (access denied,
            sharing violation, file exists), provided the target is seen to
            exist within a few short retries. False for any other error, or if
            the target never appears.
        """
        if isinstance(error, FileExistsError):
            return True
        code = getattr(error, "winerror", None)
        if code not in EXISTING_WINERRORS and not isinstance(
            error, PermissionError
        ):
            return False
        for attempt in range(EXISTS_ATTEMPTS):
            if os.path.lexists(self.path):
                return True
            time.sleep(0.005 * (attempt + 1))
        return False

    @staticmethod
    def discard(path: pathlib.Path) -> None:
        """Removes a temp file, retrying while Windows still holds it open.

        After `RETRY_ATTEMPTS` attempts that fail with PermissionError it gives
        up and logs the leaked file (ERR-18); listings skip temp files, so the
        leak costs disk space, not correctness.

        Args:
            path: The temp file to remove; a missing file is not an error.
        """
        for attempt in range(RETRY_ATTEMPTS):
            try:
                path.unlink(missing_ok=True)
            except PermissionError:
                # handled: a held temp file is retried; giving up is logged
                time.sleep(0.005 * (attempt + 1))
            else:
                return
        logger.warning(
            "temp file %s could not be removed and is left behind", path
        )


class Disk(Depot):
    """Objects as files under a root directory.

    Attributes:
        root: The resolved directory holding the objects.
    """

    scheme = "file"

    def __init__(self, root: str | pathlib.Path) -> None:
        """Initializes the store.

        Args:
            root: Directory holding the objects (created when needed).
        """
        self.root = pathlib.Path(root).resolve()
        super().__init__(self.root.as_uri())

    @staticmethod
    def partial(name: str) -> bool:
        """Whether a file name is a half-written temp file, not an object.

        Both the exclusive-create path (``.put-*``) and
        `scmle.durability.disk.write` (``.<name>.<random>.tmp``) write a
        temp file first, and a conditional write holds a lock file
        (``.lock-*``). A writer killed between the two steps leaves one behind;
        it must not make the store unlistable.

        Args:
            name: A file name, without its directory.

        Returns:
            True if the name is one of the two temp-file shapes, False for a
            name that may be an object.
        """
        return name.startswith((".put-", ".lock-")) or (
            name.startswith(".") and name.endswith(".tmp")
        )

    @staticmethod
    def direct(path: pathlib.Path) -> bool:
        """Whether an absolute path reaches its target without a link.

        Args:
            path: A normalised absolute path; its last parts may not exist.

        Returns:
            True if no existing part of the path is a symbolic link or a
            junction, compared without regard to case where the file system
            ignores it.
        """
        real = os.path.realpath(path)
        if real.startswith(UNC):
            real = "\\\\" + real.removeprefix(UNC)
        elif real.startswith(EXTENDED):
            real = real.removeprefix(EXTENDED)
        return os.path.normcase(real) == os.path.normcase(str(path))

    @staticmethod
    @contextlib.contextmanager
    def locked(path: pathlib.Path) -> Generator[None, None, None]:
        """Holds an exclusive lock on a key's file, across processes.

        The lock is a file beside the object (``.lock-<name>``); `flock` on
        POSIX and `msvcrt.locking` on Windows block until it is free.

        Args:
            path: The object's file; its directory must exist.

        Yields:
            None, while the lock is held.
        """
        with path.with_name(f".lock-{path.name}").open("a+b") as handle:
            if sys.platform == "win32":
                import msvcrt  # noqa: PLC0415 -- Windows-only module, imported only on Windows

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl  # noqa: PLC0415 -- POSIX-only module, imported only off Windows

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if sys.platform == "win32":
                    import msvcrt  # noqa: PLC0415 -- Windows-only module, imported only on Windows

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl  # noqa: PLC0415 -- POSIX-only module, imported only off Windows

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def locate(self, key: str) -> pathlib.Path:
        """The file for a key, never outside the root.

        The check is lexical on the normalised absolute path: keys are
        validated by `validate`, and resolving the target would depend on
        which directories exist at that instant (and on 8.3 short names on
        Windows), which a concurrent writer can change. A path that passes
        through a symbolic link (or a junction) already inside the root is
        refused as well: a link is the one route from one key prefix, such as
        a tenant's namespace, into another. The check runs before each
        operation, so a link planted afterwards is caught by the next one.

        Args:
            key: The object key.

        Returns:
            The absolute path of the file that holds the object.

        Raises:
            StoreError: If the key is not valid.
            EscapeError: If its path leaves the root or passes through a
                symbolic link.
        """
        target = pathlib.Path(os.path.abspath(self.root / self.validate(key)))  # noqa: PTH100 -- abspath normalises `..` without following symlinks; resolve() would also follow them and change which keys are accepted
        if self.root not in target.parents:
            raise EscapeError(f"key {key!r} escapes the store root")
        if not self.direct(target):
            raise EscapeError(f"key {key!r} passes through a symbolic link")
        return target

    def describe(self, key: str, path: pathlib.Path, data: bytes) -> Metadata:
        """Builds the metadata of a file whose bytes are known.

        Args:
            key: The object key.
            path: The file holding the object.
            data: The file's content; its length and hash are reported.

        Returns:
            The metadata, with the file's modification time; the version is
            the content's SHA-256, which is what a conditional write
            compares.
        """
        stat = path.stat()
        digest = self.checksum(data)
        return Metadata(
            key=key,
            size=len(data),
            sha256=digest,
            modified=Metadata.stamp(stat.st_mtime),
            version=digest,
        )

    def put(
        self,
        key: str,
        data: bytes,
        *,
        exclusive: bool = False,
        expected: str | None = None,
    ) -> Metadata:
        """Stores `data` atomically.

        An unconditional put replaces the file through
        `scmle.durability.disk.write`; `exclusive` links a fully
        written temp file into place only if no object exists, and raises
        `ExistsError` if one does; `expected` compares and replaces
        under an exclusive lock that other processes respect. An invalid
        key raises `StoreError`.

        Args:
            key: The object key.
            data: The content to store.
            exclusive: Create the object only if none exists.
            expected: Replace only if the current version is this one.

        Returns:
            The metadata of the stored object.

        Raises:
            ValueError: If both conditions are given.
        """
        if exclusive and expected is not None:
            raise errors.InputError("use exclusive or expected, not both")
        path = self.locate(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        if exclusive:
            Claim(path).link(data)
        elif expected is not None:
            with self.locked(path):
                self.expect(key, path, expected)
                durability.disk.write(path, data)
        else:
            durability.disk.write(path, data)
        return self.describe(key, path, data)

    def expect(self, key: str, path: pathlib.Path, version: str) -> None:
        """Raises `ConflictError` unless the file holds `version`.

        Args:
            key: The object key, for the message.
            path: Its file.
            version: The version the caller expects.
        """
        try:
            current = self.checksum(path.read_bytes())
        except FileNotFoundError:
            raise ConflictError(
                f"no object {key!r} to replace", {"key": key}
            ) from None
        if current != version:
            raise ConflictError(
                f"object {key!r} changed", {"key": key, "version": current}
            )

    def get(self, key: str) -> tuple[bytes, Metadata]:
        """Reads an object.

        An invalid key raises `StoreError`.

        Args:
            key: The object key.

        Returns:
            The file's content and its metadata. The hash is computed from
            the bytes just read, so a changed file is never reported as
            corrupt.

        Raises:
            AbsentError: If there is no file under the key.
        """
        path = self.locate(key)
        try:
            data = path.read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise AbsentError(f"no object {key!r}") from None
        return data, self.describe(key, path, data)

    def head(self, key: str) -> Metadata:
        """Reads an object's metadata; the file is read to hash it.

        An invalid key raises `StoreError`, and a key with no file raises
        `AbsentError`.

        Args:
            key: The object key.

        Returns:
            The object's metadata.
        """
        return self.get(key)[1]

    def catalog(self, prefix: str = "") -> list[Metadata]:
        """Lists the objects under a prefix, sorted by key.

        Temporary files left by interrupted writers are not listed, nor is
        a file reached through a symbolic link. An invalid prefix raises
        `StoreError`.

        Args:
            prefix: Key prefix; empty for every object.

        Returns:
            The metadata of each matching object, sorted by key.
        """
        if prefix:
            self.validate(prefix.removesuffix("/"))
        found = []
        for path in sorted(self.root.rglob("*")):
            if (
                not path.is_file()
                or self.partial(path.name)
                or not self.direct(path)
            ):
                continue
            key = path.relative_to(self.root).as_posix()
            if key.startswith(prefix):
                found.append(self.head(key))
        return sorted(found, key=lambda meta: meta.key)

    def delete(self, key: str, *, expected: str | None = None) -> None:
        """Removes an object if present.

        An invalid key raises `StoreError`.

        Args:
            key: The object key.
            expected: Remove only if the current version is this one.
        """
        path = self.locate(key)
        if expected is None:
            path.unlink(missing_ok=True)
            return
        with self.locked(path):
            self.expect(key, path, expected)
            path.unlink()
