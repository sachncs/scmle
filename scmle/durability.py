"""Filesystem durability primitives for content-addressed state writes.

`disk` is the one process-wide `Disk`: every writer goes through it, so the
per-path locks it keeps are shared by every object that writes a file.
"""

import contextlib
import logging
import os
import pathlib
import sys
import tempfile
import threading
import time

logger = logging.getLogger(__name__)

WINDOWS = sys.platform == "win32"
# Windows refuses to replace a file another handle still has open, usually
# for a few milliseconds (a reader, an indexer, a scanner).
REPLACE_ATTEMPTS = 8
REPLACE_DELAY_SECONDS = 0.02


class Disk:
    """Durable file writes, appends and flushes under per-path locks.

    Attributes:
        locks: The re-entrant lock of each guarded path, by resolved path.
        guard: Serialises creating an entry in `locks`.
    """

    def __init__(self) -> None:
        """Starts with no path locked."""
        self.locks: dict[str, threading.RLock] = {}
        self.guard = threading.Lock()

    def latch(self, path: str | pathlib.Path) -> threading.RLock:
        """Returns the re-entrant lock that guards one file.

        Every writer of a shared journal or index takes the lock for the same
        path, whichever object it goes through, so a read-modify-write or an
        append cannot interleave with another thread's. The lock is per
        process; it does not coordinate separate processes.

        Args:
            path: The guarded file or directory (symlinks are resolved).

        Returns:
            The lock for that path; the same object on every call.
        """
        key = os.path.realpath(path)
        with self.guard:
            lock = self.locks.get(key)
            if lock is None:
                lock = self.locks[key] = threading.RLock()
            return lock

    def append(self, path: str | pathlib.Path, text: str) -> None:
        """Appends text as one unit, never interleaved with another thread's.

        Args:
            path: File to append to (parent directories are created).
            text: Complete text to add, including its trailing newline.
        """
        target = pathlib.Path(path)
        with self.latch(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

    @staticmethod
    def sync(path: str | pathlib.Path) -> None:
        """Flushes an existing file's contents to stable storage.

        The file is opened for update because Windows rejects ``fsync`` on a
        read-only descriptor (``EBADF``) while POSIX accepts it.

        Args:
            path: File to flush; it must exist.
        """
        with pathlib.Path(path).open("r+b") as handle:
            os.fsync(handle.fileno())

    @staticmethod
    def flush(directory: str | pathlib.Path) -> None:
        """Flushes a directory entry after an atomic replacement.

        ``fsync`` on the temporary file protects its contents. A second
        ``fsync`` on the containing directory protects the rename itself from
        being lost during a sudden power failure. Windows does not expose a
        portable, supported directory-handle equivalent, so file flushing
        remains the available durability guarantee there.

        Args:
            directory: Directory whose metadata must be flushed.
        """
        if os.name == "nt":
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(pathlib.Path(directory), flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def swap(
        self, source: str | pathlib.Path, target: str | pathlib.Path
    ) -> None:
        """Atomically moves ``source`` over ``target``, tolerating Windows.

        The replacement holds the target's path lock, so in-process readers
        that take the same lock never overlap it. On Windows a replace can
        still be denied by a handle held elsewhere (another process); it is
        retried a bounded number of times with a short growing delay. Other
        platforms, and other errors, surface immediately.

        Args:
            source: Fully written temporary file.
            target: Destination path.

        Raises:
            PermissionError: If the replacement is still denied after the
                attempts, or at once on a platform other than Windows.
        """
        with self.latch(target):
            attempt = 1
            while True:
                try:
                    pathlib.Path(source).replace(target)
                except PermissionError:
                    if not WINDOWS or attempt >= REPLACE_ATTEMPTS:
                        logger.exception(
                            "replacing %s was denied after %d attempts",
                            target,
                            attempt,
                        )
                        raise
                    logger.debug(
                        "replacing %s was denied, retry %d", target, attempt
                    )
                    time.sleep(REPLACE_DELAY_SECONDS * attempt)
                    attempt += 1
                else:
                    return

    def write(self, path: str | pathlib.Path, content: bytes) -> None:
        """Writes bytes with flush, fsync, atomic replacement, and cleanup.

        The temporary file is created beside the destination so the
        replacement remains atomic on the supported filesystems. The
        containing directory is flushed after replacement so the directory
        entry is durable as well.

        Args:
            path: Destination file path.
            content: Complete file contents to persist.
        """
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            self.swap(temporary, target)
            self.flush(target.parent)
        except BaseException:
            logger.debug("removing the temporary file of %s", target)
            with contextlib.suppress(FileNotFoundError):
                pathlib.Path(temporary).unlink()
            raise


disk = Disk()
