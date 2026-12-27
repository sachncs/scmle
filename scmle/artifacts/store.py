"""Run directory management, the local backend for run evidence."""

import datetime
import json
import logging
import os
import pathlib
import tempfile
from typing import Any
from typing import Self

from scmle import durability

logger = logging.getLogger(__name__)

# The folder beside the run directories that holds their custody journals
# (`scmle.assurance.custody.journal.FOLDER`, not imported: artifacts sits
# below assurance).
CUSTODY = "custody"


class Workspace:
    """A run directory with helpers that write files inside it.

    `create` allocates a new uniquely named directory and `open` wraps an
    existing one.

    Attributes:
        run: Identifier of the run.
        directory: The run directory.
    """

    def __init__(self, run: str, directory: pathlib.Path) -> None:
        """Initializes the store over an existing directory.

        Args:
            run: Identifier of the run.
            directory: The run directory.
        """
        self.run = run
        self.directory = directory

    @classmethod
    def create(cls, root: str | pathlib.Path) -> Self:
        """Allocates `run_YYYYMMDD_NNN` under `root` without collisions.

        A run id whose custody journal or head remains is skipped even when
        its directory is gone, so a new run never inherits the custody
        record (an opened test set, a rejection) of a deleted one.

        Args:
            root: Parent directory (created if needed).

        Returns:
            A store for the new directory.
        """
        parent = pathlib.Path(root)
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
        number = 1
        while True:
            name = f"run_{stamp}_{number:03d}"
            custody = parent / CUSTODY
            if (custody / f"{name}.jsonl").exists() or (
                custody / f"{name}.head"
            ).exists():
                number += 1
                continue
            try:
                (parent / name).mkdir()
                logger.info("allocated run directory %s", name)
                return cls(name, parent / name)
            except FileExistsError:
                # handled: expected collision; next run id tried
                number += 1

    @classmethod
    def open(cls, directory: str | pathlib.Path) -> Self:
        """Opens an existing run directory (for resume).

        Args:
            directory: A directory previously created by `create`.

        Returns:
            A store over it.

        Raises:
            FileNotFoundError: If the path is not an existing directory.
        """
        path = pathlib.Path(directory)
        if not path.is_dir():
            logger.debug("refused to open a missing run directory")
            raise FileNotFoundError(f"run directory not found: {path}")
        return cls(path.name, path)

    def path(self, relative: str) -> pathlib.Path:
        """Returns a path inside the run directory.

        Args:
            relative: Path relative to the run directory.

        Returns:
            The run directory joined with `relative` (absolute only if the
            directory is; the file need not exist).
        """
        return self.directory / relative

    def write(self, relative: str, payload: Any) -> None:
        """Writes `payload` as indented JSON, creating parent directories.

        Values `json` cannot encode are rendered with `str`. The write goes
        through `save`, so it is atomic.

        Args:
            relative: File path relative to the run directory.
            payload: The JSON-serializable value to write.
        """
        self.save(relative, json.dumps(payload, indent=2, default=str))

    def save(self, relative: str, text: str) -> None:
        """Atomically writes plain text, creating parent directories.

        The text goes to a temporary file beside the destination, is flushed
        and fsynced, and then replaces the destination with `os.replace`; the
        directory is synced afterwards (not on Windows). Any failure removes
        the temporary file and propagates. The temporary file sits in the same
        directory so the replace stays atomic on the supported operating
        systems and filesystems.

        Args:
            relative: File path relative to the run directory.
            text: The text to write, encoded as UTF-8 with LF line endings.
        """
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, location = tempfile.mkstemp(
            prefix=f".{target.name}.", dir=target.parent
        )
        temporary = pathlib.Path(location)
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(target)
            durability.disk.flush(target.parent)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
