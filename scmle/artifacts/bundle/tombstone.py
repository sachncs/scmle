"""The retirement mark of a bundle: a retired bundle is never loaded.

Retiring a model writes `retired.json` into its bundle directory. The file is
not one of the bundle's checksummed members, so the bundle's content address
does not change, and `Bundle.load` refuses the directory before reading
anything else. Every path that serves or scores a bundle loads it first, so a
retired model is refused by `scmle predict`, `batch`, `serve`, `package`,
`export-onnx` and the registry alike.
"""

import dataclasses
import json
import logging
import pathlib

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import records

FILE = "retired.json"

logger = logging.getLogger(__name__)


class RetiredError(errors.BlockedError):
    """A retired bundle was asked to load, score or serve."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tombstone:
    """The retirement mark of one bundle directory.

    Attributes:
        directory: The bundle directory.
    """

    directory: pathlib.Path

    def mark(self, record: records.Layout) -> None:
        """Writes the retirement mark into the bundle directory.

        Args:
            record: What the mark says: at least `reason` and `retired`.

        Raises:
            ArtifactError: If the directory does not exist.
        """
        if not self.directory.is_dir():
            raise errors.ArtifactError(
                f"no such bundle directory: {self.directory}"
            )
        text = json.dumps(dict(record), indent=2, sort_keys=True) + "\n"
        durability.disk.write(self.directory / FILE, text.encode("utf-8"))
        logger.info("retired the bundle at %s", self.directory)

    def read(self) -> records.Layout | None:
        """Returns the retirement mark of the bundle, if it has one.

        Returns:
            The mark, or None when the bundle is not retired. A mark that
            cannot be parsed still retires the bundle and reads as
            `{"reason": "unreadable retirement mark"}`.
        """
        path = self.directory / FILE
        if not path.is_file():
            return None
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            # handled: a damaged mark still retires the bundle
            logger.warning("unreadable retirement mark at %s", path)
            return {"reason": "unreadable retirement mark"}
        return found if isinstance(found, dict) else {"reason": str(found)}

    def enforce(self) -> None:
        """Refuses a retired bundle.

        Raises:
            RetiredError: If the directory carries a retirement mark.
        """
        found = self.read()
        if found is not None:
            logger.debug("refused the retired bundle at %s", self.directory)
            raise RetiredError(
                f"the model at {self.directory} was retired"
                f" ({found.get('retired', 'date unknown')}): "
                f"{found.get('reason', 'no reason recorded')}",
                {"retirement": found},
            )
