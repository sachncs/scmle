"""Reading project configuration files."""

import dataclasses
import json
import logging
import pathlib
from typing import Any

from scmle.contracts import errors
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

SECTIONS = {
    "search": tasks.Search,
    "strategies": tasks.Strategies,
    "models": tasks.Candidates,
    "ensemble": tasks.Stacking,
    "derivation": tasks.Derivation,
    "selection": tasks.Selection,
    "decision": tasks.Threshold,
    "fairness": tasks.Fairness,
    "assurance": tasks.Assurance,
}
KEYWORDS = {"derivation": "graph"}
"""Section names whose `Project` keyword is another word."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Overlay:
    """The nested specification sections an optional JSON file declares.

    Attributes:
        sections: `Project` keyword to specification object; empty without
            a file.
    """

    sections: dict[str, Any]

    @classmethod
    def read(cls, path: str | pathlib.Path | None) -> "Overlay":
        """Reads the optional JSON file of nested specification sections.

        Args:
            path: JSON file whose keys are section names, or None.

        Returns:
            The overlay; its sections are empty without a file.

        Raises:
            ConfigError: For unknown sections.
        """
        if path is None:
            return cls(sections={})
        record = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        unknown = set(record) - set(SECTIONS)
        if unknown:
            logger.debug("unknown config sections %s", sorted(unknown))
            raise errors.ConfigError(
                f"unknown config sections {sorted(unknown)}; allowed: "
                f"{sorted(SECTIONS)}"
            )
        logger.debug("read config sections %s from %s", sorted(record), path)
        return cls(
            sections={
                KEYWORDS.get(str(name), str(name)): SECTIONS[name](**body)
                for name, body in record.items()
            }
        )
