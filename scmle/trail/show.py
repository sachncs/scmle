"""A readable account of a trail, from the business question to outcomes."""

from collections.abc import Mapping
import dataclasses
import logging
from pathlib import Path
from typing import Any

from scmle.trail import records

logger = logging.getLogger(__name__)

WIDTH = 78


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Page:
    """A trail's ``trail.json`` laid out as text.

    Attributes:
        document: The parsed ``trail.json``.
        width: The display width a fact line is cut to.
    """

    document: Mapping[str, Any]
    width: int = WIDTH

    @classmethod
    def read(cls, directory: str | Path) -> "Page":
        """Reads the trail in a folder.

        Args:
            directory: The trail folder.

        Returns:
            The page. A folder without ``trail.json`` raises
            `FileNotFoundError`.
        """
        return cls(
            document=records.File(Path(directory) / records.TRAIL_FILE).read()
        )

    def clip(self, text: str) -> str:
        """Shortens a line to the display width.

        Args:
            text: The line.

        Returns:
            The line, or its first `width - 3` characters followed by `...`
            if it is longer than `width`.
        """
        if len(text) <= self.width:
            return text
        return text[: self.width - 3] + "..."

    def describe(self, facts: Mapping[str, Any]) -> list[str]:
        """Formats the facts of a step.

        Args:
            facts: The step's facts.

        Returns:
            One line per fact, sorted by name, each cut to the display width.
            A fact that is a non-empty list of mappings that all have `passed`
            gets one line per criterion (not cut, and no line for the fact
            itself) marked `ok` or `FAIL`.
        """
        lines = []
        for key in sorted(facts):
            value = facts[key]
            if (
                isinstance(value, list)
                and value
                and all(isinstance(i, dict) and "passed" in i for i in value)
            ):
                for item in value:
                    mark = "ok  " if item.get("passed") else "FAIL"
                    lines.append(
                        f"    [{mark}] {item.get('id')}: {item.get('path')} "
                        f"{item.get('op')} {item.get('value')} "
                        f"(observed {item.get('observed')})"
                    )
                continue
            lines.append(self.clip(f"    {key}: {value}"))
        return lines

    def render(self) -> str:
        """Renders the trail as text.

        Returns:
            The model, version, charter hash and head, then each numbered step
            with its facts and its records, each shown with the first 12
            characters of its digest.
        """
        document = self.document
        lines = [
            f"Trail for {document['model']} v{document['version']}",
            f"charter {document['charter_hash']}",
            f"head    {document['head']}",
            "",
        ]
        for index, step in enumerate(document["steps"], start=1):
            lines.append(f"{index}. {step['title']}  [{step['kind']}]")
            lines.extend(self.describe(step["facts"]))
            for relative, held in step["records"].items():
                lines.append(f"    record {relative}  {held[:12]}")
            lines.append("")
        return "\n".join(lines)
