"""Layout of a trail folder and the small readers its modules share.

A trail folder holds ``trail.json`` (the chained steps), ``reports/`` (the
derived reports) and ``retained/`` (verbatim copies of the records the trail
was built from). Everything a reviewer needs is inside it; nothing is read
from the machine that produced the model.
"""

import abc
from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar

from scmle.contracts import errors

logger = logging.getLogger(__name__)

FORMAT = 2
# A megabyte: large enough to amortise reads, small enough to stay resident.
CHUNK = 1 << 20
TRAIL_FILE = "trail.json"
RETAINED = "retained"
REPORTS = "reports"
INPUTS = "inputs.json"
EXPLORATORY = "reports/exploratory_report.json"
EXPERIMENTS = "reports/experiment_comparison.json"
OUTCOME_TRACKING = "reports/outcome_tracking.json"
ROLES = ("analyst", "stakeholder", "reviewer")
RUN_FILES = (
    "analysis_charter.json",
    "hypothesis_ledger.jsonl",
    "confirmed_claims.json",
    "negative_control.json",
    "baseline_report.json",
    "causal_claims.json",
    "custody_log.jsonl",
    "error_budget.json",
    "split_manifest.json",
    "evaluation.json",
    "curation_report.json",
    "dataset_manifest.json",
    "feasibility.json",
    "framing_link.json",
    "model/model_manifest.json",
)
FRAMING_FILES = (
    "framing_draft.json",
    "framing_questions.json",
    "decision_cost_model.json",
)
REGISTRY_FILES = ("registry.json", "audit.jsonl", "release_state.json")
DEPLOYMENT_FILES = (
    "deployment_ledger.jsonl",
    "loop_state.json",
    "observed_outcomes.json",
)


class File:
    """One file of a trail folder, read and written as JSON.

    Attributes:
        path: The file.
    """

    __slots__ = ("path",)

    def __init__(self, path: Path) -> None:
        """Binds the file.

        Args:
            path: The file.
        """
        self.path = path

    def checksum(self) -> str:
        """Digests the file's bytes, a megabyte at a time.

        Returns:
            The hex SHA-256 digest.
        """
        digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def read(self) -> Any:
        """Reads the file as JSON.

        Returns:
            The parsed JSON value. A missing file raises `FileNotFoundError` and
            text that is not JSON raises `ValueError`.
        """
        return json.loads(self.path.read_text(encoding="utf-8"))

    def scan(self) -> list[dict[str, Any]]:
        """Reads the file as JSON lines.

        Returns:
            One parsed object per non-blank line.
        """
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def write(self, value: Any) -> None:
        """Writes sorted, indented JSON with a trailing newline.

        Args:
            value: A JSON-serializable value; the file's directory is created.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )


class Operator(abc.ABC):
    """A comparison a criterion names by its symbol.

    Each subclass registers under its `symbol` in `known`.
    """

    known: ClassVar[dict[str, type["Operator"]]] = {}
    symbol: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an operator under its symbol.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Operator.known[cls.symbol] = cls

    @classmethod
    def named(cls, symbol: str) -> "Operator":
        """The operator a symbol names.

        Args:
            symbol: One of `>=`, `<=`, `>`, `<`, `==`.

        Returns:
            The operator.

        Raises:
            InputError: For an unknown symbol.
        """
        if symbol not in cls.known:
            logger.debug("refused unknown operator %r", symbol)
            raise errors.InputError(f"unknown operator {symbol!r}")
        return cls.known[symbol]()

    @abc.abstractmethod
    def holds(self, value: Any, bound: Any) -> bool:
        """Applies the comparison.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            The result of `value symbol bound`; incomparable types raise
            `TypeError`.
        """


class Least(Operator):
    """At least the bound."""

    symbol = ">="

    def holds(self, value: Any, bound: Any) -> bool:
        """Tests `value >= bound`.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            Whether the value is at least the bound.
        """
        return bool(value >= bound)


class Most(Operator):
    """At most the bound."""

    symbol = "<="

    def holds(self, value: Any, bound: Any) -> bool:
        """Tests `value <= bound`.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            Whether the value is at most the bound.
        """
        return bool(value <= bound)


class Above(Operator):
    """Strictly above the bound."""

    symbol = ">"

    def holds(self, value: Any, bound: Any) -> bool:
        """Tests `value > bound`.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            Whether the value is above the bound.
        """
        return bool(value > bound)


class Below(Operator):
    """Strictly below the bound."""

    symbol = "<"

    def holds(self, value: Any, bound: Any) -> bool:
        """Tests `value < bound`.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            Whether the value is below the bound.
        """
        return bool(value < bound)


class Equal(Operator):
    """Equal to the bound."""

    symbol = "=="

    def holds(self, value: Any, bound: Any) -> bool:
        """Tests `value == bound`.

        Args:
            value: The observed value.
            bound: The value compared against.

        Returns:
            Whether the value equals the bound.
        """
        return bool(value == bound)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pointer:
    """A ``file#dotted.path`` reference into a trail's records.

    Attributes:
        name: The file, relative to ``retained/``, or the name of a derived
            report.
        dotted: Path components separated by dots; numbers index lists. Empty
            for the whole document.
    """

    name: str
    dotted: str

    @classmethod
    def parse(cls, spec: str) -> "Pointer":
        """Splits ``file#dotted.path``.

        Args:
            spec: The file name, optionally followed by `#` and a dotted path.

        Returns:
            The pointer.
        """
        name, separator, dotted = spec.partition("#")
        return cls(name=name, dotted=dotted if separator else "")

    def follow(self, document: Any) -> Any:
        """Follows the dotted path through mappings and lists.

        A list index that is not an integer raises `ValueError` and one out of
        range raises `IndexError`.

        Args:
            document: A parsed JSON value.

        Returns:
            The value at the path, or the document for an empty path.

        Raises:
            KeyError: If a mapping lacks a component, or the path continues into
                a value that is neither a mapping nor a list.
        """
        if not self.dotted:
            return document
        value = document
        for part in self.dotted.split("."):
            if isinstance(value, Mapping):
                value = value[part]
            elif isinstance(value, list):
                value = value[int(part)]
            else:
                raise KeyError(self.dotted)
        return value

    def resolve(self, directory: Path, derived: Mapping[str, Any]) -> Any:
        """Reads the value the pointer names.

        The file is relative to ``retained/``; a name that is a key of
        `derived` (the tracer uses ``exploratory``, ``experiments`` and
        ``outcomes``) names that derived report instead.

        Args:
            directory: The trail folder.
            derived: The derived reports by pseudo-file name.

        Returns:
            The whole document, or the value at the dotted path. A path missing
            in the document raises `KeyError` (see `follow` for the list-index
            errors) and a missing file raises `FileNotFoundError`.
        """
        if self.name in derived:
            return self.follow(derived[self.name])
        return self.follow(File(directory / RETAINED / self.name).read())
