"""Graph nodes, edges, event times, validation reports and their errors."""

import dataclasses
from datetime import datetime
from datetime import UTC
import logging
import math
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)


class GraphError(ValueError):
    """Base error for invalid graph data or graph input."""


class ParseError(GraphError):
    """Raised when a graph input file cannot be parsed."""


class TemporalError(GraphError):
    """Raised when temporal graph evidence is incomplete or invalid."""


class ValidationError(GraphError):
    """Raised when a graph fails structural validation.

    Attributes:
        report: The complete validation report that caused the error.
    """

    def __init__(self, report: "Validation") -> None:
        """Builds an error containing the complete validation report.

        Args:
            report: The validation report; its messages, joined by ``; ``,
                form the error message.
        """
        self.report = report
        super().__init__("; ".join(issue.message for issue in report.issues))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Node:
    """Immutable node with an optional numeric feature vector and label.

    Attributes:
        identifier: Non-empty node identifier.
        features: Finite numeric feature vector, stored as floats; may be
            empty.
        label: Optional node label.
    """

    identifier: str
    features: tuple[float, ...] = ()
    label: str | int | float | bool | None = None

    def __post_init__(self) -> None:
        """Validates the node identifier and numeric feature vector.

        Raises:
            ValueError: If node_id is not a non-empty string or a feature is
                not finite.
            TypeError: If a feature is not an int or float.
        """
        node_id: object = self.identifier
        if not isinstance(node_id, str) or not node_id.strip():
            raise errors.InputError("node_id must be a non-empty string")
        if any(not isinstance(value, (int, float)) for value in self.features):
            raise errors.KindError("node features must be numeric")
        if any(not math.isfinite(float(value)) for value in self.features):
            raise errors.InputError("node features must be finite")
        object.__setattr__(
            self,
            "features",
            tuple(float(value) for value in self.features),
        )

    @classmethod
    def cast(cls, value: "Node | str") -> "Node":
        """A node, or a featureless node for an identifier.

        Args:
            value: A node or a node identifier.

        Returns:
            The node unchanged, or a new node with that identifier.
        """
        return value if isinstance(value, Node) else cls(identifier=value)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Edge:
    """Immutable weighted edge between two node identifiers.

    Attributes:
        source: Non-empty identifier of the source node.
        target: Non-empty identifier of the target node.
        weight: Finite edge weight, stored as a float.
        relation: Non-empty relation name.
        time: Optional timezone-aware time, stored in UTC.
    """

    source: str
    target: str
    weight: float = 1.0
    relation: str = "default"
    time: datetime | None = None

    def __post_init__(self) -> None:
        """Validates endpoint, relation, and weight values.

        Raises:
            ValueError: If an endpoint or the relation is not a non-empty
                string, the weight is not finite, or the event time has no
                timezone.
            TypeError: If the weight is not numeric or the event time is not
                a datetime.
        """
        source: object = self.source
        target: object = self.target
        if not isinstance(source, str) or not source.strip():
            raise errors.InputError("edge source must be a non-empty string")
        if not isinstance(target, str) or not target.strip():
            raise errors.InputError("edge target must be a non-empty string")
        if not isinstance(self.weight, (int, float)):
            raise errors.KindError("edge weight must be numeric")
        if not math.isfinite(float(self.weight)):
            raise errors.InputError("edge weight must be finite")
        relation: object = self.relation
        if not isinstance(relation, str) or not relation.strip():
            raise errors.InputError("edge relation must be a non-empty string")
        if self.time is not None:
            if not isinstance(self.time, datetime):
                raise errors.KindError("event_time must be a datetime")
            if self.time.tzinfo is None or self.time.utcoffset() is None:
                raise errors.InputError("event_time must be timezone-aware")
            object.__setattr__(
                self,
                "time",
                self.time.astimezone(UTC),
            )
        object.__setattr__(self, "weight", float(self.weight))

    @staticmethod
    def normalize(value: datetime | str) -> datetime:
        """Parses and normalizes a timezone-aware event time to UTC.

        Args:
            value: A datetime, or ISO 8601 text; a trailing ``Z`` means UTC.

        Returns:
            The same instant as a UTC datetime.

        Raises:
            TemporalError: If the text is not ISO 8601, the value is
                neither datetime nor text, or the time has no timezone.
        """
        if isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith(("Z", "z")):
                normalized = normalized[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as error:
                raise TemporalError(
                    f"invalid graph event time: {value!r}"
                ) from error
        elif isinstance(value, datetime):
            parsed = value
        else:
            raise TemporalError("graph event time must be datetime or text")
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise TemporalError("graph event time must be timezone-aware")
        return parsed.astimezone(UTC)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Chronology:
    """Time-ordered graph edges separated at an explicit UTC cutoff.

    Attributes:
        cutoff: Timezone-aware cutoff, converted to UTC.
        past: Edges with event time at or before the cutoff.
        edges: Edges with event time after the cutoff.
    """

    cutoff: datetime
    past: tuple[Edge, ...]
    edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        """Validates the cutoff and timestamp completeness of both partitions.

        Raises:
            ValueError: If the cutoff is not timezone-aware or an edge in
                either partition has no event time.
        """
        if self.cutoff.tzinfo is None or self.cutoff.utcoffset() is None:
            raise errors.InputError("cutoff must be timezone-aware")
        object.__setattr__(
            self,
            "cutoff",
            self.cutoff.astimezone(UTC),
        )
        if any(edge.time is None for edge in self.past):
            raise errors.InputError("train_edges must contain event times")
        if any(edge.time is None for edge in self.edges):
            raise errors.InputError("future_edges must contain event times")

    @property
    def lookahead(self) -> bool:
        """Whether a training edge occurs after the cutoff."""
        cutoff = self.cutoff.astimezone(UTC)
        return any(
            edge.time is not None and edge.time > cutoff for edge in self.past
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Issue:
    """One deterministic graph validation finding.

    Attributes:
        code: Machine-readable issue code.
        message: Human-readable description.
        affected: Identifiers of the nodes or edge parts concerned.
    """

    code: str
    message: str
    affected: tuple[str, ...] = ()

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible issue mapping.

        Returns:
            A dict with `code`, `message` and `affected` (as a list).
        """
        return {
            "code": self.code,
            "message": self.message,
            "affected": list(self.affected),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Validation:
    """Complete graph validation result.

    Attributes:
        issues: Every issue found; empty when the graph is valid.
    """

    issues: tuple[Issue, ...]

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"is_valid": "valid", "error_codes": "codes"}
    )
    """Field names to the stored keys; `read` gives the field names back."""

    @property
    def valid(self) -> bool:
        """Whether no validation issues were found."""
        return not self.issues

    @property
    def codes(self) -> tuple[str, ...]:
        """The unique issue codes, sorted."""
        return tuple(sorted({issue.code for issue in self.issues}))

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible report mapping.

        Returns:
            A dict with `valid`, `codes` and `issues` (each issue as a
            dict).
        """
        return self.spelling.write(
            {
                "is_valid": self.valid,
                "error_codes": list(self.codes),
                "issues": [issue.encode() for issue in self.issues],
            }
        )
