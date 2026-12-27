"""Identity, validation and components of a graph."""

from collections import defaultdict
import hashlib
import json
import logging
import math
from typing import Any

from scmle.data.modalities.graph.elements import Edge
from scmle.data.modalities.graph.elements import Issue
from scmle.data.modalities.graph.elements import Node
from scmle.data.modalities.graph.elements import Validation
from scmle.data.modalities.graph.elements import ValidationError

logger = logging.getLogger(__name__)


class Structure:
    """Identity, validation and components of a graph.

    Attributes:
        nodes: Nodes, sorted by identifier.
        edges: Edges, in canonical order.
        directed: Whether edges are directed.
        features: Names of the node feature columns.
    """

    __slots__ = ()

    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    directed: bool
    features: tuple[str, ...]

    @property
    def identifiers(self) -> tuple[str, ...]:
        """The node identifiers, in canonical (sorted) order."""
        return tuple(node.identifier for node in self.nodes)

    @property
    def identity(self) -> str:
        """The canonical SHA-256 identity, independent of input ordering.

        For an undirected graph the endpoints of each edge are sorted before
        hashing; feature names are hashed in sorted order.

        Returns:
            The SHA-256 hex digest of the canonical JSON of the content.
        """
        nodes: list[dict[str, Any]] = [
            {
                "node_id": node.identifier,
                "features": list(node.features),
                "label": node.label,
            }
            for node in self.nodes
        ]
        edges: list[dict[str, Any]] = [
            {
                "source": edge.source,
                "target": edge.target,
                "weight": edge.weight,
                "relation": edge.relation,
                "event_time": (edge.time.isoformat() if edge.time else None),
            }
            for edge in self.edges
        ]
        if not self.directed:
            for record in edges:
                source = str(record["source"])
                target = str(record["target"])
                record["source"], record["target"] = sorted((source, target))
        payload = {
            "directed": self.directed,
            "feature_names": sorted(str(name) for name in self.features),
            "nodes": sorted(nodes, key=lambda record: str(record["node_id"])),
            "edges": sorted(
                edges,
                key=lambda record: (
                    str(record["source"]),
                    str(record["target"]),
                    str(record["relation"]),
                    float(record["weight"]),
                    str(record["event_time"]),
                ),
            ),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def validate(self) -> Validation:
        """Finds missing endpoints, duplicates, self-loops, and bad weights.

        Returns:
            A report with the issues found, in edge order followed by
            duplicates. Codes are `missing_endpoint`, `self_loop`,
            `invalid_weight` and `duplicate_edge`.
        """
        declared = set(self.identifiers)
        issues: list[Issue] = []
        counts: defaultdict[tuple[str, str, str, str], int] = defaultdict(int)
        for edge in self.edges:
            if edge.source not in declared:
                issues.append(
                    Issue(
                        code="missing_endpoint",
                        message=(
                            f"edge source '{edge.source}' is not a declared "
                            "node"
                        ),
                        affected=(edge.source,),
                    )
                )
            if edge.target not in declared:
                issues.append(
                    Issue(
                        code="missing_endpoint",
                        message=(
                            f"edge target '{edge.target}' is not a declared "
                            "node"
                        ),
                        affected=(edge.target,),
                    )
                )
            if edge.source == edge.target:
                issues.append(
                    Issue(
                        code="self_loop",
                        message=f"self-loop found on node '{edge.source}'",
                        affected=(edge.source,),
                    )
                )
            if not math.isfinite(edge.weight):
                issues.append(
                    Issue(
                        code="invalid_weight",
                        message=(
                            f"edge '{edge.source}->{edge.target}' has a "
                            "non-finite weight"
                        ),
                        affected=(edge.source, edge.target),
                    )
                )
            key = self.canonicalize(edge)
            counts[key] += 1
        for key, count in sorted(counts.items()):
            if count > 1:
                issues.append(
                    Issue(
                        code="duplicate_edge",
                        message=f"edge {key[0]}->{key[1]} ({key[2]}) occurs "
                        f"{count} times",
                        affected=key,
                    )
                )
        return Validation(issues=tuple(issues))

    def ensure(self) -> None:
        """Raises `ValidationError` unless the graph is valid.

        Raises:
            ValidationError: If `validate` finds any issue.
        """
        report = self.validate()
        if not report.valid:
            logger.debug("graph failed validation with codes %s", report.codes)
            raise ValidationError(report)

    def canonicalize(self, edge: Edge) -> tuple[str, str, str, str]:
        """Returns the canonical duplicate-detection key for an edge.

        Args:
            edge: The edge.

        Returns:
            The tuple (first endpoint, second endpoint, relation, ISO event
            time or empty text). The endpoints are sorted when the graph is
            undirected. The weight is not part of the key.
        """
        endpoints = (edge.source, edge.target)
        if not self.directed:
            endpoints = tuple(sorted(endpoints))  # type: ignore[assignment]
        moment = edge.time.isoformat() if edge.time else ""
        return (endpoints[0], endpoints[1], edge.relation, moment)

    def components(self) -> tuple[frozenset[str], ...]:
        """Returns deterministic weakly connected components.

        Edges are treated as undirected and edges to undeclared nodes are
        ignored.

        Returns:
            The components as frozensets of node identifiers, ordered by
            their smallest identifier.
        """
        adjacency: dict[str, set[str]] = {
            identifier: set() for identifier in self.identifiers
        }
        for edge in self.edges:
            if edge.source in adjacency and edge.target in adjacency:
                adjacency[edge.source].add(edge.target)
                adjacency[edge.target].add(edge.source)
        remaining = set(adjacency)
        components: list[frozenset[str]] = []
        while remaining:
            root = min(remaining)
            pending = [root]
            component: set[str] = set()
            while pending:
                identifier = pending.pop()
                if identifier not in remaining:
                    continue
                remaining.remove(identifier)
                component.add(identifier)
                pending.extend(sorted(adjacency[identifier] & remaining))
            components.append(frozenset(component))
        return tuple(sorted(components, key=min))
