"""The immutable graph dataset."""

from collections.abc import Iterable
import dataclasses
import logging
from pathlib import Path

from scmle.contracts import errors
from scmle.data.modalities.graph.elements import Edge
from scmle.data.modalities.graph.elements import Node
from scmle.data.modalities.graph.files import Edgelist
from scmle.data.modalities.graph.survey import Survey

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dataset(Survey):
    """Immutable graph dataset with canonical node and edge ordering.

    Attributes:
        nodes: Nodes, sorted by identifier; identifiers are unique.
        edges: Edges, sorted by source, target, relation, weight and event
            time.
        directed: Whether edges are directed.
        features: Names of the node feature columns; when given, they
            match the populated feature length.
        uri: URI the graph was loaded from.
    """

    nodes: tuple[Node, ...] = ()
    edges: tuple[Edge, ...] = ()
    directed: bool = True
    features: tuple[str, ...] = ()
    uri: str = "memory://"

    def __post_init__(self) -> None:
        """Normalizes collections and checks basic shape invariants.

        Raises:
            ValueError: If node identifiers repeat, populated feature
                vectors differ in length, feature_names does not match that
                length, or a feature name is blank.
        """
        nodes = tuple(sorted(self.nodes, key=lambda node: node.identifier))
        edges = tuple(
            sorted(
                self.edges,
                key=lambda edge: (
                    edge.source,
                    edge.target,
                    edge.relation,
                    edge.weight,
                    edge.time.isoformat() if edge.time else "",
                ),
            )
        )
        if len({node.identifier for node in nodes}) != len(nodes):
            raise errors.InputError("node identifiers must be unique")
        dimensions = {len(node.features) for node in nodes if node.features}
        if len(dimensions) > 1:
            raise errors.InputError(
                "all populated node feature vectors must have equal length"
            )
        if (
            self.features
            and dimensions
            and len(self.features) != next(iter(dimensions))
        ):
            raise errors.InputError(
                "feature_names must match the node feature dimension"
            )
        if any(not name.strip() for name in self.features):
            raise errors.InputError(
                "feature_names must not contain empty names"
            )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "features", tuple(self.features))

    @classmethod
    def connect(
        cls,
        edges: Iterable[Edge],
        nodes: Iterable[Node | str] | None = None,
        directed: bool = True,
        feature_names: Iterable[str] = (),
        source_uri: str = "memory://",
    ) -> "Dataset":
        """Builds a graph and derives nodes when no node collection is given.

        Args:
            edges: The edges.
            nodes: Nodes or node identifiers. When None, one featureless
                node is created for every edge endpoint.
            directed: Whether edges are directed.
            feature_names: Names of the node feature columns.
            source_uri: URI recorded as the graph source.

        Returns:
            The new graph. It is not validated beyond the invariants checked
            on construction; call `ensure` for endpoint checks.
        """
        edge_values = tuple(edges)
        if nodes is None:
            node_values = tuple(
                Node(identifier=node_id)
                for node_id in sorted(
                    {
                        endpoint
                        for edge in edge_values
                        for endpoint in (edge.source, edge.target)
                    }
                )
            )
        else:
            node_values = tuple(Node.cast(value) for value in nodes)
        return cls(
            nodes=node_values,
            edges=edge_values,
            directed=directed,
            features=tuple(feature_names),
            uri=source_uri,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        nodes: Iterable[Node | str] | None = None,
        directed: bool = True,
        source_column: str = "source",
        target_column: str = "target",
        weight_column: str = "weight",
        relation_column: str = "relation",
        time_column: str | None = None,
    ) -> "Dataset":
        """Loads CSV or JSONL edges into a validated graph dataset.

        Args:
            path: Edge file (``.csv``, ``.jsonl`` or ``.ndjson``).
            nodes: Nodes or node identifiers. When None, nodes are derived
                from the edge endpoints.
            directed: Whether edges are directed.
            source_column: Name of the source column or key.
            target_column: Name of the target column or key.
            weight_column: Name of the weight column or key.
            relation_column: Name of the relation column or key.
            time_column: Name of the event-time column or key, or None for
                untimed edges.

        Returns:
            The graph, with its source URI set to the file's URI. Errors
            from `Edgelist.read` propagate; a graph that fails `validate`
            raises ValidationError.
        """
        edges = Edgelist(
            source=source_column,
            target=target_column,
            weight=weight_column,
            relation=relation_column,
            time=time_column,
        ).read(path)
        graph = cls.connect(
            edges,
            nodes=nodes,
            directed=directed,
            source_uri=Path(path).expanduser().resolve(strict=False).as_uri(),
        )
        graph.ensure()
        logger.info(
            "loaded a graph of %d nodes and %d edges",
            len(graph.nodes),
            len(graph.edges),
        )
        return graph
