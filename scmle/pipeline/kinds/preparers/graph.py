"""The graph node preparer."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any
from typing import TYPE_CHECKING

import numpy

from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import curation
from scmle.data.modalities import graph
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds.preparers import scoring

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

NODES = 64
"""Most nodes one sample's one-hop context reports.

A review bound, not an estimate from data: the context is evidence a
person reads, so it is capped at a size one review can cover. Callers may
pass another bound to `Neighbourhood.around`.
"""

EDGES = 128
"""Most edges one sample's one-hop context reports: twice `NODES`.

Twice the node bound keeps a neighbourhood of mean degree up to four
(each edge counted at both ends) whole; denser contexts are truncated and
say so.
"""

FEATURES = 64
"""Most declared node features a knockout explanation masks, one each.

Each knockout scores the model once, so the bound caps an explanation at
64 model calls; feature sets wider than that keep their first 64 columns.
"""

REMARKS = (
    (
        "The baseline is inductive node classification on declared "
        "node features."
    ),
    (
        "It excludes topology-derived features across partitions and "
        "does not claim graph-neural-network support."
    ),
)
OCCLUSION_LIMITATIONS = (
    (
        "The perturbation masks declared node features, not "
        "graph topology or neighbor identity."
    ),
    (
        "Topology remains review context because the baseline "
        "does not consume edges."
    ),
    "Score changes are associational and not causal.",
)
LIMITATIONS = (
    "The baseline uses declared node features, not graph topology.",
    "One-hop context is evidence for review, not GNN attribution.",
    "No causal or counterfactual graph claim is made.",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Neighbourhood:
    """Bounded, deterministic one-hop topology evidence around one node.

    The record is review context for a node-feature baseline. It does not
    claim that the model used topology or that edge removal is a faithful
    graph-neural-network attribution method.

    Attributes:
        center: Node at the center of the subgraph.
        nodes: Selected node IDs, the center first, then neighbours in
            sorted order.
        edges: Edges among the selected nodes, in graph order.
        limit: Maximum number of nodes returned, including the center.
        bound: Maximum number of edges returned.
        neighbours: Count of every neighbour of the center.
        incident: Count of every edge touching the center.
        candidates: Count of the incident edges among the selected nodes.
    """

    center: str
    nodes: tuple[str, ...]
    edges: tuple[graph.Edge, ...]
    limit: int
    bound: int
    neighbours: int
    incident: int
    candidates: int

    @classmethod
    def around(
        cls,
        dataset: graph.Dataset,
        center: str,
        limit: int = NODES,
        bound: int = EDGES,
    ) -> Neighbourhood:
        """Collects the one-hop subgraph of a node within the bounds.

        Args:
            dataset: Graph the node belongs to.
            center: Node at the center of the subgraph.
            limit: Maximum number of nodes returned, including the center.
            bound: Maximum number of edges returned.

        Returns:
            The bounded neighbourhood.

        Raises:
            InputError: If `center` is blank or unknown, or a bound is
                below 1.
        """
        if not center.strip():
            raise errors.InputError("node_id must not be empty")
        if limit < 1:
            raise errors.InputError("max_nodes must be positive")
        if bound < 1:
            raise errors.InputError("max_edges must be positive")
        if center not in dataset.identifiers:
            raise errors.InputError(f"unknown graph node: {center}")
        incident = tuple(
            edge
            for edge in dataset.edges
            if center in (edge.source, edge.target)
        )
        neighbours = tuple(
            sorted(
                {
                    edge.target if edge.source == center else edge.source
                    for edge in incident
                }
            )
        )
        nodes = (center, *neighbours[: limit - 1])
        selected = set(nodes)
        candidates = tuple(
            edge
            for edge in incident
            if edge.source in selected and edge.target in selected
        )
        return cls(
            center=center,
            nodes=nodes,
            edges=candidates[:bound],
            limit=limit,
            bound=bound,
            neighbours=len(neighbours),
            incident=len(incident),
            candidates=len(candidates),
        )

    def links(self) -> list[dict[str, object]]:
        """Writes the selected edges as JSON-native mappings.

        Returns:
            Per edge its source, target, weight and relation.
        """
        return [
            {
                "source": edge.source,
                "target": edge.target,
                "weight": edge.weight,
                "relation": edge.relation,
            }
            for edge in self.edges
        ]

    def encode(self) -> dict[str, object]:
        """Writes the neighbourhood as a JSON-native mapping.

        Returns:
            Mapping with the center node, the selected node IDs, the edges
            among them, the limits, flags for whether nodes or edges were
            truncated, and the observed counts of incident edges and
            neighbours.
        """
        return {
            "center_node_id": self.center,
            "node_ids": list(self.nodes),
            "edges": self.links(),
            "limits": {"max_nodes": self.limit, "max_edges": self.bound},
            "truncated": {
                "nodes": self.neighbours > len(self.nodes) - 1,
                "edges": self.candidates > len(self.edges),
            },
            "observed_counts": {
                "incident_edges": self.incident,
                "neighbors": self.neighbours,
            },
        }


class Graph(prepared.Preparer):
    """Adapter for inductive node classification on graph node features.

    Attributes:
        dataset: Validated graph with declared node features.
    """

    modality = modalities.Modality.GRAPH

    def __init__(self, dataset: graph.Dataset) -> None:
        """Binds a validated graph with declared node features.

        Args:
            dataset: Graph the lifecycle runs on.
        """
        self.dataset = dataset

    @property
    def digest(self) -> str:
        """The full graph identity."""
        return self.dataset.identity

    @property
    def samples(self) -> tuple[graph.Node, ...]:
        """The canonical graph nodes."""
        return self.dataset.nodes

    def curate(self) -> curation.Curation:
        """Builds topology, feature, and label evidence.

        Returns:
            The curation report for the graph.
        """
        return self.dataset.curate()

    def split(self, seed: int) -> prepared.Partitions:
        """Splits nodes inductively and retains partition-local edge evidence.

        Args:
            seed: Random seed for the split.

        Returns:
            Train, validation and test partitions of nodes, with the node IDs of
            each under `groups`.
        """
        result = self.dataset.induct(seed=seed)
        by_id = {node.identifier: node for node in self.dataset.nodes}
        return prepared.Partitions(
            train=tuple(by_id[node_id] for node_id in result.train_nodes),
            validation=tuple(
                by_id[node_id] for node_id in result.validation_nodes
            ),
            test=tuple(by_id[node_id] for node_id in result.test_nodes),
            groups={
                "train": result.train_nodes,
                "validation": result.validation_nodes,
                "test": result.test_nodes,
            },
        )

    def features(self, samples: Sequence[graph.Node]) -> prepared.Batch:
        """Prepares declared node features without cross-partition topology.

        Args:
            samples: Nodes to featurize.

        Returns:
            Batch with one row per node, identified by its node ID, and one
            column per declared node feature.

        Raises:
            ValueError: If the graph declares no node features.
        """
        if not self.dataset.features:
            raise errors.InputError(
                "graph baseline requires declared node features"
            )
        rows = numpy.asarray(
            [sample.features for sample in samples], dtype=float
        )
        return prepared.Batch(
            sample_ids=tuple(sample.identifier for sample in samples),
            feature_names=self.dataset.features,
            values=rows,
        )

    def sample(self, sample: graph.Node) -> str:
        """Gives a node identity.

        Args:
            sample: Graph node.

        Returns:
            The node ID.
        """
        return sample.identifier

    def label(self, sample: graph.Node) -> object | None:
        """Gives the node label.

        Args:
            sample: Graph node.

        Returns:
            The node's label, or None if it has none.
        """
        return sample.label

    def elucidate(
        self,
        sample: Any,
        model: LogisticRegression,
        feature_names: Sequence[str],
        coefficients: numpy.ndarray,
    ) -> dict[str, object]:
        """Builds one-hop graph context and node-feature evidence.

        Args:
            sample: Graph node to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features.
            coefficients: Linear coefficients for the model's features, one per
                feature name.

        Returns:
            Mapping with the one-hop subgraph, the ten largest feature
            contributions (value times coefficient), the decision score and the
            change in score when each of up to 64 features is zeroed.

        Raises:
            TypeError: If `sample` is not a `Node`.
        """
        if not isinstance(sample, graph.Node):
            raise errors.KindError("sample must be a Node")
        subgraph = Neighbourhood.around(self.dataset, sample.identifier)
        values = numpy.asarray(sample.features, dtype=numpy.float64)
        decision = numpy.asarray(model.decision_function(values[None]))
        scorer = scoring.Scorer(model)
        anchored = scorer.anchor(values[None], decision)
        feature_terms = scorer.rank(
            (name, float(values[index] * coefficients[index]))
            for index, name in enumerate(feature_names)
        )
        raw_features = self.knockouts(sample, scorer, feature_names, anchored)
        return {
            "status": "available",
            "method": "one_hop_graph_context_and_node_feature_contribution",
            "node_id": sample.identifier,
            "neighbors": list(subgraph.nodes[1:]),
            "edges": subgraph.links(),
            "subgraph": subgraph.encode(),
            "feature_terms": [[name, value] for name, value in feature_terms],
            "decision_score": float(decision.reshape(-1)[0]),
            "model_uses_topology": False,
            "raw_input_occlusion": {
                "status": "available",
                "method": "raw_graph_node_feature_occlusion",
                "features": raw_features,
                "baseline": "zero replacement in source node features",
                "feature_space_only": False,
                "bounded_by": FEATURES,
                "limitations": list(OCCLUSION_LIMITATIONS),
            },
            "limitations": list(LIMITATIONS),
        }

    def monitor(self, observed: prepared.Preparer) -> dict[str, object]:
        """Builds graph identity and profile drift evidence.

        Args:
            observed: Adapter over the newly observed graph.

        Returns:
            Mapping with both graph identities and, per profile key, whether its
            value differs.

        Raises:
            TypeError: If `observed` is not a `Graph`.
        """
        if not isinstance(observed, Graph):
            raise errors.KindError("observed adapter must be a GraphPreparer")
        reference = self.dataset.profile().encode()
        current = observed.dataset.profile().encode()
        return {
            "reference_hash": self.dataset.identity,
            "observed_hash": observed.dataset.identity,
            "profile_delta": {
                key: current.get(key) != reference.get(key)
                for key in sorted(set(current) | set(reference))
            },
        }

    def remarks(self) -> tuple[str, ...]:
        """Describes graph lifecycle limits.

        Returns:
            Plain statements of what the baseline does and does not claim.
        """
        return REMARKS

    def knockouts(
        self,
        sample: graph.Node,
        scorer: scoring.Scorer,
        feature_names: Sequence[str],
        anchored: tuple[int, float],
    ) -> list[dict[str, object]]:
        """Scores the node with each of its first features zeroed in turn.

        Args:
            sample: Graph node to explain.
            scorer: Scorer of the fitted classifier.
            feature_names: Names of the model's features.
            anchored: The tracked class and the unmasked node's score for it.

        Returns:
            For each of up to `FEATURES` features, its name and index and the
            score change (unmasked minus masked).
        """
        tracked, original = anchored
        raw: list[dict[str, object]] = []
        for index in range(min(len(feature_names), FEATURES)):
            masked = list(sample.features)
            masked[index] = 0.0
            node = graph.Node(
                identifier=sample.identifier,
                features=tuple(masked),
                label=sample.label,
            )
            score = scorer.score(self.features((node,)).values, tracked)
            raw.append(
                {
                    "feature": feature_names[index],
                    "feature_index": index,
                    "score_delta_from_full": original - score,
                }
            )
        return raw
