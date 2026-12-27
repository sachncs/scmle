"""Profiling and curation of a graph."""

from collections import defaultdict
from collections.abc import Mapping
import logging

import numpy

from scmle.contracts import data
from scmle.data.modalities.curation import Curation
from scmle.data.modalities.graph.evidence import Connectivity
from scmle.data.modalities.graph.evidence import Degrees
from scmle.data.modalities.graph.evidence import Profile
from scmle.data.modalities.graph.preparation import Preparation

logger = logging.getLogger(__name__)


class Survey(Preparation):
    """Profiling and curation of a graph.

    Attributes:
        uri: URI the graph was loaded from.
    """

    __slots__ = ()

    uri: str

    def census(self) -> Degrees:
        """Profiles node counts, labels, features, and undirected degree.

        A self-loop adds one to its node's degree.

        Returns:
            The node profile.
        """
        degrees = dict.fromkeys(self.identifiers, 0)
        for edge in self.edges:
            if edge.source in degrees:
                degrees[edge.source] += 1
            if edge.target in degrees and edge.target != edge.source:
                degrees[edge.target] += 1
        values = tuple(degrees.values())
        return Degrees(
            nodes=len(self.nodes),
            isolated=sum(value == 0 for value in values),
            labeled=sum(node.label is not None for node in self.nodes),
            dimension=max(
                (len(node.features) for node in self.nodes), default=0
            ),
            degree_min=min(values, default=0),
            degree_max=max(values, default=0),
            degree_mean=float(numpy.mean(values)) if values else 0.0,
        )

    def inspect(self) -> Connectivity:
        """Profiles edge counts, duplicate edges, loops, and weights.

        Returns:
            The edge profile.
        """
        weights = tuple(edge.weight for edge in self.edges)
        duplicates = sum(max(0, count - 1) for count in self.tally().values())
        return Connectivity(
            edges=len(self.edges),
            duplicates=duplicates,
            loops=sum(edge.source == edge.target for edge in self.edges),
            weight_min=min(weights) if weights else None,
            weight_max=max(weights) if weights else None,
            weight_mean=float(numpy.mean(weights)) if weights else None,
        )

    def tally(self) -> dict[tuple[str, str, str, str], int]:
        """Returns canonical edge multiplicities.

        Returns:
            A dict from `canonicalize` to the number of edges with that key.
        """
        counts: defaultdict[tuple[str, str, str, str], int] = defaultdict(int)
        for edge in self.edges:
            counts[self.canonicalize(edge)] += 1
        return dict(counts)

    def profile(self) -> Profile:
        """Returns the combined graph profile.

        Returns:
            The profile with identity, direction, component count, and node
            and edge profiles.
        """
        return Profile(
            identity=self.identity,
            directed=self.directed,
            components=len(self.components()),
            node=self.census(),
            edge=self.inspect(),
        )

    def curate(self) -> Curation:
        """Builds graph-structure evidence before choosing a graph model.

        Returns:
            A curation report for modality ``graph`` whose sample count is
            the node count. The profile holds the graph profile, node label
            counts and temporal status (`complete`, `mixed` or `absent`).
            Findings cover partly timestamped edges, duplicate edges,
            isolated nodes, missing declared features and mixed labelled and
            unlabelled nodes.
        """
        profile = self.profile()
        labels = Curation.tally(node.label for node in self.nodes)
        summary = profile.encode()
        summary["node"]["label_counts"] = labels
        summary["temporal"] = self.timeline()
        quality, risk = self.findings(profile, summary["temporal"], labels)
        return Curation(
            modality="graph",
            dataset_hash=self.identity,
            samples=len(self.nodes),
            profile=summary,
            findings=quality,
            risk_findings=risk,
        )

    def timeline(self) -> dict[str, str | int]:
        """Summarises how completely the edges carry event times.

        Returns:
            Status ``"complete"`` with the earliest and latest event time when
            every edge is timed, ``"mixed"`` with the timed and untimed counts
            when only some are, and ``"absent"`` when none is.
        """
        timed = [edge for edge in self.edges if edge.time is not None]
        times = tuple(edge.time for edge in timed if edge.time is not None)
        if times and len(times) == len(self.edges):
            return {
                "status": "complete",
                "event_time_min": min(times).isoformat(),
                "event_time_max": max(times).isoformat(),
            }
        if timed:
            return {
                "status": "mixed",
                "timed_edge_count": len(timed),
                "untimed_edge_count": len(self.edges) - len(timed),
            }
        return {"status": "absent"}

    def findings(
        self,
        profile: Profile,
        temporal: Mapping[str, object],
        labels: dict[str, int],
    ) -> tuple[tuple[data.Finding, ...], tuple[data.Finding, ...]]:
        """Builds the quality and risk findings of a graph curation.

        Args:
            profile: Its profile.
            temporal: Its temporal summary (see `timeline`).
            labels: Its node label counts.

        Returns:
            The quality findings (mixed temporal state, duplicate edges,
            isolated nodes, no declared features) and the risk findings (mixed
            label state).
        """
        quality: list[data.Finding] = []
        if temporal["status"] == "mixed":
            quality.append(
                Curation.flaw(
                    "quality.graph-mixed-temporal-state",
                    data.Severity.WARNING,
                    {"source": self.uri},
                    {"temporal": temporal},
                    "Supply event times for every edge or explicitly use a "
                    "non-temporal graph capability.",
                    blocking=False,
                )
            )
        if profile.edge.duplicates:
            quality.append(
                Curation.flaw(
                    "quality.graph-duplicate-edges",
                    data.Severity.WARNING,
                    {"source": self.uri},
                    {"duplicate_edge_count": (profile.edge.duplicates)},
                    "Declare whether parallel edges are valid or deduplicate "
                    "them.",
                    blocking=False,
                )
            )
        if profile.node.isolated:
            quality.append(
                Curation.flaw(
                    "quality.graph-isolated-nodes",
                    data.Severity.WARNING,
                    {"source": self.uri},
                    {"isolated_node_count": profile.node.isolated},
                    "Confirm isolated nodes are valid for the intended task.",
                    blocking=False,
                )
            )
        if not self.features:
            quality.append(
                Curation.flaw(
                    "quality.graph-no-declared-features",
                    data.Severity.INFO,
                    {"source": self.uri},
                    {"node_count": profile.node.nodes},
                    "Declare node features or select a topology-only model "
                    "explicitly.",
                    blocking=False,
                )
            )
        risk = self.risks(labels)
        logger.debug(
            "graph curation found %d quality and %d risk findings",
            len(quality),
            len(risk),
        )
        return tuple(quality), tuple(risk)

    def risks(self, labels: dict[str, int]) -> list[data.Finding]:
        """Builds the risk findings of a graph curation.

        Args:
            labels: Its node label counts.

        Returns:
            One warning when labelled and unlabelled nodes are mixed;
            otherwise nothing.
        """
        if "unlabeled" not in labels or len(labels) <= 1:
            return []
        return [
            Curation.flaw(
                "risk.graph-mixed-label-state",
                data.Severity.WARNING,
                {"source": self.uri},
                {"label_counts": labels},
                "Declare whether unlabeled nodes are valid for the "
                "intended graph task before training.",
                blocking=False,
            )
        ]
