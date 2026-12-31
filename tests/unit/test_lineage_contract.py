"""Tests for content-linked evidence graph contracts."""

import pytest

from scmle.contracts import lineage


class TestLineageContract:
    """The lineage contract tests."""

    @staticmethod
    def node(identifier: str, kind: lineage.Kind) -> lineage.Node:
        """Build a deterministic evidence node fixture."""
        return lineage.Node(
            identifier=identifier,
            kind=kind,
            digest=f"sha256:{identifier}",
            attributes={"path": f"{identifier}.json"},
        )

    @staticmethod
    def graph() -> lineage.Graph:
        """Build a small source-to-bundle graph."""
        result = lineage.Graph(
            (
                TestLineageContract.node("source", lineage.Kind.RAW_SOURCE),
                TestLineageContract.node("snapshot", lineage.Kind.SNAPSHOT),
                TestLineageContract.node("curation", lineage.Kind.CURATION),
                TestLineageContract.node("bundle", lineage.Kind.BUNDLE),
            )
        )
        result.connect(
            lineage.Edge(
                source="source", target="snapshot", relationship="materializes"
            )
        )
        result.connect(
            lineage.Edge(
                source="snapshot", target="curation", relationship="curated"
            )
        )
        result.connect(
            lineage.Edge(
                source="curation", target="bundle", relationship="packages"
            )
        )
        return result

    def test_graph_is_deterministic_and_content_addressed(self):
        """Equivalent registration orders produce the same graph digest."""
        first = self.graph()
        second = lineage.Graph(
            (
                self.node("bundle", lineage.Kind.BUNDLE),
                self.node("curation", lineage.Kind.CURATION),
                self.node("snapshot", lineage.Kind.SNAPSHOT),
                self.node("source", lineage.Kind.RAW_SOURCE),
            )
        )
        for edge in (
            lineage.Edge(
                source="curation", target="bundle", relationship="packages"
            ),
            lineage.Edge(
                source="source", target="snapshot", relationship="materializes"
            ),
            lineage.Edge(
                source="snapshot", target="curation", relationship="curated"
            ),
        ):
            second.connect(edge)

        assert first.reachable("source", "bundle")
        assert first.order() == (
            "source",
            "snapshot",
            "curation",
            "bundle",
        )
        assert first.digest() == second.digest()

    def test_graph_round_trip_preserves_digest_and_order(self):
        """Serialized evidence can be validated and restored independently."""
        original = self.graph()

        restored = lineage.Graph.decode(original.encode())

        assert restored.digest() == original.digest()
        assert restored.encode() == original.encode()

    def test_graph_rejects_conflicts_dangling_edges_and_cycles(self):
        """Evidence cannot become ambiguous or cyclic through registration."""
        result = self.graph()
        with pytest.raises(ValueError, match="conflicting evidence node"):
            result.add(self.node("source", lineage.Kind.SNAPSHOT))
        with pytest.raises(ValueError, match="unknown node"):
            result.connect(
                lineage.Edge(
                    source="bundle", target="missing", relationship="points"
                )
            )
        with pytest.raises(ValueError, match="acyclic"):
            result.connect(
                lineage.Edge(
                    source="bundle", target="source", relationship="loops"
                )
            )

    def test_graph_rejects_invalid_node_and_edge_metadata(self):
        """Empty identities and self-loops fail at the contract boundary."""
        with pytest.raises(ValueError, match="digest"):
            lineage.Node(
                identifier="source", kind=lineage.Kind.RAW_SOURCE, digest=""
            )
        with pytest.raises(ValueError, match="self-loops"):
            lineage.Edge(
                source="source", target="source", relationship="invalid"
            )
