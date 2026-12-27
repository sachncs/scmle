"""The content-linked graph of a completed package."""

import hashlib
from typing import Any

import scmle.artifacts.bundle
from scmle.contracts import lineage
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import bracketing
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import selecting


class Tracing(bracketing.Bracketing):
    """The content-linked graph and the artifact checksums.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def trace(
        self,
        board: engine.Board,
        store: Any,
    ) -> lineage.Graph:
        """Builds the content-linked graph for one completed package.

        The graph is validated; the package (`packaging.Package`) keeps it.

        Args:
            board: The run's board, supplying the manifest, split and trial.
            store: The run store holding the hashed artifacts (curation
                report, pipeline, evaluation, bundle manifest).

        Returns:
            The graph from the raw source through the snapshot, curation,
            optional feature graph, split, model and evaluation to the bundle,
            with an explanations node when explanation files exist.
        """
        split = board.get(profiling.Partition).split
        selected = products.require(
            board.get(selecting.Choice).selected, "selected"
        )
        graph = lineage.Graph()

        split_parent = self.originate(board, store, graph)

        self.extend(
            graph,
            lineage.Node(
                identifier="split",
                kind=lineage.Kind.SPLIT,
                digest=split.manifest.fingerprint,
                attributes={"artifact": "validation_manifest.json"},
            ),
            (split_parent, "partitions"),
        )
        pipeline_path = store.path("model/pipeline.joblib")
        model_manifest_path = store.path(
            f"model/{scmle.artifacts.bundle.MANIFEST_FILE}"
        )
        self.extend(
            graph,
            lineage.Node(
                identifier="model",
                kind=lineage.Kind.MODEL,
                digest=scmle.artifacts.bundle.Manifest.checksum(pipeline_path),
                attributes={"model_family": selected.model},
            ),
            ("split", "trains"),
        )
        self.extend(
            graph,
            lineage.Node(
                identifier="evaluation",
                kind=lineage.Kind.EVALUATION,
                digest=scmle.artifacts.bundle.Manifest.checksum(
                    store.path("evaluation.json")
                ),
                attributes={"artifact": "evaluation.json"},
            ),
            ("model", "evaluates"),
        )
        explained = self.annotate(store, graph)
        self.extend(
            graph,
            lineage.Node(
                identifier="bundle",
                kind=lineage.Kind.BUNDLE,
                digest=scmle.artifacts.bundle.Manifest.checksum(
                    model_manifest_path
                ),
                attributes={
                    "artifact": "model/" + scmle.artifacts.bundle.MANIFEST_FILE
                },
            ),
            ("model", "packages"),
            ("evaluation", "gates"),
            *([("explanations", "includes")] if explained else []),
        )
        graph.validate()
        return graph

    @staticmethod
    def extend(
        graph: lineage.Graph, node: lineage.Node, *edges: tuple[str, str]
    ) -> None:
        """Adds a node and, in order, an edge into it from each parent.

        Args:
            graph: The graph being built.
            node: The node to add.
            *edges: Each parent's identifier and the relationship of its
                edge into the node.
        """
        graph.add(node)
        for source, relationship in edges:
            graph.connect(
                lineage.Edge(
                    source=source,
                    target=node.identifier,
                    relationship=relationship,
                )
            )

    def originate(
        self,
        board: engine.Board,
        store: Any,
        graph: lineage.Graph,
    ) -> str:
        """Adds the source, snapshot, curation and feature-graph nodes.

        Args:
            board: The run's board, supplying the manifest.
            store: The run store holding the curation report.
            graph: The graph being built.

        Returns:
            The node the split descends from: the feature graph when the
            project declares one, else the curation.
        """
        manifest = board.get(ingestion.Intake).manifest
        raw_digest = manifest.lineage.digests.get(
            "raw-source", manifest.digests["data"]
        )
        graph.add(
            lineage.Node(
                identifier="raw-source",
                kind=lineage.Kind.RAW_SOURCE,
                digest=raw_digest,
                attributes={"uri": manifest.uri},
            )
        )
        graph.add(
            lineage.Node(
                identifier="snapshot",
                kind=lineage.Kind.SNAPSHOT,
                digest=manifest.snapshot or manifest.digests["data"],
                attributes={"dataset_id": manifest.identifier},
            )
        )
        graph.connect(
            lineage.Edge(
                source="raw-source",
                target="snapshot",
                relationship="materializes",
            )
        )
        graph.add(
            lineage.Node(
                identifier="curation",
                kind=lineage.Kind.CURATION,
                digest=scmle.artifacts.bundle.Manifest.checksum(
                    store.path("curation_report.json")
                ),
                attributes={"artifact": "curation_report.json"},
            )
        )
        graph.connect(
            lineage.Edge(
                source="snapshot", target="curation", relationship="curated"
            )
        )

        if board.services.spec.derivation.nodes:
            graph.add(
                lineage.Node(
                    identifier="feature-graph",
                    kind=lineage.Kind.FEATURE_GRAPH,
                    digest=board.services.spec.derivation.fingerprint(),
                    attributes={
                        "version": str(board.services.spec.derivation.version)
                    },
                )
            )
            graph.connect(
                lineage.Edge(
                    source="curation",
                    target="feature-graph",
                    relationship="transforms",
                )
            )
            return "feature-graph"
        return "curation"

    def annotate(self, store: Any, graph: lineage.Graph) -> bool:
        """Adds the explanations node when explanation files exist.

        Args:
            store: The run store holding the explanation files.
            graph: The graph being built, holding the model and evaluation.

        Returns:
            Whether the node was added.
        """
        explanation_paths = sorted(
            store.path("explanations").glob("*.json")
            if store.path("explanations").exists()
            else ()
        )
        if explanation_paths:
            explanation_identity = hashlib.sha256(
                "\n".join(
                    f"{path.name}:"
                    f"{scmle.artifacts.bundle.Manifest.checksum(path)}"
                    for path in explanation_paths
                ).encode("utf-8")
            ).hexdigest()
            graph.add(
                lineage.Node(
                    identifier="explanations",
                    kind=lineage.Kind.EXPLANATION,
                    digest=explanation_identity,
                    attributes={"artifact_count": str(len(explanation_paths))},
                )
            )
            graph.connect(
                lineage.Edge(
                    source="model",
                    target="explanations",
                    relationship="explains",
                )
            )
            graph.connect(
                lineage.Edge(
                    source="evaluation",
                    target="explanations",
                    relationship="contextualizes",
                )
            )
        return bool(explanation_paths)

    def lineage(self, store: Any) -> dict[str, str]:
        """Returns checksums of the artifacts a run produced, for lineage.

        Args:
            store: The run store whose artifacts are hashed.

        Returns:
            A mapping from artifact path to its SHA-256 checksum, for the
            known artifacts that exist.
        """
        names = (
            "config.json",
            "dataset_manifest.json",
            "dataset_card.json",
            "model_card.json",
            "source_registry.json",
            "fault_injection_plan.json",
            "provenance.json",
            "sbom.json",
            "release_attestation.json",
            "release_evidence.json",
            "parameter_estimation.json",
            "evidence_graph.json",
            "evaluation.json",
            f"model/{scmle.artifacts.bundle.MANIFEST_FILE}",
            f"model/{scmle.artifacts.bundle.MODEL_FILE}",
            "explanations/permutation_importance.html",
            "explanations/partial_dependence.html",
            "explanations/pairwise_interaction.html",
        )
        return {
            name: scmle.artifacts.bundle.Manifest.checksum(store.path(name))
            for name in names
            if store.path(name).exists()
        }
