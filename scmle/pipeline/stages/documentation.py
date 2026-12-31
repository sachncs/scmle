"""Explanation evidence, provenance and the SBOM of a package."""

import logging
from typing import Any

import scmle
from scmle.artifacts import explanation_report
import scmle.artifacts.bundle
from scmle.contracts import explanations
from scmle.contracts import records
from scmle.contracts import reliability
import scmle.evaluation.holistic.assessment
import scmle.explainability.suite
from scmle.governance import model_card
from scmle.governance import sbom
from scmle.pipeline import engine
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import releasing

logger = logging.getLogger(__name__)


class Documentation(releasing.Releasing):
    """Model card, explanation evidence, SBOM and fault-injection plan.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def explain(
        self,
        board: engine.Board,
        store: Any,
    ) -> dict[str, dict[str, Any]]:
        """Persists portable evidence for explanations produced by the run.

        Each record is written as JSON, with an HTML rendering, under
        `explanations/`.

        Args:
            board: The run's board, holding the diagnostics, manifest and
                split.
            store: The run store; the evidence is written under `explanations/`.

        Returns:
            A mapping from diagnostic name to its evidence record, for each
            explanation diagnostic that ran without error and has a report.
        """
        manifest = board.get(ingestion.Intake).manifest
        location = store.path(f"model/{scmle.artifacts.bundle.MANIFEST_FILE}")
        digest = scmle.artifacts.bundle.Manifest.checksum(location)
        snapshot = explanations.Snapshot(
            identifier=manifest.identifier,
            version=manifest.snapshot or manifest.digests["data"],
            digest=manifest.digests["data"],
        )
        lineage = explanations.Lineage(
            version=board.services.spec.derivation.version,
            fingerprint=board.services.spec.derivation.fingerprint(),
        )
        catalogue = {
            diagnostic.name: diagnostic
            for diagnostic in scmle.explainability.suite.PANOPLY
        }
        evidence: dict[str, dict[str, Any]] = {}
        for name, diagnostic in catalogue.items():
            result = board.get(examination.Readings).diagnostics.get(name)
            if (
                result is None
                or "error" in result
                or result.get("available") is False
            ):
                continue
            path = store.path(f"diagnostics/{name}.json")
            if not path.exists():
                continue
            record = self.substantiate(
                board,
                diagnostic,
                (path, digest),
                snapshot,
                lineage,
            )
            evidence[name] = record.model_dump(mode="json")
            store.write(f"explanations/{name}.json", evidence[name])
            store.save(
                f"explanations/{name}.html",
                explanation_report.Renderer().render(
                    record, title=f"{name} explanation"
                ),
            )
        return evidence

    def substantiate(
        self,
        board: engine.Board,
        diagnostic: Any,
        report: tuple[Any, str],
        snapshot: explanations.Snapshot,
        lineage: explanations.Lineage,
    ) -> Any:
        """Builds the evidence record of one explanation diagnostic.

        Args:
            board: The run's board, holding the diagnostics and split.
            diagnostic: The explanation diagnostic.
            report: The path of its report and the digest of the bundle
                manifest.
            snapshot: The dataset snapshot explained.
            lineage: The feature graph's version and fingerprint.

        Returns:
            The evidence record.
        """
        split = board.get(profiling.Partition).split
        result = board.get(examination.Readings).diagnostics[diagnostic.name]
        path, digest = report
        limitations = [
            "associational evidence is not causal evidence",
            "stability and fidelity require separate validation",
        ]
        if result.get("truncated"):
            limitations.append("feature coverage was truncated by budget")
        return scmle.explainability.suite.Provenance(
            model=digest,
            bundle=digest,
            inputs=split.manifest.fingerprint,
            snapshot=snapshot,
            lineage=lineage,
            parameters={"seed": board.services.spec.validation.seed},
            timestamp=board.services.clock.now(),
            software=scmle.__version__,
            uncertainty={
                "status": "not_estimated",
                "reason": "explanation evidence does not estimate "
                "prediction uncertainty",
            },
            stability={
                "status": "not_estimated",
                "reason": "repeatability must be evaluated separately",
            },
            limitations=tuple(limitations),
            caveat=(
                "This explanation describes model associations; it does "
                "not establish that changing a feature causes an outcome."
            ),
            clearance=explanations.Clearance(
                decision="allowed",
                reason=(
                    "diagnostic output contains aggregate feature evidence"
                ),
            ),
            links=(
                explanations.Link(
                    relation="diagnostic-report",
                    uri=f"diagnostics/{diagnostic.name}.json",
                    digest=scmle.artifacts.bundle.Manifest.checksum(path),
                ),
            ),
        ).substantiate(diagnostic, result)

    def notarise(
        self,
        board: engine.Board,
        store: Any,
        bundle: scmle.artifacts.bundle.Bundle,
    ) -> dict[str, Any]:
        """Builds a content-linked provenance record for the packaged run.

        The record is also written to `provenance.json`.

        Args:
            board: The run's board, supplying the manifest and configuration.
            store: The run store, supplying the run id and model manifest.
            bundle: The packaged model bundle, supplying the model and
                environment information.

        Returns:
            The provenance record: run id, software version, configuration
            hash, dataset, model manifest digest, environment and signature
            presence.
        """
        manifest = board.get(ingestion.Intake).manifest
        location = store.path(f"model/{scmle.artifacts.bundle.MANIFEST_FILE}")
        record = {
            "schema_version": 1,
            "run_id": store.run,
            "software_version": scmle.__version__,
            "config_hash": board.services.spec.digest(),
            "dataset": {
                "snapshot_id": manifest.snapshot or manifest.digests["data"],
                "dataset_id": manifest.identifier,
                "data_hash": manifest.digests["data"],
                "raw_source_hash": manifest.lineage.digests.get("raw-source"),
            },
            "model": {
                "manifest_path": (
                    f"model/{scmle.artifacts.bundle.MANIFEST_FILE}"
                ),
                "manifest_sha256": scmle.artifacts.bundle.Manifest.checksum(
                    location
                ),
                "model_name": bundle.info.model,
                "model_version": bundle.info.version,
            },
            "environment": {
                "python": bundle.info.python,
                "platform": bundle.info.platform,
                "libraries": bundle.info.libraries,
                "lock": bundle.info.lock(),
            },
            "signature": {
                "path": f"model/{scmle.artifacts.bundle.SIGNATURE_FILE}",
                "present": store.path(
                    f"model/{scmle.artifacts.bundle.SIGNATURE_FILE}"
                ).exists(),
            },
        }
        store.write("provenance.json", record)
        return record

    def inventory(
        self,
        store: Any,
        bundle: scmle.artifacts.bundle.Bundle,
    ) -> dict[str, Any]:
        """Builds and persists the packaged environment's SBOM.

        Args:
            store: The run store receiving `sbom.json`.
            bundle: The packaged model bundle, supplying the environment.

        Returns:
            The software bill of materials.
        """
        record = sbom.Sbom(
            distributions=bundle.info.environment,
            software=scmle.__version__,
        ).build(store.run)
        store.write("sbom.json", record)
        return record

    def portray(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
        evaluation: records.Layout,
    ) -> None:
        """Writes the model card, filled from the holistic assessment.

        Args:
            board: The run's board.
            bundle: The saved bundle.
            evaluation: The evaluation record, holding the provenance
                record (`notarise`, under `provenance`) the card's
                provenance section restates; gains the card, and its
                holistic assessment (`releasing.ASSESSMENT`) gains the card
                reconciliation (N2), which the release gates read. Without
                an assessment, the card states that the release status is
                unknown.
        """
        store = board.services.workspace
        stored = evaluation.get(releasing.ASSESSMENT)
        assessed = (
            None
            if stored is None
            else scmle.evaluation.holistic.assessment.Assessment.decode(stored)
        )
        card = model_card.Card.assemble(
            manifest=board.get(ingestion.Intake).manifest,
            profile=board.get(profiling.Partition).profile,
            bundle=bundle,
            fingerprint=scmle.artifacts.bundle.Manifest.checksum(
                store.path(f"model/{scmle.artifacts.bundle.MANIFEST_FILE}")
            ),
            assessed=assessed,
            provenance=evaluation["provenance"],
        )
        if assessed is not None:
            evaluation[releasing.ASSESSMENT] = card.reconcile(assessed).encode()
        evaluation["model_card"] = card.encode()
        store.write("model_card.json", card.encode())

    def persist(self, store: Any) -> dict[str, Any]:
        """Persists the production fault-injection plan, marked as not run.

        Args:
            store: The run store receiving `fault_injection_plan.json`.

        Returns:
            The fault-injection plan of the production beta, marked as not
            executed with the release blocked, since the fault plan declares
            required evidence and does not claim that the scenarios ran.
        """
        record = reliability.Registry.prerelease().encode()
        record["execution_status"] = "planned"
        record["release_blocked"] = True
        record["limitation"] = (
            "The plan declares required fault evidence; it does not claim "
            "that the scenarios have executed."
        )
        store.write("fault_injection_plan.json", record)
        return record
