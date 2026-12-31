"""Explanation evidence, provenance and the SBOM of a package.

`Survey` answers the dataset card (N3) and REFORMS (N4) checklists from
what the run recorded: the data manifest, the data profile, the bundle,
the provenance record, the configured seed and the holistic verdicts. An
item the run has no record for is left unanswered, so the checklist names
it as missing; nothing is filled from a default or a fixed text.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

import scmle
from scmle.artifacts import explanation_report
import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import explanations
from scmle.contracts import records
from scmle.contracts import reliability
from scmle.evaluation.holistic import verdict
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

# The catalogue ids whose verdicts answer the verdict-backed checklist
# items. Derivation: plan/research/ml_testing.md section 2: G20 is the PII
# scan the dataset card's `pii` item names (N3); K5 (train/test
# contamination), K6 (target leakage) and K7 (temporal and
# preprocessing-before-split leakage) are the split-independence and
# leakage tests of REFORMS module 6; A1 is the held-out metric with its
# interval (module 7).
PII = ("G20",)
LEAKAGE = ("K5", "K6", "K7")
METRICS = ("A1",)
# The axes whose verdicts say where results hold and where not (REFORMS
# module 8): distribution shift and slices.
LIMITS = (verdict.Axis.SHIFT, verdict.Axis.SLICES)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Survey:
    """What a run recorded, read as answers to the N3 and N4 checklists.

    Each answer names where it came from and restates no verdict's
    number (the card states those only as reconciled statements, N2);
    the counts it gives are the manifest's and the profile's. A
    verdict-backed item is answered by a verdict that measured
    (`verdict.Status.available`), never by one skipped or unassessable;
    the `metrics` item asks for a measured metric with its interval, so it
    is also answered by a verdict that stores both while it could not rule
    (`estimated`), as A1 does when no `assurance.gates.floor` is declared.

    Attributes:
        manifest: The dataset manifest (declared source, lineage and
            privacy metadata).
        profile: The data profile (feature plan, findings, leakage screen).
        model: The selected model's name.
        metric: The selection metric.
        provenance: The run's provenance record (`Documentation.notarise`).
        seed: The configured validation seed.
        verdicts: The holistic verdicts by probe name; empty without an
            assessment.
    """

    manifest: data.Manifest
    profile: data.Portrait
    model: str
    metric: str
    provenance: Mapping[str, Any]
    seed: int
    verdicts: Mapping[str, verdict.Verdict]

    def measured(self, codes: tuple[str, ...]) -> str | None:
        """The verdicts of some catalogue ids that measured.

        Args:
            codes: The catalogue ids.

        Returns:
            `<probe> (<ids>): <status>` per measured verdict, joined, or
            None when none measured.
        """
        lines = [
            f"{name} ({', '.join(found.ids)}): {found.status.value}"
            for name, found in sorted(self.verdicts.items())
            if found.status.available and set(found.ids) & set(codes)
        ]
        return "; ".join(lines) or None

    def estimated(self, codes: tuple[str, ...]) -> str | None:
        """The verdicts of some catalogue ids that measured an interval.

        A verdict counts when it measured (`measured`) or when it stores
        its statistic with both interval bounds although it did not rule,
        such as A1 without a declared floor.

        Args:
            codes: The catalogue ids.

        Returns:
            `<probe> (<ids>): <status>` per such verdict, joined, or None
            when there is none.
        """
        lines = [
            f"{name} ({', '.join(found.ids)}): {found.status.value}"
            for name, found in sorted(self.verdicts.items())
            if set(found.ids) & set(codes)
            and (
                found.status.available
                or None not in (found.statistic, found.low, found.high)
            )
        ]
        return "; ".join(lines) or None

    @staticmethod
    def declared(parts: Mapping[str, str]) -> str | None:
        """The declared metadata fields, by name.

        Args:
            parts: Field name to its declared value ("" when undeclared).

        Returns:
            `<name>: <value>` per declared field, joined, or None when no
            field is declared.
        """
        lines = [f"{k}: {v}" for k, v in parts.items() if v.strip()]
        return "; ".join(lines) or None

    def preprocessing(self) -> str:
        """The preprocessing the run applied, with any declared lineage.

        Returns:
            The feature plan's column counts by kind and dropped, then the
            declared transformations and label source.
        """
        plan = self.profile.plan
        lineage = self.manifest.lineage
        applied = (
            f"{len(plan.numeric)} numeric, {len(plan.categorical)} "
            f"categorical and {len(plan.text)} text features kept, "
            f"{len(plan.dropped)} columns dropped by the run's feature plan"
        )
        extra = self.declared(
            {
                "transformations": ", ".join(lineage.transformations),
                "labelling": lineage.labelling,
            }
        )
        return applied if extra is None else f"{applied}; {extra}"

    def datasheet(self) -> dict[str, str | None]:
        """The dataset card's answers (N3).

        `motivation` and `uses` have no record in a run (no configuration
        or manifest field states why the data exists or what it is fit
        for), so they stay unanswered. The reader fills `acquisition`
        with how this run read the data (`local-file`, `memory`), not how
        it was gathered, so `collection` needs a declared sampling frame
        or capture time. `anonymity` (G21) is left unanswered: no probe
        measures it and no table is released.

        Returns:
            Item name to its answer, None when unanswered.
        """
        source = self.manifest.source
        privacy = self.manifest.privacy
        frame = self.declared(
            {"sampling": source.sampling, "captured": source.captured}
        )
        return {
            "motivation": None,
            "composition": (
                f"{self.manifest.rows} rows of {self.manifest.columns} "
                f"{self.manifest.modality} columns, target "
                f"{self.manifest.target} (data manifest)"
            ),
            "collection": None
            if frame is None
            else self.declared(
                {
                    "sampling": source.sampling,
                    "captured": source.captured,
                    "acquisition": source.acquisition,
                }
            ),
            "preprocessing": self.preprocessing(),
            "uses": None,
            "distribution": self.declared(
                {
                    "license": source.license,
                    "access": source.access or privacy.access,
                }
            ),
            "maintenance": self.declared(
                {
                    "owner": source.owner,
                    "evolution": self.manifest.lineage.evolution,
                }
            ),
            "pii": self.measured(PII),
            "anonymity": None,
        }

    def reforms(self) -> dict[str, str | None]:
        """The REFORMS answers (N4).

        A study goal needs its population: the target alone does not
        answer it, so `goals` stays unanswered without a declared
        sampling frame.

        Returns:
            Item name to its answer, None when unanswered.
        """
        source = self.manifest.source
        record = self.provenance
        dataset = record.get("dataset", {})
        screen = self.profile.leakage.get("level")
        leakage = "; ".join(
            line
            for line in (
                None if screen is None else f"leakage screen level {screen}",
                self.measured(LEAKAGE),
            )
            if line
        )
        limits = [
            found
            for found in self.verdicts.values()
            if found.status.available and found.axis in LIMITS
        ]
        return {
            "goals": None
            if not source.sampling.strip()
            else (
                f"target {self.manifest.target} on the population "
                f"{source.sampling}"
            ),
            "reproducibility": None
            if not (record.get("config_hash") and dataset.get("data_hash"))
            else (
                "configuration, data, environment and seed recorded "
                f"(provenance.json, run {record.get('run_id')}, seed "
                f"{self.seed})"
            ),
            "quality": (
                f"{len(self.profile.quality)} quality and "
                f"{len(self.profile.risks)} risk findings in the data profile"
            ),
            "preprocessing": self.preprocessing(),
            "modeling": f"{self.model} selected by {self.metric}",
            "leakage": leakage or None,
            "metrics": self.estimated(METRICS),
            "generalization": None
            if not limits
            else f"{len(limits)} shift and slice verdicts measured",
        }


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
                holistic assessment (`releasing.ASSESSMENT`) gains the
                dataset card (N3) and REFORMS (N4) cells (`Survey`) and the
                card reconciliation (N2), which the release gates read.
                Without an assessment, the card states that the release
                status is unknown and the verdict-backed checklist items
                stay unanswered.
        """
        store = board.services.workspace
        stored = evaluation.get(releasing.ASSESSMENT)
        assessed = (
            None
            if stored is None
            else scmle.evaluation.holistic.assessment.Assessment.decode(stored)
        )
        survey = Survey(
            manifest=board.get(ingestion.Intake).manifest,
            profile=board.get(profiling.Partition).profile,
            model=bundle.info.model,
            metric=bundle.info.metric,
            provenance=evaluation["provenance"],
            seed=board.services.spec.validation.seed,
            verdicts={} if assessed is None else assessed.verdicts,
        )
        reporting = model_card.Reporting.answer(
            survey.datasheet(), survey.reforms()
        )
        if assessed is not None:
            assessed = reporting.lay(assessed)
        card = model_card.Card.assemble(
            manifest=board.get(ingestion.Intake).manifest,
            profile=board.get(profiling.Partition).profile,
            bundle=bundle,
            fingerprint=scmle.artifacts.bundle.Manifest.checksum(
                store.path(f"model/{scmle.artifacts.bundle.MANIFEST_FILE}")
            ),
            assessed=assessed,
            provenance=evaluation["provenance"],
            reporting=reporting,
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
