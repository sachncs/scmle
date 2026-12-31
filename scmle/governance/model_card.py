"""Machine-generated model cards (Card v3), filled from the holistic assessment.

A card states the run's identity, its intended and excluded uses, and one
section per evaluation axis of plan/responsible_ml_plan.md section 3:
performance, behaviour, calibration, uncertainty, robustness, shift,
slices, fairness, privacy, explanations and data, with the `resources`
(M3 latency and footprint) and `provenance` (M1 determinism) sections of
plan/research/ml_testing.md section 3.1. The provenance section's
`Lineage` restates the run's provenance record (`provenance.json`). It
adds the coverage matrix (failures first), the release gates' rulings, the
declared gate and probe opt-outs with their reasons, the card
reconciliation (N2), and the dataset card (N3) and REFORMS (N4) checklists
(`Reporting`): each item's answer from what the run recorded, and each item
nobody answered named as missing, never filled.

Every number a section states is a `reconcile.Statement` citing the
verdict it came from, so `reconcile.Reconciler` checks the whole card
against the `assessment.Assessment` it was filled from; the value of the
bar a verdict was held to is one of them, so a configured bar shows as
the probe used it. The card states no other measured number. Only the
current version is read; an older card is refused, never migrated.
"""

from collections.abc import Mapping
import dataclasses
import datetime
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import Self

import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import reconcile
from scmle.governance import findings

logger = logging.getLogger(__name__)

# The keys a stored card cannot do without, beyond its version.
KEYS = (
    "model",
    "version",
    "digests",
    "task",
    "metric",
    "dataset",
    "snapshot",
    "use",
    "excluded",
    "limitations",
    "features",
    "artifacts",
    "support",
    "review",
    "generated",
    "sections",
    "coverage",
    "gates",
    "waivers",
    "optouts",
    "reconciliation",
    "provenance",
    "reporting",
)

EXCLUSIONS = (
    (
        "It is not evidence of causal effect or fairness outside "
        "the declared evaluation slices."
    ),
    "It must not be used with inputs that fail the packaged schema.",
    "It is not a production approval without independent review.",
)
"""The out-of-scope uses every machine-generated card states."""
ARTIFACTS = (
    "dataset_card.json",
    "dataset_manifest.json",
    "evaluation.json",
    "explanations/permutation_importance.json",
    "explanations/permutation_importance.html",
    "explanations/partial_dependence.json",
    "explanations/partial_dependence.html",
    "explanations/pairwise_interaction.json",
    "explanations/pairwise_interaction.html",
    "provenance.json",
    "sbom.json",
)
"""The evidence files a card points a reviewer to."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lineage:
    """The run's provenance record, as the card's provenance section states it.

    Every value is copied from the record `Documentation.notarise` writes
    to `provenance.json`; none is measured, so none is reconciled (N2).
    The record's library list and lock are left in the record, and its
    model manifest digest is the card's own fingerprint.

    Attributes:
        run: The run identifier.
        software: The scmle version that ran it.
        configuration: The digest of the run's configuration.
        dataset: The dataset identifier.
        snapshot: The dataset snapshot.
        data: The digest of the data.
        source: The digest of the raw source, None when not recorded.
        python: The Python version of the packaged environment.
        platform: The platform of the packaged environment.
        signed: Whether the model bundle carries a signature.
    """

    run: str
    software: str
    configuration: str
    dataset: str
    snapshot: str
    data: str
    source: str | None
    python: str
    platform: str
    signed: bool

    @classmethod
    def trace(cls, record: Mapping[str, Any]) -> Self:
        """The lineage of a provenance record.

        Args:
            record: The record written to `provenance.json`.

        Returns:
            The lineage.

        Raises:
            InputError: When the record lacks a section or a key.
        """
        try:
            dataset = record["dataset"]
            environment = record["environment"]
            source = dataset["raw_source_hash"]
            return cls(
                run=str(record["run_id"]),
                software=str(record["software_version"]),
                configuration=str(record["config_hash"]),
                dataset=str(dataset["dataset_id"]),
                snapshot=str(dataset["snapshot_id"]),
                data=str(dataset["data_hash"]),
                source=None if source is None else str(source),
                python=str(environment["python"]),
                platform=str(environment["platform"]),
                signed=bool(record["signature"]["present"]),
            )
        except KeyError as error:
            logger.debug("refused: provenance record without %s", error)
            raise errors.InputError(
                f"provenance record lacks {error}"
            ) from error

    def encode(self) -> records.Layout:
        """The JSON mapping of the lineage.

        Returns:
            Every field.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a lineage written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The lineage.

        Raises:
            InputError: When a key is missing.
        """
        names = [field.name for field in dataclasses.fields(cls)]
        missing = [name for name in names if name not in layout]
        if missing:
            logger.debug("refused: card provenance without %s", missing)
            raise errors.InputError(f"card provenance lacks {missing}")
        source = layout["source"]
        return cls(
            **{
                name: str(layout[name])
                for name in names
                if name not in ("source", "signed")
            },
            source=None if source is None else str(source),
            signed=bool(layout["signed"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Disclosure:
    """One checklist (N3 or N4) as the card states it.

    Attributes:
        block: The checked block: the answered and missing items and its
            exact verdict.
        answers: Each answered item's answer, as the run recorded it; an
            item nobody answered has no entry and is in `block.missing`.
    """

    block: reconcile.Block
    answers: Mapping[str, str]

    @classmethod
    def check(
        cls, checklist: reconcile.Checklist, answers: Mapping[str, str | None]
    ) -> Self:
        """Checks the answers against a checklist.

        Args:
            checklist: The checklist (`reconcile.Datasheet` or
                `reconcile.Reforms`).
            answers: Item name to its answer; None or a blank string when
                the run recorded none.

        Returns:
            The disclosure, holding only the filled answers.
        """
        block = checklist.check(answers)
        return cls(
            block=block,
            answers={name: str(answers[name]) for name in block.answered},
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the disclosure.

        Returns:
            The block and the answers.
        """
        return {"block": self.block.encode(), "answers": dict(self.answers)}

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a disclosure written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The disclosure.
        """
        return cls(
            block=reconcile.Block.decode(layout["block"]),
            answers={str(k): str(v) for k, v in layout["answers"].items()},
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reporting:
    """The reporting checklists of a card: the dataset card and REFORMS.

    Attributes:
        datasheet: The dataset card's fields (N3, `reconcile.Datasheet`).
        reforms: The REFORMS modules (N4, `reconcile.Reforms`).
    """

    datasheet: Disclosure
    reforms: Disclosure

    @classmethod
    def answer(
        cls,
        datasheet: Mapping[str, str | None],
        reforms: Mapping[str, str | None],
    ) -> Self:
        """Checks both checklists.

        No table or synthetic data leaves a run, so the dataset card is
        checked as not released (its anonymity item is not required).

        Args:
            datasheet: The dataset card's answers by item name.
            reforms: The REFORMS answers by item name.

        Returns:
            The checked checklists.
        """
        return cls(
            datasheet=Disclosure.check(reconcile.Datasheet(), datasheet),
            reforms=Disclosure.check(reconcile.Reforms(), reforms),
        )

    def lay(self, assessed: assessment.Assessment) -> assessment.Assessment:
        """The assessment with the N3 and N4 verdicts in its matrix.

        Like the card reconciliation (N2), each is a matrix cell no
        registered probe records, under the checklist's name; neither is
        a required cell nor a verdict of the multiplicity review, since
        both are exact record checks, not hypothesis tests.

        Args:
            assessed: The run's holistic assessment.

        Returns:
            A new assessment whose matrix holds both cells and whose
            rulings read that matrix.
        """
        table = assessed.table.record(
            reconcile.Datasheet.name, self.datasheet.block.outcome
        ).record(reconcile.Reforms.name, self.reforms.block.outcome)
        return assessment.Assessment.settle(
            verdicts=assessed.verdicts,
            table=table,
            reconciliation=assessed.reconciliation,
            variables=assessed.variables,
            waivers=assessed.waivers,
            optouts=assessed.optouts,
            elapsed=assessed.elapsed,
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the checklists.

        Returns:
            Each checklist under its cell name.
        """
        return {
            reconcile.Datasheet.name: self.datasheet.encode(),
            reconcile.Reforms.name: self.reforms.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads checklists written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The checklists.
        """
        return cls(
            datasheet=Disclosure.decode(layout[reconcile.Datasheet.name]),
            reforms=Disclosure.decode(layout[reconcile.Reforms.name]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Card:
    """Reviewable context for one packaged model.

    Attributes:
        model: The model's name.
        version: The model's version.
        fingerprint: Digest identifying the packaged model.
        task: The declared task.
        metric: The selection metric.
        dataset: The dataset identifier.
        snapshot: The dataset snapshot.
        use: The intended use.
        excluded: The out-of-scope uses.
        limitations: The limitations, the release status among them.
        features: The model's input names.
        artifacts: The evidence files the card points a reviewer to.
        support: The support level.
        evidence: The sections, coverage matrix, rulings, opt-outs and
            reconciliation, filled from the holistic assessment.
        provenance: The run's provenance record, stated beside the
            provenance section's verdicts.
        reporting: The dataset card (N3) and REFORMS (N4) checklists.
        status: The review status.
        generated: When the card was written (ISO 8601).
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 3

    model: str
    version: str
    fingerprint: str
    task: str
    metric: str
    dataset: str
    snapshot: str
    use: str
    excluded: tuple[str, ...]
    limitations: tuple[str, ...]
    features: tuple[str, ...]
    artifacts: tuple[str, ...]
    support: str
    evidence: findings.Findings
    provenance: Lineage
    reporting: Reporting
    status: str = "machine_generated_unreviewed"
    generated: str = dataclasses.field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )

    def __post_init__(self) -> None:
        """Checks the fields required for a useful review record.

        Raises:
            InputError: If a required text field is blank, or the out-of-scope
                or limitations list is empty.
        """
        for name in (
            "model",
            "version",
            "fingerprint",
            "task",
            "metric",
            "dataset",
            "snapshot",
            "use",
            "support",
            "status",
            "generated",
        ):
            if not getattr(self, name).strip():
                raise errors.InputError(f"{name} must not be empty")
        if not self.excluded:
            raise errors.InputError("out_of_scope must not be empty")
        if not self.limitations:
            raise errors.InputError("limitations must not be empty")

    @staticmethod
    def caveat(stated: findings.Findings) -> tuple[str, ...]:
        """Returns the limitations a card states for its findings.

        Args:
            stated: The card's findings.

        Returns:
            The fixed limitations (human review, snapshot scope, associational
            explanations) and the release limitation of the findings
            (`findings.Findings.caveat`): the status is unknown when no
            assessment was recorded, and the blocking gates are named when
            the gates block release.
        """
        return (
            "This machine-generated card requires human review before release.",
            (
                "Evaluation results describe the declared snapshot and split; "
                "they do not establish production-population performance."
            ),
            "Associational explanations are not causal claims.",
            *stated.caveat(),
        )

    @classmethod
    def assemble(
        cls,
        *,
        manifest: data.Manifest,
        profile: data.Portrait,
        bundle: scmle.artifacts.bundle.Bundle,
        fingerprint: str,
        assessed: assessment.Assessment | None,
        provenance: Mapping[str, Any],
        reporting: Reporting,
    ) -> Self:
        """Builds a card from the exact data, model and holistic assessment.

        Args:
            manifest: The dataset manifest, supplying the dataset and snapshot
                identifiers.
            profile: The dataset profile, supplying the feature names.
            bundle: The packaged model bundle, supplying the model identity,
                task and metric.
            fingerprint: Digest identifying the packaged model.
            assessed: The run's holistic assessment; None when the run
                recorded none, which the limitations state.
            provenance: The run's provenance record (`provenance.json`).
            reporting: The checked N3 and N4 checklists, whose cells the
                assessment's matrix holds (`Reporting.lay`).

        Returns:
            A card with fixed use, out-of-scope and evidence-file texts,
            review status ``machine_generated_unreviewed``, the profile's
            features, text columns and extra inputs without repeats, every
            verdict of the assessment reconciled with it (N2), limitations
            stating the release status the gates give once the card is
            reconciled, and the provenance record's `Lineage`.

        Raises:
            InputError: When the provenance record lacks a key.
        """
        stated = (
            findings.Findings.empty()
            if assessed is None
            else findings.Findings.fill(assessed)
        )
        card = cls(
            model=bundle.info.model,
            version=bundle.info.version,
            fingerprint=fingerprint,
            task=bundle.schema.task,
            metric=bundle.info.metric,
            dataset=manifest.identifier,
            snapshot=manifest.snapshot,
            use=(
                f"Inference for the declared {bundle.schema.task} task using "
                "the packaged schema and preprocessing pipeline."
            ),
            excluded=EXCLUSIONS,
            limitations=cls.caveat(stated),
            features=tuple(
                dict.fromkeys(
                    (
                        *profile.plan.features,
                        *profile.plan.text,
                        *profile.plan.extras,
                    )
                )
            ),
            artifacts=ARTIFACTS,
            support="tabular_beta_library_inference",
            evidence=stated,
            provenance=Lineage.trace(provenance),
            reporting=reporting,
        )
        logger.info(
            "model card v%d: %d statements, reconciliation %s",
            cls.current,
            len(stated.statements()),
            "absent"
            if stated.reconciliation is None
            else stated.reconciliation.outcome.status.value,
        )
        return card

    def reconcile(
        self, assessed: assessment.Assessment
    ) -> assessment.Assessment:
        """The assessment with this card's numbers reconciled (N2).

        Args:
            assessed: The assessment the card was filled from.

        Returns:
            The assessment whose matrix holds the N2 verdict and whose
            rulings read it (the card gate).
        """
        return self.evidence.audit(assessed)

    def encode(self) -> records.Layout:
        """Returns a JSON-compatible model card.

        Returns:
            The card in the current written layout, with `schema_version`
            set to the current version.
        """
        return {
            records.KEY: self.current,
            "model": self.model,
            "version": self.version,
            "digests": {"model": self.fingerprint},
            "task": self.task,
            "metric": self.metric,
            "dataset": self.dataset,
            "snapshot": self.snapshot,
            "use": self.use,
            "excluded": list(self.excluded),
            "limitations": list(self.limitations),
            "features": list(self.features),
            "artifacts": list(self.artifacts),
            "support": self.support,
            "review": self.status,
            "generated": self.generated,
            **self.evidence.encode(),
            "provenance": self.provenance.encode(),
            "reporting": self.reporting.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a card written by `encode`; any other version is refused.

        Args:
            layout: The stored card.

        Returns:
            The card.

        Raises:
            InputError: When the card has no schema version or another
                version than the current one (older cards are refused, not
                migrated), lacks a key, or holds a value `__post_init__`
                refuses.
        """
        if records.KEY not in layout:
            logger.debug("refused: model card without a schema version")
            raise errors.InputError(
                f"model card has no {records.KEY}; only version "
                f"{cls.current} is read"
            )
        values = records.Version(cls.current, "model card").load(layout)
        missing = [key for key in KEYS if key not in values]
        if missing:
            logger.debug("refused: model card without %s", missing)
            raise errors.InputError(f"model card lacks {missing}")
        return cls(
            model=str(values["model"]),
            version=str(values["version"]),
            fingerprint=str(values["digests"]["model"]),
            task=str(values["task"]),
            metric=str(values["metric"]),
            dataset=str(values["dataset"]),
            snapshot=str(values["snapshot"]),
            use=str(values["use"]),
            excluded=tuple(str(item) for item in values["excluded"]),
            limitations=tuple(str(item) for item in values["limitations"]),
            features=tuple(str(item) for item in values["features"]),
            artifacts=tuple(str(item) for item in values["artifacts"]),
            support=str(values["support"]),
            evidence=findings.Findings.decode(values),
            provenance=Lineage.decode(values["provenance"]),
            reporting=Reporting.decode(values["reporting"]),
            status=str(values["review"]),
            generated=str(values["generated"]),
        )

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Loads and checks a stored model card.

        A missing file raises `OSError` and invalid JSON a `ValueError`
        subclass.

        Args:
            path: The `model_card.json` file.

        Returns:
            The card.

        Raises:
            InputError: When the file does not hold a JSON object, or
                `decode` refuses it.
        """
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(record, Mapping):
            logger.debug("refused: model card is not a JSON object")
            raise errors.InputError("model card must be a JSON object")
        return cls.decode(record)
