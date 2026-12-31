"""Machine-generated model cards (Card v3), filled from the holistic assessment.

A card states the run's identity, its intended and excluded uses, and one
section per evaluation axis of plan/responsible_ml_plan.md section 3:
performance, behaviour, calibration, uncertainty, robustness, shift,
slices, fairness, privacy, explanations and data. It adds the coverage
matrix (failures first), the release gates' rulings, the declared gate and
probe opt-outs with their reasons, and the card reconciliation (N2).

Every number a section states is a `reconcile.Statement` citing the
verdict it came from, so `reconcile.Reconciler` checks the whole card
against the `assessment.Assessment` it was filled from. The card states no
other measured number: a threshold is named, and its value is in the
probe's `diagnostics/<name>.json`. Only the current version is read; an
older card is refused, never migrated.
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

        Returns:
            A card with fixed intended-use, out-of-scope and evidence-file
            texts and the review status ``machine_generated_unreviewed``. Its
            feature names are the profile's features, text columns and extra
            inputs without repeats. Its findings state every verdict of the
            assessment, reconciled with it (N2), and its limitations state
            the release status the gates give once the card is reconciled.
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
