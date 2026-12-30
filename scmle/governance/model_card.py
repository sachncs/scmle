"""Machine-generated model cards tied to run and bundle evidence."""

from collections.abc import Mapping
import dataclasses
import datetime
import logging
from typing import Any
from typing import ClassVar

import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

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
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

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
    evaluation: Mapping[str, Any]
    resources: Mapping[str, Any]
    artifacts: tuple[str, ...]
    support: str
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
    def caveat(release: object) -> tuple[str, ...]:
        """Returns the limitations a card states for a release evaluation.

        Args:
            release: The evaluation's `release_evaluation` entry, if any.

        Returns:
            The fixed limitations (human review, snapshot scope, associational
            explanations) and, when the release evaluation is missing or
            blocked, a statement that its status is unknown or that it is
            blocked.
        """
        limitations = [
            "This machine-generated card requires human review before release.",
            (
                "Evaluation results describe the declared snapshot and split; "
                "they do not establish production-population performance."
            ),
            "Associational explanations are not causal claims.",
        ]
        if not isinstance(release, dict) or "blocked" not in release:
            # ERR-23: a missing evaluation read as "not blocked".
            limitations.append(
                "No release evaluation was recorded, so the release status is "
                "unknown; treat the model as not approved for release."
            )
        elif release["blocked"]:
            limitations.append(
                "The release evaluation is blocked until explicit success "
                "criteria and reviewed evidence are present."
            )
        return tuple(limitations)

    @classmethod
    def assemble(
        cls,
        manifest: data.Manifest,
        profile: data.Portrait,
        bundle: scmle.artifacts.bundle.Bundle,
        evaluation: Mapping[str, Any],
        model_fingerprint: str,
    ) -> "Card":
        """Builds a card from the exact data, model, and evaluation records.

        Args:
            manifest: The dataset manifest, supplying the dataset and snapshot
                identifiers.
            profile: The dataset profile, supplying the feature names.
            bundle: The packaged model bundle, supplying the model identity,
                task and metric.
            evaluation: The evaluation document; its cross-validation scores,
                test metrics, release evaluation and resources are copied in.
            model_fingerprint: Digest identifying the packaged model.

        Returns:
            A card with fixed intended-use, out-of-scope and evidence-file
            texts and the review status ``machine_generated_unreviewed``. Its
            feature names are the profile's features, text columns and extra
            inputs without repeats. Its limitations state that the card needs
            human review, and, when the release evaluation is blocked or
            missing, that it is blocked or that its status is unknown.
        """
        release = evaluation.get("release_evaluation")
        return cls(
            model=bundle.info.model,
            version=bundle.info.version,
            fingerprint=model_fingerprint,
            task=bundle.schema.task,
            metric=bundle.info.metric,
            dataset=manifest.identifier,
            snapshot=manifest.snapshot,
            use=(
                f"Inference for the declared {bundle.schema.task} task using "
                "the packaged schema and preprocessing pipeline."
            ),
            excluded=EXCLUSIONS,
            limitations=cls.caveat(release),
            features=tuple(
                dict.fromkeys(
                    (
                        *profile.plan.features,
                        *profile.plan.text,
                        *profile.plan.extras,
                    )
                )
            ),
            evaluation={
                "selected_cv_score": evaluation.get("selected_cv_score"),
                "selected_cv_std": evaluation.get("selected_cv_std"),
                "test_metrics": evaluation.get("test_metrics", {}),
                "cv_confidence": evaluation.get("cv_confidence"),
                "release_evaluation": release,
            },
            resources=dict(evaluation.get("resources", {})),
            artifacts=ARTIFACTS,
            support="tabular_beta_library_inference",
        )

    def encode(self) -> dict[str, Any]:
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
            "evaluation": dict(self.evaluation),
            "resources": dict(self.resources),
            "artifacts": list(self.artifacts),
            "support": self.support,
            "review": self.status,
            "generated": self.generated,
        }
