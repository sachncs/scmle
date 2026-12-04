"""The preparer interface: a curated dataset the lifecycle can model."""

from __future__ import annotations

import abc
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

from scmle.contracts import modalities
from scmle.pipeline.kinds import dossier

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy
    from sklearn.linear_model import LogisticRegression

    from scmle.data.modalities import curation
    from scmle.explainability import quality
    from scmle.pipeline.modality_lifecycle import containers


class Preparer(dossier.Curator):
    """Polymorphic boundary between a dataset family and the lifecycle."""

    modality: ClassVar[modalities.ModalityIdentity]  # pyright: ignore[reportIncompatibleMethodOverride]  # each adapter sets a class attribute, which satisfies the abstract Curator.modality property

    @abc.abstractmethod
    def split(self, seed: int) -> containers.Partitions:
        """Splits the dataset into leakage-aware partitions.

        Args:
            seed: Random seed for the split.

        Returns:
            Train, validation and test partitions.
        """

    @abc.abstractmethod
    def features(self, samples: Sequence[Any]) -> containers.Batch:
        """Builds bounded features for the supplied samples.

        Args:
            samples: Samples to featurize.

        Returns:
            Feature batch with one row per sample, in order.
        """

    @abc.abstractmethod
    def sample(self, sample: Any) -> str:
        """Gives the stable identity of one sample.

        Args:
            sample: Sample to identify.

        Returns:
            The sample's identifier.
        """

    @abc.abstractmethod
    def label(self, sample: Any) -> object | None:
        """Gives the supervised label of one sample.

        Args:
            sample: Sample to label.

        Returns:
            The label, or None if the sample has none.
        """

    @abc.abstractmethod
    def monitor(self, observed: Preparer) -> dict[str, object]:
        """Compares this reference adapter with an observed adapter.

        Args:
            observed: Adapter over the newly observed data.

        Returns:
            Drift evidence as a JSON-native mapping.
        """

    def elucidate(
        self,
        sample: Any,  # noqa: ARG002 -- hook signature that subclasses override
        model: LogisticRegression,  # noqa: ARG002 -- hook signature that subclasses override
        feature_names: Sequence[str],  # noqa: ARG002 -- hook signature that subclasses override
        coefficients: numpy.ndarray,  # noqa: ARG002 -- hook signature that subclasses override
    ) -> dict[str, object]:
        """Builds explicit modality-specific explanation evidence.

        The default is an honest unavailable result. Adapters override this
        hook only when they own a decoder or perturbation policy that can be
        represented and tested without inventing raw-modality semantics.

        Args:
            sample: Sample to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features.
            coefficients: Linear coefficients for the predicted class, one per
                feature.

        Returns:
            Mapping with a "status" key; in this base class always
            "not_available" with the reason and limitations.
        """
        return {
            "status": "not_available",
            "modality": modalities.serialise(self.modality),
            "reason": "the adapter has no modality-specific explanation policy",
            "limitations": [
                "The lifecycle explanation remains in feature space.",
                "No raw-modality or causal interpretation is provided.",
            ],
        }

    def corroborate(
        self,
        sample: Any,
        feature_names: Sequence[str],
    ) -> quality.Truth | None:
        """Gives caller-owned independent explanation evidence, if known.

        Built-in adapters return no reference by default because raw-modality
        semantics cannot be inferred from a feature matrix. A domain adapter
        may override this method when it carries an independently authored
        annotation, benchmark, or synthetic oracle.

        Args:
            sample: Sample being explained.
            feature_names: Names of the model's features.

        Returns:
            The ground truth for the sample, or None if none is known (always
            None in this base class).
        """
        del sample, feature_names
        return None

    def labels(self, samples: Sequence[Any]) -> tuple[object, ...]:
        """Gives the labels of several samples.

        Args:
            samples: Samples to label.

        Returns:
            Labels in sample order.
        """
        return tuple(self.label(sample) for sample in samples)

    def cohorts(self, samples: Sequence[Any]) -> tuple[str, ...]:
        """Gives the stable grouping identities used for split evidence.

        Args:
            samples: Samples to identify.

        Returns:
            The sample identifier of each sample, in order.
        """
        return tuple(self.sample(sample) for sample in samples)


def drift(
    reference: curation.Curation, current: curation.Curation
) -> dict[str, object]:
    """Compares the curation of reference and observed data.

    Args:
        reference: Curation of the reference dataset.
        current: Curation of the newly observed dataset.

    Returns:
        Mapping with both dataset hashes, the sample count change (observed
        minus reference) and, per profile key, whether its value differs.
    """
    return {
        "reference_hash": reference.dataset_hash,
        "observed_hash": current.dataset_hash,
        "sample_count_delta": current.samples - reference.samples,
        "profile_delta": {
            key: current.profile.get(key) != reference.profile.get(key)
            for key in sorted(set(current.profile) | set(reference.profile))
        },
    }


def unavailable(method: str, reason: str) -> dict[str, object]:
    """Reports that one explanation method cannot run on a sample.

    Args:
        method: The explanation method.
        reason: Why it cannot run.

    Returns:
        Mapping with status "not_available", the method and the reason.
    """
    return {"status": "not_available", "method": method, "reason": reason}
