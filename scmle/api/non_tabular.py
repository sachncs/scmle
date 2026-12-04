"""Bounded non-tabular modelling through the built-in preparers.

This module is deliberately narrower than `project.Modality`. It does not
discover decoders, select foundation models, or accept arbitrary preparer
implementations: `Modeler` accepts only the exact built-in preparers of
`kinds.preparers`, whose ``features`` method already defines a finite
representation, and states the bounded claim of each (`Scope`). The run
itself is `project.Modality`'s: the shared engine trains the preparer's rows
and `kinds.package` seals and verifies the signed package. Every accepted
path remains experimental until the external release gates are satisfied.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Literal
from typing import TYPE_CHECKING

from scmle.api import project
from scmle.contracts import capabilities
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.contracts import records
from scmle.pipeline.kinds import package
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds.preparers import audio
from scmle.pipeline.kinds.preparers import document
from scmle.pipeline.kinds.preparers import geospatial
from scmle.pipeline.kinds.preparers import graph
from scmle.pipeline.kinds.preparers import image
from scmle.pipeline.kinds.preparers import raster
from scmle.pipeline.kinds.preparers import video

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    import numpy

NON_TABULAR_MODEL_DIRECTORY = "model"
NON_TABULAR_MODEL_FAMILY = "shared_engine_experimental_candidates"


@dataclasses.dataclass(frozen=True, slots=True)
class Scope:
    """The bounded representation and claim for one accepted adapter.

    Attributes:
        modality: The modality name.
        representation: How samples are turned into model inputs.
        policy: Who decodes the samples and how.
        family: The model family fitted on the representation.
        status: Always `experimental`.
        limitations: Non-empty statements of what the path does not claim.
        KEYS: Version-1 keys to the written ones (`decoder`, `family`);
            `downgrade` restores version 1.
    """

    KEYS: ClassVar[records.Migration] = records.Migration(
        renames={"decoder_policy": "decoder", "model_family": "family"}
    )

    modality: str
    representation: str
    policy: str
    family: str = NON_TABULAR_MODEL_FAMILY
    status: Literal["experimental"] = "experimental"
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates the capability record before it is persisted or returned.

        Raises:
            ValueError: If a text field is empty, the status is not
                `experimental`, or the limitations are empty or contain a blank
                entry.
        """
        for name in (
            "modality",
            "representation",
            "policy",
            "family",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise errors.InputError(f"{name} must be a non-empty string")
        if self.status != "experimental":
            raise errors.InputError(
                "non-tabular model paths must remain experimental"
            )
        limitations: tuple[object, ...] = self.limitations
        if not limitations or any(
            not isinstance(value, str) or not value.strip()
            for value in limitations
        ):
            raise errors.InputError(
                "limitations must contain non-empty strings"
            )
        object.__setattr__(self, "limitations", tuple(self.limitations))

    def to_dict(self) -> dict[str, object]:
        """Returns JSON-native capability evidence.

        Returns:
            A dict of all fields under their written keys, with the
            limitations as a list.
        """
        return self.KEYS.upgrade(
            {
                "modality": self.modality,
                "representation": self.representation,
                "decoder_policy": self.policy,
                "model_family": self.family,
                "status": self.status,
                "limitations": list(self.limitations),
            }
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Predictor:
    """A verified modality package and the bounded claim it was built under.

    It is a `serving.modality.Scorer`, so `serving.modality.Service` serves
    it.

    Attributes:
        model: The verified package (`kinds.package.Model`).
        capability: The bounded capability the model was built under.
        drift: The reference preparer's comparison with the observed one
            (`Preparer.monitor`), or None without observed samples.
    """

    model: package.Model
    capability: Scope
    drift: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """Validates that the package is the capability's modality.

        Raises:
            InputError: If the package and capability modalities differ.
        """
        if self.model.modality != self.capability.modality:
            raise errors.InputError(
                "package and capability modalities do not match"
            )

    @property
    def modality(self) -> str:
        """The declared modality."""
        return self.capability.modality

    @property
    def digest(self) -> str:
        """The SHA-256 digest of the package's bundle manifest."""
        return self.model.digest

    @property
    def dataset(self) -> str:
        """The immutable training snapshot identity."""
        return self.model.package.digests["dataset"]

    @property
    def names(self) -> tuple[str, ...]:
        """The feature names the package reads."""
        return self.model.names

    @property
    def report(self) -> str | None:
        """Digest of a verified report of the run; the package has none."""
        return self.model.report

    def predict(self, samples: Sequence[Any]) -> numpy.ndarray:
        """Predicts labels after validating the stored representation schema.

        Args:
            samples: The samples to score, in the adapter's input form.

        Returns:
            The predicted labels, one per sample.
        """
        return self.model.predict(samples)

    def predict_proba(self, samples: Sequence[Any]) -> numpy.ndarray:
        """Returns probabilities after validating the stored schema.

        Args:
            samples: The samples to score, in the adapter's input form.

        Returns:
            The class probabilities, one row per sample.
        """
        return self.model.predict_proba(samples)

    def health(self) -> dict[str, object]:
        """Returns verified inference health and the capability boundary.

        Returns:
            The package's health record plus the support status,
            representation, decoder policy, model family and limitations,
            and the drift evidence when observed samples were given.
        """
        health: dict[str, object] = {
            **self.model.health(),
            "support_status": self.capability.status,
            "representation": self.capability.representation,
            "decoder_policy": self.capability.policy,
            "model_family": self.capability.family,
            "limitations": list(self.capability.limitations),
        }
        if self.drift is not None:
            health["drift"] = dict(self.drift)
        return health


def qualify(adapter: video.Footage) -> Scope:
    """Returns the capability of a video adapter.

    Args:
        adapter: The video adapter to describe.

    Returns:
        A scope that depends on whether a frame decoder is set.
    """
    decoder_policy = (
        "caller-owned bounded frame decoder"
        if adapter.decoder is not None
        else "probed container metadata; no frame decoder"
    )
    representation = (
        "bounded_decoded_frame_statistics"
        if adapter.decoder is not None
        else "bounded_container_metadata"
    )
    return Scope(
        modality="video",
        representation=representation,
        policy=decoder_policy,
        limitations=(
            (
                "Metadata-only video does not claim visual modelling; a "
                "frame decoder is required for frame evidence."
            ),
            (
                "This is not audio-video understanding, motion recognition, "
                "or temporal event localization."
            ),
        ),
    )


def delimit(adapter: raster.Imagery) -> Scope:
    """Returns the capability of a raster adapter.

    Args:
        adapter: The raster adapter to describe.

    Returns:
        A scope that depends on whether a raster decoder is set.
    """
    decoder_policy = (
        f"caller-owned raster decoder {adapter.codec}"
        if adapter.decoder is not None
        else "metadata-only raster representation"
    )
    representation = (
        "bounded_decoded_pixel_summary"
        if adapter.decoder is not None
        else "bounded_raster_metadata"
    )
    return Scope(
        modality="raster",
        representation=representation,
        policy=decoder_policy,
        limitations=(
            (
                "Metadata-only rasters do not claim pixel modelling; a "
                "decoder is required for pixel evidence."
            ),
            (
                "This is not raster foundation-model, reprojection, or "
                "spatial causal support."
            ),
        ),
    )


ASSOCIATIONAL = "The model is associational and not a causal explanation."
SCOPES: dict[type, Scope] = {
    image.Image: Scope(
        modality="image",
        representation="decoded_resized_rgb_pixels",
        policy="built-in bounded RGB decoder",
        limitations=(
            (
                "This is a pixel baseline, not object detection, semantic "
                "segmentation, or validated saliency."
            ),
            ASSOCIATIONAL,
        ),
    ),
    audio.Audio: Scope(
        modality="audio",
        representation="bounded_decoded_wav_signal_statistics",
        policy="built-in WAV decoder; other codecs are rejected",
        limitations=(
            (
                "This representation does not provide transcript, "
                "speaker, or semantic event understanding."
            ),
            ASSOCIATIONAL,
        ),
    ),
    graph.Graph: Scope(
        modality="graph",
        representation="declared_inductive_node_features",
        policy="caller-declared graph nodes and features",
        limitations=(
            (
                "Edges are retained for evidence but are not model "
                "inputs; this is not GNN or topology attribution support."
            ),
            ASSOCIATIONAL,
        ),
    ),
    geospatial.Geospatial: Scope(
        modality="geospatial",
        representation="declared_crs_geometry_features",
        policy="caller-declared geometries and CRS",
        limitations=(
            (
                "This is a bounded geometry baseline, not a geospatial "
                "foundation model or spatial causal analysis."
            ),
            "CRS and spatial split policy remain domain responsibilities.",
        ),
    ),
}
"""The capability of each exact built-in adapter type whose scope is fixed."""


def invariant(
    adapter: prepared.Preparer,
) -> Scope | None:
    """Returns the capability of an adapter whose scope never varies.

    Args:
        adapter: The adapter to describe.

    Returns:
        The capability for a document, text, image, audio, graph or
        geospatial adapter of an exact built-in type, or None for any
        other type.
    """
    adapter_type = type(adapter)
    if adapter_type in {
        document.Document,
        document.Plaintext,
    }:
        return Scope(
            modality=modalities.serialise(adapter.modality),
            representation="bounded_character_and_token_counts",
            policy="caller-decoded text or document samples",
            limitations=(
                (
                    "This is a lexical baseline, not OCR, layout, table, or "
                    "semantic document understanding."
                ),
                ASSOCIATIONAL,
            ),
        )
    return SCOPES.get(adapter_type)


def entitle(
    adapter: prepared.Preparer,
) -> Scope:
    """Returns the explicit capability for one built-in adapter.

    Exact built-in types are required. A caller-defined subclass can change
    validation, splitting, feature construction, or decoder semantics and is
    therefore rejected by this production-oriented boundary. Such adapters
    remain usable through `project.Modality`.

    Args:
        adapter: The adapter to describe.

    Returns:
        The capability of the adapter's exact type. For video and raster
        adapters the representation and decoder policy depend on whether a
        frame decoder or raster decoder is set (decoded statistics) or not
        (container or raster metadata only).

    Raises:
        TypeError: If ``adapter`` is not a ``Preparer``.
        UnsupportedError: If its exact type is not allowlisted.
    """
    if not isinstance(adapter, prepared.Preparer):
        raise errors.KindError("adapter must be a Preparer")
    adapter_type = type(adapter)
    if adapter_type is video.Footage:
        return qualify(cast("video.Footage", adapter))
    if adapter_type is raster.Imagery:
        return delimit(cast("raster.Imagery", adapter))
    scope = invariant(adapter)
    if scope is not None:
        return scope
    raise capabilities.UnsupportedError(
        "adapter type is not allowlisted for bounded non-tabular modelling; "
        "exact built-in Preparer types are required",
        {
            "adapter_type": (
                f"{adapter_type.__module__}.{adapter_type.__qualname__}"
            ),
            "modality": modalities.serialise(adapter.modality),
            "supported_boundary": "exact built-in Preparer types",
        },
    )


def conform(
    adapter: prepared.Preparer,
    observed_adapter: prepared.Preparer,
    capability: Scope,
) -> None:
    """Checks that an observed adapter matches the reference adapter.

    Args:
        adapter: The reference adapter holding the training samples.
        observed_adapter: The adapter of later observed samples.
        capability: The capability of the reference adapter.

    Raises:
        UnsupportedError: If the observed adapter has another
            capability or, for video and raster adapters, another decoder
            object.
    """
    observed_capability = entitle(observed_adapter)
    if observed_capability != capability:
        raise capabilities.UnsupportedError(
            "observed adapter must use the same bounded capability",
            {
                "reference": capability.to_dict(),
                "observed": observed_capability.to_dict(),
            },
        )
    if isinstance(adapter, video.Footage) and (
        adapter.decoder is not cast("video.Footage", observed_adapter).decoder
    ):
        raise capabilities.UnsupportedError(
            "reference and observed video adapters must share the "
            "same frame decoder object",
            {"modality": capability.modality},
        )
    if isinstance(adapter, raster.Imagery) and (
        adapter.decoder is not cast("raster.Imagery", observed_adapter).decoder
    ):
        raise capabilities.UnsupportedError(
            "reference and observed raster adapters must share the "
            "same decoder object",
            {"modality": capability.modality},
        )


class Modeler:
    """Runs a bounded, explicitly experimental non-tabular model.

    This project is production-oriented in its artifact and failure boundary,
    not production-supported in its model claims. It requires an explicit
    ``experimental_opt_in`` because the repository has not completed the
    independent review, external fault, hosted serving, and modality-specific
    fidelity gates needed for a supported production declaration. The run is
    `project.Modality`'s: the shared engine trains the preparer's rows and
    the signed package is sealed under `directory`.

    Attributes:
        capability: The bounded capability of the adapter.
        adapter: The adapter holding the training samples.
        key: Key that signs the package.
        directory: Directory for the engine run and the package.
        observed: Adapter holding later observed samples, if any.
        modality: The modality run that trains and packages the adapter.
        result: The latest result run or loaded, or None.
    """

    def __init__(
        self,
        adapter: prepared.Preparer,
        key: str | bytes,
        *,
        experimental_opt_in: bool = False,
        directory: str | Path = "runs",
        seed: int = 42,
        observed: prepared.Preparer | None = None,
        manifest: data.Passport | None = None,
    ) -> None:
        """Defines a bounded non-tabular model run.

        Args:
            adapter: Exact built-in adapter holding the training samples.
            key: Non-empty key that signs the package.
            experimental_opt_in: Must be True to acknowledge the experimental
                status.
            directory: Directory for the engine run and the package; its
                `model` subdirectory must not already exist when it runs.
            seed: Random seed (an integer, not a bool).
            observed: Adapter of later observed samples; it must have
                the same capability and, for video and raster adapters, share
                the decoder object of `adapter`.
            manifest: Identity and governance contract of the dataset,
                checked against the adapter before the run.

        Raises:
            UnsupportedError: If opt-in is absent, the adapter is
                outside the exact built-in boundary, or the observed adapter
                differs in capability or decoder.
            KindError: If an adapter is not a `Preparer`, or the opt-in or
                the seed has the wrong type.
            InputError: If the signing key is empty.
        """
        self.capability = entitle(adapter)
        self.modality = project.Modality(
            adapter,
            key,
            experimental_opt_in=experimental_opt_in,
            directory=directory,
            seed=seed,
            manifest=manifest,
        )
        if observed is not None:
            conform(adapter, observed, self.capability)
        self.adapter = adapter
        self.key = key
        self.directory = Path(directory)
        self.observed = observed
        self.result: Predictor | None = None

    @property
    def destination(self) -> Path:
        """The signed model package location."""
        return self.directory / NON_TABULAR_MODEL_DIRECTORY

    def run(self, budget: int = 60) -> Predictor:
        """Trains, seals and returns the verified bounded model.

        Args:
            budget: Wall-clock budget of the engine run in seconds.

        Returns:
            The verified result, loaded back from the written package.

        Raises:
            CancelledError: If `cancel` was called before publication.
            InputError: If `directory` is a file, the adapter's curation is
                blocked, or the package already exists.
        """
        self.modality.run(budget)
        return self.recall()

    def recall(self) -> Predictor:
        """Loads and verifies the signed package for this project.

        Returns:
            The verified result, which is also kept as `result`.

        Raises:
            InputError: If the package does not verify, is another modality
                or features, or was trained on another dataset.
        """
        model = package.Model.load(self.adapter, self.destination, self.key)
        if model.package.digests["dataset"] != self.adapter.digest:
            raise errors.InputError("package dataset does not match project")
        drift = (
            None
            if self.observed is None
            else self.adapter.monitor(self.observed)
        )
        self.result = Predictor(
            model=model, capability=self.capability, drift=drift
        )
        return self.result

    def cancel(self) -> None:
        """Requests cancellation of the engine run and the package."""
        self.modality.cancel()


__all__ = [
    "NON_TABULAR_MODEL_DIRECTORY",
    "NON_TABULAR_MODEL_FAMILY",
    "Modeler",
    "Predictor",
    "Scope",
    "entitle",
]
