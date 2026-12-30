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

import abc
import dataclasses
import logging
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

logger = logging.getLogger(__name__)

NON_TABULAR_MODEL_DIRECTORY = "model"
NON_TABULAR_MODEL_FAMILY = "shared_engine_experimental_candidates"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scope:
    """The bounded representation and claim for one accepted adapter.

    Attributes:
        modality: The modality name.
        representation: How samples are turned into model inputs.
        policy: Who decodes the samples and how.
        family: The model family fitted on the representation.
        status: Always `experimental`.
        limitations: Non-empty statements of what the path does not claim.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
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

    def encode(self) -> dict[str, object]:
        """Returns JSON-native capability evidence.

        Returns:
            A dict of all fields under their written keys, with the
            limitations as a list.
        """
        return self.spelling.write(
            {
                "modality": self.modality,
                "representation": self.representation,
                "decoder_policy": self.policy,
                "model_family": self.family,
                "status": self.status,
                "limitations": list(self.limitations),
            }
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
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


ASSOCIATIONAL = "The model is associational and not a causal explanation."


class Boundary(abc.ABC):
    """The bounded claim of one exact built-in preparer type.

    Each subclass names the exact preparer types it covers in `kinds`;
    `__init_subclass__` registers it under each, and `of` finds the boundary
    of an adapter by its exact type. A caller-defined subclass of a preparer
    can change validation, splitting, feature construction or decoder
    semantics, so it has no boundary.

    Attributes:
        kinds: The exact preparer types the boundary covers.
        registry: Every registered boundary by exact preparer type.
        adapter: The adapter the boundary describes.
    """

    kinds: ClassVar[tuple[type, ...]] = ()
    registry: ClassVar[dict[type, type[Boundary]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under each of its exact preparer types.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for kind in cls.kinds:
            Boundary.registry[kind] = cls

    def __init__(self, adapter: prepared.Preparer) -> None:
        """Describes one adapter.

        Args:
            adapter: The adapter to describe.
        """
        self.adapter = adapter

    @classmethod
    def of(cls, adapter: object) -> Boundary:
        """Returns the boundary of one built-in adapter.

        Exact built-in types are required. A caller-defined subclass is
        rejected by this production-oriented boundary; such adapters remain
        usable through `project.Modality`.

        Args:
            adapter: The adapter to describe.

        Returns:
            The boundary of the adapter's exact type.

        Raises:
            KindError: If ``adapter`` is not a ``Preparer``.
            UnsupportedError: If its exact type is not allowlisted.
        """
        if not isinstance(adapter, prepared.Preparer):
            logger.debug("refused an adapter that is not a Preparer")
            raise errors.KindError("adapter must be a Preparer")
        kind = type(adapter)
        found = cls.registry.get(kind)
        if found is None:
            logger.debug("refused adapter type %s", kind.__qualname__)
            raise capabilities.UnsupportedError(
                "adapter type is not allowlisted for bounded non-tabular "
                "modelling; exact built-in Preparer types are required",
                {
                    "adapter_type": f"{kind.__module__}.{kind.__qualname__}",
                    "modality": adapter.modality.value,
                    "supported_boundary": "exact built-in Preparer types",
                },
            )
        return found(adapter)

    @abc.abstractmethod
    def scope(self) -> Scope:
        """Returns the explicit capability of the adapter.

        Returns:
            The bounded representation and claim of the adapter.
        """

    def conform(self, observed: prepared.Preparer) -> None:
        """Checks that an observed adapter matches this reference adapter.

        Args:
            observed: The adapter of later observed samples.

        Raises:
            KindError: If ``observed`` is not a ``Preparer``.
            UnsupportedError: If the observed adapter is outside the boundary
                or has another capability.
        """
        reference = self.scope()
        found = Boundary.of(observed).scope()
        if found != reference:
            logger.debug("refused an observed adapter of another capability")
            raise capabilities.UnsupportedError(
                "observed adapter must use the same bounded capability",
                {"reference": reference.encode(), "observed": found.encode()},
            )


class Fixed(Boundary):
    """A boundary whose capability never varies with the adapter.

    Attributes:
        capability: The capability of every adapter of the covered types.
    """

    capability: ClassVar[Scope]

    def scope(self) -> Scope:
        """Returns the fixed capability.

        Returns:
            `capability`.
        """
        return self.capability


class Text(Boundary):
    """The lexical baseline of text and document preparers."""

    kinds = (document.Document, document.Plaintext)

    def scope(self) -> Scope:
        """Returns the lexical capability under the adapter's modality.

        Returns:
            The capability of a document or text adapter.
        """
        return Scope(
            modality=self.adapter.modality.value,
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


class Pixels(Fixed):
    """The pixel baseline of the image preparer."""

    kinds = (image.Image,)
    capability = Scope(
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
    )


class Signal(Fixed):
    """The signal statistics of the audio preparer."""

    kinds = (audio.Audio,)
    capability = Scope(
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
    )


class Nodes(Fixed):
    """The inductive node features of the graph preparer."""

    kinds = (graph.Graph,)
    capability = Scope(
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
    )


class Geometry(Fixed):
    """The geometry baseline of the geospatial preparer."""

    kinds = (geospatial.Geospatial,)
    capability = Scope(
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
    )


class Decoded(Boundary):
    """A boundary whose capability depends on a caller-owned decoder.

    Attributes:
        sharing: Why a reference and an observed adapter must share the
            decoder object.
    """

    sharing: ClassVar[str]

    def conform(self, observed: prepared.Preparer) -> None:
        """Also checks that both adapters share one decoder object.

        Args:
            observed: The adapter of later observed samples.

        Raises:
            KindError: If ``observed`` is not a ``Preparer``.
            UnsupportedError: If the observed adapter has another capability
                or another decoder object.
        """
        super().conform(observed)
        decoder = cast("video.Footage | raster.Imagery", self.adapter).decoder
        if (
            decoder
            is not cast("video.Footage | raster.Imagery", observed).decoder
        ):
            logger.debug("refused an observed adapter with another decoder")
            raise capabilities.UnsupportedError(
                self.sharing, {"modality": self.adapter.modality.value}
            )


class Frames(Decoded):
    """The video preparer: frame statistics or container metadata."""

    kinds = (video.Footage,)
    sharing = (
        "reference and observed video adapters must share the "
        "same frame decoder object"
    )

    def scope(self) -> Scope:
        """Returns the capability of the video adapter.

        Returns:
            A scope that depends on whether a frame decoder is set.
        """
        decoded = cast("video.Footage", self.adapter).decoder is not None
        return Scope(
            modality="video",
            representation=(
                "bounded_decoded_frame_statistics"
                if decoded
                else "bounded_container_metadata"
            ),
            policy=(
                "caller-owned bounded frame decoder"
                if decoded
                else "probed container metadata; no frame decoder"
            ),
            limitations=(
                (
                    "Metadata-only video does not claim visual modelling; a "
                    "frame decoder is required for frame evidence."
                ),
                (
                    "This is not audio-video understanding, motion "
                    "recognition, or temporal event localization."
                ),
            ),
        )


class Raster(Decoded):
    """The raster preparer: decoded pixel summaries or raster metadata."""

    kinds = (raster.Imagery,)
    sharing = (
        "reference and observed raster adapters must share the "
        "same decoder object"
    )

    def scope(self) -> Scope:
        """Returns the capability of the raster adapter.

        Returns:
            A scope that depends on whether a raster decoder is set.
        """
        adapter = cast("raster.Imagery", self.adapter)
        decoded = adapter.decoder is not None
        return Scope(
            modality="raster",
            representation=(
                "bounded_decoded_pixel_summary"
                if decoded
                else "bounded_raster_metadata"
            ),
            policy=(
                f"caller-owned raster decoder {adapter.codec}"
                if decoded
                else "metadata-only raster representation"
            ),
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
        boundary = Boundary.of(adapter)
        self.capability = boundary.scope()
        self.modality = project.Modality(
            adapter,
            key,
            experimental_opt_in=experimental_opt_in,
            directory=directory,
            seed=seed,
            manifest=manifest,
        )
        if observed is not None:
            boundary.conform(observed)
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
    "Boundary",
    "Modeler",
    "Predictor",
    "Scope",
]
