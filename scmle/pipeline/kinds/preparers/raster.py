"""The raster preparer."""

from __future__ import annotations

import logging
from typing import Any
from typing import TYPE_CHECKING
from typing import TypedDict

import numpy

from scmle.contracts import errors
from scmle.data.modalities import geospatial
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds.preparers import scoring
from scmle.pipeline.kinds.preparers import tiles

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

METADATA_LIMITATIONS = (
    "Metadata-only rasters cannot produce pixel-region evidence.",
    "Raw encoded-payload occlusion is outside this contract.",
)
OCCLUSION_LIMITATIONS = (
    (
        "Occlusion is applied after the caller-owned decoder and "
        "is not evidence about encoded bytes or decoder failure "
        "modes."
    ),
    (
        "Regions are pixel windows, not semantic objects or "
        "validated geospatial causal explanations."
    ),
    "Score changes are associational and not causal.",
)


class Window(TypedDict):
    """One masked pixel window of an occlusion explanation."""

    pixel_window: list[int]
    spatial_bounds: list[float] | None
    score_delta: float


class Imagery(tiles.Tiles):
    """Adapter for labelled raster metadata or bounded decoded pixels."""

    def split(self, seed: int) -> prepared.Partitions:
        """Splits by source identity because the core lacks raster decoding.

        Args:
            seed: Random seed for the shuffle.

        Returns:
            Train, validation and test partitions where validation and test each
            hold a fifth of the rasters (at least one), with the sources of each
            under `groups`.
        """
        generator = numpy.random.default_rng(seed)
        order = generator.permutation(len(self.dataset))
        count = max(1, len(self.dataset) // 5)
        test = {int(value) for value in order[:count]}
        validation = {int(value) for value in order[count : 2 * count]}
        train = tuple(
            sample
            for index, sample in enumerate(self.dataset)
            if index not in test | validation
        )
        held = tuple(
            sample
            for index, sample in enumerate(self.dataset)
            if index in validation
        )
        tested = tuple(
            sample for index, sample in enumerate(self.dataset) if index in test
        )
        return prepared.Partitions(
            train=train,
            validation=held,
            test=tested,
            groups={
                "train": tuple(sample.source for sample in train),
                "validation": tuple(sample.source for sample in held),
                "test": tuple(sample.source for sample in tested),
            },
        )

    def features(self, samples: Sequence[geospatial.Tile]) -> prepared.Batch:
        """Prepares raster metadata or bounded decoded pixel features.

        Args:
            samples: Rasters to featurize.

        Returns:
            Batch with one row per raster, identified by its source: per-band
            pixel statistics if a decoder is set, otherwise width, height, band
            count, byte size and six transform values.

        Raises:
            GeometryError: If decoding is on and the rasters do not
                share one band count (an empty sequence counts as not sharing
                one).
        """
        if self.decoder is None:
            return self.metadata(samples)
        band_counts = {sample.bands for sample in samples}
        if len(band_counts) != 1:
            raise geospatial.GeometryError(
                "decoded raster features require a consistent band count",
                {"code": "pixel_band_mismatch"},
            )
        bands = tiles.Bands(count=next(iter(band_counts)))
        names = bands.names()
        rows = []
        for sample in samples:
            pixels = sample.decode(self.decoder, max_pixels=self.pixels)
            rows.append(bands.summarise(pixels))
        return prepared.Batch(
            sample_ids=tuple(sample.source for sample in samples),
            feature_names=names,
            values=numpy.asarray(rows, dtype=numpy.float64),
        )

    def sample(self, sample: geospatial.Tile) -> str:
        """Gives the canonical raster source identity.

        Args:
            sample: Raster sample.

        Returns:
            The raster's source.
        """
        return sample.source

    def label(self, sample: geospatial.Tile) -> object | None:
        """Gives the caller-owned raster label.

        Args:
            sample: Raster sample.

        Returns:
            The label recorded for the raster's source.
        """
        return self.annotations[sample.source]

    def elucidate(
        self,
        sample: Any,
        model: LogisticRegression,
        feature_names: Sequence[str],
        coefficients: numpy.ndarray,
    ) -> dict[str, object]:
        """Builds bounded occlusion evidence for decoded raster pixels.

        Args:
            sample: Raster sample to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features; they must be the
                raster's pixel feature names.
            coefficients: Linear coefficients, one per feature.

        Returns:
            Mapping with the ten pixel windows (a 4 x 4 grid) whose masking
            changes the decision score most (original minus masked), all
            windows with their spatial bounds, and limitations; or status
            "not_available" if no decoder is set.

        Raises:
            TypeError: If `sample` is not a `Tile`.
            ValueError: If the feature names or coefficients do not match the
                raster's pixel features.
        """
        if not isinstance(sample, geospatial.Tile):
            raise errors.KindError("sample must be a Tile")
        if self.decoder is None:
            return {
                "status": "not_available",
                "modality": self.modality.value,
                "reason": "an explicit named raster decoder is required",
                "limitations": list(METADATA_LIMITATIONS),
            }
        pixels = sample.decode(self.decoder, max_pixels=self.pixels)
        bands = tiles.Bands(count=sample.bands)
        original_values = numpy.asarray(
            bands.summarise(pixels), dtype=numpy.float64
        )
        if tuple(feature_names) != bands.names():
            raise errors.InputError(
                "raster explanation feature schema does not match"
            )
        if original_values.shape[0] != coefficients.shape[0]:
            raise errors.InputError(
                "raster explanation coefficients do not match features"
            )
        scorer = scoring.Scorer(model)
        anchored = scorer.anchor(original_values.reshape(1, -1))
        terms, windows = self.regions(sample, pixels, scorer, anchored)
        height, width = pixels.shape[:2]
        return {
            "status": "available",
            "method": "decoded_pixel_region_occlusion",
            "source": sample.source,
            "decoder": self.codec,
            "decoded_dimensions": [int(width), int(height), int(sample.bands)],
            "crs": sample.crs,
            "window_count": len(terms),
            "terms": [
                [name, float(value)] for name, value in scorer.rank(terms)
            ],
            "windows": windows,
            "baseline": "zero-valued decoded raster pixels",
            "feature_space_only": False,
            "limitations": list(OCCLUSION_LIMITATIONS),
        }

    def regions(
        self,
        sample: geospatial.Tile,
        pixels: numpy.ndarray,
        scorer: scoring.Scorer,
        anchored: tuple[int, float],
    ) -> tuple[list[tuple[str, float]], list[Window]]:
        """Scores the raster with each window of a 4 x 4 grid masked to zero.

        Args:
            sample: Raster sample to explain.
            pixels: Its decoded pixels.
            scorer: Scorer of the fitted classifier.
            anchored: The tracked class and the unmasked raster's score for
                it.

        Returns:
            Per window, its name and score change (original minus masked),
            and its pixel window, spatial bounds and score change.
        """
        tracked, original = anchored
        bands = tiles.Bands(count=sample.bands)
        height, width = pixels.shape[:2]
        rowstep = max(1, int(numpy.ceil(height / 4)))
        columnstep = max(1, int(numpy.ceil(width / 4)))
        terms: list[tuple[str, float]] = []
        windows: list[Window] = []
        for row in range(0, height, rowstep):
            for column in range(0, width, columnstep):
                bottom = min(row + rowstep, height)
                right = min(column + columnstep, width)
                masked = pixels.copy()
                masked[row:bottom, column:right, ...] = 0.0
                features = numpy.asarray(
                    bands.summarise(masked), dtype=numpy.float64
                ).reshape(1, -1)
                delta = original - scorer.score(features, tracked)
                bounds = sample.extent(row, bottom, column, right)
                terms.append(
                    (f"region[{row}:{bottom},{column}:{right}]", delta)
                )
                windows.append(
                    {
                        "pixel_window": [row, bottom, column, right],
                        "spatial_bounds": (
                            list(bounds) if bounds is not None else None
                        ),
                        "score_delta": float(delta),
                    }
                )
        return terms, windows

    def monitor(self, observed: prepared.Preparer) -> dict[str, object]:
        """Builds raster profile drift evidence.

        Args:
            observed: Adapter over the newly observed rasters.

        Returns:
            Mapping with both dataset hashes and whether the profile differs.

        Raises:
            TypeError: If `observed` is not a `Imagery`.
        """
        if not isinstance(observed, Imagery):
            raise errors.KindError("observed adapter must be a Imagery")
        reference = self.curate()
        current = observed.curate()
        return {
            "reference_hash": reference.dataset_hash,
            "observed_hash": current.dataset_hash,
            "profile_changed": current.profile != reference.profile,
        }

    def remarks(self) -> tuple[str, ...]:
        """Describes raster lifecycle limits.

        Returns:
            Plain statements of the representation in use and what it does not
            cover.
        """
        representation = (
            "The baseline uses caller-decoded, bounded pixel summary "
            "features with an explicit decoder policy."
            if self.decoder is not None
            else "The baseline uses raster metadata and a caller-owned label "
            "sidecar; it does not decode pixels."
        )
        return (
            representation,
            (
                "Raster transforms, reprojection, window sampling, and spatial "
                "joins require an explicit codec policy; nodata metadata is "
                "caller-owned unless measured through the decoder."
            ),
        )
