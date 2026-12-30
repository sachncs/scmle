"""The raster preparer's tiles: their admission, bands and profile."""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING
from typing import TypedDict

import numpy

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import curation
from scmle.data.modalities import geospatial
from scmle.pipeline.kinds import prepared

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

MATRIX = 2
"""Rank of a single-band pixel window (rows by columns)."""

CHANNELED = 3
"""Rank of a multi-band pixel window (rows by columns by bands)."""

METADATA = (
    "width",
    "height",
    "bands",
    "byte_size",
    "transform_0",
    "transform_1",
    "transform_2",
    "transform_3",
    "transform_4",
    "transform_5",
)
"""Feature names of a raster described without decoding its pixels."""


class Nodata(TypedDict):
    """The nodata part of a raster profile."""

    statuses: list[str]
    declared_values: list[float | int]
    fraction_min: float | None
    fraction_max: float | None


class Pixels(TypedDict, total=False):
    """Decoded pixel statistics, or a metadata-only marker."""

    status: str
    decoder: str | None
    max_pixels: int
    shapes: list[list[int]]
    minimum: float
    maximum: float
    measured_nodata_fraction: list[float]


class Survey(TypedDict):
    """The profile of a raster dataset."""

    dimensions: list[list[int]]
    crs: list[str]
    dtypes: list[str]
    transform_lengths: list[int]
    total_bytes: int
    nodata: Nodata
    label_counts: dict[str, int]
    pixels: Pixels


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bands:
    """The band count decoded pixels are summarised under.

    Attributes:
        count: Number of bands the raster declares.
    """

    count: int

    def names(self) -> tuple[str, ...]:
        """Names the bounded decoded-pixel summary features.

        Returns:
            For each band in order, the names of its mean, standard deviation,
            minimum and maximum.

        Raises:
            InputError: If the band count is below 1.
        """
        if self.count < 1:
            raise errors.InputError("band_count must be positive")
        return tuple(
            f"pixel_band_{band}_{statistic}"
            for band in range(self.count)
            for statistic in ("mean", "std", "min", "max")
        )

    def summarise(self, pixels: numpy.ndarray) -> tuple[float, ...]:
        """Computes finite per-band summary values for decoded pixels.

        Args:
            pixels: Decoded array of shape (rows, columns) for one band or
                (rows, columns, bands).

        Returns:
            For each band in order, the mean, standard deviation, minimum and
            maximum of its values.

        Raises:
            GeometryError: If the pixel shape does not match the band count.
        """
        values = numpy.asarray(pixels)
        if values.ndim == MATRIX:
            if self.count != 1:
                raise geospatial.GeometryError(
                    "single-band decoded pixels must declare one band",
                    {"code": "pixel_band_mismatch"},
                )
            channels = values[:, :, None]
        elif values.ndim == CHANNELED and values.shape[2] == self.count:
            channels = values
        else:
            raise geospatial.GeometryError(
                "decoded pixels do not match the declared band count",
                {"code": "pixel_band_mismatch"},
            )
        return tuple(
            statistic
            for band in range(self.count)
            for statistic in (
                float(channels[:, :, band].mean()),
                float(channels[:, :, band].std()),
                float(channels[:, :, band].min()),
                float(channels[:, :, band].max()),
            )
        )


class Tiles(prepared.Preparer):
    """Labelled raster tiles with a caller-owned decoder policy, profiled.

    Attributes:
        dataset: Raster samples, in the order given.
        annotations: Caller-owned label of each raster, keyed by source.
        decoder: Caller-owned pixel decoder, or None for metadata only.
        codec: Stripped name and version of the decoder, or None.
        pixels: Maximum number of pixels decoded per raster.
    """

    modality = modalities.Modality.RASTER
    dataset: tuple[geospatial.Tile, ...]

    def __init__(
        self,
        samples: Sequence[geospatial.Tile],
        labels: Mapping[str, object],
        decoder: geospatial.Decoder | None = None,
        codec: str | None = None,
        pixels: int = 4_000_000,
    ) -> None:
        """Binds raster identities and caller-owned labels.

        Raster payload decoding remains caller-owned. When supplied, the
        decoder name and pixel budget become part of the representation
        contract. The label sidecar is keyed by the canonical raster source
        and is part of the caller's dataset evidence.

        Args:
            samples: Rasters to run on; at least one, with unique sources.
            labels: Label of each raster, keyed by its source.
            decoder: Callable that decodes a raster payload to pixels, or None
                to use metadata only.
            codec: Name and version that identify the decoder; required
                with a decoder and not allowed without one.
            pixels: Maximum number of pixels decoded per raster.

        Raises:
            InputError: If the arguments fail `admit`.
            KindError: If `decoder` is not callable.
        """
        self.dataset = self.admit(samples, labels, decoder, codec, pixels)
        self.annotations = dict(labels)
        self.decoder = decoder
        self.codec = codec.strip() if codec else None
        self.pixels = pixels

    @staticmethod
    def admit(
        samples: Sequence[geospatial.Tile],
        labels: Mapping[str, object],
        decoder: geospatial.Decoder | None,
        codec: str | None,
        pixels: int,
    ) -> tuple[geospatial.Tile, ...]:
        """Checks the arguments of a raster preparer.

        Args:
            samples: Rasters to run on.
            labels: Label of each raster, keyed by its source.
            decoder: Callable that decodes a raster payload to pixels, or None.
            codec: Name and version that identify the decoder, or None.
            pixels: Maximum number of pixels decoded per raster.

        Returns:
            The rasters, in the order given.

        Raises:
            InputError: If there are no samples, sources repeat, a source has
                no label, `pixels` is below 1, or the decoder and its name are
                not given together.
            KindError: If `decoder` is not callable.
        """
        normalized = tuple(samples)
        if not normalized:
            raise errors.InputError("raster samples must not be empty")
        if decoder is not None and not callable(decoder):
            raise errors.KindError("decoder must be callable")
        if decoder is None and codec is not None:
            raise errors.InputError(
                "decoder_name requires a caller-owned decoder"
            )
        if decoder is not None and not codec:
            raise errors.InputError(
                "decoder_name must identify a caller-owned decoder and version"
            )
        if pixels < 1:
            raise errors.InputError("max_pixels must be positive")
        sources = tuple(sample.source for sample in normalized)
        if len(set(sources)) != len(sources):
            raise errors.InputError("raster sources must be unique")
        if any(source not in labels for source in sources):
            raise errors.InputError(
                "raster labels must cover every sample source"
            )
        return normalized

    @property
    def digest(self) -> str:
        """The raster identity and label-sidecar digest."""
        identities = (
            f"{sample.source}\0{sample.digest}\0"
            f"{sample.sentinel}\0{sample.nodata}\0"
            f"{self.annotations[sample.source]}\0"
            f"decoder={self.codec or 'metadata-only'}\0"
            f"max_pixels={self.pixels}"
            for sample in self.dataset
        )
        return curation.Curation.digest(identities)

    @property
    def samples(self) -> tuple[geospatial.Tile, ...]:
        """The raster samples in the dataset."""
        return self.dataset

    def curate(self) -> curation.Curation:
        """Builds raster shape, CRS, transform, and label evidence.

        Returns:
            The curation report for modality `raster` (register row MM-4),
            with decoded pixel statistics if a decoder is set (otherwise a
            metadata-only marker) and warnings for mixed shapes, CRS or data
            types and for unknown nodata handling.
        """
        profile = self.survey()
        return curation.Curation(
            modality=self.modality.value,
            dataset_hash=self.digest,
            samples=len(self.dataset),
            profile=profile,
            findings=self.flaws(profile),
        )

    def survey(self) -> Survey:
        """Profiles the shapes, CRS, data types, nodata and labels of rasters.

        Returns:
            The profile, with decoded pixel statistics if a decoder is set and
            a metadata-only marker otherwise.
        """
        dimensions = sorted(
            {
                (sample.width, sample.height, sample.bands)
                for sample in self.dataset
            }
        )
        fractions = [
            sample.nodata
            for sample in self.dataset
            if sample.nodata is not None
        ]
        nodata: Nodata = {
            "statuses": sorted({sample.status for sample in self.dataset}),
            "declared_values": sorted(
                {
                    sample.sentinel
                    for sample in self.dataset
                    if sample.sentinel is not None
                }
            ),
            "fraction_min": min(fractions, default=None),
            "fraction_max": max(fractions, default=None),
        }
        return {
            "dimensions": [list(value) for value in dimensions],
            "crs": sorted({sample.crs for sample in self.dataset}),
            "dtypes": sorted({sample.dtype for sample in self.dataset}),
            "transform_lengths": sorted(
                {len(sample.transform) for sample in self.dataset}
            ),
            "total_bytes": sum(sample.size for sample in self.dataset),
            "nodata": nodata,
            "label_counts": curation.Curation.tally(self.annotations.values()),
            "pixels": self.decoding(),
        }

    def decoding(self) -> Pixels:
        """Profiles decoded pixel values, or marks the rasters metadata-only.

        Each raster is decoded once and dropped before the next, so the
        profile holds one decoded array at a time (register row MM-6).

        Returns:
            The decoder, pixel budget, decoded shapes, value range and measured
            nodata fractions; or a metadata-only marker without a decoder.
        """
        decoder = self.decoder
        if decoder is None:
            return {
                "status": "metadata_only",
                "decoder": None,
                "max_pixels": self.pixels,
            }
        shapes: set[tuple[int, ...]] = set()
        low, high = math.inf, -math.inf
        measured = []
        for sample in self.dataset:
            values = sample.decode(decoder, max_pixels=self.pixels)
            shapes.add(tuple(values.shape))
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
            if sample.sentinel is not None:
                measured.append(
                    float(numpy.equal(values, sample.sentinel).mean())
                )
        return {
            "status": "decoded",
            "decoder": self.codec,
            "max_pixels": self.pixels,
            "shapes": [list(shape) for shape in sorted(shapes)],
            "minimum": low,
            "maximum": high,
            "measured_nodata_fraction": sorted(measured),
        }

    def flaws(self, profile: Survey) -> tuple[data.Finding, ...]:
        """Flags mixed raster shapes, CRS or data types and unknown nodata.

        Args:
            profile: The rasters' profile from `survey`.

        Returns:
            The warning findings, shape drift first.
        """
        crs = profile["crs"]
        dtypes = profile["dtypes"]
        found: list[data.Finding] = []
        if len(crs) > 1 or len(profile["dimensions"]) > 1 or len(dtypes) > 1:
            found.append(
                curation.Curation.flaw(
                    "quality.raster-shape-or-crs-drift",
                    data.Severity.WARNING,
                    {"dataset": self.digest},
                    {
                        "dimensions": profile["dimensions"],
                        "crs": crs,
                        "dtypes": dtypes,
                    },
                    "Record an explicit raster normalization policy before "
                    "promotion.",
                    blocking=False,
                )
            )
        if any(sample.status == "unknown" for sample in self.dataset):
            found.append(
                curation.Curation.flaw(
                    "quality.raster-nodata-unknown",
                    data.Severity.WARNING,
                    {"dataset": self.digest},
                    {"statuses": profile["nodata"]["statuses"]},
                    "Declare or measure nodata handling before interpreting "
                    "raster values.",
                    blocking=False,
                )
            )
        return tuple(found)

    @staticmethod
    def metadata(samples: Sequence[geospatial.Tile]) -> prepared.Batch:
        """Prepares raster metadata features without decoding pixels.

        Args:
            samples: Rasters to featurize.

        Returns:
            Batch with one row per raster, identified by its source: width,
            height, band count, byte size and six transform values (missing
            transform values are zero).
        """
        rows = []
        for sample in samples:
            transform = tuple(sample.transform) + (0.0,) * 6
            rows.append(
                (
                    float(sample.width),
                    float(sample.height),
                    float(sample.bands),
                    float(sample.size),
                    *transform[:6],
                )
            )
        return prepared.Batch(
            sample_ids=tuple(sample.source for sample in samples),
            feature_names=METADATA,
            values=numpy.asarray(rows),
        )
