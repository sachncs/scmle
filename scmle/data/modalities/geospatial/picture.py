"""Raster tile description in bounded strips.

`Picture.describe` reads a tile file once, in strips of rows bounded by
`STRIP` bytes, so the memory it holds does not grow with the tile (register row
MM-6). Pixels equal to the declared nodata value, and pixels that are not
finite (NaN nodata, MM-16), are left out of every statistic. It returns the
tile's per-band features, the digest of its decoded pixels (exact
duplicates), a standardised thumbnail whose distance to another tile's
measures how alike the two look (near-duplicates), and the tile's bounds.
"""

import dataclasses
import hashlib
import logging
import pathlib

import numpy

from scmle.data.modalities.geospatial.identity import GeometryError
from scmle.data.modalities.geospatial.raster import Raster
from scmle.data.modalities.geospatial.raster import Shape

logger = logging.getLogger(__name__)

STRIP = 1024 * 1024
"""Bytes of float64 pixels decoded per strip. A strip's statistics make
about a dozen strip-sized temporaries, so 1 MiB keeps the working set of
one tile near 16 MiB whatever its size."""

GRID = 8
"""Thumbnail cells per side: 8 x 8 = 64 cells, as many as an audio
envelope."""

NOISE = 20.0
"""Signal-to-noise ratio in dB down to which a noisy copy of a tile is the
same scene: noise at 20 dB has a tenth of the signal's amplitude."""

RADIUS = 10.0 ** (-NOISE / 20.0)
"""Largest root-mean-square thumbnail difference of two near-copies. A
thumbnail is standardised, so noise `NOISE` dB below the signal moves a
cell by at most a tenth of a standard deviation before the cell's average
shrinks it further."""


class Scan:
    """Running sums over a tile's strips.

    Attributes:
        shape: The tile's shape.
        count: Valid pixels per band.
        total: Sum per band.
        energy: Sum of squares per band.
        low: Smallest value per band.
        high: Largest value per band.
        rough: Sum of absolute neighbour differences per band.
        pairs: Valid neighbour pairs per band.
        last: The previous strip's last row, or None.
        row: Rows already read.
        cells: Thumbnail sums of the band mean.
        weights: Valid pixels per thumbnail cell.
        hasher: The digest of the decoded pixels.
    """

    def __init__(self, shape: Shape) -> None:
        """Starts empty sums.

        Args:
            shape: The tile's shape.
        """
        self.shape = shape
        bands = shape.bands
        self.count = numpy.zeros(bands)
        self.total = numpy.zeros(bands)
        self.energy = numpy.zeros(bands)
        self.low = numpy.full(bands, numpy.inf)
        self.high = numpy.full(bands, -numpy.inf)
        self.rough = numpy.zeros(bands)
        self.pairs = numpy.zeros(bands)
        self.last: numpy.ndarray | None = None
        self.row = 0
        self.cells = numpy.zeros((GRID, GRID))
        self.weights = numpy.zeros((GRID, GRID))
        self.hasher = hashlib.sha256(
            f"{shape.height}:{shape.width}:{shape.bands}".encode()
        )

    def add(self, strip: numpy.ndarray) -> None:
        """Adds one strip.

        Args:
            strip: Rows by columns by bands; nodata already NaN.
        """
        self.hasher.update(strip.tobytes())
        valid = numpy.isfinite(strip)
        zeroed = numpy.where(valid, strip, 0.0)
        self.count += valid.sum(axis=(0, 1))
        self.total += zeroed.sum(axis=(0, 1))
        self.energy += numpy.square(zeroed).sum(axis=(0, 1))
        self.low = numpy.fmin(
            self.low, numpy.nanmin(strip, axis=(0, 1), initial=numpy.inf)
        )
        self.high = numpy.fmax(
            self.high, numpy.nanmax(strip, axis=(0, 1), initial=-numpy.inf)
        )
        stacked = (
            strip
            if self.last is None
            else numpy.concatenate([self.last[None], strip])
        )
        for steps in (numpy.diff(strip, axis=1), numpy.diff(stacked, axis=0)):
            finite = numpy.isfinite(steps)
            self.rough += numpy.where(finite, numpy.abs(steps), 0.0).sum(
                axis=(0, 1)
            )
            self.pairs += finite.sum(axis=(0, 1))
        self.last = strip[-1]
        counted = valid.sum(axis=2)
        mean = zeroed.sum(axis=2) / numpy.maximum(counted, 1)
        rows = (
            (self.row + numpy.arange(strip.shape[0]))
            * GRID
            // self.shape.height
        )
        columns = numpy.arange(strip.shape[1]) * GRID // self.shape.width
        where = (rows[:, None], columns[None, :])
        present = counted > 0
        numpy.add.at(self.cells, where, numpy.where(present, mean, 0.0))
        numpy.add.at(self.weights, where, present)
        self.row += strip.shape[0]

    def finish(self) -> "Picture":
        """Closes the sums.

        Returns:
            The tile's features, digest, thumbnail and bounds.

        Raises:
            GeometryError: If the tile has no valid pixel.
        """
        if not self.count.sum():
            raise GeometryError(
                "the tile holds no valid pixel (all nodata)",
                {"code": "all_nodata"},
            )
        count = numpy.maximum(self.count, 1)
        mean = self.total / count
        spread = numpy.sqrt(
            numpy.maximum(self.energy / count - mean * mean, 0.0)
        )
        size = float(self.shape.height * self.shape.width)
        features: dict[str, float] = {
            "raster_height": float(self.shape.height),
            "raster_width": float(self.shape.width),
            "raster_bands": float(self.shape.bands),
        }
        for band in range(self.shape.bands):
            empty = not self.count[band]
            features |= {
                f"raster_band{band}_mean": float(mean[band]),
                f"raster_band{band}_std": float(spread[band]),
                f"raster_band{band}_min": 0.0
                if empty
                else float(self.low[band]),
                f"raster_band{band}_max": 0.0
                if empty
                else float(self.high[band]),
                f"raster_band{band}_valid": float(self.count[band] / size),
                f"raster_band{band}_rough": float(
                    self.rough[band] / max(self.pairs[band], 1.0)
                ),
            }
        return Picture(
            features=features,
            digest=self.hasher.hexdigest(),
            envelope=self.thumbnail(),
            bounds=self.shape.bounds,
            crs=self.shape.crs,
        )

    def thumbnail(self) -> tuple[float, ...]:
        """The standardised `GRID` x `GRID` thumbnail of the band mean.

        Standardising (mean 0, standard deviation 1 over the cells) makes
        the thumbnail blind to gain and offset, so a brighter or rescaled
        copy of a tile keeps it. A flat thumbnail is all zeros.

        Returns:
            `GRID` x `GRID` cells, row by row.
        """
        cells = self.cells / numpy.maximum(self.weights, 1.0)
        cells = numpy.where(
            self.weights > 0,
            cells,
            float(numpy.mean(cells[self.weights > 0])),
        )
        spread = float(cells.std())
        if spread <= 0.0:
            return (0.0,) * cells.size
        return tuple(
            float(value) for value in ((cells - cells.mean()) / spread).flat
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Picture:
    """What one tile yields.

    Attributes:
        features: Feature name to finite value.
        digest: SHA-256 of the decoded pixels and their shape.
        envelope: The standardised thumbnail, for near-duplicates.
        bounds: West, south, east and north in the CRS, or None.
        crs: The CRS identifier; empty when unknown.
    """

    features: dict[str, float]
    digest: str
    envelope: tuple[float, ...]
    bounds: tuple[float, float, float, float] | None
    crs: str

    @classmethod
    def describe(
        cls,
        path: pathlib.Path,
        nodata: float | None = None,
        bounds: tuple[float, float, float, float] | None = None,
        crs: str = "",
    ) -> "Picture":
        """Reads a whole tile in bounded strips and describes it.

        Args:
            path: The tile's file.
            nodata: The nodata value, overriding one the file declares.
            bounds: West, south, east and north, overriding the file's.
            crs: The CRS identifier, overriding the file's.

        Returns:
            Its features, digest, thumbnail, bounds and CRS.

        Raises:
            GeometryError: If the file is unreadable, its format unsupported
                or missing its optional library, or it holds no valid pixel.
        """
        source = Raster.open(path)
        found = source.shape()
        shape = dataclasses.replace(
            found,
            nodata=found.nodata if nodata is None else float(nodata),
            bounds=found.bounds if bounds is None else bounds,
            crs=crs or found.crs,
        )
        scan = Scan(shape)
        rows = max(1, STRIP // (8 * shape.width * shape.bands))
        for strip in source.strips(rows):
            scan.add(
                strip
                if shape.nodata is None
                else numpy.where(strip == shape.nodata, numpy.nan, strip)
            )
        try:
            picture = scan.finish()
        except GeometryError as error:  # adds the file to the details
            error.details = {**error.details, "source": str(path)}
            raise
        logger.debug(
            "described a %dx%dx%d raster tile in strips of %d rows",
            shape.height,
            shape.width,
            shape.bands,
            rows,
        )
        return picture
