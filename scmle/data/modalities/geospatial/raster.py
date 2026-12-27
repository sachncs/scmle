"""Raster tiles: identity, metadata and bounded decoding.

`.npy` arrays (height, width[, bands]) are read with numpy; GeoTIFF is read
through the optional `rasterio` library, and without it a GeoTIFF raises
`GeometryError` naming the library.
"""

import abc
from collections.abc import Callable
from collections.abc import Iterator
import dataclasses
import hashlib
import importlib
import logging
import math
from numbers import Real
import pathlib
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.data.modalities.geospatial.identity import GeometryError

logger = logging.getLogger(__name__)

AFFINE_TRANSFORM_LENGTH = 6

Decoder = Callable[[bytes], numpy.ndarray]
"""A caller-owned raster codec: encoded bytes to a pixel array."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Projector(abc.ABC):
    """The map from a pixel boundary to source-CRS coordinates.

    Each subclass names the transform length it reads in `length` and
    registers itself under it, so `read` finds it without a length ladder.

    Attributes:
        transform: The transform values.
    """

    kinds: ClassVar[dict[int, type["Projector"]]] = {}
    """The registered subclasses, by transform length."""

    length: ClassVar[int] = 0
    """The transform length a subclass reads; zero on the base."""

    transform: tuple[float, ...]

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a subclass under the transform length it reads.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        if cls.length:
            Projector.kinds[cls.length] = cls

    @classmethod
    def read(cls, transform: tuple[float, ...]) -> "Projector":
        """The projector of a six- or nine-value transform.

        Args:
            transform: A six-value affine transform in the order ``a, b, c,
                d, e, f``, or a nine-value row-major homogeneous matrix.

        Returns:
            The projector for that transform.
        """
        return Projector.kinds[len(transform)](transform=tuple(transform))

    @abc.abstractmethod
    def project(self, column: int, row: int) -> tuple[float, float]:
        """Maps a pixel boundary to source-CRS coordinates.

        Args:
            column: Pixel-column boundary.
            row: Pixel-row boundary.

        Returns:
            The (x, y) coordinates.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Affine(Projector):
    """A six-value affine transform ``a, b, c, d, e, f``."""

    length = AFFINE_TRANSFORM_LENGTH

    def project(self, column: int, row: int) -> tuple[float, float]:
        """Maps a pixel boundary through the affine transform.

        Args:
            column: Pixel-column boundary.
            row: Pixel-row boundary.

        Returns:
            The (x, y) coordinates.
        """
        first, second, third, fourth, fifth, sixth = self.transform
        return (
            first * column + second * row + third,
            fourth * column + fifth * row + sixth,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Homogeneous(Projector):
    """A nine-value row-major homogeneous matrix."""

    length = 9

    def project(self, column: int, row: int) -> tuple[float, float]:
        """Maps a pixel boundary through the homogeneous matrix.

        Args:
            column: Pixel-column boundary.
            row: Pixel-row boundary.

        Returns:
            The (x, y) coordinates.

        Raises:
            GeometryError: If the transform is singular at the boundary.
        """
        (
            first,
            second,
            third,
            fourth,
            fifth,
            sixth,
            seventh,
            eighth,
            ninth,
        ) = self.transform
        denominator = seventh * column + eighth * row + ninth
        if denominator == 0:
            raise GeometryError(
                "raster transform is singular at a pixel boundary",
                {"code": "singular_transform"},
            )
        return (
            (first * column + second * row + third) / denominator,
            (fourth * column + fifth * row + sixth) / denominator,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tile:
    """Raster identity and metadata without assuming a raster codec.

    Attributes:
        source: Non-empty source identifier.
        encoded: Encoded raster payload, which must not be empty.
        digest: SHA-256 hex digest of ``encoded``.
        width: Raster width in pixels.
        height: Raster height in pixels.
        bands: Number of bands.
        dtype: Non-empty pixel data type name.
        crs: Non-empty CRS identifier.
        transform: Empty, a six-value affine transform, or a nine-value
            row-major homogeneous matrix.
        sentinel: Declared nodata sentinel, stored as a float, or None.
        nodata: Measured fraction of nodata pixels in ``[0, 1]``,
            or None.
        size: Length of ``encoded``.
    """

    source: str
    encoded: bytes = dataclasses.field(repr=False)
    digest: str
    width: int
    height: int
    bands: int
    dtype: str
    crs: str
    transform: tuple[float, ...]
    sentinel: float | int | None = None
    nodata: float | None = None
    size: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Validates raster shape, CRS provenance, and source identity.

        Raises:
            ValueError: If the source, CRS, or dtype is empty, dimensions or
                bands are not positive, the transform length is not 0, 6, or
                9, nodata values are non-numeric, non-finite, or out of
                range, or ``digest`` does not match the payload.
            GeometryError: If the payload is empty.
        """
        raw = bytes(self.encoded)
        object.__setattr__(self, "encoded", raw)
        if (
            not self.source.strip()
            or not self.crs.strip()
            or not self.dtype.strip()
        ):
            raise errors.InputError("source, crs, and dtype must not be empty")
        if min(self.width, self.height, self.bands) < 1:
            raise errors.InputError(
                "raster dimensions and bands must be positive"
            )
        if len(self.transform) not in {0, 6, 9}:
            raise errors.InputError(
                "transform must be empty or an affine transform"
            )
        self.normalize()
        if not raw:
            raise GeometryError(
                "raster payload is empty", {"code": "empty_payload"}
            )
        if hashlib.sha256(raw).hexdigest() != self.digest:
            raise errors.InputError("file_hash does not match encoded_bytes")
        object.__setattr__(self, "size", len(raw))

    def normalize(self) -> None:
        """Validates the nodata value and fraction, normalising the value.

        Raises:
            ValueError: If the nodata value is non-numeric or non-finite, or
                the nodata fraction is non-finite or outside [0, 1].
        """
        if self.sentinel is not None:
            nodata: object = self.sentinel
            if isinstance(nodata, bool) or not isinstance(nodata, Real):
                raise errors.InputError("nodata_value must be numeric")
            if not math.isfinite(float(nodata)):
                raise errors.InputError("nodata_value must be finite")
            object.__setattr__(self, "sentinel", float(nodata))
        if self.nodata is not None and not 0.0 <= float(self.nodata) <= 1.0:
            raise errors.InputError("nodata_fraction must be in [0, 1]")
        if self.nodata is not None and not math.isfinite(float(self.nodata)):
            raise errors.InputError("nodata_fraction must be finite")

    def conform(self, decoded: numpy.ndarray, max_pixels: int) -> None:
        """Checks decoded pixels against the tile's shape and a pixel limit.

        Args:
            decoded: The decoded pixel array.
            max_pixels: Maximum decoded array elements allowed.

        Raises:
            GeometryError: If the array is not 2-D or 3-D, is empty or larger
                than ``max_pixels``, or does not match the declared
                dimensions.
        """
        if decoded.ndim not in {2, 3}:
            raise GeometryError(
                "decoded raster pixels must be grayscale or channel-last",
                {
                    "code": "invalid_pixel_shape",
                    "source": self.source,
                    "shape": list(decoded.shape),
                },
            )
        if decoded.size < 1 or decoded.size > max_pixels:
            raise GeometryError(
                "decoded raster exceeds the configured pixel limit",
                {
                    "code": "pixel_limit",
                    "source": self.source,
                    "pixel_count": int(decoded.size),
                    "max_pixels": max_pixels,
                },
            )
        if self.bands == 1 and decoded.shape == (self.height, self.width):
            return
        if decoded.shape != (self.height, self.width, self.bands):
            raise GeometryError(
                "decoded raster dimensions do not match metadata",
                {
                    "code": "pixel_dimension_mismatch",
                    "source": self.source,
                    "expected": [self.height, self.width, self.bands],
                    "observed": list(decoded.shape),
                },
            )

    @property
    def status(self) -> str:
        """``"measured"``, ``"declared"``, or ``"unknown"`` nodata state."""
        if self.nodata is not None:
            return "measured"
        if self.sentinel is not None:
            return "declared"
        return "unknown"

    def extent(
        self,
        row_start: int,
        row_end: int,
        column_start: int,
        column_end: int,
    ) -> tuple[float, float, float, float] | None:
        """Returns the CRS bounds of a validated pixel window.

        Pixel boundaries are transformed rather than pixel centers so the
        returned envelope describes the full window. Empty transforms have no
        spatial reference and therefore return ``None``. Six-value transforms
        use the conventional affine order ``a, b, c, d, e, f``; nine-value
        transforms use a row-major homogeneous matrix.

        Args:
            row_start: Inclusive pixel-row boundary.
            row_end: Exclusive pixel-row boundary.
            column_start: Inclusive pixel-column boundary.
            column_end: Exclusive pixel-column boundary.

        Returns:
            Minimum x, minimum y, maximum x, and maximum y in the source CRS,
            or ``None`` when the sample has no transform. A homogeneous
            transform that is singular at a window boundary raises
            ``GeometryError``.

        Raises:
            ValueError: If the window is outside the raster or empty.
        """
        if not (
            0 <= row_start < row_end <= self.height
            and 0 <= column_start < column_end <= self.width
        ):
            raise errors.InputError(
                "pixel window must be non-empty and in bounds"
            )
        if not self.transform:
            return None
        corners = (
            (column_start, row_start),
            (column_start, row_end),
            (column_end, row_start),
            (column_end, row_end),
        )
        projector = Projector.read(self.transform)
        projected = tuple(
            projector.project(column, row) for column, row in corners
        )
        x_values = tuple(point[0] for point in projected)
        y_values = tuple(point[1] for point in projected)
        return (min(x_values), min(y_values), max(x_values), max(y_values))

    def decode(
        self,
        decoder: Decoder,
        max_pixels: int = 4_000_000,
    ) -> numpy.ndarray:
        """Decodes bounded numeric pixels through a caller-owned decoder.

        The core package does not select a raster codec. The caller owns the
        decoder and must return a grayscale ``(height, width)`` array or a
        channel-last ``(height, width, bands)`` array. The decoded values are
        copied into a read-only float matrix after shape, size, type, and
        finiteness checks.

        Args:
            decoder: Caller-owned function that decodes the encoded payload.
            max_pixels: Maximum decoded array elements allowed per sample.

        Returns:
            A read-only, finite, channel-last-compatible pixel matrix.

        Raises:
            TypeError: If the decoder is not callable.
            ValueError: If ``max_pixels`` is not positive.
            GeometryError: If the decoder raises, the decoded
                array is not 2-D or 3-D, is empty or larger than
                ``max_pixels``, does not match the declared dimensions, is
                not real numeric, or contains non-finite values.
        """
        if not callable(decoder):
            raise errors.KindError("decoder must be callable")
        if max_pixels < 1:
            raise errors.InputError("max_pixels must be positive")
        try:
            decoded = numpy.asarray(decoder(self.encoded))
        except Exception as error:
            raise GeometryError(
                "raster decoding failed",
                {"code": "decode_failed", "source": self.source},
            ) from error
        self.conform(decoded, max_pixels)
        if not numpy.issubdtype(
            decoded.dtype, numpy.number
        ) or numpy.issubdtype(decoded.dtype, numpy.complexfloating):
            raise GeometryError(
                "decoded raster pixels must be real numeric values",
                {"code": "invalid_pixel_type", "source": self.source},
            )
        values = numpy.asarray(decoded, dtype=numpy.float64).copy()
        if not numpy.isfinite(values).all():
            raise GeometryError(
                "decoded raster pixels must be finite",
                {"code": "non_finite_pixels", "source": self.source},
            )
        values.setflags(write=False)
        return values

    def measure(
        self,
        decoder: Decoder,
        max_pixels: int = 4_000_000,
    ) -> float | None:
        """Measures the declared nodata sentinel in decoded pixels.

        Args:
            decoder: Caller-owned function that decodes the encoded payload.
            max_pixels: Maximum decoded array elements allowed per sample.

        Returns:
            The fraction of decoded values equal to the declared nodata
            value, or None when no nodata value is declared. Decoding errors
            are those of ``decode``.
        """
        if self.sentinel is None:
            return None
        pixels = self.decode(decoder, max_pixels=max_pixels)
        return float(numpy.equal(pixels, self.sentinel).mean())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """What a tile file says about its pixels.

    Attributes:
        height: Rows of pixels.
        width: Columns of pixels.
        bands: Bands per pixel.
        nodata: The declared nodata value, or None.
        bounds: West, south, east and north in the CRS, or None.
        crs: The CRS identifier; empty when unknown.
    """

    height: int
    width: int
    bands: int
    nodata: float | None
    bounds: tuple[float, float, float, float] | None
    crs: str


class Raster(abc.ABC):
    """A tile file, read by the reader of its format.

    Each subclass lists the file suffixes it reads in `suffixes` and
    registers itself under them, so `open` finds the reader without a
    ladder on the suffix.

    Attributes:
        path: The tile's file.
    """

    kinds: ClassVar[dict[str, type["Raster"]]] = {}
    """The registered readers, by lower-case file suffix."""

    suffixes: ClassVar[frozenset[str]] = frozenset()
    """The lower-case file suffixes a reader reads."""

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a reader under each suffix it reads.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        for suffix in cls.suffixes:
            Raster.kinds[suffix] = cls

    def __init__(self, path: pathlib.Path) -> None:
        """Binds the tile's file.

        Args:
            path: The tile's file.
        """
        self.path = path

    @classmethod
    def open(cls, path: pathlib.Path) -> "Raster":
        """The reader of a tile's format.

        Args:
            path: The tile's file.

        Returns:
            `Array` for `.npy`, `Geotiff` for `.tif` and `.tiff`.

        Raises:
            GeometryError: For any other suffix.
        """
        kind = Raster.kinds.get(path.suffix.lower())
        if kind is None:
            raise GeometryError(
                f"'{path.name}' is neither .npy nor GeoTIFF",
                {"code": "unsupported_raster", "source": str(path)},
            )
        return kind(path)

    @abc.abstractmethod
    def shape(self) -> Shape:
        """The tile's dimensions and what it declares.

        Returns:
            The shape.
        """

    @abc.abstractmethod
    def strips(self, rows: int) -> Iterator[numpy.ndarray]:
        """Reads `rows` rows at a time.

        Args:
            rows: Rows per strip.

        Yields:
            Strips of rows by columns by bands, as float64.
        """


class Array(Raster):
    """A `.npy` tile, height by width or height by width by bands.

    Attributes:
        values: The memory-mapped array.
    """

    suffixes = frozenset({".npy"})

    def __init__(self, path: pathlib.Path) -> None:
        """Maps the file without reading it.

        Args:
            path: The tile's file.

        Raises:
            GeometryError: If the file is not a numeric 2-D or 3-D array.
        """
        super().__init__(path)
        try:
            self.values = numpy.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, EOFError) as error:
            raise GeometryError(
                f"'{path}' is not a readable .npy array",
                {"code": "invalid_raster", "source": str(path)},
            ) from error
        if (
            self.values.ndim not in {2, 3}
            or not self.values.size
            or not numpy.issubdtype(self.values.dtype, numpy.number)
            or numpy.issubdtype(self.values.dtype, numpy.complexfloating)
        ):
            raise GeometryError(
                f"'{path}' must hold real numbers, height by width[ by bands]",
                {
                    "code": "invalid_pixel_shape",
                    "source": str(path),
                    "shape": list(self.values.shape),
                },
            )

    def shape(self) -> Shape:
        """The array's dimensions; it declares no nodata, bounds or CRS.

        Returns:
            The shape.
        """
        dims = (*self.values.shape, 1)
        return Shape(
            height=dims[0],
            width=dims[1],
            bands=dims[2],
            nodata=None,
            bounds=None,
            crs="",
        )

    def strips(self, rows: int) -> Iterator[numpy.ndarray]:
        """Reads `rows` rows at a time.

        Args:
            rows: Rows per strip.

        Yields:
            Strips of rows by columns by bands, as float64.
        """
        for start in range(0, self.values.shape[0], rows):
            block = numpy.asarray(
                self.values[start : start + rows], dtype=numpy.float64
            )
            yield block.reshape(block.shape[0], block.shape[1], -1)


class Geotiff(Raster):
    """A GeoTIFF tile read through the optional `rasterio` library.

    Attributes:
        library: The imported `rasterio` module.
    """

    suffixes = frozenset({".tif", ".tiff"})

    def __init__(self, path: pathlib.Path) -> None:
        """Binds the file and imports the library.

        Args:
            path: The tile's file.

        Raises:
            GeometryError: If `rasterio` is not installed.
        """
        super().__init__(path)
        try:
            self.library: Any = importlib.import_module("rasterio")
        except ImportError as error:
            raise GeometryError(
                f"'{path.name}' is a GeoTIFF; reading it needs the optional "
                "rasterio library (pip install rasterio), or save the tile "
                "as .npy",
                {"code": "decoder_missing", "source": str(path)},
            ) from error

    def shape(self) -> Shape:
        """The tile's dimensions, nodata value, bounds and CRS.

        Returns:
            The shape.
        """
        with self.library.open(self.path) as opened:
            bounds = tuple(float(value) for value in opened.bounds)
            return Shape(
                height=opened.height,
                width=opened.width,
                bands=opened.count,
                nodata=None if opened.nodata is None else float(opened.nodata),
                bounds=(bounds[0], bounds[1], bounds[2], bounds[3])
                if opened.transform is not None
                else None,
                crs=str(opened.crs or ""),
            )

    def strips(self, rows: int) -> Iterator[numpy.ndarray]:
        """Reads `rows` rows at a time.

        Args:
            rows: Rows per strip.

        Yields:
            Strips of rows by columns by bands, as float64.
        """
        windows = self.library.windows
        with self.library.open(self.path) as opened:
            for start in range(0, opened.height, rows):
                window = windows.Window(
                    0, start, opened.width, min(rows, opened.height - start)
                )
                block = opened.read(window=window).astype(numpy.float64)
                yield numpy.moveaxis(block, 0, -1)
