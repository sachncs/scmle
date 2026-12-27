"""Deterministic pixel decoding and the feature configuration it accepts."""

import io
import logging
from typing import TYPE_CHECKING

import numpy

from scmle.contracts import errors
from scmle.data.modalities import image
from scmle.data.modalities.image.failures import ViolationError

if TYPE_CHECKING:
    from collections.abc import Iterable

IMAGE_SIZE_DIMENSIONS = 2

MIN_HASH_SIZE = 2
MAX_HASH_SIZE = 32
MATRIX_DIMENSIONS = 2

SUPPORTED_FEATURE_MODES = ("L", "RGB", "RGBA")

logger = logging.getLogger(__name__)


class Pixels:
    """Pixel decoding of a validated image sample.

    Attributes:
        source: Source label or URI of the sample.
        encoded: The encoded image payload.
        mode: Pillow mode of the stored image.
    """

    __slots__ = ()

    source: str
    encoded: bytes
    mode: str

    @staticmethod
    def configure(size: tuple[int, int], mode: str) -> tuple[int, int]:
        """Validates the deterministic baseline feature configuration.

        Args:
            size: ``(width, height)`` of the resized image.
            mode: Pillow mode; one of ``SUPPORTED_FEATURE_MODES``.

        Returns:
            ``size`` unchanged.

        Raises:
            ValueError: If ``size`` is not two positive integers, or
                ``mode`` is not a supported mode.
        """
        sides: Iterable[object] = size
        if len(size) != IMAGE_SIZE_DIMENSIONS or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in sides
        ):
            logger.debug("image target size is not two positive integers")
            raise errors.InputError(
                "target_size must contain two positive integers"
            )
        if mode not in SUPPORTED_FEATURE_MODES:
            logger.debug("image mode %r is not supported", mode)
            raise errors.InputError(
                f"mode must be one of {SUPPORTED_FEATURE_MODES}, got {mode!r}"
            )
        return size

    def fingerprint(self, side: int = 8) -> str:
        """Returns a bounded luminance signature for near-duplicate review.

        Args:
            side: Side length of the square luminance thumbnail.

        Returns:
            A hex string of ``side ** 2`` digits, one per pixel of the
            grayscale thumbnail in row-major order, each the pixel value
            divided by 16.

        Raises:
            ValueError: If ``side`` is not an integer from 2 to 32.
        """
        candidate: object = side
        if (
            not isinstance(candidate, int)
            or isinstance(candidate, bool)
            or not MIN_HASH_SIZE <= candidate <= MAX_HASH_SIZE
        ):
            logger.debug("image hash size is out of range")
            raise errors.InputError("side must be an integer between 2 and 32")
        pixels = self.decode("L", (side, side))[..., 0]
        quantized = numpy.asarray(pixels, dtype=numpy.uint8) // 16
        return "".join(f"{int(value):x}" for value in quantized.flat)

    def decode(
        self,
        mode: str | None = None,
        size: tuple[int, int] | None = None,
    ) -> numpy.ndarray:
        """Decodes pixels into a deterministic ``uint8`` NumPy array.

        Args:
            mode: Optional Pillow mode, limited to ``L``, ``RGB`` or ``RGBA``.
            size: Optional ``(width, height)`` resize target.

        Returns:
            Array shaped ``(height, width, channels)``.

        Raises:
            ValueError: If the mode is unsupported or ``size`` is not
                two positive integers.
            ViolationError: If the stored bytes cannot be decoded.
        """
        library = image.pillow.require("image decoding")
        selected = mode or self.mode
        if selected not in SUPPORTED_FEATURE_MODES:
            logger.debug("image mode %r is not supported", selected)
            raise errors.InputError(
                f"mode must be one of {SUPPORTED_FEATURE_MODES}, got "
                f"{selected!r}"
            )
        if size is not None:
            self.configure(size, selected)
        try:
            with library.open(io.BytesIO(self.encoded)) as opened:
                converted = opened.convert(selected)
                if size is not None:
                    resampling = library.Resampling.BILINEAR
                    converted = converted.resize(size, resampling)
                pixels = numpy.asarray(converted, dtype=numpy.uint8)
        except Exception as error:
            logger.debug("could not decode a validated image", exc_info=True)
            raise ViolationError(
                f"could not decode validated image: {error}",
                code="decode_failure",
                source=self.source,
                details={"exception": type(error).__name__},
            ) from error
        if pixels.ndim == MATRIX_DIMENSIONS:
            pixels = pixels[..., numpy.newaxis]
        return numpy.ascontiguousarray(pixels)
