"""Immutable image samples, bounded profiling, and baseline features.

Pillow is intentionally optional. Importing this module remains safe without
it, while every operation that needs image decoding raises
``DependencyError`` with an actionable, structured error envelope.

The Pillow guard (`Pillow` and its one instance `pillow`) lives in this
package module rather than a submodule, so that replacing `pillow.module`
here governs every decoding path.
"""

import logging
from typing import Any

from scmle.data.modalities.image.dataset import Dataset
from scmle.data.modalities.image.evidence import Profile
from scmle.data.modalities.image.evidence import Split
from scmle.data.modalities.image.failures import DependencyError
from scmle.data.modalities.image.failures import ImageError
from scmle.data.modalities.image.failures import ViolationError
from scmle.data.modalities.image.pixels import IMAGE_SIZE_DIMENSIONS
from scmle.data.modalities.image.pixels import MATRIX_DIMENSIONS
from scmle.data.modalities.image.pixels import MAX_HASH_SIZE
from scmle.data.modalities.image.pixels import MIN_HASH_SIZE
from scmle.data.modalities.image.pixels import Pixels
from scmle.data.modalities.image.pixels import SUPPORTED_FEATURE_MODES
from scmle.data.modalities.image.sample import Augmentation
from scmle.data.modalities.image.sample import DEFAULT_MAX_BYTES
from scmle.data.modalities.image.sample import DEFAULT_MAX_PIXELS
from scmle.data.modalities.image.sample import DEFAULT_PROFILE_SIZE
from scmle.data.modalities.image.sample import Sample
from scmle.data.modalities.image.sample import SENSITIVE_METADATA_TAGS
from scmle.data.modalities.image.sample import SHA256_HEX_LENGTH

logger = logging.getLogger(__name__)


class Pillow:
    """The optional Pillow image module, looked for once at import.

    Attributes:
        module: The imported Pillow image module, or None when Pillow is
            not installed.
    """

    __slots__ = ("module",)

    def __init__(self) -> None:
        """Imports the optional Pillow image module, if it is installed."""
        self.module: Any = None
        try:
            from PIL import Image  # pyright: ignore[reportMissingImports]  # noqa: PLC0415 -- optional extra, imported once and guarded; not installed in the type-check environment
        except ImportError:
            # handled: optional Pillow absent; `available` reports it
            logger.debug("Pillow is not installed; image decoding is off")
        else:
            self.module = Image

    @property
    def available(self) -> bool:
        """Whether Pillow is installed."""
        return self.module is not None

    def require(self, operation: str = "image data") -> Any:
        """Returns the optional Pillow module or raises a structured error.

        Args:
            operation: Operation that requires image decoding.

        Returns:
            The imported Pillow image module.

        Raises:
            DependencyError: If Pillow is not installed.
        """
        if self.module is None:
            logger.debug("Pillow is required for %s", operation)
            raise DependencyError(operation)
        return self.module


pillow = Pillow()
"""The one Pillow guard every decoding path asks."""


__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_PROFILE_SIZE",
    "IMAGE_SIZE_DIMENSIONS",
    "MATRIX_DIMENSIONS",
    "MAX_HASH_SIZE",
    "MIN_HASH_SIZE",
    "SENSITIVE_METADATA_TAGS",
    "SHA256_HEX_LENGTH",
    "SUPPORTED_FEATURE_MODES",
    "Augmentation",
    "Dataset",
    "DependencyError",
    "ImageError",
    "Pillow",
    "Pixels",
    "Profile",
    "Sample",
    "Split",
    "ViolationError",
    "pillow",
]
