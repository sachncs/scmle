"""The configuration and the evidence records of the image model."""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.modalities import image

logger = logging.getLogger(__name__)

PATCH_DIMENSION_COUNT = 2


MIN_CLASS_COUNT = 2


BINARY_CLASS_COUNT = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Bounded configuration for the deterministic pixel baseline.

    Attributes:
        size: Width and height images are resized to.
        mode: Pillow color mode of the pixels ("L", "RGB" or "RGBA").
        normalize: Whether pixel values are scaled to [0, 1].
        regularization: Inverse regularization strength of the logistic
            regression; must be positive.
        max_iter: Maximum solver iterations; must be at least 1.
        random_state: Seed for the estimator.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    __module__ = "scmle.models.images"

    size: tuple[int, int] = (16, 16)
    mode: str = "RGB"
    normalize: bool = True
    regularization: float = 1.0
    max_iter: int = 500
    random_state: int = 0

    def __post_init__(self) -> None:
        """Validates feature and estimator bounds before fitting.

        Raises:
            ValueError: If `size` or `mode` is unsupported,
                `regularization` is not positive, or `max_iter` is below 1.
        """
        image.Pixels.configure(self.size, self.mode)
        if self.regularization <= 0:
            message = "regularization must be positive"
            logger.debug("refused the configuration: %s", message)
            raise errors.InputError(message)
        if self.max_iter < 1:
            message = "max_iter must be positive"
            logger.debug("refused the configuration: %s", message)
            raise errors.InputError(message)

    @property
    def channels(self) -> int:
        """The number of values per pixel in the configured color mode."""
        return 1 if self.mode == "L" else len(self.mode)

    def encode(self) -> dict[str, Any]:
        """Converts the configuration to JSON-compatible values.

        Returns:
            Mapping of field name to value, with the size as a list.
        """
        return {
            "size": list(self.size),
            "mode": self.mode,
            "normalize": self.normalize,
            "regularization": self.regularization,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Evaluation:
    """Evaluation evidence for a held-out image dataset.

    Attributes:
        samples: Number of images evaluated.
        accuracy: Share of images classified correctly.
        macro_f1: Unweighted mean of the per-class harmonic mean of
            precision and recall.
        log_loss: Mean negative log probability of the true class.
        labels: Class labels, as text, in the classifier's class order.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    samples: int
    accuracy: float
    macro_f1: float
    log_loss: float
    labels: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Converts the evaluation to JSON-compatible values.

        Returns:
            Mapping of field name to value.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explanation:
    """Global or local signed pixel-contribution evidence.

    Attributes:
        digest: Digest of the model state that was explained.
        input_hash: Content hash of the explained image, or None for a
            global explanation.
        method: Name of the explanation method.
        terms: Pairs of feature or region name and its score, strongest
            first.
        limitations: Plain statements of what the explanation does not show.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    digest: str
    input_hash: str | None
    method: str
    terms: tuple[tuple[str, float], ...]
    limitations: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Converts the explanation to JSON-compatible values.

        Returns:
            Mapping of field name to value, with `terms` as lists of name
            and score.
        """
        return {
            "digests": {"model": self.digest, "payload": self.input_hash},
            "method": self.method,
            "terms": [list(term) for term in self.terms],
            "limitations": list(self.limitations),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Package:
    """Identity of an atomically written trusted-model package.

    Attributes:
        path: Directory of the package.
        digest: SHA-256 digest of the model payload file.
        schema_version: Version of the package layout.
    """

    path: str
    digest: str
    schema_version: int = 1

    def encode(self) -> dict[str, Any]:
        """Converts the package identity to JSON-compatible values.

        Returns:
            Mapping of field name to value.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Drift:
    """Profile drift evidence comparing reference and observed images.

    Attributes:
        reference_hash: Dataset hash of the reference images.
        observed_hash: Dataset hash of the observed images.
        pixels: Mean absolute difference of the per-channel
            mean pixel values, divided by 255.
        duplicates: Share of observed images that are duplicates.
        threshold: Level above which a signal counts as shifted.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "digests": {
                "reference_hash": "reference",
                "observed_hash": "observed",
            }
        }
    )

    reference_hash: str
    observed_hash: str
    pixels: float
    duplicates: float
    threshold: float

    @property
    def shifted(self) -> bool:
        """Whether the pixel distance or duplicate rate passes the threshold."""
        return self.pixels > self.threshold or self.duplicates > self.threshold

    def encode(self) -> dict[str, Any]:
        """Converts the drift report to JSON-compatible values.

        Returns:
            Mapping of field name to value, plus a `shifted` flag.
        """
        return self.spelling.write(
            {**dataclasses.asdict(self), "shifted": self.shifted}
        )
