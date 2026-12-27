"""The image classifier and its explanations."""

import logging

import numpy

from scmle.contracts import errors
from scmle.data.modalities import image
from scmle.models.images.archive import Archive
from scmle.models.images.records import BINARY_CLASS_COUNT
from scmle.models.images.records import Explanation
from scmle.models.images.records import PATCH_DIMENSION_COUNT

logger = logging.getLogger(__name__)


class Classifier(Archive):
    """Pixel-baseline classifier with evidence and safe package boundaries.

    Attributes:
        config: Feature and estimator configuration.
        estimator: Fitted logistic regression, or None before fitting.
        names: Names of the flattened pixel features, empty before fitting.
        report: Curation report of the training images, or None before
            fitting.
    """

    __module__ = "scmle.models.images"

    def overview(self, count: int = 10) -> Explanation:
        """Ranks pixels by their mean absolute linear coefficient.

        Args:
            count: Number of pixel features to keep.

        Returns:
            Global explanation whose terms are (feature name, mean absolute
            coefficient) pairs, largest first.

        Raises:
            ValueError: If `count` is below 1.
            RuntimeError: If the classifier has not been fitted.
        """
        if count < 1:
            logger.debug("refused a term count of %d", count)
            raise errors.InputError("count must be positive")
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        strengths = numpy.mean(numpy.abs(estimator.coef_), axis=0)
        selected = sorted(
            zip(self.names, strengths, strict=True),
            key=lambda item: (-float(item[1]), item[0]),
        )[:count]
        return Explanation(
            digest=self.digest,
            input_hash=None,
            method="linear_global_pixel_weight",
            terms=tuple((name, float(value)) for name, value in selected),
            limitations=(
                "Pixel weights are associational, not causal.",
                (
                    "Resize, color mode, and corpus composition constrain the "
                    "explanation."
                ),
            ),
        )

    def spotlight(
        self,
        sample: image.Sample,
        count: int = 10,
    ) -> Explanation:
        """Computes signed pixel contributions for one image.

        Args:
            sample: Image to explain.
            count: Number of pixel features to keep.

        Returns:
            Local explanation whose terms are (feature name, coefficient
            times pixel value) pairs for the predicted class, largest
            absolute value first; positive favors the predicted class.

        Raises:
            ValueError: If `count` is below 1.
            RuntimeError: If the classifier has not been fitted.
        """
        if count < 1:
            logger.debug("refused a term count of %d", count)
            raise errors.InputError("count must be positive")
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        matrix = self.transform(image.Dataset(samples=(sample,)))
        predicted = estimator.predict(matrix)[0]
        position = int(numpy.flatnonzero(estimator.classes_ == predicted)[0])
        coefficients = self.orient(position)
        contributions = sorted(
            zip(
                self.names,
                matrix[0] * coefficients,
                strict=True,
            ),
            key=lambda item: (-abs(float(item[1])), item[0]),
        )[:count]
        return Explanation(
            digest=self.digest,
            input_hash=sample.content_hash,
            method="linear_local_pixel_contribution",
            terms=tuple((name, float(value)) for name, value in contributions),
            limitations=(
                "Contributions explain this fitted linear approximation only.",
                "Positive contribution favors the predicted class.",
            ),
        )

    def occlude(
        self,
        sample: image.Sample,
        count: int = 10,
        patch: tuple[int, int] = (4, 4),
    ) -> Explanation:
        """Measures predicted-class score changes under regional occlusion.

        Occlusion is performed after the declared resize and color transform.
        A patch is replaced by the zero-valued feature baseline, which is black
        for the supported image representations. A positive term means that
        the unoccluded patch supports the predicted class relative to that
        baseline.

        Args:
            sample: Image to explain.
            count: Maximum number of regions to retain.
            patch: Region width and height in transformed pixels.

        Returns:
            Deterministic local regional perturbation evidence.

        Raises:
            ValueError: If the requested output or patch dimensions are
                invalid.
        """
        if count < 1:
            logger.debug("refused a term count of %d", count)
            raise errors.InputError("count must be positive")
        if len(patch) != PATCH_DIMENSION_COUNT or any(
            size < 1 for size in patch
        ):
            logger.debug("refused a patch of %s", patch)
            raise errors.InputError("patch must contain positive dimensions")
        self.preflight()
        features = self.transform(image.Dataset(samples=(sample,)))
        baseline = self.confidence(features)
        width, height = self.config.size
        channels = self.config.channels
        across, down = patch
        terms: list[tuple[str, float]] = []
        for row in range(0, height, down):
            for column in range(0, width, across):
                bottom = min(row + down, height)
                right = min(column + across, width)
                indexes = [
                    (y * width + x) * channels + channel
                    for y in range(row, bottom)
                    for x in range(column, right)
                    for channel in range(channels)
                ]
                occluded = features.copy()
                occluded[0, indexes] = 0.0
                delta = baseline - self.confidence(occluded)
                terms.append(
                    (f"region[{row}:{bottom},{column}:{right}]", float(delta))
                )
        selected = sorted(
            terms,
            key=lambda item: (-abs(item[1]), item[0]),
        )[:count]
        return Explanation(
            digest=self.digest,
            input_hash=sample.content_hash,
            method="occlusion_pixel_region",
            terms=tuple(selected),
            limitations=(
                "Occlusion replaces transformed pixels with a black baseline.",
                "Regions are not raw-image saliency or object localization.",
                "The score change is associational, not causal.",
            ),
        )

    def orient(self, position: int) -> numpy.ndarray:
        """Returns the coefficients that favor the class at `position`.

        A binary logistic regression stores one coefficient row, for the
        second class; the first class's row is its negation.

        Args:
            position: Position in `classes_` of the class.

        Returns:
            The coefficient row whose positive values favor that class.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        if len(estimator.classes_) == BINARY_CLASS_COUNT:
            return -estimator.coef_[0] if position == 0 else estimator.coef_[0]
        return estimator.coef_[position]

    def confidence(self, features: numpy.ndarray) -> float:
        """Computes the decision score of the predicted class.

        Args:
            features: Feature matrix whose first row is scored.

        Returns:
            The decision-function value for the class predicted for the
            first row; larger means more support for that class.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        predicted = estimator.predict(features)[0]
        position = int(numpy.flatnonzero(estimator.classes_ == predicted)[0])
        decision = numpy.asarray(estimator.decision_function(features))
        if decision.ndim == 1:
            score = float(decision[0])
            return score if position == 1 else -score
        return float(decision[0, position])
