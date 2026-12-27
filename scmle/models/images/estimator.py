"""The fitted pixel and logistic regression estimator."""

import hashlib
import json
import logging
from typing import Any
from typing import cast
from typing import Self

import numpy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import log_loss

from scmle.contracts import errors
from scmle.data.modalities import curation
from scmle.data.modalities import image
from scmle.models.images.records import Config
from scmle.models.images.records import Evaluation
from scmle.models.images.records import MIN_CLASS_COUNT

logger = logging.getLogger(__name__)


class Estimator:
    """Resized pixels and a logistic regression, fitted and evaluated.

    Attributes:
        config: Feature and estimator configuration.
        estimator: Fitted logistic regression, or None before fitting.
        names: Names of the flattened pixel features, empty before
            fitting.
        report: Curation report of the training images, or None
            before fitting.
    """

    def __init__(self, config: Config | None = None) -> None:
        """Initializes an unfitted classifier.

        Args:
            config: Configuration to use; defaults to `Config()`.
        """
        self.config = config or Config()
        self.estimator: LogisticRegression | None = None
        self.names: tuple[str, ...] = ()
        self.report: curation.Curation | None = None

    @property
    def fitted(self) -> bool:
        """Whether the classifier has been fitted."""
        return self.estimator is not None

    @property
    def classes(self) -> tuple[Any, ...]:
        """The fitted class labels in estimator order.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        return tuple(estimator.classes_.tolist())

    @property
    def digest(self) -> str:
        """The SHA-256 digest of the configuration, classes and coefficients.

        The configuration is hashed in its stored layout.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        state = {
            "config": self.config.encode(),
            "feature_names": self.names,
            "classes": estimator.classes_.tolist(),
            "coef": estimator.coef_.tolist(),
            "intercept": cast("numpy.ndarray", estimator.intercept_).tolist(),
        }
        encoded = json.dumps(
            state, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def fit(self, dataset: image.Dataset) -> Self:
        """Fits the baseline on labelled, deduplicated images.

        Args:
            dataset: Curated training images with at least two labels.

        Returns:
            The fitted classifier.

        Raises:
            ValueError: If labels are missing, duplicate content is present,
                curation is blocking, or fewer than two classes are available.
        """
        report = dataset.curate()
        if report.blockers:
            blockers = tuple(finding.identifier for finding in report.blockers)
            detail = (
                "duplicate content has conflicting labels"
                if "risk.image-conflicting-duplicate-labels" in blockers
                else "curation policy requires review"
            )
            logger.debug(
                "refused to fit: %d blocking curation findings", len(blockers)
            )
            raise errors.InputError(
                "image curation has unresolved blocking findings ("
                + detail
                + "): "
                + ", ".join(blockers)
            )
        if report.profile["duplicates"]:
            logger.debug("refused to fit: duplicate training images")
            raise errors.InputError(
                "training images contain duplicate content; deduplicate "
                "before fitting"
            )
        labels = tuple(sample.label for sample in dataset.samples)
        if any(label is None for label in labels):
            logger.debug("refused to fit: a training image has no label")
            raise errors.InputError("every training image must have a label")
        if len(set(labels)) < MIN_CLASS_COUNT:
            logger.debug("refused to fit: fewer than two classes")
            raise errors.InputError("training images must contain two classes")
        features = dataset.flatten(
            self.config.size,
            self.config.mode,
            self.config.normalize,
        )
        if features.shape[1] == 0:
            logger.debug("refused to fit: no usable pixels")
            raise errors.InputError("training images contain no usable pixels")
        estimator = LogisticRegression(
            C=self.config.regularization,
            max_iter=self.config.max_iter,
            random_state=self.config.random_state,
            solver="lbfgs",
        )
        estimator.fit(features, labels)
        self.estimator = estimator
        self.names = self.label()
        self.report = report
        logger.info(
            "fitted the image classifier on %d images, %d features",
            len(labels),
            features.shape[1],
        )
        return self

    def predict(self, dataset: image.Dataset) -> tuple[Any, ...]:
        """Predicts labels for validated images.

        Args:
            dataset: Images to classify.

        Returns:
            Predicted labels, one per image in order; empty if the dataset
            has no samples.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        if not dataset.samples:
            return ()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        return tuple(
            cast(
                "numpy.ndarray", estimator.predict(self.transform(dataset))
            ).tolist()
        )

    def predict_proba(
        self,
        dataset: image.Dataset,
    ) -> tuple[tuple[float, ...], ...]:
        """Predicts class probabilities for validated images.

        Args:
            dataset: Images to classify.

        Returns:
            One tuple of probabilities per image, in `classes` order; empty
            if the dataset has no samples.

        Raises:
            RuntimeError: If the classifier has not been fitted.
        """
        self.preflight()
        if not dataset.samples:
            return ()
        estimator = self.estimator
        if estimator is None:
            raise errors.OrderError("classifier is not fitted")
        probabilities = estimator.predict_proba(self.transform(dataset))
        return tuple(tuple(row) for row in probabilities)

    def evaluate(self, dataset: image.Dataset) -> Evaluation:
        """Evaluates labelled images without refitting or changing features.

        Args:
            dataset: Labelled images to score.

        Returns:
            Evidence with the sample count, accuracy, macro-averaged F-score,
            log loss and the class labels.

        Raises:
            ValueError: If the dataset is empty, any image has no label, or a
                label is not one of the classifier's classes.
            RuntimeError: If the classifier has not been fitted.
        """
        if not dataset.samples:
            logger.debug("refused to evaluate no images")
            raise errors.InputError("evaluation images must not be empty")
        labels = tuple(sample.label for sample in dataset.samples)
        if any(label is None for label in labels):
            logger.debug("refused to evaluate: an image has no label")
            raise errors.InputError("every evaluation image must have a label")
        actual = list(labels)
        predicted = self.predict(dataset)
        probabilities = self.predict_proba(dataset)
        return Evaluation(
            samples=len(dataset.samples),
            accuracy=float(accuracy_score(actual, predicted)),
            macro_f1=float(f1_score(actual, predicted, average="macro")),
            log_loss=float(
                log_loss(actual, probabilities, labels=list(self.classes))
            ),
            labels=tuple(str(value) for value in self.classes),
        )

    def transform(self, dataset: image.Dataset) -> numpy.ndarray:
        """Prepares pixels with the fitted configuration.

        Args:
            dataset: Images to convert.

        Returns:
            Array with one row of flattened pixels per image.
        """
        self.preflight()
        return dataset.flatten(
            self.config.size,
            self.config.mode,
            self.config.normalize,
        )

    def label(self) -> tuple[str, ...]:
        """Builds the names of the flattened pixel features.

        Returns:
            Names of the form "pixel[row,column,channel]", ordered by row,
            then column, then channel.
        """
        width, height = self.config.size
        names: list[str] = []
        for row in range(height):
            for column in range(width):
                names.extend(
                    f"pixel[{row},{column},{channel}]"
                    for channel in range(self.config.channels)
                )
        return tuple(names)

    def preflight(self) -> None:
        """Checks that the classifier has been fitted.

        Raises:
            RuntimeError: If it has not been fitted.
        """
        if not self.fitted:
            logger.debug("refused: the image classifier is not fitted")
            raise errors.OrderError("image classifier has not been fitted")
