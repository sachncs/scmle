"""Training-fold resampling for class imbalance.

`Resampled` resamples *inside* `fit`, so under cross-validation
only the training fold is ever rebalanced and validation folds keep the
original distribution; this is the only leakage-safe place to resample.
"""

import abc
import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base

logger = logging.getLogger(__name__)


class Resampler(abc.ABC):
    """Strategy that rebalances a labelled training set.

    Attributes:
        name: Short identifier.
    """

    name: ClassVar[str]

    @abc.abstractmethod
    def resample(
        self, features: pandas.DataFrame, target: pandas.Series, seed: int
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Rebalances the training data for one fit operation.

        Args:
            features: Training features.
            target: Training labels.
            seed: Random seed.

        Returns:
            Resampled features and labels with a fresh index.
        """
        ...


class Indexed(Resampler):
    """Resampler whose output is selected from existing row positions."""

    @abc.abstractmethod
    def indices(
        self, target: pandas.Series, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Chooses row positions for a resampled training set.

        Args:
            target: Training labels.
            rng: Source of randomness.

        Returns:
            Positions, with repeats for oversampling, into training rows.
        """

    def resample(
        self, features: pandas.DataFrame, target: pandas.Series, seed: int
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Selects rows from the input according to ``indices``.

        Args:
            features: Training features.
            target: Training labels.
            seed: Seed of the random generator passed to ``indices``.

        Returns:
            The selected features and labels, with a fresh index.
        """
        chosen = self.indices(target, numpy.random.default_rng(seed))
        return (
            features.iloc[chosen].reset_index(drop=True),
            target.iloc[chosen].reset_index(drop=True),
        )


class Oversampler(Indexed):
    """Duplicates minority-class rows until every class matches the largest."""

    name = "random_oversample"

    def indices(
        self, target: pandas.Series, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Samples minority rows with replacement up to the majority count.

        Args:
            target: Training labels.
            rng: Source of randomness.

        Returns:
            Every original position plus the extra sampled positions, in
            random order.
        """
        positions = numpy.arange(len(target))
        counts = target.value_counts()
        goal = int(counts.max())
        chosen = [positions]
        for label, count in counts.items():
            members = positions[(target == label).to_numpy()]
            if count < goal:
                chosen.append(
                    rng.choice(members, goal - int(count), replace=True)
                )
        return rng.permutation(numpy.concatenate(chosen))


class Undersampler(Indexed):
    """Drops majority-class rows until every class matches the smallest."""

    name = "random_undersample"

    def indices(
        self, target: pandas.Series, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Samples each class without replacement down to the smallest.

        Args:
            target: Training labels.
            rng: Source of randomness.

        Returns:
            The sampled positions, in random order; every class contributes
            as many positions as the smallest class has rows.
        """
        positions = numpy.arange(len(target))
        goal = int(target.value_counts().min())
        chosen = [
            rng.choice(
                positions[(target == label).to_numpy()], goal, replace=False
            )
            for label in target.unique()
        ]
        return rng.permutation(numpy.concatenate(chosen))


class Jittered(Oversampler):
    """Experimental: oversamples with Gaussian-jittered copies of minority rows.

    Synthetic rows copy a real minority row and add noise (a fraction of the
    column's standard deviation) to its numeric columns; categorical values
    are copied unchanged. Treat it as an experiment: it is only adopted when
    it beats the un-augmented baseline on the original validation folds.

    Attributes:
        scale: Noise standard deviation as a fraction of each column's std.
    """

    name = "jitter_oversample"

    def __init__(self, scale: float = 0.05) -> None:
        """Initializes the sampler.

        Args:
            scale: Noise level relative to each numeric column's std.
        """
        self.scale = scale

    def resample(
        self, features: pandas.DataFrame, target: pandas.Series, seed: int
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Oversample, then jitter every repeated (synthetic) copy.

        Args:
            features: Training features.
            target: Training labels.
            seed: Seed for the row choice and the noise.

        Returns:
            The oversampled features, with noise added to the numeric
            (non-boolean) columns of repeated rows, and the matching labels,
            both with a fresh index.
        """
        rng = numpy.random.default_rng(seed)
        chosen = self.indices(target, rng)
        sampled = features.iloc[chosen].reset_index(drop=True)
        repeated = pandas.Series(chosen).duplicated().to_numpy()
        numeric = [
            column
            for column in features.columns
            if pandas.api.types.is_numeric_dtype(features[column])
            and not pandas.api.types.is_bool_dtype(features[column])
        ]
        for column in numeric:
            spread = float(pandas.to_numeric(features[column]).std() or 0.0)
            noise = rng.normal(0.0, self.scale * spread, repeated.sum())
            values = (
                sampled[column].to_numpy(dtype=float, na_value=numpy.nan).copy()
            )
            values[repeated] = values[repeated] + noise
            sampled[column] = values
        return sampled, target.iloc[chosen].reset_index(drop=True)


class Preprocessed(
    base.ClassifierMixin,  # type: ignore[misc]  # scikit-learn is untyped
    base.BaseEstimator,  # type: ignore[misc]  # scikit-learn is untyped
):
    """Resamples in *feature space*, after preprocessing, inside `fit`.

    Interpolating samplers such as SMOTE need numeric matrices, so the
    preprocessor is fitted on the training fold, the encoded training rows
    are resampled, and the model is fitted on the result. Prediction applies
    the fitted preprocessor only; validation rows are never resampled.

    Attributes:
        preprocessor: Unfitted column transformer.
        sampler: Unfitted imbalanced-learn style sampler (`fit_resample`).
        estimator: Unfitted classifier.
        preprocessor_: Fitted preprocessor.
        estimator_: Fitted classifier.
        classes_: Class labels.
    """

    def __init__(
        self,
        preprocessor: base.BaseEstimator,
        sampler: Any,
        estimator: base.BaseEstimator,
    ) -> None:
        """Initializes the wrapper.

        Args:
            preprocessor: Preprocessing transformer.
            sampler: Sampler with `fit_resample(features, target)`.
            estimator: Classifier trained on the resampled matrix.
        """
        self.preprocessor = preprocessor
        self.sampler = sampler
        self.estimator = estimator

    def fit(self, features: Any, target: Any) -> Self:
        """Fits the preprocessor, resamples the encoded rows and fits the model.

        Args:
            features: Training features.
            target: Training labels.

        Returns:
            The fitted wrapper.
        """
        self.preprocessor_ = cast("Any", base.clone(self.preprocessor)).fit(
            features, target
        )
        encoded = self.preprocessor_.transform(features)
        resampled, labels = cast("Any", base.clone(self.sampler)).fit_resample(
            encoded, numpy.asarray(target)
        )
        logger.debug(
            "resampled %d encoded rows to %d", encoded.shape[0], len(labels)
        )
        self.estimator_ = cast("Any", base.clone(self.estimator)).fit(
            resampled, labels
        )
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts from the preprocessed rows (no resampling).

        Args:
            features: Rows to predict.

        Returns:
            The predicted labels.
        """
        predictions: numpy.ndarray = self.estimator_.predict(
            self.preprocessor_.transform(features)
        )
        return predictions

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Predicts class probabilities (no resampling).

        Args:
            features: Rows to predict.

        Returns:
            Class probabilities, one row per input row, columns in the
            order of `classes_`.
        """
        probabilities: numpy.ndarray = self.estimator_.predict_proba(
            self.preprocessor_.transform(features)
        )
        return probabilities


class Resampled(base.ClassifierMixin, base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Fits a classifier on a resampled copy of its training data.

    Attributes:
        estimator: Unfitted classifier (typically a full pipeline).
        resampler: Resampling strategy.
        random_state: Seed for the resampling.
        estimator_: Fitted clone of `estimator`.
        classes_: Class labels of the fitted classifier.
    """

    def __init__(
        self,
        estimator: base.BaseEstimator,
        resampler: Resampler,
        random_state: int = 0,
    ) -> None:
        """Initializes the wrapper.

        Args:
            estimator: Classifier to fit on resampled data.
            resampler: How to rebalance the training data.
            random_state: Seed for the resampling.
        """
        self.estimator = estimator
        self.resampler = resampler
        self.random_state = random_state

    def fit(self, features: Any, target: Any) -> Self:
        """Rebalances the training data and fits the wrapped classifier.

        Args:
            features: Training features.
            target: Training labels.

        Returns:
            The fitted wrapper.
        """
        labels = pandas.Series(numpy.asarray(target))
        frame = pandas.DataFrame(features).reset_index(drop=True)
        resampled, outcome = self.resampler.resample(
            frame, labels, self.random_state
        )
        logger.debug(
            "resampled %d training rows to %d", len(frame), len(resampled)
        )
        self.estimator_ = cast("Any", base.clone(self.estimator)).fit(
            resampled, outcome
        )
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts with the fitted classifier (no resampling).

        Args:
            features: Rows to predict.

        Returns:
            The predicted labels.
        """
        predictions: numpy.ndarray = self.estimator_.predict(features)
        return predictions

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Predicts class probabilities (no resampling).

        Args:
            features: Rows to predict.

        Returns:
            Class probabilities, one row per input row, columns in the
            order of `classes_`.
        """
        probabilities: numpy.ndarray = self.estimator_.predict_proba(features)
        return probabilities


class Density(base.RegressorMixin, base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Fits a regression pipeline with weights that favour rare target values.

    Rows whose target falls in a sparsely populated region of the target's
    range get proportionally larger weights (inverse bin frequency over
    equal-width bins, capped at `max_weight` times the lightest row), so a
    long tail is not ignored. This is the regression counterpart of class
    weighting; classification resampling does not apply to a continuous
    target. The weights are computed from the training fold only.

    Attributes:
        estimator: Unfitted pipeline whose final step is named `model`.
        bins: Number of equal-width target bins.
        max_weight: Largest weight relative to the smallest.
        estimator_: Fitted clone.
    """

    def __init__(
        self,
        estimator: base.BaseEstimator,
        bins: int = 10,
        max_weight: float = 10.0,
    ) -> None:
        """Initializes the wrapper.

        Args:
            estimator: Pipeline to fit with sample weights.
            bins: Number of equal-width target bins.
            max_weight: Largest weight relative to the smallest.
        """
        self.estimator = estimator
        self.bins = bins
        self.max_weight = max_weight

    def weights(self, target: numpy.ndarray) -> numpy.ndarray:
        """Computes inverse-density weights.

        Args:
            target: Continuous target values.

        Returns:
            One weight per value, inversely proportional to the number of
            targets in its equal-width bin, capped at `max_weight` times the
            smallest weight, and scaled to a mean of 1.
        """
        edges = numpy.histogram_bin_edges(target, bins=self.bins)
        index = numpy.clip(
            numpy.digitize(target, edges[1:-1]), 0, len(edges) - 2
        )
        counts = numpy.bincount(index, minlength=len(edges) - 1).astype(float)
        raw = 1.0 / counts[index]
        raw = numpy.minimum(raw, raw.min() * self.max_weight)
        weights: numpy.ndarray = raw * len(raw) / raw.sum()
        return weights

    def fit(self, features: Any, target: Any) -> Self:
        """Fits the pipeline with density weights on the model step.

        Args:
            features: Training features.
            target: Continuous training target.

        Returns:
            The fitted wrapper.
        """
        values = numpy.asarray(target, dtype=float)
        self.estimator_ = cast("Any", base.clone(self.estimator)).fit(
            features, values, model__sample_weight=self.weights(values)
        )
        return self

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts with the fitted pipeline.

        Args:
            features: Rows to predict.

        Returns:
            The predicted target values.
        """
        predictions: numpy.ndarray = self.estimator_.predict(features)
        return predictions
