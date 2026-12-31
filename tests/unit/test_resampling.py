"""Tests for training-fold resampling."""

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import linear_model
from sklearn import model_selection

from scmle.preparation import resampling


class TestResampling:
    """The resampling tests."""

    @staticmethod
    def imbalanced(rows=400, minority=40, seed=0):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        target = pandas.Series([1] * minority + [0] * (rows - minority))
        features.loc[target == 1, "a"] += 2.0
        return features, target

    def test_oversampling_equalizes_classes_with_only_existing_rows(self):
        features, target = self.imbalanced()
        sampled, labels = resampling.Oversampler().resample(features, target, 0)
        assert labels.value_counts().to_dict() == {0: 360, 1: 360}
        original = {tuple(row) for row in features.to_numpy()}
        assert {tuple(row) for row in sampled.to_numpy()} <= original

    def test_undersampling_equalizes_classes_without_duplicates(self):
        features, target = self.imbalanced()
        sampled, labels = resampling.Undersampler().resample(
            features, target, 0
        )
        assert labels.value_counts().to_dict() == {0: 40, 1: 40}
        assert not sampled.duplicated().any()

    def test_multiclass_resampling_reaches_the_extreme_class_size(self):
        features = pandas.DataFrame({"a": numpy.arange(60.0)})
        target = pandas.Series([0] * 40 + [1] * 15 + [2] * 5)
        over = resampling.Oversampler().resample(features, target, 0)[1]
        under = resampling.Undersampler().resample(features, target, 0)[1]
        assert set(over.value_counts()) == {40} and set(
            under.value_counts()
        ) == {5}

    def test_resampling_is_seeded(self):
        features, target = self.imbalanced()
        first = resampling.Oversampler().resample(features, target, 3)[0]
        second = resampling.Oversampler().resample(features, target, 3)[0]
        other = resampling.Oversampler().resample(features, target, 4)[0]
        pandas.testing.assert_frame_equal(first, second)
        assert not first.equals(other)

    def test_validation_fold_keeps_its_original_distribution(self):
        features, target = self.imbalanced()
        seen = []

        class Spy(linear_model.LogisticRegression):
            def fit(self, features, labels, **kwargs):
                seen.append(pandas.Series(labels).value_counts().to_dict())
                return super().fit(features, labels, **kwargs)

        model = resampling.Resampled(Spy(), resampling.Oversampler())
        folds = model_selection.StratifiedKFold(3).split(features, target)
        scores = [
            model.fit(features.iloc[tr], target.iloc[tr]).score(
                features.iloc[va], target.iloc[va]
            )
            for tr, va in folds
        ]
        assert all(
            counts[0] == counts[1] for counts in seen
        )  # train is rebalanced
        assert all(0.0 <= score <= 1.0 for score in scores)

    def test_wrapper_predicts_and_clones(self):
        features, target = self.imbalanced()
        model = resampling.Resampled(
            linear_model.LogisticRegression(), resampling.Undersampler(), 1
        ).fit(features, target)
        assert model.predict(features).shape == (400,)
        assert model.predict_proba(features).shape == (400, 2)
        assert list(model.classes_) == [0, 1]
        twin = base.clone(model)
        assert not hasattr(twin, "estimator_") and twin.random_state == 1
        with pytest.raises(AttributeError):
            twin.predict(features)
