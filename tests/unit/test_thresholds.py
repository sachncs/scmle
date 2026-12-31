"""Tests for threshold optimization."""

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import linear_model

from scmle.models import thresholds


class TestThresholds:
    """The thresholds tests."""

    @staticmethod
    def labelled(rows=2000, positive_rate=0.1, seed=0):
        rng = numpy.random.default_rng(seed)
        actual = rng.random(rows) < positive_rate
        probability = numpy.clip(
            numpy.where(actual, rng.beta(4, 2, rows), rng.beta(1.5, 6, rows)),
            0,
            1,
        )
        return probability, actual

    def test_f1_optimum_is_not_the_default_cutoff_on_imbalanced_data(self):
        probability, actual = self.labelled()
        best, score = thresholds.F1().argmax(probability, actual)
        default = thresholds.F1().score(actual, probability >= 0.5)
        assert best != 0.5 and score >= default

    def test_cost_objective_moves_the_threshold_with_the_costs(self):
        probability, actual = self.labelled()
        cheap_miss = thresholds.Costs(alarm=5.0, miss=1.0)
        costly_miss = thresholds.Costs(alarm=1.0, miss=10.0)
        high = cheap_miss.argmax(probability, actual)[0]
        low = costly_miss.argmax(probability, actual)[0]
        assert low < high

    def test_objectives_on_known_decisions(self):
        actual = numpy.array([True, True, False, False])
        flagged = numpy.array([True, False, True, False])
        assert thresholds.F1().score(actual, flagged) == pytest.approx(0.5)
        assert thresholds.Accuracy().score(actual, flagged) == 0.5
        assert thresholds.Balance().score(actual, flagged) == 0.5
        assert thresholds.Costs(alarm=2.0, miss=3.0).score(
            actual, flagged
        ) == pytest.approx(-1.25)
        assert thresholds.F1().score(actual, numpy.zeros(4, dtype=bool)) == 0.0

    def test_ties_prefer_thresholds_near_one_half(self):
        probability = numpy.array([0.1, 0.9])
        actual = numpy.array([False, True])
        best = thresholds.Accuracy().argmax(probability, actual)[0]
        assert 0.1 < best <= 0.9 and abs(best - 0.5) <= 0.4

    def test_threshold_classifier_applies_cutoff_and_keeps_probabilities(self):
        rng = numpy.random.default_rng(1)
        features = pandas.DataFrame({"a": rng.normal(size=300)})
        target = pandas.Series(
            numpy.where(features.a + rng.normal(size=300) > 0, "yes", "no")
        )
        model = thresholds.Classifier(
            linear_model.LogisticRegression(), 0.8
        ).fit(features, target)
        proba = model.predict_proba(features)[:, 1]
        expected = numpy.where(proba >= 0.8, "yes", "no")
        numpy.testing.assert_array_equal(model.predict(features), expected)
        assert (model.predict(features) == "yes").mean() < 0.5
        assert list(model.classes_) == ["no", "yes"]

    def test_around_fitted_does_not_refit_and_clone_resets(self):
        features = pandas.DataFrame({"a": numpy.arange(100.0)})
        target = pandas.Series([0] * 50 + [1] * 50)
        fitted = linear_model.LogisticRegression().fit(features, target)
        wrapper = thresholds.Classifier.around(fitted, 0.3)
        assert wrapper.estimator_ is fitted and wrapper.predict(
            features
        ).shape == (100,)
        twin = base.clone(wrapper)
        assert not hasattr(twin, "estimator_") and twin.threshold == 0.3

    def test_out_of_fold_probabilities_cover_validation_rows_only_once(self):
        rng = numpy.random.default_rng(2)
        features = pandas.DataFrame({"a": rng.normal(size=120)})
        target = pandas.Series((features.a > 0).astype(int))
        folds = [
            (list(range(60)), list(range(60, 90))),
            (list(range(90)), list(range(90, 120))),
        ]
        probability, positions = thresholds.Folds(pairs=folds).heldout(
            linear_model.LogisticRegression, features, target
        )
        assert (
            sorted(positions) == list(range(60, 120)) and len(probability) == 60
        )

    def test_rewrap_keeps_the_thresholds_around_a_refit_core(self):
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"x": rng.normal(size=80), "g": rng.choice(["a", "b"], 80)}
        )
        target = (features.x > 0).astype(int)
        rows = features[["x"]]
        first = linear_model.LogisticRegression().fit(rows[:40], target[:40])
        second = linear_model.LogisticRegression().fit(rows, target)
        cut = thresholds.Classifier.around(first, 0.3)
        grouped = thresholds.Segmenter(
            cut, "g", thresholds.Grouper.fit(features.g), {"a": 0.2}, 0.3
        )

        plain = thresholds.Wrapper.transplant(first, second)
        single = thresholds.Wrapper.transplant(cut, second)
        both = thresholds.Wrapper.transplant(grouped, second)

        assert plain is second
        assert single.threshold == 0.3 and single.estimator_ is second
        assert both.thresholds == {"a": 0.2} and both.fallback == 0.3
        assert both.assigner is grouped.assigner
        assert both.estimator.estimator_ is second
        assert first.coef_.tolist() != second.coef_.tolist()
