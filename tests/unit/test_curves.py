"""Learning curves and boosting holdouts on many-class, uneven tables."""

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import metrics

from scmle.contracts import errors
import scmle.contracts.metrics
from scmle.evaluation import learning_curve
from scmle.models.boosting import stopping

# Scorers the multiclass metrics resolve to; each reads class columns.
PROBABILITY_SCORERS = ("neg_log_loss",)
LABEL_SCORERS = ("accuracy", "f1_macro", "balanced_accuracy")


class TestCurves:
    """The curves tests."""

    @staticmethod
    def uneven(classes=40, largest=200, decay=0.85, seed=0):
        """A shuffled table whose class sizes fall geometrically to one row."""
        rng = numpy.random.default_rng(seed)
        sizes = [max(1, int(largest * decay**rank)) for rank in range(classes)]
        labels = numpy.repeat(numpy.arange(classes), sizes)
        rng.shuffle(labels)
        features = pandas.DataFrame(
            rng.normal(size=(len(labels), 5)) + labels[:, None] * 0.1,
            columns=list("abcde"),
        )
        return features, pandas.Series(labels)

    @staticmethod
    def chart(scorer, estimator=None, features=None, target=None):
        if features is None:
            features, target = TestCurves.uneven()
        cut = int(len(target) * 0.8)
        return learning_curve.Curve.compute(
            estimator or linear_model.LogisticRegression(max_iter=300),
            features,
            target,
            range(cut),
            range(cut, len(target)),
            metrics.get_scorer(scorer),
            scorer != "neg_log_loss",
        )

    @pytest.mark.parametrize("scorer", PROBABILITY_SCORERS + LABEL_SCORERS)
    def test_many_uneven_classes_give_a_curve_not_a_shape_error(self, scorer):
        curve = self.chart(scorer)

        assert curve is not None
        assert len(curve.scores) == len(learning_curve.FRACTIONS)
        assert all(numpy.isfinite(curve.scores))

    def test_an_undefined_one_vs_rest_auc_gives_no_curve_not_an_error(self):
        # The held rows lack some classes, whose one-vs-rest AUC is undefined
        # over the full class set; every point is skipped rather than crashing
        # or reporting NaN.
        assert self.chart("roc_auc_ovr") is None

    def test_one_vs_rest_auc_charts_when_the_held_rows_hold_every_class(self):
        features, target = self.uneven(classes=25, largest=200, decay=0.9)
        cut = int(len(target) * 0.8)
        assert set(target.iloc[cut:]) == set(target)

        curve = self.chart("roc_auc_ovr", features=features, target=target)

        assert curve is not None
        assert all(numpy.isfinite(curve.scores))

    def test_log_loss_is_scored_against_the_full_class_set(self):
        features, target = self.uneven()
        cut = int(len(target) * 0.8)
        seen = target.iloc[: int(cut * learning_curve.FRACTIONS[0])]
        held = target.iloc[cut:]
        assert set(held) - set(seen)  # the first slice misses held-out classes
        assert set(target) - set(held)  # and the held rows miss some classes

        curve = self.chart("neg_log_loss")

        model = linear_model.LogisticRegression(max_iter=300).fit(
            features.iloc[:cut], target.iloc[:cut]
        )
        padded = learning_curve.Padded(model, numpy.unique(target))
        expected = metrics.log_loss(
            held,
            padded.predict_proba(features.iloc[cut:]),
            labels=numpy.unique(target),
        )
        assert curve.scores[-1] == pytest.approx(expected)

    def test_padding_places_each_column_under_its_own_class(self):
        features, target = self.uneven(classes=6, largest=40)
        kept = target.isin([1, 3, 4])
        model = linear_model.LogisticRegression(max_iter=300).fit(
            features[kept], target[kept]
        )
        padded = learning_curve.Padded(model, numpy.arange(6))

        probabilities = padded.predict_proba(features)

        assert probabilities.shape == (len(target), 6)
        assert numpy.allclose(probabilities[:, [0, 2, 5]], 0.0)
        assert numpy.allclose(
            probabilities[:, [1, 3, 4]], model.predict_proba(features)
        )
        assert list(padded.classes_) == list(range(6))
        assert numpy.array_equal(
            padded.predict(features), model.predict(features)
        )

    def test_a_class_outside_the_full_set_is_an_input_error(self):
        features, target = self.uneven(classes=4, largest=40)
        model = linear_model.LogisticRegression(max_iter=300).fit(
            features, target
        )

        with pytest.raises(errors.InputError):
            learning_curve.Padded(model, numpy.arange(3)).predict_proba(
                features
            )

    @staticmethod
    def classes_lost(target, fraction=stopping.DEFAULT_FRACTION, seed=0):
        holdout = stopping.Classifier(
            linear_model.LogisticRegression(),
            fraction=fraction,
            random_state=seed,
        )
        train, held = holdout.carve(numpy.asarray(target))
        assert len(numpy.intersect1d(train, held)) == 0
        assert len(train) + len(held) == len(target)
        return set(numpy.unique(target)) - set(numpy.asarray(target)[train])

    @pytest.mark.parametrize("seed", range(5))
    def test_the_holdout_keeps_every_class_of_a_many_class_table(self, seed):
        target = numpy.repeat(numpy.arange(40), 2)  # 80 rows, 40 classes

        assert self.classes_lost(target, seed=seed) == set()

    @pytest.mark.parametrize("fraction", [0.15, 0.3, 0.5, 0.6, 0.9])
    def test_the_holdout_keeps_every_class_at_any_fraction(self, fraction):
        rng = numpy.random.default_rng(3)
        for seed in range(25):
            counts = rng.geometric(rng.uniform(0.05, 0.9), size=60)
            target = numpy.repeat(numpy.arange(60), counts)
            rng.shuffle(target)

            assert self.classes_lost(target, fraction, seed) == set()

    def test_the_holdout_still_holds_out_close_to_its_fraction(self):
        target = numpy.repeat(numpy.arange(4), [400, 300, 200, 100])
        holdout = stopping.Classifier(linear_model.LogisticRegression())

        held = holdout.carve(target)[1]

        assert len(held) == pytest.approx(0.15 * len(target), abs=4)
        for label, count in zip(range(4), [400, 300, 200, 100], strict=True):
            assert (target[held] == label).sum() == pytest.approx(
                0.15 * count, abs=1
            )

    def test_one_row_classes_stay_in_training(self):
        target = numpy.array([0] * 40 + [1] * 40 + [2] * 2 + [3])

        for seed in range(20):
            holdout = stopping.Classifier(
                linear_model.LogisticRegression(), random_state=seed
            )
            train, held = holdout.carve(target)
            assert 82 in train
            assert set(target[train]) == {0, 1, 2, 3}
            assert len(held)

    @pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.5])
    def test_a_fraction_outside_the_unit_interval_is_an_input_error(
        self, fraction
    ):
        holdout = stopping.Classifier(
            linear_model.LogisticRegression(), fraction=fraction
        )

        with pytest.raises(errors.InputError):
            holdout.carve(numpy.repeat(numpy.arange(3), 30))

    def test_an_early_stopped_booster_charts_a_many_class_table(self):
        lightgbm = pytest.importorskip("lightgbm")
        features, target = self.uneven(classes=30, largest=120)
        booster = stopping.Holdout.wrap(
            lightgbm.LGBMClassifier(n_estimators=40, verbose=-1)
        )

        curve = self.chart("neg_log_loss", booster, features, target)

        assert curve is not None
        assert all(numpy.isfinite(curve.scores))

    @staticmethod
    def hinge(truth, decisions, labels=None):
        """A module-level user metric over decision scores."""
        return metrics.hinge_loss(truth, decisions, labels=labels)

    def test_a_decision_function_metric_charts_a_curve(self):
        # A user metric registered with response_method="decision_function"
        # reads decision scores; the curve must not hide them behind padding.
        features, target = self.uneven(classes=4, largest=60, decay=1.0)
        formula = scmle.contracts.metrics.Formula(
            name="hinge",
            scoring="",
            maximize=False,
            tasks=frozenset(),
            function=self.hinge,
            method="decision_function",
        )

        curve = learning_curve.Curve.compute(
            linear_model.LogisticRegression(max_iter=300),
            features,
            target,
            range(int(len(target) * 0.8)),
            range(int(len(target) * 0.8), len(target)),
            formula.scorer(),
            False,
        )

        assert curve is not None
        assert len(curve.scores) == len(learning_curve.FRACTIONS)
        assert all(numpy.isfinite(curve.scores))

    def test_a_binary_auc_reads_decision_scores_when_nothing_is_padded(self):
        features, target = self.uneven(classes=2, largest=150, decay=1.0)
        cut = int(len(target) * 0.8)

        curve = self.chart("roc_auc", features=features, target=target)

        model = linear_model.LogisticRegression(max_iter=300).fit(
            features.iloc[:cut], target.iloc[:cut]
        )
        expected = metrics.roc_auc_score(
            target.iloc[cut:], model.decision_function(features.iloc[cut:])
        )
        assert curve.scores[-1] == pytest.approx(expected)

    def test_a_decision_metric_skips_points_whose_model_misses_classes(self):
        # Decision scores have no neutral value for a class the model never saw,
        # so such a point is undefined over the full class set and is skipped.
        features, target = self.uneven()
        scorer = metrics.make_scorer(
            self.hinge,
            greater_is_better=False,
            response_method="decision_function",
        )
        cut = int(len(target) * 0.8)

        curve = learning_curve.Curve.compute(
            linear_model.LogisticRegression(max_iter=300),
            features,
            target,
            range(cut),
            range(cut, len(target)),
            scorer,
            False,
        )

        # Only the full slice holds every class, one point short of a curve.
        seen = [
            target.iloc[: int(cut * fraction)].nunique()
            for fraction in learning_curve.FRACTIONS
        ]
        assert seen.count(target.nunique()) == 1
        assert curve is None
