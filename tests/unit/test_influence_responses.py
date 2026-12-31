"""The arrays each closed-form influence reads from the cached predictions."""

import numpy
import pandas

from scmle.evaluation import caching
from scmle.evaluation import influence


class InfluenceResponses:
    """Fixtures and helpers the influence responses tests share."""

    @staticmethod
    def make_cache(classes, predictions, probabilities=None):
        cache = caching.Cache.__new__(caching.Replay)
        cache.classes_ = None if classes is None else numpy.array(classes)
        cache.predictions = predictions
        cache.probabilities = probabilities
        return cache


BINARY = InfluenceResponses.make_cache(
    ["no", "yes"],
    pandas.Series(["yes", "no", "yes"]),
    pandas.DataFrame([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]]),
)
TARGET = pandas.Series(["yes", "no", "no"])


class TestInfluenceResponses:
    """The influence responses tests."""

    def test_roc_auc_reads_the_second_class_whatever_the_positive(self):
        found = influence.Rank().responses(BINARY, TARGET, "no")

        assert found is not None
        assert numpy.allclose(found[0], [0.8, 0.3, 0.6])
        assert numpy.array_equal(found[1], [True, False, False])

    def test_probability_metrics_need_probabilities_and_two_classes(self):
        bare = InfluenceResponses.make_cache(["no", "yes"], BINARY.predictions)
        three = InfluenceResponses.make_cache(
            ["a", "b", "c"],
            pandas.Series(["a", "b", "c"]),
            pandas.DataFrame(numpy.full((3, 3), 1 / 3)),
        )

        for kind in (influence.Rank(), influence.Precision()):
            assert kind.responses(bare, TARGET, None) is None
            assert (
                kind.responses(three, pandas.Series(["a", "b", "c"]), None)
                is None
            )

    def test_rmse_reads_predictions_and_values_as_floats(self):
        cache = InfluenceResponses.make_cache(None, pandas.Series([1, 2, 3]))

        found = influence.Square().responses(
            cache, pandas.Series([1, 1, 4]), None
        )

        assert found is not None
        assert found[0].dtype == float and found[1].dtype == float
        assert numpy.array_equal(found[1], [1.0, 1.0, 4.0])

    def test_multiclass_f1_and_label_metrics_read_the_labels(self):
        labels = pandas.Series(["a", "b", "c"])
        cache = InfluenceResponses.make_cache(["a", "b", "c"], labels)
        target = pandas.Series(["a", "c", "c"])

        for name in ("f1", "f1_macro", "accuracy", "balanced_accuracy"):
            found = influence.Influence.registry[name].responses(
                cache, target, None
            )
            assert found is not None
            assert numpy.array_equal(found[0], labels.to_numpy())
            assert numpy.array_equal(found[1], target.to_numpy())

    def test_label_metrics_refuse_a_regressor_or_several_columns(self):
        regressor = InfluenceResponses.make_cache(
            None, pandas.Series([0.1, 0.2])
        )
        wide = InfluenceResponses.make_cache(
            ["a", "b"], pandas.DataFrame([[1, 0], [0, 1]])
        )
        target = pandas.Series(["a", "b"])

        for name in ("f1", "accuracy", "roc_auc", "pr_auc"):
            kind = influence.Influence.registry[name]
            assert kind.responses(regressor, target, None) is None
            assert kind.responses(wide, target, None) is None

    def test_a_ranking_metric_reads_no_row_arrays(self):
        kind = influence.Influence.registry["ndcg"]

        assert kind.responses(BINARY, TARGET, None) is None

    def test_f1_flags_the_named_positive_class_not_the_second(self):
        found = influence.Harmonize().responses(BINARY, TARGET, "no")

        assert found is not None
        assert numpy.array_equal(found[0], [False, True, False])
        assert numpy.array_equal(found[1], [False, True, True])
