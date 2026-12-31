"""Multi-target metrics score every target column at once."""

import numpy
import pandas
import pytest

from scmle.contracts import tasks
from scmle.evaluation import multitarget

TRUTH = numpy.array([[1, 0], [1, 1], [0, 0], [0, 1]])
GUESS = numpy.array([[1, 0], [0, 1], [0, 1], [0, 1]])


class Stub:
    target_columns = ("first", "second")

    def predict(self, features):
        return GUESS


class TestUnitMultitargetmetrics:
    """The unit multitargetmetrics tests."""

    def test_a_macro_f1_averages_the_per_label_f1(self):
        # label 0: tp=1 fp=0 fn=1 -> 2/3; label 1: tp=2 fp=1 fn=0 -> 0.8
        assert multitarget.Macro.measure(TRUTH, GUESS) == pytest.approx(
            (2 / 3 + 0.8) / 2
        )

    def test_a_micro_f1_pools_every_decision(self):
        # tp=3 fp=1 fn=1 -> 6/8
        assert multitarget.Micro.measure(TRUTH, GUESS) == pytest.approx(0.75)

    def test_an_f1_with_no_positives_counts_as_zero(self):
        empty = numpy.zeros((2, 2), dtype=int)
        assert multitarget.Macro.measure(empty, empty) == 0.0
        assert multitarget.Micro.measure(empty, empty) == 0.0

    def test_a_hamming_loss_is_the_share_of_wrong_decisions(self):
        assert multitarget.Hamming.measure(TRUTH, GUESS) == 0.25

    def test_a_subset_accuracy_needs_every_label_right(self):
        assert multitarget.Subset.measure(TRUTH, GUESS) == 0.5
        assert multitarget.Subset.measure(TRUTH, TRUTH) == 1.0
        assert isinstance(multitarget.Subset.measure(TRUTH, GUESS), float)

    def test_an_r2_mean_averages_columns_uniformly(self):
        truth = numpy.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        guess = numpy.array([[1.0, 2.0], [2.0, 4.0], [3.0, 2.0]])
        # column 1: ss_res=16, ss_tot=8 -> -1
        assert multitarget.Rsquared.measure(truth, guess) == pytest.approx(
            (1.0 - 1.0) / 2
        )

    def test_a_scaled_mae_divides_by_the_population_spread(self):
        truth = numpy.array([[0.0, 5.0], [2.0, 5.0]])
        guess = numpy.array([[1.0, 6.0], [2.0, 3.0]])
        # column 0 std 1, column 1 constant -> 1
        assert multitarget.Relative.measure(truth, guess) == pytest.approx(
            (1.0 + 0.0 + 1.0 + 2.0) / 4
        )

    def test_every_joint_metric_is_a_subclass_overriding_measure(self):
        kinds = (
            multitarget.Macro,
            multitarget.Micro,
            multitarget.Hamming,
            multitarget.Subset,
            multitarget.Rsquared,
            multitarget.Relative,
        )
        for kind in kinds:
            assert issubclass(kind, multitarget.Joint)
            assert kind.measure is not multitarget.Joint.measure

    @staticmethod
    def joint(kind, better):
        return kind(
            name="name",
            scoring="scorer",
            maximize=better,
            tasks=frozenset({tasks.Task.BINARY}),
        )

    def test_a_joint_metric_is_unweighted_and_abstract(self):
        metric = multitarget.Macro(
            name="n", scoring="s", maximize=True, tasks=frozenset()
        )
        assert metric.weightable() is False
        with pytest.raises(TypeError):
            multitarget.Joint(
                name="n", scoring="s", maximize=True, tasks=frozenset()
            )

    def test_a_joint_scorer_stacks_the_primary_and_other_targets(self):
        features = pandas.DataFrame({"second": TRUTH[:, 1], "x": [0, 0, 0, 0]})
        score = self.joint(multitarget.Hamming, True).scorer()
        assert score(Stub(), features, pandas.Series(TRUTH[:, 0])) == 0.25

    def test_a_joint_scorer_negates_when_lower_is_better(self):
        features = pandas.DataFrame({"second": TRUTH[:, 1]})
        score = self.joint(multitarget.Hamming, False).scorer(
            positive="ignored"
        )
        assert (
            score(Stub(), features, TRUTH[:, 0], sample_weight=[9] * 4) == -0.25
        )
