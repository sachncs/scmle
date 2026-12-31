"""Reweighing for a continuous outcome: the outcome is cut into bins."""

import numpy
import pandas
import pytest

from scmle.contracts import capabilities
from scmle.contracts import tasks
from scmle.evaluation.fairness import weights
from scmle.pipeline import kinds


class TestReweighingRegression:
    """The reweighing regression tests."""

    def test_the_bin_count_follows_sturges_and_is_capped(self):
        assert weights.BANDS == 10
        assert weights.Bands(outcome=pandas.Series(numpy.zeros(1))).count() == 1
        assert weights.Bands(outcome=pandas.Series(numpy.zeros(2))).count() == 2
        assert weights.Bands(outcome=pandas.Series(numpy.zeros(8))).count() == 4
        assert weights.Bands(outcome=pandas.Series(numpy.zeros(9))).count() == 5
        assert (
            weights.Bands(outcome=pandas.Series(numpy.zeros(100))).count() == 8
        )
        assert (
            weights.Bands(outcome=pandas.Series(numpy.zeros(512))).count() == 10
        )
        assert (
            weights.Bands(outcome=pandas.Series(numpy.zeros(100000))).count()
            == 10
        )

    def test_a_continuous_outcome_is_cut_into_equal_count_bins(self):
        values = pandas.Series(numpy.arange(100, dtype=float)[::-1])

        cut = weights.Bands(outcome=values).cut()

        assert (
            sorted(cut.value_counts().tolist()) == [12, 12, 12, 12] + [13] * 4
        )
        assert cut.iloc[0] == 7 and cut.iloc[-1] == 0
        assert cut.index.equals(values.index)

    def test_ties_never_split_a_value_across_bins_by_order_alone(self):
        values = pandas.Series([1.0] * 50 + [2.0] * 50)

        cut = weights.Bands(outcome=values).cut()

        assert cut.groupby(values).nunique().tolist() == [1, 1]
        assert sorted(cut.unique().tolist()) == [0, 1]

    def test_a_missing_outcome_is_refused(self):
        with pytest.raises(
            ValueError, match=r"^the outcome has missing values$"
        ):
            weights.Bands(outcome=pandas.Series([1.0, numpy.nan, 2.0])).cut()

    def test_binned_weights_make_group_and_outcome_level_independent(self):
        rng = numpy.random.default_rng(4)
        groups = pandas.Series(rng.choice(["a", "b"], size=400))
        outcome = pandas.Series(rng.normal(size=400) + (groups == "a") * 1.5)

        levels = weights.Bands(outcome=outcome).cut()
        found = weights.Weights(groups=groups, labels=levels).weigh()

        frame = pandas.DataFrame({"g": groups, "y": levels, "w": found})
        joint = frame.groupby(["g", "y"]).w.sum() / frame.w.sum()
        group = frame.groupby("g").w.sum() / frame.w.sum()
        level = frame.groupby("y").w.sum() / frame.w.sum()
        expected = [group[g] * level[y] for g, y in joint.index]
        assert joint.to_numpy() == pytest.approx(expected)
        assert found.mean() == pytest.approx(1.0)

    def test_regression_is_registered_with_mitigation(self):
        assert kinds.Tabular.fairnesses(tasks.Task.REGRESSION) == (
            capabilities.Fairness.NONE,
            capabilities.Fairness.MITIGATION,
        )
        assert kinds.Tabular.fairnesses(tasks.Task.ORDINAL) == (
            capabilities.Fairness.NONE,
        )
