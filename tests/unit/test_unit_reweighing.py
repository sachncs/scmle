"""Reweighing makes group and label independent in the weighted data."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.evaluation.fairness import weights


class TestUnitReweighing:
    """The unit reweighing tests."""

    def test_a_weighing_gives_the_kamiran_calders_weights(self):
        groups = pandas.Series(["a", "a", "a", "b"])
        labels = pandas.Series([1, 1, 0, 0])
        found = weights.Weights(groups=groups, labels=labels).weigh()
        raw = numpy.array(
            [0.75 * 0.5 / 0.5] * 2 + [0.75 * 0.5 / 0.25, 0.25 * 0.5 / 0.25]
        )
        numpy.testing.assert_allclose(found, raw / raw.mean())
        assert found.mean() == pytest.approx(1.0)

    def test_independent_groups_and_labels_get_unit_weights(self):
        groups = pandas.Series(["a", "a", "b", "b"])
        labels = pandas.Series([0, 1, 0, 1])
        numpy.testing.assert_allclose(
            weights.Weights(groups=groups, labels=labels).weigh(), 1.0
        )

    def test_weighted_data_has_no_group_label_association(self):
        rng = numpy.random.default_rng(0)
        groups = pandas.Series(rng.choice(["x", "y"], 400))
        labels = pandas.Series(
            (rng.random(400) < numpy.where(groups == "x", 0.8, 0.2)).astype(int)
        )
        found = weights.Weights(groups=groups, labels=labels).weigh()
        for group in ("x", "y"):
            mask = (groups == group).to_numpy()
            rate = (found[mask] * labels[mask]).sum() / found[mask].sum()
            assert rate == pytest.approx(labels.mean())

    def test_a_weighing_ignores_the_series_index(self):
        groups = pandas.Series(["a", "b"], index=[5, 9])
        labels = pandas.Series([1, 1], index=[0, 1])
        numpy.testing.assert_allclose(
            weights.Weights(groups=groups, labels=labels).weigh(), [1.0, 1.0]
        )

    def test_unequal_lengths_raise_an_input_error(self):
        with pytest.raises(errors.InputError, match="same non-zero length"):
            weights.Weights(
                groups=pandas.Series(["a"]), labels=pandas.Series([1, 0])
            ).weigh()

    def test_empty_inputs_raise_an_input_error(self):
        with pytest.raises(errors.InputError, match="same non-zero length"):
            weights.Weights(
                groups=pandas.Series([], dtype=str),
                labels=pandas.Series([], dtype=int),
            ).weigh()
