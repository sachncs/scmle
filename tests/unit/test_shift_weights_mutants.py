"""Behaviours of the shift weights that the main suite left open."""

import inspect

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.evaluation import shift_weights
from scmle.evaluation.sequential import weighting


class Discriminator:
    """Returns fixed probabilities and records what it was asked about."""

    def __init__(self, probability):
        self.probability = numpy.asarray(probability, dtype=float)
        self.seen = None

    def predict_proba(self, features):
        self.seen = features
        return numpy.column_stack([1.0 - self.probability, self.probability])


class TestShiftWeightsMutants:
    """The shift weights mutants tests."""

    @staticmethod
    def kish(weights):
        return weighting.Weights(values=numpy.asarray(weights)).kish()

    @staticmethod
    def sample(seed=0, rows=(300, 200), shift=0.5):
        rng = numpy.random.default_rng(seed)
        return (
            rng.standard_normal((rows[0], 2)),
            rng.standard_normal((rows[1], 2)) + shift,
        )

    def test_the_defaults_are_the_documented_ones(self):
        parameters = inspect.signature(shift_weights.Ratios.weigh).parameters
        assert shift_weights.MIN_EFFECTIVE_SIZE == 50.0
        assert shift_weights.DEFAULT_CLIP == 20.0
        assert parameters["clip"].default == 20.0
        assert parameters["minimum"].default == 50.0
        bare = shift_weights.Ratios(
            calibration=numpy.ones(1),
            target=numpy.ones(1),
            effective=1.0,
            clip=2.0,
        )
        assert bare.discriminator is None
        assert bare.scale == 1.0

    def test_the_weights_are_the_clipped_size_corrected_odds_of_the_fit(self):
        calibration, target = self.sample()
        result = shift_weights.Ratios.weigh(calibration, target, clip=3.0)
        matrix = numpy.vstack([calibration, target])
        probability = result.discriminator.predict_proba(matrix)[:, 1]
        expected = numpy.minimum(probability / (1.0 - probability) * 1.5, 3.0)
        assert len(result.calibration) == 300
        assert len(result.target) == 200
        numpy.testing.assert_allclose(result.calibration, expected[:300])
        numpy.testing.assert_allclose(result.target, expected[300:])
        assert result.calibration.max() <= 3.0
        assert result.target.max() == pytest.approx(3.0)
        assert result.clip == 3.0
        assert result.scale == 1.5

    def test_the_discriminator_separates_calibration_from_target(self):
        calibration, target = self.sample(seed=1, shift=2.0)
        result = shift_weights.Ratios.weigh(
            calibration, target, clip=50.0, minimum=0.0
        )
        model = result.discriminator
        assert isinstance(model, linear_model.LogisticRegression)
        assert model.max_iter == 1000
        assert list(model.classes_) == [0.0, 1.0]
        assert result.target.mean() > result.calibration.mean()
        ahead = model.predict_proba(numpy.array([[4.0, 4.0]]))[0, 1]
        behind = model.predict_proba(numpy.array([[-4.0, -4.0]]))[0, 1]
        assert ahead > 0.9 > 0.1 > behind

    def test_the_effective_size_is_that_of_the_calibration_weights(self):
        calibration, target = self.sample(seed=2)
        result = shift_weights.Ratios.weigh(calibration, target, minimum=1.0)
        assert result.effective == pytest.approx(self.kish(result.calibration))
        assert result.effective != pytest.approx(self.kish(result.target))
        assert isinstance(result.effective, float)

    def test_a_perfectly_separated_target_is_pinned_at_the_clip(self):
        calibration = numpy.linspace(-3.0, -1.0, 200).reshape(-1, 1)
        target = numpy.linspace(1.0, 3.0, 200).reshape(-1, 1)
        result = shift_weights.Ratios.weigh(
            calibration, target, clip=7.0, minimum=0.0
        )
        assert result.target.max() == 7.0
        assert result.target[-1] == 7.0
        assert result.calibration.min() >= 0.0

    def test_the_minimum_is_inclusive_and_the_refusal_says_both_sizes(self):
        calibration, target = self.sample(seed=3)
        size = shift_weights.Ratios.weigh(
            calibration, target, minimum=0.0
        ).effective
        kept = shift_weights.Ratios.weigh(calibration, target, minimum=size)
        assert kept.effective == size
        with pytest.raises(shift_weights.RefusedError) as raised:
            shift_weights.Ratios.weigh(calibration, target, minimum=size + 1)
        assert str(raised.value) == (
            f"effective sample size {size:.1f} is below {size + 1:.0f}; "
            "weighted conformal is refused"
        )

    def test_the_default_minimum_refuses_a_handful_of_effective_rows(self):
        calibration, target = self.sample(seed=4, rows=(30, 30), shift=0.0)
        with pytest.raises(shift_weights.RefusedError, match="below 50;"):
            shift_weights.Ratios.weigh(calibration, target)

    def test_the_effective_size_of_known_weights(self):
        assert self.kish([1, 1, 1, 1]) == 4.0
        assert self.kish([1.0, 2.0, 3.0]) == (36.0 / 14.0)
        assert self.kish(numpy.array([5.0, 0.0])) == 1.0
        assert self.kish(numpy.zeros(3)) == 0.0
        assert isinstance(self.kish([1, 2]), float)

    def test_ratio_is_the_clipped_scaled_odds_of_the_second_column(self):
        stub = Discriminator([0.5, 0.9, 1.0])
        weights = shift_weights.Ratios(
            calibration=numpy.ones(2),
            target=numpy.ones(2),
            effective=2.0,
            clip=3.0,
            discriminator=stub,
            scale=2.0,
        )
        features = [[1, 2], [3, 4], [5, 6]]
        out = weights.ratio(features)
        numpy.testing.assert_allclose(out, [2.0, 3.0, 3.0])
        assert stub.seen.dtype == float
        numpy.testing.assert_array_equal(stub.seen, numpy.array(features))

    def test_ratio_uses_the_small_floor_not_one_for_certain_rows(self):
        stub = Discriminator([1.0])
        weights = shift_weights.Ratios(
            calibration=numpy.ones(1),
            target=numpy.ones(1),
            effective=1.0,
            clip=1e15,
            discriminator=stub,
            scale=1.0,
        )
        assert weights.ratio(numpy.zeros((1, 1)))[0] == pytest.approx(1e12)

    def test_the_stored_weights_read_the_named_columns_in_order(self):
        stub = Discriminator([0.5, 0.5])
        weights = shift_weights.Ratios(
            calibration=numpy.ones(1),
            target=numpy.ones(1),
            effective=1.0,
            clip=5.0,
            discriminator=stub,
            scale=1.0,
        )
        stored = shift_weights.Weights(weights=weights, columns=("b", "a"))
        frame = pandas.DataFrame({"a": [1, 2], "b": [3, 4], "c": [9, 9]})
        out = stored.test(frame)
        numpy.testing.assert_allclose(out, [1.0, 1.0])
        numpy.testing.assert_array_equal(
            stub.seen, numpy.array([[3.0, 1.0], [4.0, 2.0]])
        )
        assert stub.seen.dtype == float

    def test_integer_weights_are_summed_as_floats_and_small_ones_count(self):
        huge = numpy.array([3_000_000_000, 3_000_000_000])
        assert self.kish(huge) == 2.0
        assert self.kish([0.5, 0.5]) == 2.0
