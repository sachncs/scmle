from hypothesis import given
from hypothesis import settings
from hypothesis import strategies
import numpy

from scmle.assurance.framing import costs

HUMAN = (costs.Basis.HUMAN,) * 4


class TestFramingCostModelProperties:
    """The framing cost model properties tests."""

    @settings(max_examples=200, deadline=None)
    @given(
        strategies.integers(0, 10_000),
        strategies.floats(0.1, 5.0),
        strategies.floats(0.1, 5.0),
        strategies.floats(-3.0, 3.0),
        strategies.floats(-3.0, 3.0),
    )
    def test_cost_is_constant_minus_scaled_net_benefit(
        self, seed, fp, fn, c00, c11
    ):
        model = costs.Tariff(
            c_00=c00,
            c_01=c11 + fn,
            c_10=c00 + fp,
            c_11=c11,
            low=0.001,
            high=0.999,
            sources=HUMAN,
            basis=costs.Basis.HUMAN,
        )
        rng = numpy.random.default_rng(seed)
        y = (rng.random(30) < 0.4).astype(float)
        a = (rng.random(30) < 0.5).astype(float)
        direct = costs.Outcomes(y).price(a, model)
        prevalence = float(numpy.mean(y))
        never_acts = model.c_00 * (1.0 - prevalence) + model.c_01 * prevalence
        via = never_acts - model.miss * costs.Outcomes(y).benefit(
            a, model.threshold
        )
        assert abs(direct - via) <= 1e-9

    @settings(max_examples=100, deadline=None)
    @given(strategies.integers(0, 10_000), strategies.floats(0.01, 0.99))
    def test_treat_all_equals_all_ones_rule(self, seed, t):
        rng = numpy.random.default_rng(seed)
        y = (rng.random(25) < 0.5).astype(float)
        assert (
            abs(
                costs.Outcomes(y).everyone(t)
                - costs.Outcomes(y).benefit(numpy.ones(25), t)
            )
            <= 1e-12
        )
