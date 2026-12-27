"""Promotion sub-budget, online e-BH, horizons and budget exhaustion."""

from fractions import Fraction
import logging

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies
import pytest

from scmle.assurance.ledger import online_fdr
from scmle.monitoring import spending

ALPHA = Fraction(1, 10)

evalues = strategies.lists(
    strategies.floats(min_value=0.0, max_value=1e4, allow_nan=False),
    min_size=1,
    max_size=15,
)
horizons = strategies.one_of(
    strategies.none(), strategies.integers(min_value=1, max_value=10)
)


class TestEbh:
    """Online e-BH follows its definition and dominates e-LOND."""

    @settings(max_examples=150, deadline=None)
    @given(evalues, horizons)
    def test_rejection_set_matches_the_definition(self, values, horizon):
        rule = online_fdr.Ebh(ALPHA, online_fdr.Discount(horizon=horizon))
        state = online_fdr.State()
        for time, value in enumerate(values, start=1):
            state = rule.step(state, online_fdr.Evidence(e=value)).state
            exact = [Fraction(v) for v in values[:time]]
            best = 0
            for k in range(1, time + 1):
                count = sum(
                    e * k * ALPHA * rule.discount.weight(j) >= 1
                    for j, e in enumerate(exact, start=1)
                )
                if count >= k:
                    best = k
            expected = tuple(
                j
                for j, e in enumerate(exact, start=1)
                if best and e * best * ALPHA * rule.discount.weight(j) >= 1
            )
            assert state.rejections == expected

    @settings(max_examples=150, deadline=None)
    @given(evalues, horizons)
    def test_it_rejects_everything_e_lond_rejects(self, values, horizon):
        evidence = [online_fdr.Evidence(e=v) for v in values]
        lond = online_fdr.Settings(
            rule=online_fdr.ELOND, alpha=ALPHA, horizon=horizon
        ).replay(evidence)
        ebh = online_fdr.Settings(
            rule=online_fdr.EBH, alpha=ALPHA, horizon=horizon
        ).replay(evidence)
        for weak, strong in zip(lond, ebh, strict=True):
            assert set(weak.state.rejections) <= set(strong.state.rejections)

    def test_a_later_hypothesis_can_reject_an_earlier_one(self):
        rule = online_fdr.Ebh(ALPHA, online_fdr.Discount(horizon=3))
        first = rule.step(online_fdr.State(), online_fdr.Evidence(e=20.0))
        second = rule.step(first.state, online_fdr.Evidence(e=20.0))
        assert not first.rejected
        assert second.rejected
        assert second.added == (1,)
        assert second.state.rejections == (1, 2)

    def test_settings_round_trip_rebuilds_it(self):
        config = online_fdr.Settings(
            rule=online_fdr.EBH, alpha=ALPHA, horizon=4
        )
        rebuilt = online_fdr.Settings.decode(config.encode())
        assert isinstance(rebuilt.build(), online_fdr.Ebh)
        assert isinstance(rebuilt.build(), online_fdr.Calibrated)
        assert rebuilt.encode()["horizon"] == 4


class TestSpending:
    """Alpha-spending levels never depend on earlier rejections."""

    def test_rejections_do_not_raise_later_levels(self):
        rule = online_fdr.Spending(ALPHA, online_fdr.Discount(horizon=4))
        state = online_fdr.State()
        for ignored in range(4):
            assert rule.level(state) == ALPHA / 4
            state = rule.step(state, online_fdr.Evidence(e=1e6)).state
        assert len(state.rejections) == 4

    def test_e_lond_would_loosen_the_promotion_level(self):
        # Risk 4.1: after three true discoveries a shared e-LOND stream
        # gives the next promotion four times the level; the sub-budget
        # does not move.
        lond = online_fdr.Lond(ALPHA, online_fdr.Discount(horizon=4))
        state = online_fdr.State()
        for ignored in range(3):
            state = lond.step(state, online_fdr.Evidence(e=1e6)).state
        allocation = online_fdr.Allocation.declare(ALPHA, ALPHA, 4, 4)
        for ignored in range(3):
            allocation.decide("dataset", online_fdr.Evidence(e=1e6))
        promotion = allocation.rules[online_fdr.PROMOTION]
        assert lond.level(state) == 4 * ALPHA / 4
        assert promotion.level(allocation.states[online_fdr.PROMOTION]) == (
            ALPHA / 4
        )


class TestAllocation:
    """Promotion and discovery decisions run in separate budgets."""

    def test_streams_are_routed_and_accounted_separately(self):
        allocation = online_fdr.Allocation.declare(ALPHA, Fraction(1, 20), 5, 2)
        verdict = allocation.decide("leak", online_fdr.Evidence(e=1e6))
        assert verdict.stream == "discovery"
        assert verdict.status == "rejected"
        verdict = allocation.decide(
            online_fdr.PROMOTION, online_fdr.Evidence(e=1.0)
        )
        assert verdict.stream == online_fdr.PROMOTION
        assert verdict.status == "retained"
        report = allocation.accounting()
        assert report["discovery"]["error_rate"] == "FDR"
        assert report[online_fdr.PROMOTION]["error_rate"] == "FWER"
        assert report["discovery"]["gamma"]["horizon"] == 5
        assert report[online_fdr.PROMOTION]["gamma"]["horizon"] == 2
        assert allocation.remaining() == {
            "discovery": ALPHA * Fraction(4, 5),
            online_fdr.PROMOTION: Fraction(1, 40),
        }

    def test_exhausted_budget_refuses_and_logs(self, caplog):
        allocation = online_fdr.Allocation.declare(ALPHA, ALPHA, None, 1)
        allocation.decide(online_fdr.PROMOTION, online_fdr.Evidence(e=1.0))
        assert allocation.accounting()[online_fdr.PROMOTION]["exhausted"]
        with caplog.at_level(logging.WARNING):
            verdict = allocation.decide(
                online_fdr.PROMOTION, online_fdr.Evidence(e=1e12)
            )
        assert verdict.status == "exhausted"
        assert verdict.step.exhausted
        assert not verdict.step.rejected
        assert "budget exhausted" in caplog.text
        assert allocation.remaining()[online_fdr.PROMOTION] == 0

    def test_the_promotion_stream_must_be_family_wise(self):
        fdr = online_fdr.Settings(rule=online_fdr.ELOND, alpha=ALPHA)
        with pytest.raises(ValueError, match="promotion stream"):
            online_fdr.Allocation(fdr, fdr)
        spending = online_fdr.Settings(rule=online_fdr.SPENDING, alpha=ALPHA)
        with pytest.raises(ValueError, match="discovery stream"):
            online_fdr.Allocation(spending, spending)

    def test_dict_round_trip_keeps_both_horizons(self):
        allocation = online_fdr.Allocation.declare(
            ALPHA, ALPHA, 7, 3, rule=online_fdr.EBH
        )
        rebuilt = online_fdr.Allocation.decode(allocation.encode())
        assert rebuilt.encode() == allocation.encode()
        with pytest.raises(ValueError, match="streams"):
            online_fdr.Allocation.decode({"discovery": {}})


class TestExhaustion:
    """Every rule marks and logs a hypothesis it has no level for."""

    @pytest.mark.parametrize("rule", online_fdr.EVALUE_RULES)
    def test_past_the_horizon_is_refused(self, rule, caplog):
        tester = online_fdr.Settings(rule=rule, alpha=ALPHA, horizon=2).build()
        state = online_fdr.State()
        for ignored in range(2):
            step = tester.step(state, online_fdr.Evidence(e=1.0))
            assert not step.exhausted
            state = step.state
        assert tester.exhausted(state)
        assert tester.remaining(state) == 0
        with caplog.at_level(logging.WARNING):
            step = tester.step(state, online_fdr.Evidence(e=1e12))
        assert step.exhausted
        assert not step.rejected
        assert "budget exhausted" in caplog.text

    def test_discount_describes_its_derivation(self):
        assert online_fdr.Discount(horizon=4).describe() == {
            "horizon": 4,
            "gamma_1": "1/4",
            "derivation": "maximin 1/H over the declared horizon",
        }
        assert online_fdr.Discount().describe()["gamma_1"] == "1/2"


class TestSequence:
    """The deployment promotion sequence is an alpha-spending stream."""

    def test_promotions_do_not_raise_the_next_level(self):
        sequence = spending.Sequence(ALPHA, horizon=3)
        assert isinstance(sequence.rule, online_fdr.Spending)
        for name in ("a", "b", "c"):
            sequence.register(name)
        sequence.decide("a", 1e6)
        assert sequence.rule.level(sequence.state) == ALPHA / 3
        assert sequence.wealth == ALPHA * Fraction(2, 3)

    def test_a_challenger_past_the_horizon_is_refused(self, caplog):
        sequence = spending.Sequence(ALPHA, horizon=1)
        sequence.register("a")
        sequence.register("b")
        sequence.decide("a", 1.0)
        with caplog.at_level(logging.WARNING):
            step = sequence.decide("b", 1e12)
        assert step.exhausted
        assert not step.rejected
        assert "promotion budget is exhausted" in caplog.text
