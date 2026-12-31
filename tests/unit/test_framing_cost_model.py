import math

import numpy
import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.framing import costs

HUMAN = (costs.Basis.HUMAN,) * 4


class TestFramingCostModel:
    """The framing cost model tests."""

    @staticmethod
    def model(c00=0.0, c01=5.0, c10=1.0, c11=0.0, lo=0.05, hi=0.5):
        return costs.Tariff(
            c_00=c00,
            c_01=c01,
            c_10=c10,
            c_11=c11,
            low=lo,
            high=hi,
            sources=HUMAN,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def reference_nb(y, a, t):
        """Independent loop implementation of the Vickers-Elkin definition."""
        n = len(y)
        tp = fp = 0
        for yi, ai in zip(y, a, strict=True):
            if ai == 1 and yi == 1:
                tp += 1
            elif ai == 1 and yi == 0:
                fp += 1
        return tp / n - fp / n * (t / (1 - t))

    def test_identity_over_random_cost_matrices(self):
        worst = 0.0
        for draw in range(10_000):
            rng = numpy.random.default_rng(draw)
            c00, c11 = rng.normal(size=2)
            c_fp, c_fn = rng.uniform(0.1, 5.0, size=2)
            m = costs.Tariff(
                c_00=c00,
                c_01=c11 + c_fn,
                c_10=c00 + c_fp,
                c_11=c11,
                low=0.001,
                high=0.999,
                sources=HUMAN,
                basis=costs.Basis.HUMAN,
            )
            y = (rng.random(40) < rng.uniform(0.05, 0.95)).astype(float)
            a = (rng.random(40) < 0.5).astype(float)
            direct = costs.Outcomes(y).price(a, m)
            prevalence = float(numpy.mean(y))
            never_acts = m.c_00 * (1.0 - prevalence) + m.c_01 * prevalence
            via = never_acts - m.miss * costs.Outcomes(y).benefit(
                a, m.threshold
            )
            worst = max(worst, abs(direct - via))
        assert worst <= 1e-9

    def test_net_benefit_fixed_inputs_match_reference_and_hand_value(self):
        y = [1, 1, 0, 0, 1]
        a = [1, 0, 1, 0, 1]
        assert costs.Outcomes(y).benefit(a, 0.25) == pytest.approx(1 / 3)
        for t in (0.05, 0.1, 0.25, 0.5, 0.9):
            assert costs.Outcomes(y).benefit(a, t) == pytest.approx(
                self.reference_nb(y, a, t), abs=1e-9
            )
            assert costs.Outcomes(y).everyone(t) == pytest.approx(
                self.reference_nb(y, [1] * 5, t), abs=1e-9
            )
        assert costs.Outcomes.nobody() == 0.0

    def test_decision_curve_rethresholds_and_matches_reference(self):
        rng = numpy.random.default_rng(2)
        y = (rng.random(200) < 0.3).astype(int)
        scores = rng.random(200)
        grid = [0.1, 0.2, 0.4]
        curve = costs.Outcomes(y).trace(scores, grid)
        for t, got in zip(grid, curve["model"], strict=True):
            rule = [int(s >= t) for s in scores]
            assert got == pytest.approx(
                self.reference_nb(list(y), rule, t), abs=1e-9
            )
        assert len(costs.Outcomes(y).benefits(scores > 0.5, grid)["all"]) == 3

    def test_dominated_action_is_refused(self):
        with pytest.raises(costs.DominatedError):
            self.model(c10=0.0)  # c_FP = 0
        with pytest.raises(costs.DominatedError):
            self.model(c01=-1.0)  # c_FN < 0

    def test_range_must_contain_the_implied_threshold(self):
        assert self.model().threshold == pytest.approx(1 / 6)
        with pytest.raises(ValueError, match="outside"):
            self.model(lo=0.3, hi=0.5)
        with pytest.raises(ValueError, match="0 < low"):
            self.model(lo=0.0)

    def test_round_trip_and_unverified_entries(self):
        m = self.model()
        assert costs.Tariff.decode(m.encode()) == m
        assert m.unreviewed == ()
        data = costs.Tariff(
            c_00=0,
            c_01=5,
            c_10=1,
            c_11=0,
            low=0.05,
            high=0.5,
            sources=(costs.Basis.DATA, *HUMAN[1:]),
            basis=costs.Basis.TEMPLATE,
        )
        assert data.unreviewed == ("c_00",)
        assert data.digest != m.digest
        with pytest.raises(ValueError):
            costs.Tariff.decode({**m.encode(), "extra": 1})

    @pytest.mark.parametrize("bad", [[0, 2], [], [[0, 1]]])
    def test_vectors_are_validated(self, bad):
        with pytest.raises(ValueError):
            costs.Outcomes(bad).benefit(bad, 0.2)
        with pytest.raises(ValueError):
            costs.Outcomes([0, 1]).benefit([0, 1, 1], 0.2)
        with pytest.raises(ValueError):
            costs.Outcomes.odds(1.0)
        assert math.isclose(costs.Outcomes.odds(0.5), 1.0)

    def test_charter_cost_model_round_trip_and_old_charters_keep_their_hash(
        self,
    ):
        record = contracts.Charter.template()
        record["question"] = "q"
        record["estimand"].update(
            population="p",
            target="y",
            moment="m",
            summary="nb",
            intercurrent=[{"event": "none", "strategy": "not applicable"}],
        )
        record["unit"] = "u"
        record["population"] = "d"
        old = contracts.Charter.decode(record)
        assert "costs" not in old.encode()
        assert old.costs is None
        new = contracts.Charter.decode(
            {**record, "costs": self.model().encode()}
        )
        assert new.costs == self.model()
        assert new.digest != old.digest
        again = contracts.Charter.decode(new.encode())
        assert again.digest == new.digest
        with pytest.raises(ValueError):
            contracts.Charter.decode({**record, "bogus": 1})
