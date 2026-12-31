"""Declared horizons: promotions in the deployment ledger, drift monitors.

The promotion horizon is written into the ledger's `open` row and gives each
challenger ``alpha_promo / horizon``; one past it is refused. A drift
monitor's horizon caps its observations, is stored with its state, and a
loop whose monitor has taken it halts instead of falling silent.
"""

from fractions import Fraction
import logging

import pytest

from benchmarks.qualification import streams
from scmle.decision import anytime
from scmle.governance import deployment_ledger
import scmle.governance.loop.terms
from scmle.monitoring import sequential_tests
from scmle.monitoring import spending
from tests.unit import test_loop

pytestmark = pytest.mark.usefixtures("certified")

ALPHA = "1/20"


class TestPromotion:
    """The ledger spends the promotion level over the declared horizon."""

    def build(self, horizon=None, path=None):
        """A ledger with an optional promotion horizon."""
        return deployment_ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            policy={"p": 1},
            alpha_promo=ALPHA,
            horizon=horizon,
        )

    def test_the_open_row_records_the_horizon_and_splits_alpha(self):
        ledger = self.build(horizon=4)
        assert ledger.header["horizon"] == 4
        sequence = ledger.sequence()
        assert sequence.config.horizon == 4
        level = sequence.rule.level(sequence.state)
        assert level == Fraction(1, 20) / 4

    def test_no_horizon_leaves_the_row_without_one_and_is_open_ended(self):
        ledger = self.build()
        assert "horizon" not in ledger.header
        sequence = ledger.sequence()
        assert sequence.config.horizon is None
        assert sequence.rule.level(sequence.state) == Fraction(1, 40)

    def test_a_challenger_past_the_horizon_is_refused_and_replays(
        self, tmp_path
    ):
        path = tmp_path / deployment_ledger.FILE_NAME
        ledger = self.build(horizon=1, path=path)
        for name in ("c1", "c2"):
            ledger.commit(
                deployment_ledger.CHALLENGER_RESULT,
                {"name": name, "phase": deployment_ledger.REGISTERED},
            )
        for name in ("c1", "c2"):
            sequence = ledger.sequence()
            step = sequence.rule.step(
                sequence.state,
                spending.online_fdr.Evidence(e=1e6),
            )
            ledger.commit(
                deployment_ledger.CHALLENGER_RESULT,
                {
                    "name": name,
                    "phase": deployment_ledger.DECIDED,
                    "e_value": 1e6,
                    "level": str(step.level),
                    "rejected": step.rejected,
                    "wealth_after": str(step.wealth_after),
                },
            )
        assert ledger.decided["c1"]["rejected"] is True
        assert ledger.decided["c2"]["rejected"] is False
        assert ledger.decided["c2"]["level"] == "0"
        reloaded = deployment_ledger.Ledger.load(path)
        assert reloaded.sequence().config.horizon == 1

    def test_an_invalid_horizon_is_refused(self):
        with pytest.raises(deployment_ledger.MisuseError):
            self.build(horizon=0)

    def test_the_loop_writes_its_declared_promotion_horizon(self, tmp_path):
        policy = test_loop.Loop.make_policy(
            promotion={"alpha": ALPHA, "delta": 0.0, "horizon": 3}
        )
        loop = test_loop.Loop.open_loop(tmp_path, policy)
        assert loop.ledger.header["horizon"] == 3

    def test_a_challenger_past_the_loop_horizon_escalates_at_once(
        self, tmp_path
    ):
        policy = test_loop.Loop.make_policy(
            reference=0.2,
            tolerance=0.3,
            budget=10,
            timeout=1000,
            promotion={"alpha": ALPHA, "delta": 0.0, "horizon": 1},
        )
        loop = test_loop.Loop.open_loop(tmp_path, policy)
        stream, sequence = test_loop.Loop.paired([0.0, 0.12])
        loop.enroll("null")
        loop.enroll("late")
        test_loop.Loop.feed(
            loop,
            stream,
            last=40,
            challengers={
                "null": sequence.challengers[0],
                "late": sequence.challengers[1],
            },
        )
        actions = [e.question["action"] for e in loop.survey()]
        assert "promotion_budget_exhausted" in actions
        assert not test_loop.Loop.rows(
            loop, deployment_ledger.PROMOTION_PROPOSAL
        )
        decided = {
            r["body"]["name"]: r["body"]
            for r in test_loop.Loop.rows(
                loop, deployment_ledger.CHALLENGER_RESULT
            )
            if r["body"]["phase"] == deployment_ledger.DECIDED
        }
        assert decided["late"]["level"] == "0"
        assert decided["late"]["rejected"] is False


class TestMonitor:
    """A drift monitor takes at most its declared horizon of observations."""

    def test_observations_past_the_horizon_are_refused_and_logged(self, caplog):
        test = sequential_tests.Mixture(0.3, anytime.GREATER, 0.05, horizon=2)
        test.update(0.9)
        test.update(0.9)
        assert test.exhausted
        before = float(test.capital)
        with caplog.at_level(logging.WARNING):
            test.update(0.9)
        assert test.count == 2
        assert float(test.capital) == before
        assert "declared horizon of 2" in caplog.text

    def test_no_horizon_is_never_exhausted(self):
        test = sequential_tests.Mixture(0.3, anytime.GREATER, 0.05)
        for value in [0.1] * 5:
            test.update(value)
        assert not test.exhausted
        assert test.count == 5

    @pytest.mark.parametrize("horizon", [0, -1, 2.5, True])
    def test_an_invalid_horizon_is_refused(self, horizon):
        with pytest.raises(ValueError, match="horizon"):
            sequential_tests.Mixture(
                0.3, anytime.GREATER, 0.05, horizon=horizon
            )

    def test_the_horizon_survives_a_round_trip(self):
        alarm = sequential_tests.Tripwire(0.1, 0.05, 0.05, horizon=7)
        alarm.update(0.2)
        record = alarm.encode()
        assert record["test"]["horizon"] == 7
        again = sequential_tests.Tripwire.decode(record)
        assert again.test.horizon == 7
        assert again.encode() == record

    def test_a_state_without_a_horizon_is_refused(self):
        test = sequential_tests.Mixture(0.3, anytime.GREATER, 0.05)
        record = test.encode()
        del record["horizon"]
        with pytest.raises(ValueError, match="horizon"):
            sequential_tests.Mixture.decode(record)


class TestLoop:
    """The loop declares the drift horizon and halts when it is spent."""

    def test_a_spent_monitor_halts_and_escalates(self, tmp_path):
        loop = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(horizon=3)
        )
        stream = streams.simulate(test_loop.Loop.spec(batches=6, seed=3))
        test_loop.Loop.feed(loop, stream)
        assert loop.halted
        assert loop.reason == scmle.governance.loop.terms.HALT_HORIZON
        alarms = [
            r["body"]
            for r in test_loop.Loop.rows(loop, deployment_ledger.ALARM)
            if r["body"]["rule"] == "horizon"
        ]
        assert len(alarms) == 1
        assert "novelty_test" in alarms[0]["monitors"]
        actions = [e.question["action"] for e in loop.survey()]
        assert actions.count("drift_monitor_horizon_reached") == 1

    def test_the_monitors_carry_the_policy_horizon(self, tmp_path):
        loop = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(horizon=9)
        )
        assert {t.horizon for t in loop.monitors.values()} == {9}

    @pytest.mark.parametrize(
        "changes",
        [
            {"horizon": 0},
            {"promotion": {"alpha": ALPHA, "delta": 0.0, "horizon": 0}},
            {"promotion": {"alpha": ALPHA, "delta": 0.0, "span": 3}},
            {"rollback": {"alpha": 0.05, "delta": 0.01, "horizon": 3}},
        ],
    )
    def test_invalid_horizons_and_keys_are_refused(self, changes):
        with pytest.raises(ValueError):
            test_loop.Loop.make_policy(**changes)
