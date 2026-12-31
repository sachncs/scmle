import math

import numpy
import pytest

from scmle.decision import anytime
from scmle.monitoring import sequential_tests
from scmle.monitoring import spending


class TestSequentialTests:
    """The sequential tests tests."""

    @staticmethod
    def brute_force_log_capital(values, null_mean, direction, alpha, cap=0.5):
        """The recurrence written out with plain loops."""
        sign = 1.0 if direction == anytime.GREATER else -1.0
        room = null_mean if direction == anytime.GREATER else 1.0 - null_mean
        log_capital, total, deviation = 0.0, 0.0, 0.0
        for step, value in enumerate(values, start=1):
            variance = (0.25 + deviation) / step
            raw = math.sqrt(
                2 * math.log(1 / alpha) / (variance * step * math.log(1 + step))
            )
            size = min(raw, cap / room)
            log_capital += math.log(1 + sign * size * (value - null_mean))
            total += value
            deviation += (value - (0.5 + total) / (step + 1)) ** 2
        return log_capital

    @pytest.mark.parametrize("direction", [anytime.GREATER, anytime.LESS])
    def test_betting_test_matches_a_plain_loop(self, direction):
        values = numpy.random.default_rng(1).beta(2, 6, 60)
        test = sequential_tests.Betting(0.3, direction, 0.05)
        for value in values:
            test.update(value)
        expected = self.brute_force_log_capital(values, 0.3, direction, 0.05)
        assert float(test.capital) == pytest.approx(expected, rel=1e-12)

    def test_vector_test_equals_scalar_tests(self):
        rng = numpy.random.default_rng(2)
        data = rng.random((40, 3))
        vector = sequential_tests.Betting(
            numpy.full(3, 0.4), anytime.GREATER, 0.05
        )
        scalars = [
            sequential_tests.Betting(0.4, anytime.GREATER, 0.05)
            for ignored in range(3)
        ]
        for row in data:
            vector.update(row)
            for index, scalar in enumerate(scalars):
                scalar.update(row[index])
        assert numpy.allclose(
            vector.capital, [float(s.capital) for s in scalars]
        )

    def test_false_alarm_rate_is_below_the_level_at_every_look(self):
        rng = numpy.random.default_rng(3)
        test = sequential_tests.Betting(
            numpy.full(1000, 0.15), anytime.GREATER, 0.05
        )
        for ignored in range(1500):
            test.update(rng.binomial(50, 0.15, 1000) / 50)
        assert test.surpassed.mean() <= 0.05

    def test_a_rise_is_detected(self):
        rng = numpy.random.default_rng(4)
        alarm = sequential_tests.Tripwire(0.10, 0.05, 0.05)
        fired = [
            alarm.update(rng.binomial(50, 0.25) / 50) for ignored in range(60)
        ]
        assert any(fired)

    def test_confidence_sequence_covers_and_tightens(self):
        rng = numpy.random.default_rng(5)
        sequence = sequential_tests.Confidence(0.05)
        widths = []
        for ignored in range(200):
            low, high = sequence.update(rng.binomial(50, 0.3) / 50)
            widths.append(high - low)
        assert low <= 0.3 <= high
        assert widths[-1] < widths[0]

    def test_paired_process_proposes_for_a_better_challenger_only(self):
        rng = numpy.random.default_rng(6)
        better = sequential_tests.Comparison(0.0, 0.05)
        same = sequential_tests.Comparison(0.0, 0.05)
        for ignored in range(80):
            latent = rng.random(200)
            champion = (latent < 0.2).astype(float)
            better.update(champion, (latent < 0.1).astype(float))
            same.update(champion, champion)
        assert better.crossed
        assert not same.crossed
        assert same.evidence <= 1.0 + 1e-9

    def test_reverse_process_flags_a_worse_new_champion(self):
        rng = numpy.random.default_rng(7)
        process = sequential_tests.Comparison(0.0, 0.05)
        for ignored in range(80):
            latent = rng.random(200)
            process.update(
                (latent < 0.3).astype(float), (latent < 0.1).astype(float)
            )
        assert process.crossed

    def test_state_round_trips(self):
        test = sequential_tests.Betting(0.2, anytime.LESS, 0.1)
        for value in (0.1, 0.4, 0.2):
            test.update(value)
        again = sequential_tests.Betting.decode(test.encode())
        again.update(0.3)
        test.update(0.3)
        assert float(again.capital) == pytest.approx(float(test.capital))

    def test_promotion_sequence_enforces_registration_order(self):
        sequence = spending.Sequence("1/20")
        sequence.register("a")
        sequence.register("b")
        with pytest.raises(ValueError, match="registration order"):
            sequence.decide("b", 100.0)
        assert sequence.decide("a", 1000.0).rejected
        assert not sequence.decide("b", 1.0).rejected
        with pytest.raises(ValueError, match="already decided"):
            sequence.decide("a", 1.0)
        with pytest.raises(ValueError, match="not registered"):
            sequence.decide("c", 1.0)

    @pytest.mark.parametrize(
        "bad",
        [
            {"null_mean": 0.0, "direction": "greater", "alpha": 0.05},
            {"null_mean": 0.5, "direction": "up", "alpha": 0.05},
            {"null_mean": 0.5, "direction": "greater", "alpha": 1.0},
        ],
    )
    def test_invalid_arguments_are_refused(self, bad):
        with pytest.raises(ValueError):
            sequential_tests.Betting(**bad)

    def test_observations_outside_the_unit_interval_are_refused(self):
        with pytest.raises(ValueError, match="within"):
            sequential_tests.Betting(0.5, anytime.GREATER, 0.05).update(1.5)

    def test_scaled_gaps_and_state_round_trip_for_processes_and_alarms(self):
        process = sequential_tests.Comparison(0.0, 0.05, scale=10.0)
        for gap in (2.0, 3.0, -1.0):
            process.ingest(gap)
        again = sequential_tests.Comparison.decode(process.encode())
        assert again.evidence == pytest.approx(process.evidence)
        with pytest.raises(ValueError, match="gap"):
            process.ingest(11.0)
        with pytest.raises(ValueError, match="margin"):
            sequential_tests.Comparison(10.0, 0.05, scale=10.0)
        alarm = sequential_tests.Tripwire(0.1, 0.05, 0.05, scale=2.0)
        alarm.update(0.5)
        restored = sequential_tests.Tripwire.decode(alarm.encode())
        assert restored.update(0.9) == alarm.update(0.9)
        assert float(restored.test.capital) == pytest.approx(
            float(alarm.test.capital)
        )

    def test_mixture_false_alarm_rate_is_below_the_level(self):
        rng = numpy.random.default_rng(11)
        test = sequential_tests.Mixture(
            numpy.full(600, 0.15), anytime.GREATER, 0.05, stride=10
        )
        for ignored in range(800):
            test.update(rng.binomial(50, 0.15, 600) / 50)
        assert test.surpassed.mean() <= 0.05

    def test_mixture_detects_a_change_after_a_long_quiet_stretch(self):
        rng = numpy.random.default_rng(12)
        plain = sequential_tests.Betting(
            numpy.full(100, 0.15), anytime.GREATER, 0.05
        )
        mixed = sequential_tests.Mixture(
            numpy.full(100, 0.15), anytime.GREATER, 0.05
        )
        for step in range(500):
            risk = 0.05 if step < 300 else 0.35
            values = rng.binomial(50, risk, 100) / 50
            plain.update(values)
            mixed.update(values)
        assert mixed.surpassed.mean() == 1.0
        assert plain.surpassed.mean() < 0.5

    def test_mixture_weights_add_to_at_most_one_and_old_terms_are_dropped(self):
        test = sequential_tests.Mixture(
            0.3, anytime.GREATER, 0.05, stride=2, terms=3
        )
        for ignored in range(30):
            test.update(0.3)
        assert len(test.inner) == 3
        assert sum(math.exp(w) for w in test.weights) < 1.0
        fresh = sequential_tests.Mixture(0.3, anytime.GREATER, 0.05)
        assert math.exp(fresh.weights[0]) == pytest.approx(0.5)

    def test_mixture_state_round_trips(self):
        test = sequential_tests.Mixture(
            0.2, anytime.LESS, 0.1, stride=3, terms=4
        )
        for value in (0.1, 0.4, 0.2, 0.3, 0.1, 0.0, 0.5):
            test.update(value)
        again = sequential_tests.Mixture.decode(test.encode())
        test.update(0.25)
        again.update(0.25)
        assert float(again.capital) == pytest.approx(float(test.capital))
        with pytest.raises(ValueError, match="positive"):
            sequential_tests.Mixture(0.2, anytime.LESS, 0.1, stride=0)

    @staticmethod
    def enumerate_paths(p, horizon, direction, alpha):
        """Exact law of the capital over every Bernoulli(p) sequence.

        Returns, per horizon t, the exact mean of the capital after t steps, and
        the exact probability that the capital reached 1 / alpha by step
        `horizon`. Nothing is sampled: every one of the 2**horizon sequences is
        run through the test and weighted by its probability.
        """
        means = numpy.zeros(horizon)
        crossing = 0.0
        for code in range(2**horizon):
            bits = [(code >> k) & 1 for k in range(horizon)]
            probability = float(
                numpy.prod([p if bit else 1 - p for bit in bits])
            )
            test = sequential_tests.Betting(p, direction, alpha)
            for step, bit in enumerate(bits):
                test.update(float(bit))
                means[step] += probability * float(test.evidence)
            if test.surpassed:
                crossing += probability
        return means, crossing

    @pytest.mark.parametrize("direction", [anytime.GREATER, anytime.LESS])
    def test_the_capital_is_a_martingale_at_the_null_mean_by_enumeration(
        self, direction
    ):
        means, crossing = self.enumerate_paths(0.4, 12, direction, 0.1)
        assert means == pytest.approx(numpy.ones(12), abs=1e-12)
        assert crossing <= 0.1

    @pytest.mark.parametrize(
        ("direction", "p"),
        [(anytime.GREATER, 0.3), (anytime.LESS, 0.5)],
    )
    def test_the_capital_is_a_supermartingale_inside_the_null_by_enumeration(
        self, direction, p
    ):
        means, crossing = self.enumerate_paths(p, 12, direction, 0.1)
        assert numpy.all(means <= 1.0 + 1e-12)
        assert crossing <= 0.1
