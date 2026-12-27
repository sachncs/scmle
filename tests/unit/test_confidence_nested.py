"""The nested cross-validation interval of Bates, Hastie and Tibshirani."""

import math

import numpy
import pytest

from scmle.evaluation import confidence

WEIGHTS = numpy.array([1.0, 0.5, -0.5])


class TestNested:
    """`confidence.Nested.interval`."""

    def constant(
        self, train: numpy.ndarray, test: numpy.ndarray
    ) -> numpy.ndarray:
        """A unit loss per test row, whatever the fit."""
        return numpy.ones(test.size)

    def record(
        self, train: numpy.ndarray, test: numpy.ndarray
    ) -> numpy.ndarray:
        """Notes the sizes of each fit and checks its rows are disjoint."""
        assert not set(train.tolist()) & set(test.tolist())
        self.seen.append((train.size, test.size))
        return numpy.arange(test.size, dtype=float)

    def test_too_few_folds_or_rows_are_unavailable(self) -> None:
        rng = numpy.random.default_rng(0)
        two = confidence.Nested(folds=2).interval(40, self.constant, rng)
        assert two["available"] is False
        few = confidence.Nested(folds=5).interval(9, self.constant, rng)
        assert few["available"] is False

    def test_inner_fits_leave_out_two_folds_and_outer_fits_one(self) -> None:
        self.seen: list[tuple[int, int]] = []
        rng = numpy.random.default_rng(1)
        found = confidence.Nested(folds=4, repeats=2).interval(
            40, self.record, rng
        )
        assert found["available"] is True
        # Per repeat: 4 outer folds, each 3 inner fits and 1 outer fit.
        assert len(self.seen) == 2 * 4 * 4
        assert sorted(set(self.seen)) == [(20, 10), (30, 10)]

    def test_losses_that_ignore_the_fit_give_no_bias(self) -> None:
        rng = numpy.random.default_rng(2)
        losses = rng.uniform(size=50)
        found = confidence.Nested(folds=5, repeats=3).interval(
            50, lambda train, test: losses[test], rng
        )
        assert found["mean"] == pytest.approx(losses.mean())
        assert found["nested"] == pytest.approx(losses.mean())
        assert found["bias"] == pytest.approx(0.0)
        naive = found["naive_standard_error"]
        assert naive <= found["standard_error"] <= math.sqrt(5) * naive + 1e-12

    def test_the_bias_carries_an_a_plus_b_over_n_curve_to_all_rows(
        self,
    ) -> None:
        # Loss 1 + 1 / training rows: Err_NCV = 1 + 1/30, Err_CV = 1 + 1/40
        # at 50 rows and 5 folds, and equation 15 of Bates, Hastie and
        # Tibshirani lands exactly on the full-sample error 1 + 1/50.
        rng = numpy.random.default_rng(4)
        found = confidence.Nested(folds=5, repeats=2).interval(
            50,
            lambda train, test: numpy.full(test.size, 1 + 1 / train.size),
            rng,
        )
        assert found["nested"] == pytest.approx(1 + 1 / 30)
        assert found["mean"] == pytest.approx(1 + 1 / 40)
        assert sum(found["interval"]) / 2 == pytest.approx(1 + 1 / 50)

    def test_it_covers_the_error_of_the_fit_on_all_rows(self) -> None:
        # 300 trials of 100 rows; the target is Err_XY of the full fit. A
        # nominal interval covers 0.95; accept +- 3 Monte Carlo errors, which
        # excludes the 0.98 the Nadeau-Bengio factor gives at K = 5.
        rng = numpy.random.default_rng(5)
        trials = 300
        hits = 0
        for draw in rng.standard_normal((trials, 100, 4)):
            x = draw[:, :3]
            y = x @ WEIGHTS + draw[:, 3]
            found = confidence.Nested(folds=5, repeats=20).interval(
                100,
                lambda train, test, x=x, y=y: (
                    (
                        y[test]
                        - x[test]
                        @ numpy.linalg.lstsq(x[train], y[train], rcond=None)[0]
                    )
                    ** 2
                ),
                rng,
            )
            full = numpy.linalg.lstsq(x, y, rcond=None)[0]
            truth = 1.0 + float(((full - WEIGHTS) ** 2).sum())
            low, high = found["interval"]
            hits += low <= truth <= high
        error = 3 * math.sqrt(0.95 * 0.05 / trials)
        assert abs(hits / trials - 0.95) <= error
