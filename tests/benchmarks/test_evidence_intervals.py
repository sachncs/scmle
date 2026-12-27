"""C3 harness declarations for slice flags, validation and the screen."""

import itertools
import math

import numpy
import pytest
from scipy import stats

from benchmarks.evidence.calibration import checks
from benchmarks.evidence.calibration import intervals
from benchmarks.evidence.calibration import scenarios
from scmle.evaluation import conformal


class TestDeclarations:
    """What `scenarios.SCENARIOS` promises for the fixed C3 rows."""

    def find(self, name: str) -> checks.Scenario:
        """The scenario of that name."""
        return next(s for s in scenarios.SCENARIOS if s.name == name)

    def rates(self, name: str) -> dict[str, checks.Rate]:
        """The scenario's rate checks by field."""
        return {
            c.field: c
            for c in self.find(name).checks
            if isinstance(c, checks.Rate)
        }

    def test_the_screen_null_is_an_fdr_bound(self) -> None:
        assert len(self.find("screen.null").checks) == 1
        check = self.rates("screen.null")["rejected"]
        assert check.liberal == 1
        assert check.exact is False

    def test_both_validation_intervals_are_calibrated(self) -> None:
        assert self.find("validation.interval").location.endswith(
            "confidence.py:Folds.bound"
        )
        assert self.find("validation.nested").location.endswith(
            "confidence.py:Nested.interval"
        )

    def test_conformal_slices_are_judged_against_the_beta_mixture(self) -> None:
        assert self.rates("slices.conformal")[
            "coverage.flagged"
        ].nominal == pytest.approx(
            intervals.holm(
                intervals.SLICE_ROWS,
                conformal.DEFAULT_COVERAGE,
                intervals.SLICES,
                intervals.CALIBRATION,
            )
        )
        assert self.rates("slices.boundary")[
            "coverage.flagged"
        ].nominal == pytest.approx(
            intervals.holm(
                intervals.SLICE_ROWS,
                conformal.DEFAULT_COVERAGE,
                intervals.SLICES,
            )
        )


class TestHolm:
    """`intervals.holm` under the shared conformal quantile."""

    def test_the_mixture_matches_a_direct_sum(self) -> None:
        # Sum over a fine grid of t instead of quadrature.
        rows, tests, calibration = 100, 4, intervals.CALIBRATION
        rank = math.ceil((calibration + 1) * 0.9)
        cut = 0.05 / tests
        tail = stats.betabinom.cdf(
            numpy.arange(rows + 1), rows, rank, calibration + 1 - rank
        )
        top = int(numpy.flatnonzero(tail <= cut).max())
        grid = (numpy.arange(200000) + 0.5) / 200000
        weight = stats.beta.pdf(grid, rank, calibration + 1 - rank) / 200000
        one = stats.binom.cdf(top, rows, grid)
        direct = float(((1 - (1 - one) ** tests) * weight).sum())
        assert intervals.holm(rows, 0.9, tests, calibration) == pytest.approx(
            direct, rel=1e-4
        )

    def test_the_beta_binomial_family_stays_below_its_level(self) -> None:
        found = intervals.holm(100, 0.9, 4, intervals.CALIBRATION)
        assert 0.03 < found < 0.05

    def test_the_conformal_draws_flag_at_the_mixture_rate(self) -> None:
        # 3000 trials of `partition`: within 3 Monte Carlo errors of the
        # exact rates (0.038 and 0.030).
        rng = numpy.random.default_rng(17)
        trials = 3000
        records = [
            intervals.partition(draw, conformed=True)
            for draw in itertools.repeat(rng, trials)
        ]
        for field, null in (
            ("coverage.flagged", conformal.DEFAULT_COVERAGE),
            ("floor.flagged", scenarios.FLOOR),
        ):
            rate = sum(r[field] for r in records) / trials
            exact = intervals.holm(
                intervals.SLICE_ROWS,
                null,
                intervals.SLICES,
                intervals.CALIBRATION,
            )
            error = 3 * math.sqrt(exact * (1 - exact) / trials)
            assert abs(rate - exact) <= error, field


class TestValidation:
    """The two cross-validation draws and their targets."""

    def test_the_nested_target_is_the_full_fit_error(self) -> None:
        coef = intervals.WEIGHTS + 0.1
        expected = 1 + 0.01 * intervals.FEATURES
        assert intervals.risk(coef) == pytest.approx(expected)

    @pytest.mark.parametrize("nested", [False, True])
    def test_each_draw_reports_coverage(self, nested: bool) -> None:
        found = intervals.validate(numpy.random.default_rng(0), nested)
        assert set(found) == {"covered"}
        assert found["covered"] in (0.0, 1.0)
