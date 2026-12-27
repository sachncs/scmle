"""Slice flags of split-conformal coverage under the shared quantile."""

import itertools
import math

import numpy
import pytest
from scipy import stats

from scmle.evaluation import coverage


class TestDeficit:
    """`coverage.Binomial.deficit` with and without the calibration size."""

    def test_independent_rows_keep_the_binomial(self) -> None:
        assert coverage.Binomial(covered=85, rows=100).deficit(
            nominal=0.9
        ) == pytest.approx(stats.binom.cdf(85, 100, 0.9))

    def test_conformal_rows_are_beta_binomial(self) -> None:
        # n = 199, c = 0.9: k = ceil(200 * 0.9) = 180, Beta(180, 20).
        assert coverage.Binomial(covered=85, rows=100).deficit(
            nominal=0.9, calibration=199
        ) == pytest.approx(stats.betabinom.cdf(85, 100, 180, 20))

    def test_the_rank_follows_the_conformal_quantile(self) -> None:
        rank = math.ceil((49 + 1) * 0.85)
        assert coverage.Binomial(covered=30, rows=40).deficit(
            nominal=0.85, calibration=49
        ) == pytest.approx(stats.betabinom.cdf(30, 40, rank, 50 - rank))

    def test_the_shared_quantile_widens_the_null(self) -> None:
        # The mixture has the same mean and a wider spread, so a low count
        # is less surprising than under the binomial.
        assert coverage.Binomial(covered=82, rows=100).deficit(
            nominal=0.9, calibration=199
        ) > coverage.Binomial(covered=82, rows=100).deficit(nominal=0.9)

    def test_an_infinite_margin_covers_every_row(self) -> None:
        # ceil(10 * 0.95) = 10 > 9 scores: the margin is infinite.
        assert (
            coverage.Binomial(covered=30, rows=30).deficit(
                nominal=0.95, calibration=9
            )
            == 1.0
        )
        assert (
            coverage.Binomial(covered=29, rows=30).deficit(
                nominal=0.95, calibration=9
            )
            == 0.0
        )

    def test_no_rows_is_no_evidence(self) -> None:
        assert (
            coverage.Binomial(covered=0, rows=0).deficit(
                nominal=0.9, calibration=199
            )
            == 1.0
        )


class TestFlags:
    """`stratify` and `undercovered` given the calibration size."""

    def draw(self, rng: numpy.random.Generator) -> numpy.ndarray:
        """Rows of four slices of 100 under one split-conformal quantile."""
        share = rng.beta(180, 20)
        return rng.uniform(size=400) < share

    def test_the_calibration_size_reaches_the_slice_p_values(self) -> None:
        rng = numpy.random.default_rng(3)
        covered = self.draw(rng)
        labels = numpy.repeat(numpy.arange(4), 100).tolist()
        found = coverage.Coverage(covered=covered, nominal=0.9).stratify(
            labels=labels, calibration=199
        )
        for item in found["slices"]:
            assert item["p_value"] == pytest.approx(
                stats.betabinom.cdf(item["covered"], item["rows"], 180, 20)
            )
        margin = coverage.Coverage(covered=covered, nominal=0.9).undercovered(
            labels=labels, calibration=199
        )
        rank = math.ceil(200 * margin["floor"])
        for name, item in margin["slices"].items():
            hits = int(covered[numpy.asarray(labels) == int(name)].sum())
            assert item["p_value"] == pytest.approx(
                stats.betabinom.cdf(hits, 100, rank, 200 - rank)
            )

    def test_the_familywise_rate_holds_at_the_null(self) -> None:
        # 4000 draws at the exact null: Holm over beta-binomial p-values
        # flags about 0.038 (plan/claims/c3.md, R8), the binomial about
        # 0.098. The bound 0.05 + 3 Monte Carlo errors.
        rng = numpy.random.default_rng(11)
        labels = numpy.repeat(numpy.arange(4), 100).tolist()
        trials = 4000
        flagged = sum(
            bool(
                coverage.Coverage(
                    covered=self.draw(draw), nominal=0.9
                ).stratify(labels=labels, calibration=199)["flagged"]
            )
            for draw in itertools.repeat(rng, trials)
        )
        bound = 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)
        assert flagged / trials <= bound
