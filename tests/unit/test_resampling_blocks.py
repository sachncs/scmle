"""Circular blocks of an automatic length for the temporal bootstrap (C3).

The C3 pilots found the percentile block bootstrap liberal for threshold
metrics on stationary series (temporal_binary f1_macro, temporal_multiclass
balanced_accuracy). The fixed moving blocks of sqrt(n) rows under-sample
both ends of the series and, on the weakly dependent influence series of
those metrics, cost more variance than they recover.
"""

import math

import numpy
import pandas
import pytest
from scipy import signal

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.evaluation import resampling
from tests.unit import test_diagnostics


class TestResamplingBlocks:
    """The resampling blocks tests."""

    @staticmethod
    def series(phi: float, rows: int, seed: int) -> numpy.ndarray:
        """A stationary AR(1) of lag-one correlation `phi`."""
        shocks = numpy.random.default_rng(seed).standard_normal(rows)
        return numpy.asarray(signal.lfilter([1.0], [1.0, -phi], shocks))

    @staticmethod
    def theory(phi: float, rows: int) -> float:
        """The circular block length of Politis-White for an AR(1) mean.

        With R(k) proportional to phi^|k|, G / g = 2 phi / (1 - phi^2), so the
        optimum `(2 G^2 / D)^(1/3) n^(1/3)` with `D = 4/3 g^2` is
        `(3/2)^(1/3) (2 phi / (1 - phi^2))^(2/3) n^(1/3)`.
        """
        ratio = 2 * phi / (1 - phi**2)
        return (1.5 * ratio**2) ** (1 / 3) * rows ** (1 / 3)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_length_tracks_the_ar1_optimum(self, seed: int) -> None:
        rows = 20_000
        found = resampling.Series(values=self.series(0.5, rows, seed)).length()
        assert (
            0.6 * self.theory(0.5, rows)
            <= found
            <= 1.5 * self.theory(0.5, rows)
        )

    def test_length_is_short_for_independent_rows(self) -> None:
        noise = numpy.random.default_rng(3).standard_normal(2000)
        assert resampling.Series(values=noise).length() <= 2

    def test_length_is_capped_and_floored(self) -> None:
        walk = numpy.cumsum(numpy.random.default_rng(4).standard_normal(300))
        assert resampling.Series(values=walk).length() <= min(
            resampling.CAP * math.sqrt(300), 300 / resampling.SHARE
        )
        assert resampling.Series(values=numpy.ones(50)).length() == 1
        with pytest.raises(errors.InputError):
            resampling.Series(values=numpy.ones(1)).length()

    def test_circular_blocks_draw_every_row_equally(self) -> None:
        rng = numpy.random.default_rng(5)
        counts = numpy.zeros(60)
        for draw in range(4000):  # noqa: B007
            rows, units = resampling.Blocks(rows=60, block=12).circle(rng)
            assert len(rows) == 60 and len(units) == 60
            numpy.add.at(counts, rows, 1)
        share = counts / counts.mean()
        # 4,000 draws of 60 rows: each count has sd about sqrt(4000 * 12) / 1
        # of blocks, under 2.5 percent of the mean; ends match the middle.
        assert numpy.abs(share - 1).max() < 0.1

    def test_circular_blocks_wrap_and_run(self) -> None:
        rows, units = resampling.Blocks(rows=10, block=4).circle(
            numpy.random.default_rng(6)
        )
        for unit in numpy.unique(units):
            run = rows[units == unit]
            assert numpy.all(numpy.diff(run) % 10 == 1)

    def test_variance_correction_undoes_the_block_shrinkage(self) -> None:
        """E Var* = sigma^2 / n (1 - l / n) for independent rows."""
        rows, block = 120, 20
        rng = numpy.random.default_rng(7)
        ratios = []
        for trial in range(300):  # noqa: B007
            values = rng.standard_normal(rows)
            means = [
                values[
                    resampling.Blocks(rows=rows, block=block).circle(rng)[0]
                ].mean()
                for draw in range(200)
            ]
            ratios.append(numpy.var(means) * rows)
        corrected = (
            numpy.mean(ratios)
            * resampling.Blocks(rows=rows, block=block).widen() ** 2
        )
        assert numpy.mean(ratios) == pytest.approx(1 - block / rows, abs=0.04)
        assert corrected == pytest.approx(1.0, abs=0.05)

    def test_temporal_report_states_its_block_length(self) -> None:
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)
        temporal = diagnostics.Input(
            estimator=inputs.estimator,
            features=inputs.features,
            target=inputs.target,
            task=inputs.task,
            metric=metrics.CATALOG.resolve("f1_macro", tasks.Task.BINARY),
            plan=inputs.plan,
            seed=0,
            temporal=True,
        )
        report = bootstrap.Uncertainty().compute(temporal)
        assert report["resampling_unit"] == "blocks"
        assert 1 <= report["block_length"] <= math.sqrt(len(inputs.target)) * 3
        low, high = report["ci_95"]
        assert low <= report["estimate"] <= high
        plain = bootstrap.Uncertainty().compute(inputs)
        assert "block_length" not in plain

    def test_influence_is_the_jackknife_pseudo_value(self) -> None:
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)
        metric = metrics.CATALOG.resolve("accuracy", tasks.Task.BINARY)
        evaluation = diagnostics.Input(
            estimator=inputs.estimator,
            features=inputs.features,
            target=inputs.target,
            task=inputs.task,
            metric=metric,
            plan=inputs.plan,
            seed=0,
        )
        sample = bootstrap.Sample.align(evaluation)
        cache, features, target, ignored = (
            sample.cache,
            sample.features,
            sample.target,
            sample.groups,
        )
        found = resampling.Block(inputs=evaluation, replay=cache).influence(
            features, target
        )
        hits = pandas.Series(cache.predict(features) == target.to_numpy())
        # Accuracy is a mean, so its pseudo-values are the row hits.
        numpy.testing.assert_allclose(found, hits.to_numpy(float), atol=1e-9)

    def test_length_scales_a_stretch_to_the_whole_series(self) -> None:
        values = self.series(0.5, 2000, 8)
        alone = resampling.Series(values=values).length()
        scaled = resampling.Series(values=values, total=16_000).length()
        # The optimum grows as n^(1/3): eight times the rows, twice the length.
        assert scaled == pytest.approx(2 * alone, abs=1)

    def test_student_counts_the_blocks_as_degrees_of_freedom(self) -> None:
        # 300 rows in blocks of 17: 18 blocks, 17 degrees of freedom.
        assert resampling.Blocks.student(18, 95) == pytest.approx(
            2.1098 / 1.95996, 1e-4
        )
        assert resampling.Blocks.student(10_000, 95) == pytest.approx(
            1.0, abs=1e-3
        )
        assert resampling.Blocks.student(1, 95) == 1.0

    def test_expand_scales_each_side_about_the_estimate(self) -> None:
        scale = resampling.Blocks(
            rows=300, block=17
        ).widen() * resampling.Blocks.student(18, 95)
        low, high = resampling.Blocks(rows=300, block=17).expand(
            [0.6, 0.9], 0.7, 95, "accuracy"
        )
        assert low == pytest.approx(0.7 - scale * 0.1)
        assert high == pytest.approx(0.7 + scale * 0.2)
        unchanged = resampling.Blocks(rows=300, block=None).expand(
            [0.6, 0.9], 0.7, 95, "accuracy"
        )
        assert unchanged == [0.6, 0.9]

    @pytest.mark.parametrize(
        ("name", "interval", "estimate", "expected"),
        [
            # One error in 300 rows: the widened upper bound would be 1.0011.
            ("accuracy", [0.97, 1.0], 0.99, (None, 1.0)),
            ("roc_auc", [0.97, 1.0], 0.99, (None, 1.0)),
            ("f1_macro", [0.97, 1.0], 0.99, (None, 1.0)),
            # A near-zero error: the widened lower bound would be negative.
            ("rmse", [0.0, 0.03], 0.01, (0.0, None)),
            ("mae", [0.0, 0.03], 0.01, (0.0, None)),
            ("mase", [0.0, 0.03], 0.01, (0.0, None)),
            ("hamming", [0.0, 0.03], 0.01, (0.0, None)),
            ("forecast_smape", [1.97, 2.0], 1.99, (None, 2.0)),
            ("qwk", [-1.0, -0.97], -0.99, (-1.0, None)),
            ("r2", [0.97, 1.0], 0.99, (None, 1.0)),
        ],
    )
    def test_expand_stays_inside_the_metric_range(
        self,
        name: str,
        interval: list[float],
        estimate: float,
        expected: tuple[float | None, float | None],
    ) -> None:
        low, high = resampling.Blocks(rows=300, block=17).expand(
            interval, estimate, 95, name
        )
        floor, ceiling = resampling.RANGES[name]
        assert floor <= low <= high <= ceiling
        if expected[0] is not None:
            assert low == expected[0]
        if expected[1] is not None:
            assert high == expected[1]

    def test_expand_leaves_unbounded_metrics_unclipped(self) -> None:
        # Qini and a plug-in metric have no fixed range: only the widening.
        scale = resampling.Blocks(
            rows=300, block=17
        ).widen() * resampling.Blocks.student(18, 95)
        for name in ("qini", "plugin_metric"):
            low, high = resampling.Blocks(rows=300, block=17).expand(
                [-0.1, 0.0], -0.05, 95, name
            )
            assert low == pytest.approx(-0.05 - scale * 0.05)
            assert high == pytest.approx(-0.05 + scale * 0.05)

    def test_every_catalog_metric_with_a_fixed_range_is_listed(self) -> None:
        bounded = {
            metric.name
            for metric in metrics.DEFAULT_METRICS
            if metric.name not in {"qini", "uplift_at_30"}
        }
        assert bounded <= set(resampling.RANGES)
