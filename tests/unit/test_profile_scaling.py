"""Wide-table preparation: exact faster association, honest cost bounds."""

import numpy
import pandas
import pytest
import sklearn.tree

from scmle.assurance.admissibility.screen import settings
from scmle.data.profiling import label_noise
from scmle.data.profiling import purity
from scmle.data.validation import columns
from scmle.pipeline import fingerprint
from scmle.pipeline import pricing
from scmle.runtime import budget


class TestProfileScaling:
    """The profile scaling tests."""

    @staticmethod
    def grouped(key, target):
        # The grouped value count `purity.Purity.determinacy` replaced.
        majority = target.value_counts().iloc[0]
        if len(target) == majority:
            return 0.0
        group_majority = target.groupby(key, observed=True).agg(
            lambda labels: labels.value_counts().iloc[0]
        )
        return float(
            (group_majority.sum() - majority) / (len(target) - majority)
        )

    @staticmethod
    def scored(values, labels):
        # The fitted tree's `score` `purity.Purity.stump` replaced.
        majority = labels.value_counts(normalize=True).iloc[0]
        if majority >= 1.0:
            return 0.0
        column = values.to_numpy().reshape(-1, 1)
        tree = sklearn.tree.DecisionTreeClassifier(
            max_leaf_nodes=purity.TREE_LEAVES,
            min_samples_leaf=max(3, len(values) // 100),
            random_state=0,
        ).fit(column, labels)
        accuracy = float(tree.score(column, labels))
        return max(0.0, (accuracy - majority) / (1.0 - majority))

    @staticmethod
    def moments(series):
        # The list `agg` `Quantitative.statistics` replaced.
        finite = columns.Quantitative.scrub(series)
        found = finite.agg(["skew", "mean", "std", "min", "max"]).to_dict()
        return {str(k): float(numpy.nan_to_num(v)) for k, v in found.items()}

    @pytest.mark.parametrize("seed", range(12))
    def test_stump_equals_the_fitted_trees_score_exactly(self, seed):
        rng = numpy.random.default_rng(seed)
        rows = int(rng.integers(30, 3000))
        classes = int(rng.integers(2, 6))
        values = pandas.Series(rng.normal(size=rows).round(int(seed % 4)))
        labels = pandas.Series(
            numpy.array(["b", "a", "d", "c", "e"])[
                numpy.minimum(
                    (values.rank(pct=True) * classes).astype(int)
                    + rng.integers(0, 2, rows),
                    classes - 1,
                )
            ]
        )
        assert purity.Purity(labels).stump(values) == self.scored(
            values, labels
        )

    @pytest.mark.parametrize("seed", range(12))
    def test_determinacy_equals_the_grouped_count_exactly(self, seed):
        rng = numpy.random.default_rng(seed)
        rows = int(rng.integers(20, 2000))
        key = pandas.Series(rng.integers(0, 15, rows).astype(float))
        key[rng.random(rows) < 0.1] = numpy.nan
        target = pandas.Series(rng.choice(["x", "y", "z"], rows))
        assert purity.Purity(target).determinacy(key) == self.grouped(
            key, target
        )
        flags = key.isna()
        assert purity.Purity(target).determinacy(flags) == self.grouped(
            flags, target
        )

    def test_a_single_class_scores_nothing(self):
        labels = pandas.Series(["a"] * 40)
        values = pandas.Series(numpy.arange(40.0))
        assert purity.Purity(labels).stump(values) == 0.0
        assert purity.Purity(labels).determinacy(values) == 0.0

    @pytest.mark.parametrize(
        "series",
        [
            pandas.Series(numpy.random.default_rng(1).lognormal(size=500)),
            pandas.Series([1, 2, 2, 3, None, 7, numpy.inf], dtype=float),
            pandas.Series([numpy.nan] * 5),
            pandas.Series(numpy.arange(50), dtype="Int64"),
            pandas.Series(["1", "2", "x", "4"] * 5),
        ],
    )
    def test_numeric_moments_equal_the_list_agg_exactly(self, series):
        stats = columns.Quantitative().statistics(series)
        expected = self.moments(series)
        assert list(stats)[4:9] == list(expected)
        assert {k: stats[k] for k in expected} == expected

    def test_label_noise_prices_each_column_a_short_wide_table_bins(self):
        # arcene's first 80 rows at 10,000 columns took 5.37 CPU s; the model
        # without the column term predicted 3.81 s, under the measurement.
        assert label_noise.Budget(columns=10_000, classes=2).cost(80) >= 5.37
        narrow = label_noise.Budget(columns=10_000, classes=2).cost(
            80
        ) - label_noise.Budget(columns=0, classes=2).cost(80)
        assert narrow == pytest.approx(
            label_noise.MARGIN
            * (
                label_noise.COLUMN_SECONDS * 10_000
                + label_noise.CELL_SECONDS * 80 * 10_000
            )
        )

    def test_affordable_rows_keep_the_check_within_its_allowance(self):
        for width in (30, 1636, 10_000):
            allowance = 6.0
            rows = label_noise.Budget(columns=width, classes=2).affordable(
                allowance
            )
            assert (
                label_noise.Budget(columns=width, classes=2).cost(rows)
                <= allowance + 1e-9
            )
            assert (
                label_noise.Budget(columns=width, classes=2).cost(rows + 1)
                > allowance
            )

    @pytest.mark.parametrize(
        "shape",
        [
            (4000, 1636, 2),
            (5418, 1636, 2),
            (100, 10_000, 2),
            (1500, 10_000, 50),
        ],
    )
    def test_preparation_estimate_grows_at_most_its_shares_of_the_budget(
        self, shape
    ):
        # christine (4,000 x 1,636) prepared in 308 s at a 120 s budget and was
        # told the smallest budget that fits is about 1,008,661 s: the measured
        # seconds were scaled by the estimate's growth ratio, and the screen's
        # share grows the estimate without bound until its 78,498 s cap. The
        # parts that grow with the budget are capped by its shares, so the
        # estimate rises by at most their sum per budget second beyond a fixed
        # part; a retry estimate may add that growth, never multiply by it.
        # The fixed part holds the reading a declining screen pays, whatever
        # the budget (`pricing.Price.dismiss`).
        rows, width, classes = shape
        shares = settings.SCREEN_SHARE + fingerprint.SHARE + label_noise.SHARE
        fixed = (
            pricing.Price(rows=rows, columns=width).rest()
            + pricing.Price(columns=width, classes=classes).dismiss()
        )
        for allowed in numpy.geomspace(1, 1e7, 60):
            estimated = pricing.Price.estimate(
                rows, width, classes, float(allowed)
            )
            assert estimated <= fixed + shares * allowed + 1e-6

    def test_christines_suggested_budget_stays_near_its_preparation(self):
        # christine prepared in 308 s at a 120 s budget and was told to retry
        # at about 1,008,661 s.
        reserve = budget.Reserve(120.0)
        reserve.provision(4000, 1636, 2, pricing.Price.estimate)
        assert reserve.smallest(308.0) < 10 * 308

    @pytest.mark.parametrize("seconds", [60.0, 90.0])
    def test_a_wide_table_checks_label_noise_on_a_column_sample(self, seconds):
        # arcene (10,000 columns, binary): with the per-column binning priced,
        # 50 rows of every column no longer fit 5 % of 60 or 90 s. The check
        # runs on a seeded column sample instead of being skipped.
        allowance = seconds * label_noise.SHARE
        assert (
            label_noise.Budget(columns=10_000, classes=2).affordable(allowance)
            < label_noise.MIN_ROWS
        )
        limit, width = label_noise.Budget(columns=10_000, classes=2).plan(
            allowance
        )
        assert 0 < width < 10_000
        assert limit >= label_noise.MIN_ROWS
        assert (
            label_noise.Budget(columns=width, classes=2).cost(limit)
            <= allowance + 1e-9
        )
        assert (
            label_noise.Budget(columns=width + 1, classes=2).cost(
                label_noise.MIN_ROWS
            )
            > allowance
        )
        assert pricing.Price(
            rows=100, columns=10_000, classes=2, budget=seconds
        ).noise() == pytest.approx(
            label_noise.Budget(columns=width, classes=2).cost(min(100, limit))
        )

    def test_a_column_sampled_label_noise_check_is_recorded(self):
        generator = numpy.random.default_rng(3)
        features = pandas.DataFrame(generator.normal(size=(120, 2000)))
        labels = pandas.Series((features[0] > 0).astype(int))
        allowance = 1.0
        limit, width = label_noise.Budget(columns=2000, classes=2).plan(
            allowance
        )
        assert 0 < width < 2000

        observation = label_noise.Check(features, labels, 5).inspect(
            allowance=allowance
        )

        bounds = observation.evidence["sample_bounds"]
        assert observation.evidence["status"] in ("clear", "flagged")
        assert bounds["input_columns"] == 2000
        assert bounds["columns_checked"] == width
        assert bounds["rows_checked"] == min(120, limit)
        assert bounds["sampled"] is True

    def test_label_noise_is_skipped_only_when_one_column_does_not_fit(self):
        allowance = (
            label_noise.Budget(columns=1, classes=2).cost(label_noise.MIN_ROWS)
            * 0.99
        )
        assert label_noise.Budget(columns=10_000, classes=2).plan(
            allowance
        ) == (
            0,
            0,
        )
        assert (
            pricing.Price(
                rows=100,
                columns=10_000,
                classes=2,
                budget=allowance / label_noise.SHARE,
            ).noise()
            == 0
        )
