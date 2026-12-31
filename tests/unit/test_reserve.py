"""The bootstrap part of the post-training reserve follows its cost model.

C14 refused wide tables at a 30 s budget on a reserve for the final refit,
diagnostics and packaging. Part of it was a bootstrap column term
(7.6e-6 s per column per resample) fitted before the diagnostic cached
its predictions (`evaluation.bootstrap`); a resample no longer touches
the columns. These tests pin the reserve's bootstrap to the diagnostic's
own cost model and check it against the two measured runs.
"""

import pytest

from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.runtime import budget


class TestReserve:
    """The reserve tests."""

    def test_the_bootstrap_constants_match_the_diagnostic(self):
        assert budget.RESAMPLE_SECONDS == bootstrap.RESAMPLE_SECONDS
        assert budget.RESAMPLE_ROW == bootstrap.RESAMPLE_ROW_SECONDS
        assert budget.RESAMPLE_CLASS == bootstrap.RESAMPLE_CLASS_ROW_SECONDS
        assert (
            budget.RESAMPLE_REGRESSION == bootstrap.REGRESSION_RESAMPLE_SECONDS
        )
        assert (
            budget.RESAMPLE_REGRESSION_ROW
            == bootstrap.REGRESSION_RESAMPLE_ROW_SECONDS
        )
        assert budget.RESAMPLE_MARGIN == diagnostics.MARGIN
        assert bootstrap.Uncertainty.floor == budget.RESAMPLES_MIN
        assert bootstrap.Uncertainty.resamples == budget.RESAMPLES_MAX
        assert bootstrap.Uncertainty.budget == budget.RESAMPLE_WORK

    @pytest.mark.parametrize(
        ("tested", "classes"), [(20, 2), (300, 50), (750, 2), (114, 20)]
    )
    def test_the_resamples_cost_the_diagnostic_model(self, tested, classes):
        resample = diagnostics.MARGIN * (
            bootstrap.RESAMPLE_SECONDS
            + bootstrap.RESAMPLE_ROW_SECONDS * tested
            + bootstrap.RESAMPLE_CLASS_ROW_SECONDS
            * tested
            * max(classes - 2, 0)
        )
        for columns in (10, 10000):
            least = budget.Shape(
                rows=tested, columns=columns, classes=classes
            ).bootstrap(200)
            assert least == pytest.approx(
                200 * resample
                + budget.Shape(
                    rows=tested, columns=columns, classes=classes
                ).predict(),
                rel=1e-12,
            )

    def test_the_regression_resamples_cost_the_diagnostic_model(self):
        resample = diagnostics.MARGIN * (
            bootstrap.REGRESSION_RESAMPLE_SECONDS
            + bootstrap.REGRESSION_RESAMPLE_ROW_SECONDS * 500
        )
        assert budget.Shape(rows=500, columns=40, classes=0).bootstrap(
            200
        ) == pytest.approx(
            200 * resample
            + budget.Shape(rows=500, columns=40, classes=0).predict(),
            rel=1e-12,
        )

    def test_columns_reach_the_bootstrap_only_through_the_predictions(self):
        # The stale column term charged 200 x 7.6e-6 x 9,990 = 15.2 s for the
        # extra columns of arcene's least bootstrap.
        narrow = budget.Shape(rows=20, columns=10, classes=2).bootstrap(200)
        wide = budget.Shape(rows=20, columns=10000, classes=2).bootstrap(200)
        extra = (
            budget.Shape(rows=20, columns=10000, classes=2).predict()
            - budget.Shape(rows=20, columns=10, classes=2).predict()
        )
        assert wide - narrow == pytest.approx(extra, rel=1e-12)

    @pytest.mark.parametrize(
        ("tested", "columns", "classes", "seconds"),
        [
            # Both predictions of the test rows, timed (2026-12-04,
            # OMP_NUM_THREADS=1, load average ~45): linear, then default
            # boosted (200 rounds) where it was fitted.
            (750, 1776, 2, 0.0133),
            (750, 1776, 2, 0.0804),
            (800, 1636, 2, 0.0569),
            (300, 10000, 50, 0.0301),
            (20, 10000, 2, 0.0023),
            (114, 1300, 20, 0.0378),
            (800, 617, 26, 0.6281),
        ],
    )
    def test_the_predictions_cover_the_measured_ones(
        self, tested, columns, classes, seconds
    ):
        margin = budget.RESAMPLE_MARGIN
        assert (
            budget.Shape(
                rows=tested, columns=columns, classes=classes
            ).predict()
            / margin
            >= seconds
        )

    @pytest.mark.parametrize(
        ("name", "rows", "columns", "classes", "seconds"),
        [
            # Full bootstraps timed in instrumented runs (2026-12-04, load
            # average 22-36): micro_mass at 60 s, amazon_commerce_reviews at
            # 240 s, each 2,000 resamples.
            ("micro_mass", 571, 1300, 20, 3.4),
            ("amazon_commerce_reviews", 1500, 10000, 50, 7.137),
        ],
    )
    def test_the_full_bootstrap_estimate_covers_the_measured_runs(
        self, name, rows, columns, classes, seconds
    ):
        tested = round(budget.TEST_SHARE * rows)
        assert (
            budget.Shape(
                rows=tested, columns=columns, classes=classes
            ).bootstrap()
            >= seconds
        ), name

    @pytest.mark.parametrize(
        ("rows", "columns", "classes"),
        [(3751, 1776, 2), (4000, 1636, 2), (100, 10000, 2), (1500, 10000, 50)],
    )
    def test_the_floor_holds_the_least_bootstrap_and_other_diagnostics(
        self, rows, columns, classes
    ):
        tested = round(budget.TEST_SHARE * rows)
        least = budget.Shape(rows=rows, columns=columns, classes=classes).floor(
            30
        )
        assert least["diagnostics"] == pytest.approx(
            budget.Shape(
                rows=tested, columns=columns, classes=classes
            ).bootstrap(budget.RESAMPLES_MIN)
            + budget.OTHER_DIAGNOSTIC_SECONDS
        )
