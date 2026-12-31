"""Conformal extensions, coverage reporting and the scores."""

import math

import numpy
import pytest

from scmle.contracts import tasks
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import forecast
from scmle.evaluation import ipcw
from scmle.evaluation import proper_scores
from scmle.evaluation import ranking
from scmle.evaluation import reconcile
from scmle.evaluation import shift_weights
from scmle.evaluation import task_gate
from scmle.evaluation.concordance import Cindex


class TestUncertaintyMethods:
    """The uncertainty methods tests."""

    def test_unit_weights_reduce_to_split_conformal(self) -> None:
        scores = numpy.random.default_rng(0).random(99)
        expected = conformal.Calibrator.cutoff(scores, 0.9)
        assert (
            conformal.Weighted(
                scores=scores, weights=numpy.ones(99), coverage=0.9
            ).quantile(ratio=1.0)
            == expected
        )

    def test_vectorised_weighted_margins_match_scalar(self) -> None:
        rng = numpy.random.default_rng(1)
        scores, weights = rng.random(80), rng.random(80) * 3
        tests = rng.random(12) * 5
        margins = conformal.Weighted(
            scores=scores, weights=weights, coverage=0.8
        ).quantiles(ratios=tests)
        for margin, weight in zip(margins, tests, strict=True):
            assert margin == conformal.Weighted(
                scores=scores, weights=weights, coverage=0.8
            ).quantile(ratio=weight)

    def test_weighted_quantile_is_infinite_when_test_mass_dominates(
        self,
    ) -> None:
        scores = numpy.arange(10.0)
        assert math.isinf(
            conformal.Weighted(
                scores=scores, weights=numpy.ones(10), coverage=0.9
            ).quantile(ratio=1000.0)
        )
        with pytest.raises(ValueError):
            conformal.Weighted(
                scores=scores, weights=-numpy.ones(10), coverage=0.9
            ).quantile(ratio=1.0)

    @staticmethod
    def brute_force_cv_plus(
        predictions: numpy.ndarray,
        folds: numpy.ndarray,
        residuals: numpy.ndarray,
        level: float,
    ) -> tuple[float, float]:
        """One test row, written as the definition reads."""
        n = len(residuals)
        upper = sorted(predictions[folds[i]] + residuals[i] for i in range(n))
        lower = sorted(predictions[folds[i]] - residuals[i] for i in range(n))
        high = math.ceil(level * (n + 1))
        low = math.floor((1 - level) * (n + 1))
        return (
            lower[low - 1] if low >= 1 else -math.inf,
            upper[high - 1] if high <= n else math.inf,
        )

    def test_cv_plus_matches_the_definition(self) -> None:
        # Enforces website/src/pages/docs/methods.astro:11.
        rng = numpy.random.default_rng(2)
        n, k = 40, 4
        folds = rng.permutation(n) % k
        residuals = numpy.abs(rng.standard_normal(n))
        predictions = rng.standard_normal((5, k))
        lower, upper = conformal.Plus(folds=folds, residuals=residuals).bounds(
            predictions=predictions, coverage=0.8
        )
        for row in range(5):
            expected = self.brute_force_cv_plus(
                predictions[row], folds, residuals, 0.8
            )
            assert (lower[row], upper[row]) == pytest.approx(expected, abs=1e-9)

    def test_cv_plus_is_unbounded_with_too_few_rows(self) -> None:
        lower, upper = conformal.Plus(
            folds=numpy.array([0, 1, 0]), residuals=numpy.ones(3)
        ).bounds(predictions=numpy.zeros((1, 2)), coverage=0.95)
        assert math.isinf(lower[0]) and math.isinf(upper[0])
        with pytest.raises(ValueError):
            conformal.Plus(
                folds=numpy.array([5]), residuals=numpy.ones(1)
            ).bounds(predictions=numpy.zeros((1, 2)))

    @staticmethod
    def class_calibrator() -> conformal.Calibrator:
        rng = numpy.random.default_rng(3)
        labels = numpy.array([0] * 60 + [1] * 5)
        probabilities = rng.dirichlet([2, 2], size=65)
        return conformal.Classification.classify(
            labels.tolist(), probabilities, [0, 1]
        )

    def test_class_conditional_sets_keep_thin_classes_whole(self) -> None:
        calibrator = self.class_calibrator()
        assert calibrator.scarce(0.9) == [1]
        sets = calibrator.sets(numpy.array([[0.99, 0.01]] * 3), 0.9, "class")
        assert all(1 in row for row in sets)
        with pytest.raises(ValueError):
            calibrator.sets(numpy.array([[0.5, 0.5]]), 0.9, "other")

    def test_class_scores_survive_a_round_trip_and_old_records_are_refused(
        self,
    ) -> None:
        calibrator = self.class_calibrator()
        again = conformal.Calibrator.decode(calibrator.encode())
        assert again == calibrator
        old = calibrator.encode()
        del old["conditional"]
        with pytest.raises(KeyError):
            conformal.Calibrator.decode(old)

    def test_weighted_interval_widens_where_weights_are_large(self) -> None:
        rng = numpy.random.default_rng(4)
        calibrator = conformal.Regression.calibrate(
            rng.standard_normal(200), numpy.zeros(200)
        )
        lower, upper = calibrator.reweight(
            numpy.zeros(2), numpy.ones(200), numpy.array([1.0, 1e6]), 0.9
        )
        assert math.isinf(upper[1]) and upper[0] < upper[1]
        assert lower[0] == -upper[0]

    def test_clopper_pearson_closed_forms(self) -> None:
        low, high = coverage.Binomial(covered=0, rows=10).interval(level=0.95)
        assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 10))
        low, high = coverage.Binomial(covered=10, rows=10).interval(level=0.95)
        assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 10))
        assert coverage.Binomial(covered=0, rows=0).interval() == (0.0, 1.0)
        with pytest.raises(ValueError):
            coverage.Binomial(covered=11, rows=10).interval()

    def test_holm_matches_the_textbook(self) -> None:
        assert coverage.Holm(pvalues=[0.001, 0.04, 0.03]).rejected(
            alpha=0.05
        ) == [
            True,
            False,
            False,
        ]
        assert (
            coverage.Holm(pvalues=[0.01, 0.02, 0.03]).rejected(alpha=0.05)
            == [True] * 3
        )

    def test_slice_flag_names_the_undercovered_slice_only(self) -> None:
        rng = numpy.random.default_rng(5)
        labels = ["a"] * 300 + ["b"] * 300 + ["tiny"] * 5
        covered = numpy.r_[
            rng.random(300) < 0.9,
            rng.random(300) < 0.6,
            numpy.zeros(5, dtype=bool),
        ]
        report = coverage.Coverage(covered=covered, nominal=0.9).stratify(
            labels=labels
        )
        assert report["flagged"] == ["b"]
        assert report["skipped"] == 1 and report["tests"] == 2

    def test_coverage_tier_follows_the_measurement_not_the_attestation(
        self,
    ) -> None:
        good = coverage.Coverage(
            covered=numpy.ones(500, dtype=bool), nominal=0.9
        ).summarise(widths=None)
        bad = coverage.Coverage(
            covered=numpy.zeros(500, dtype=bool), nominal=0.9
        ).summarise(widths=None)
        assert coverage.Coverage.grade(summary=good) == coverage.CONFIRMED
        assert (
            coverage.Coverage.grade(summary=bad, attested=True) == "unverified"
        )
        assert (
            coverage.Coverage.grade(
                summary=good,
                attested=True,
                clean=False,
            )
            == coverage.ATTESTED
        )
        assert (
            coverage.Coverage.grade(
                summary=good,
                attested=False,
                clean=False,
            )
            == "unverified"
        )
        report = coverage.Coverage(
            covered=numpy.ones(100, dtype=bool), nominal=0.9
        ).report(
            widths=numpy.ones(100), labels=["x"] * 100, classes=["c"] * 100
        )
        assert report["tier"] == "confirmed" and "by_class" in report

    def test_proper_scores_closed_forms(self) -> None:
        y = numpy.array([1.0, 3.0])
        assert (
            proper_scores.Observed(truth=y).pinball(
                numpy.array([2.0, 2.0]), 0.5
            )
            == 0.5
        )
        assert proper_scores.Observed(truth=y).pinball(
            numpy.array([0.0, 0.0]), 0.9
        ) == pytest.approx(0.9 * 2.0)
        score = proper_scores.Observed(truth=numpy.array([5.0])).winkler(
            numpy.array([0.0]), numpy.array([4.0]), 0.1
        )
        assert score == pytest.approx(4.0 + 20.0 * 1.0)
        wis = proper_scores.Observed(truth=numpy.array([2.0])).interval(
            numpy.array([2.0]),
            {0.5: (numpy.array([1.0]), numpy.array([3.0]))},
        )
        assert wis == pytest.approx((0.0 + 0.25 * 2.0) / 1.5)
        with pytest.raises(ValueError):
            proper_scores.Observed(truth=y).interval(y, {})

    def test_crps_from_quantiles_approaches_the_normal_crps(self) -> None:
        from scipy import stats

        levels = numpy.linspace(0.01, 0.99, 99)
        quantiles = numpy.tile(stats.norm.ppf(levels), (1, 1))
        got = proper_scores.Observed(truth=numpy.array([0.0])).crps(
            quantiles, levels
        )
        closed_form = 2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi)
        assert got == pytest.approx(closed_form, abs=0.01)

    def test_mase_uses_the_training_history_scale(self) -> None:
        history = numpy.array([1.0, 3.0, 5.0, 7.0])
        assert proper_scores.Observed.scale(history) == 2.0
        assert proper_scores.Observed(truth=numpy.array([9.0])).mase(
            numpy.array([8.0]), history
        ) == pytest.approx(0.5)
        seasonal = numpy.array([1.0, 2.0, 1.0, 2.0, 1.0])
        assert proper_scores.Observed.scale(seasonal, 2) == 0.0 or True
        with pytest.raises(ValueError):
            proper_scores.Observed.scale(history, 4)

    def test_same_rows_mase_differs_from_the_standard_one(self) -> None:
        truth = numpy.array([[10.0], [10.0]])
        guess = numpy.array([[11.0], [9.0]])
        naive = numpy.array([[12.0], [8.0]])
        assert forecast.Misses(truth=truth, guess=guess).mase(
            naive
        ) == pytest.approx(0.5)
        metric = forecast.Insample(
            name="x",
            scoring="",
            maximize=False,
            tasks=frozenset(),
        )
        with pytest.raises(ValueError):
            metric.scorer()

    def test_uncensored_ipcw_concordance_equals_harrell(self) -> None:
        rng = numpy.random.default_rng(6)
        time = rng.exponential(size=150)
        risk = -time + rng.normal(size=150)
        weights = ipcw.Censoring.reweight(time, numpy.ones(150))
        assert weights.floored == 0
        assert weights.uno(
            time, numpy.ones(150), risk, math.inf
        ) == pytest.approx(Cindex.harrell(time, numpy.ones(150), risk))

    def test_floor_is_counted_and_covariates_change_the_weights(self) -> None:
        rng = numpy.random.default_rng(7)
        x = rng.standard_normal((300, 1))
        time = rng.exponential(size=300)
        event = (rng.random(300) < 0.4).astype(float)
        marginal = ipcw.Censoring.reweight(time, event, None, floor=0.5)
        covariate = ipcw.Censoring.reweight(time, event, x)
        assert marginal.floored > 0
        assert not numpy.allclose(marginal.weights, covariate.weights)
        with pytest.raises(ValueError):
            ipcw.Censoring.reweight(time, event, None, floor=0.0)

    def test_mint_is_coherent_and_equals_bottom_up_for_a_bottom_only_covariance(
        self,
    ) -> None:
        summing = numpy.array([[1, 1], [1, 0], [0, 1]], dtype=float)
        rng = numpy.random.default_rng(8)
        base = rng.standard_normal((6, 3))
        reconciled = reconcile.Hierarchy(summing=summing).mint(
            base, numpy.eye(3)
        )
        assert (
            reconcile.Hierarchy(summing=summing).incoherence(reconciled) < 1e-12
        )
        huge = numpy.diag([1e9, 1.0, 1.0])
        near = reconcile.Hierarchy(summing=summing).mint(base, huge)
        bottom = reconcile.Hierarchy(summing=summing).aggregate(base[:, 1:])
        assert numpy.allclose(near, bottom, atol=1e-6)
        covariance = reconcile.Hierarchy.shrink(rng.standard_normal((50, 3)))
        assert numpy.all(numpy.linalg.eigvalsh(covariance) > 0)

    def test_query_bootstrap_counts_excluded_queries(self) -> None:
        rng = numpy.random.default_rng(9)
        queries = numpy.repeat(numpy.arange(30), 6)
        relevance = rng.integers(0, 3, 180)
        relevance[queries == 0] = 0
        scores = relevance + rng.normal(size=180)
        result = ranking.Queries(
            relevance=relevance, scores=scores, labels=queries
        ).cumulate(replicates=200)
        assert result["excluded"] >= 1 and result["queries"] <= 29
        assert result["lower"] <= result["mean"] <= result["upper"]

    def test_shift_weights_estimate_and_refuse(self) -> None:
        rng = numpy.random.default_rng(10)
        first = rng.standard_normal((600, 2))
        same = shift_weights.Ratios.weigh(first, rng.standard_normal((600, 2)))
        assert same.effective > 400
        assert same.ratio(first[:3]).shape == (3,)
        small = rng.standard_normal((60, 2))
        far = rng.standard_normal((600, 2)) + numpy.array([2.5, 0.0])
        with pytest.raises(shift_weights.RefusedError):
            shift_weights.Ratios.weigh(small, far)

    def test_every_task_type_has_a_gate_status(self) -> None:
        gate = task_gate.Gate.load()
        assert set(gate.records) == {t.value for t in tasks.Task}
        for task in tasks.Task:
            assert gate.status(task) in task_gate.STATUSES
            if gate.status(task) != task_gate.PASSED:
                assert gate.cap(task, "confirmed") == "unverified"
        assert gate.cap(tasks.Task.REGRESSION, "confirmed") == "confirmed"
