"""Calibration tests and the claim of each structured task."""

import dataclasses
import json

import numpy
import pytest
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import ranking
from scmle.evaluation.calibration import hazard
from scmle.evaluation.calibration import relevance
from scmle.evaluation.calibration import treatment
from scmle.evaluation.calibration import verdict
import scmle.evaluation.calibration.labels
from scmle.models.survival import estimators

REPLICATES = 1000
"""Seeded calibrated simulations per task in the size test."""

MARGIN = stats.norm.ppf(0.999) * numpy.sqrt(
    verdict.LEVEL * (1 - verdict.LEVEL) / REPLICATES
)
"""Monte Carlo allowance on the measured size: a one-sided 99.9% binomial
(normal) margin, so a test of exact size `LEVEL` fails this check once in a
thousand seeds; with 1,000 replicates it is about 2.1 percentage points."""


class TestTaskCalibration:
    """The task calibration tests."""

    @staticmethod
    def levels(rows=4000, seed=0, shift=0.0):
        """Ordinal truth drawn from known probabilities; `shift` biases them."""
        rng = numpy.random.default_rng(seed)
        latent = rng.normal(size=rows)
        edges = numpy.array([-0.5, 0.7])
        below = special.expit(edges[None, :] - latent[:, None])
        cumulative = numpy.column_stack([below, numpy.ones(rows)])
        probabilities = numpy.diff(
            numpy.column_stack([numpy.zeros(rows), cumulative]), axis=1
        )
        draw = rng.random(rows)
        truth = (draw[:, None] > cumulative).sum(axis=1)
        biased = special.expit(edges[None, :] + shift - latent[:, None])
        stated = numpy.diff(
            numpy.column_stack([numpy.zeros(rows), biased, numpy.ones(rows)]),
            axis=1,
        )
        return truth, stated if shift else probabilities

    def test_group_statistics_follow_the_chi_square_formula(self):
        groups = (
            verdict.Group(count=10, predicted=0.2, observed=0.3, variance=0.01),
            verdict.Group(count=30, predicted=0.5, observed=0.4, variance=0.04),
        )

        check = verdict.Check(subject="demo", groups=groups)

        assert check.tested is True
        assert check.statistic == pytest.approx(1.0 + 0.25)
        assert check.freedom == 2
        assert check.pvalue == pytest.approx(stats.chi2.sf(1.25, 2))
        assert check.error == pytest.approx((10 * 0.1 + 30 * 0.1) / 40)

    def test_a_check_without_groups_is_untested_and_never_supports_a_claim(
        self,
    ):
        check = verdict.Check(subject="empty", groups=())
        claim = verdict.Claim(
            task=tasks.Task.ORDINAL, statement="statement", checks=(check,)
        )

        assert check.tested is False
        assert numpy.isnan(check.pvalue)
        assert claim.supported is False

    def test_partition_merges_short_groups_into_their_neighbour(self):
        order = numpy.arange(10)

        found = verdict.Check.partition(order, (numpy.ones(10),), 3, 4)

        assert [list(group) for group in found] == [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8, 9],
        ]

    def test_partition_finds_nothing_when_the_whole_sample_is_too_small(self):
        found = verdict.Check.partition(numpy.arange(4), (numpy.ones(4),), 5, 2)

        assert found == []

    def test_bernoulli_groups_use_the_exact_null_variance(self):
        probability = numpy.repeat([0.6, 0.2], 5)
        outcome = numpy.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1])

        check = verdict.Check.bernoulli(
            "pair", probability, outcome, expected=1.0, groups=2
        )

        assert check.groups == (
            verdict.Group(
                count=5,
                predicted=pytest.approx(0.2),
                observed=0.2,
                variance=pytest.approx(0.032),
            ),
            verdict.Group(
                count=5,
                predicted=pytest.approx(0.6),
                observed=0.8,
                variance=pytest.approx(0.048),
            ),
        )
        assert check.statistic == pytest.approx(0.04 / 0.048)
        assert check.freedom == 2

    def test_calibrated_ordinal_probabilities_support_the_claim(self):
        truth, probabilities = self.levels()

        claim = scmle.evaluation.calibration.labels.Labels(
            truth=truth, probabilities=probabilities
        ).ordinal()

        assert claim.task is tasks.Task.ORDINAL
        assert [check.subject for check in claim.checks] == [
            "level <= 0",
            "level <= 1",
        ]
        assert all(check.tested for check in claim.checks)
        assert claim.threshold == pytest.approx(verdict.LEVEL / 2)
        assert claim.supported is True
        assert claim.statement == verdict.STATEMENTS[tasks.Task.ORDINAL]

    def test_shifted_ordinal_probabilities_are_rejected(self):
        truth, probabilities = self.levels(shift=0.6)

        claim = scmle.evaluation.calibration.labels.Labels(
            truth=truth, probabilities=probabilities
        ).ordinal()

        assert claim.supported is False
        assert min(check.pvalue for check in claim.checks) < claim.threshold

    def test_ordinal_rejects_rows_that_do_not_sum_to_one(self):
        with pytest.raises(errors.InputError, match="sum to one"):
            scmle.evaluation.calibration.labels.Labels(
                truth=numpy.array([0, 1]), probabilities=numpy.full((2, 3), 0.5)
            ).ordinal()

    def test_ordinal_rejects_a_level_outside_the_columns(self):
        with pytest.raises(errors.InputError, match="level"):
            scmle.evaluation.calibration.labels.Labels(
                truth=numpy.array([0, 3]),
                probabilities=numpy.full((2, 3), 1 / 3),
            ).ordinal()

    def test_multilabel_checks_each_label_and_spots_the_biased_one(self):
        rng = numpy.random.default_rng(3)
        probabilities = rng.uniform(0.05, 0.95, size=(5000, 2))
        truth = (rng.random((5000, 2)) < probabilities).astype(int)
        stated = probabilities.copy()
        stated[:, 1] = numpy.clip(stated[:, 1] + 0.15, 0, 1)

        fair = scmle.evaluation.calibration.labels.Labels(
            truth=truth, probabilities=probabilities
        ).multilabel(("red", "blue"))
        biased = scmle.evaluation.calibration.labels.Labels(
            truth=truth, probabilities=stated
        ).multilabel(("red", "blue"))

        assert [check.subject for check in fair.checks] == [
            "label red",
            "label blue",
        ]
        assert fair.supported is True
        assert biased.supported is False
        assert biased.checks[0].pvalue >= biased.threshold
        assert biased.checks[1].pvalue < biased.threshold

    def test_probabilities_outside_the_unit_interval_are_refused(self):
        with pytest.raises(errors.InputError, match="between 0 and 1"):
            scmle.evaluation.calibration.labels.Labels(
                truth=numpy.array([[0, 1]]),
                probabilities=numpy.array([[1.2, 0.3]]),
            ).multilabel()

    def test_multilabel_needs_one_name_per_column(self):
        with pytest.raises(errors.InputError, match="names"):
            scmle.evaluation.calibration.labels.Labels(
                truth=numpy.zeros((3, 2)), probabilities=numpy.full((3, 2), 0.5)
            ).multilabel(("only",))

    @staticmethod
    def cohort(rows=3000, seed=0):
        """Exponential event times with rate `exp(x)` and uniform censoring."""
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        rate = numpy.exp(x)
        event_time = rng.exponential(1 / rate)
        censor_time = rng.uniform(0, 3, rows)
        duration = numpy.minimum(event_time, censor_time)
        event = (event_time <= censor_time).astype(int)
        return x, rate, duration, event

    def test_the_kaplan_meier_point_and_greenwood_variance_match_by_hand(self):
        duration = numpy.array([1.0, 2.0, 2.0, 3.0, 4.0])
        event = numpy.array([1, 1, 0, 1, 0])

        estimate, variance = hazard.Hazard(
            duration=duration, event=event
        ).meier(3.0)
        curve = estimators.Curve.estimate(duration, event)

        # At-risk 5, 4, 2 with one event each: S = 4/5 * 3/4 * 1/2.
        assert estimate == pytest.approx(0.3)
        assert estimate == pytest.approx(curve.levels[curve.moments == 3.0][0])
        greenwood = 0.3**2 * (1 / (5 * 4) + 1 / (4 * 3) + 1 / (2 * 1))
        assert variance == pytest.approx(greenwood)
        assert hazard.Hazard(duration=duration, event=event).meier(0.5) == (
            1.0,
            0.0,
        )

    def test_true_survival_curves_support_the_claim_at_each_horizon(self):
        rate, duration, event = self.cohort()[1:]
        times = numpy.array([0.3, 0.7, 1.2])
        curve = numpy.exp(-numpy.outer(rate, times))

        claim = hazard.Hazard.observe(duration, event).claim(curve, times)

        assert [check.subject for check in claim.checks] == [
            "horizon 0.3",
            "horizon 0.7",
            "horizon 1.2",
        ]
        assert claim.supported is True

    def test_survival_curves_that_halve_the_hazard_are_rejected(self):
        rate, duration, event = self.cohort()[1:]
        times = numpy.array([0.3, 0.7, 1.2])
        curve = numpy.exp(-numpy.outer(rate / 2, times))

        claim = hazard.Hazard.observe(duration, event).claim(curve, times)

        assert claim.supported is False

    def test_survival_defaults_to_the_event_time_quartiles(self):
        duration, event = self.cohort()[2:]
        times = hazard.Hazard.observe(duration, event).quartiles()
        expected = numpy.quantile(duration[event == 1], [0.25, 0.5, 0.75])

        assert numpy.allclose(times, expected)

    def test_a_fitted_cox_model_is_calibrated_on_fresh_rows(self):
        x = self.cohort(rows=6000, seed=1)[0]
        duration, event = self.cohort(rows=6000, seed=1)[2:]
        model = estimators.Hazards(penalty=1e-3).fit(
            x[:3000, None], duration[:3000], event[:3000]
        )
        times = hazard.Hazard.observe(duration[3000:], event[3000:]).quartiles()
        curve = model.predict_survival(x[3000:, None], times)

        claim = hazard.Hazard.observe(duration[3000:], event[3000:]).claim(
            curve, times
        )

        assert claim.supported is True

    def test_survival_refuses_a_curve_of_the_wrong_width(self):
        duration, event = self.cohort(rows=50)[2:]
        with pytest.raises(errors.InputError, match="column per horizon"):
            hazard.Hazard.observe(duration, event).claim(
                numpy.ones((50, 2)), numpy.array([1.0])
            )

    @staticmethod
    def queries(count=300, size=12, seed=0, link=special.expit):
        """Queries whose relevance depends on the score through `link`."""
        rng = numpy.random.default_rng(seed)
        scores = rng.normal(scale=2.0, size=count * size)
        relevant = (rng.random(count * size) < link(scores)).astype(int)
        labels = numpy.repeat(numpy.arange(count), size)
        return scores, relevant, labels

    def test_logistic_relevance_scores_are_calibrated_after_platt_scaling(self):
        scores, relevant, labels = self.queries()

        claim = relevance.Relevance.observe(relevant, scores, labels).claim()

        assert [check.subject for check in claim.checks] == ["relevance >= 1"]
        assert claim.supported is True

    def test_scores_with_a_non_monotone_link_cannot_be_calibrated(self):
        scores, relevant, labels = self.queries(
            link=lambda s: numpy.where(numpy.abs(s) > 1.5, 0.9, 0.1)
        )

        claim = relevance.Relevance.observe(relevant, scores, labels).claim()

        assert claim.supported is False

    def test_platt_maps_scores_monotonically_to_probabilities(self):
        scores, relevant = self.queries()[:2]

        platt = relevance.Platt().fit(scores, relevant)
        mapped = platt.predict(numpy.array([-3.0, 0.0, 3.0]))

        assert numpy.all(numpy.diff(mapped) > 0)
        assert mapped[1] == pytest.approx(0.5, abs=0.05)

    def test_platt_with_one_class_predicts_that_class_share(self):
        platt = relevance.Platt().fit(numpy.arange(4.0), numpy.ones(4))

        assert numpy.array_equal(platt.predict(numpy.zeros(2)), numpy.ones(2))

    def test_reversed_scores_do_not_support_the_ranking_claim(self):
        scores, relevant, labels = self.queries()

        claim = relevance.Relevance.observe(relevant, -scores, labels).claim()

        assert claim.checks[0].tested is False
        assert claim.intervals[0].name == "gain"
        assert claim.intervals[0].upper < 0.0
        assert claim.supported is False

    def test_informative_scores_gain_ndcg_over_a_random_order(self):
        scores, relevant, labels = self.queries()

        claim = relevance.Relevance.observe(relevant, scores, labels).claim(
            draws=400
        )

        interval = claim.intervals[0]
        assert interval.null == 0.0
        assert 0.0 < interval.lower <= interval.estimate <= interval.upper

    def test_a_decreasing_platt_map_is_not_increasing(self):
        scores, relevant = self.queries()[:2]

        assert relevance.Platt().fit(scores, relevant).increasing is True
        assert relevance.Platt().fit(-scores, relevant).increasing is False
        assert (
            relevance.Platt().fit(scores, numpy.ones(len(scores))).increasing
            is False
        )

    def test_random_order_ndcg_by_hand(self):
        grades = numpy.array([2.0, 0.0, 1.0])
        discount = 1 / numpy.log2(numpy.arange(3) + 2.0)

        expected = 1.0 * discount.sum() / (2 * discount[0] + 1 * discount[1])

        assert relevance.Relevance.chance(grades) == pytest.approx(expected)

    def test_the_random_order_expectation_matches_shuffled_orders(self):
        rng = numpy.random.default_rng(4)
        grades = numpy.array([3.0, 0.0, 1.0, 0.0, 2.0, 1.0])
        labels = numpy.zeros(len(grades))
        shuffled = [
            ranking.Ndcg.measure(
                ranking.Queries(
                    relevance=grades,
                    scores=rng.permutation(len(grades)),
                    labels=labels,
                )
            )
            for draw in range(5000)
        ]

        # 5,000 shuffles put the mean within 0.01 at about five standard errors.
        assert numpy.mean(shuffled) == pytest.approx(
            relevance.Relevance.chance(grades), abs=0.01
        )

    def test_a_gain_without_scorable_queries_never_supports_the_claim(self):
        labels = numpy.repeat(numpy.arange(20), 5)

        claim = relevance.Relevance.observe(
            numpy.zeros(100), numpy.arange(100.0), labels
        ).claim()

        assert numpy.isnan(claim.intervals[0].lower)
        assert claim.supported is False

    def test_negative_relevance_grades_are_refused(self):
        with pytest.raises(errors.InputError, match="negative"):
            relevance.Relevance.observe(
                numpy.array([-1.0, 1.0]), numpy.ones(2), [0, 1]
            ).claim()

    def test_ranking_with_one_query_cannot_be_tested(self):
        scores, relevant = self.queries(count=1, size=200)[:2]

        claim = relevance.Relevance.observe(
            relevant, scores, numpy.zeros(200)
        ).claim()

        assert claim.checks[0].tested is False
        assert claim.supported is False

    @staticmethod
    def trial(rows=6000, seed=0):
        """A randomized trial whose effect depends on the first covariate."""
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        arm = rng.integers(0, 2, rows)
        effect = 0.3 * (x > 0)
        outcome = (rng.random(rows) < 0.25 + arm * effect).astype(int)
        return outcome, arm, effect

    def test_the_true_effect_supports_the_uplift_claim_with_intervals(self):
        outcome, arm, effect = self.trial()

        claim = treatment.Uplift.observe(outcome, arm, effect).claim(draws=400)

        names = [interval.name for interval in claim.intervals]
        assert names == ["qini", "auuc"]
        qini = claim.intervals[0]
        assert qini.null == 0.0
        assert qini.lower > 0.0
        assert qini.lower <= qini.estimate <= qini.upper
        assert claim.intervals[1].null is None
        assert claim.checks[0].subject == "effect"
        assert claim.supported is True

    def test_a_random_ranking_does_not_support_the_uplift_claim(self):
        outcome, arm = self.trial()[:2]
        noise = numpy.random.default_rng(9).normal(size=len(arm))

        claim = treatment.Uplift.observe(outcome, arm, noise * 0.01).claim(
            draws=400
        )

        assert claim.intervals[0].lower <= 0.0
        assert claim.supported is False

    def test_an_effect_three_times_too_large_fails_effect_calibration(self):
        outcome, arm, effect = self.trial()

        claim = treatment.Uplift.observe(outcome, arm, effect * 3 + 0.01).claim(
            draws=200
        )

        assert claim.intervals[0].lower > 0.0
        assert claim.checks[0].pvalue < claim.threshold
        assert claim.supported is False

    def test_the_area_under_the_uplift_curve_by_hand(self):
        outcome = numpy.array([1.0, 0.0, 1.0, 0.0])
        arm = numpy.array([1, 0, 0, 1])
        score = numpy.array([4.0, 3.0, 2.0, 1.0])

        # Walked 1: no control yet (0). Walked 2: 1 - 0 = 1, times 2/4.
        # Walked 3: 1 - 0.5 = 0.5, times 3/4. Walked 4: 0.5 - 0.5 = 0.
        assert treatment.Uplift(
            outcome=outcome, arm=arm, score=score
        ).area() == pytest.approx((0 + 0.5 + 0.375 + 0) / 4)

    def test_uplift_needs_both_arms(self):
        with pytest.raises(errors.InputError, match="both arms"):
            treatment.Uplift.observe(
                numpy.ones(10), numpy.ones(10), numpy.ones(10)
            ).claim()

    def test_every_task_states_its_claim_and_the_claim_is_json_ready(self):
        truth, probabilities = self.levels(rows=200)

        claim = scmle.evaluation.calibration.labels.Labels(
            truth=truth, probabilities=probabilities
        ).ordinal()
        record = json.loads(json.dumps(dataclasses.asdict(claim)))

        assert set(verdict.STATEMENTS) == {
            tasks.Task.ORDINAL,
            tasks.Task.MULTILABEL,
            tasks.Task.SURVIVAL,
            tasks.Task.RANKING,
            tasks.Task.UPLIFT,
        }
        assert record["task"] == "ordinal"
        assert record["supported"] == claim.supported
        assert record["level"] == verdict.LEVEL

    @staticmethod
    def calibrated(task, seed):
        """One held-out claim of a calibrated model of `task`, drawn at `seed`."""
        if task is tasks.Task.ORDINAL:
            truth, probabilities = TestTaskCalibration.levels(seed=seed)
            return scmle.evaluation.calibration.labels.Labels(
                truth=truth, probabilities=probabilities
            ).ordinal()
        if task is tasks.Task.MULTILABEL:
            rng = numpy.random.default_rng(seed)
            probabilities = rng.uniform(0.05, 0.95, size=(3000, 2))
            truth = (rng.random((3000, 2)) < probabilities).astype(int)
            return scmle.evaluation.calibration.labels.Labels(
                truth=truth, probabilities=probabilities
            ).multilabel()
        if task is tasks.Task.SURVIVAL:
            rate, duration, event = TestTaskCalibration.cohort(seed=seed)[1:]
            times = numpy.array([0.3, 0.7, 1.2])
            curve = numpy.exp(-numpy.outer(rate, times))
            return hazard.Hazard.observe(duration, event).claim(curve, times)
        if task is tasks.Task.RANKING:
            scores, relevant, labels = TestTaskCalibration.queries(seed=seed)
            check = relevance.Relevance(
                grades=relevant, points=scores, labels=labels
            ).crossfit(1.0, "relevant")
            return verdict.Claim(task=task, statement="", checks=(check,))
        outcome, arm, effect = TestTaskCalibration.trial(rows=3000, seed=seed)
        return treatment.Uplift.observe(outcome, arm, effect).claim(draws=1)

    @staticmethod
    def size(task, replicates=REPLICATES):
        """Share of calibrated simulations in which some check rejects."""
        rejected = 0
        for seed in range(replicates):
            claim = TestTaskCalibration.calibrated(task, seed)
            rejected += any(
                not check.tested or check.pvalue < claim.threshold
                for check in claim.checks
            )
        return rejected / replicates

    @pytest.mark.parametrize("task", sorted(verdict.STATEMENTS, key=str))
    def test_calibrated_predictions_are_rejected_at_most_at_the_level(
        self, task
    ):
        assert self.size(task) <= verdict.LEVEL + MARGIN
