"""Pins for survivors of mutation testing in the monitoring modules.

Golden values were computed from the committed code on fixed sequences; each
test names what the mutants it kills would change. See
`tests/unit/MUTANTS_loop.md`.
"""

from fractions import Fraction
import re

import numpy
import pandas
import pytest

from scmle.assurance.robustness import shift
from scmle.decision import anytime
from scmle.monitoring import labels
from scmle.monitoring import sequential_tests
from scmle.monitoring import spending

OBS = [0.3, 0.9, 0.1, 0.7, 0.5, 0.8, 0.2, 0.6, 0.95, 0.4, 0.85, 0.15]


class TestMonitoringMutants:
    """The monitoring mutants tests."""

    # ------------------------------------------------------------- validation

    @pytest.mark.parametrize("bad", [-0.01, 1.01, numpy.nan, numpy.inf])
    def test_validate_unit_names_the_argument_and_the_range(self, bad):
        with pytest.raises(ValueError, match="x must be finite and within"):
            sequential_tests.Betting.validate(bad, "x")
        assert sequential_tests.Betting.validate([0.0, 1.0], "x").tolist() == [
            0.0,
            1.0,
        ]
        assert (
            sequential_tests.Betting.validate(0.5, "x").dtype == numpy.float64
        )

    def test_validate_unit_checks_each_side_of_the_range_on_its_own(self):
        with pytest.raises(ValueError):
            sequential_tests.Betting.validate([0.5, -0.1], "x")
        with pytest.raises(ValueError):
            sequential_tests.Betting.validate([0.5, 1.1], "x")
        with pytest.raises(ValueError):
            sequential_tests.Betting.validate([0.5, numpy.nan], "x")

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            (("sideways", 0.1), "direction must be one of"),
            (("greater", 0.0), "alpha must be strictly between 0 and 1"),
            (("greater", 1.0), "alpha must be strictly between 0 and 1"),
            (("greater", 0.1, 0.0), "cap must be strictly between 0 and 1"),
            (("greater", 0.1, 1.0), "cap must be strictly between 0 and 1"),
            (("greater", 0.1, 1.5), "cap must be strictly between 0 and 1"),
        ],
    )
    def test_betting_test_rejects_invalid_arguments_with_the_right_message(
        self, arguments, message
    ):
        with pytest.raises(ValueError, match=message):
            sequential_tests.Betting(0.4, *arguments)

    @pytest.mark.parametrize("null", [0.0, 1.0, 1.5, [0.5, 1.0], [0.0, 0.5]])
    def test_betting_test_rejects_a_null_mean_on_or_outside_the_boundary(
        self, null
    ):
        with pytest.raises(
            ValueError, match="null_mean must be strictly between"
        ):
            sequential_tests.Betting(null, "greater", 0.1)

    def test_betting_test_accepts_values_just_inside_the_boundaries(self):
        sequential_tests.Betting(0.999, "greater", 0.999, cap=0.999)
        sequential_tests.Betting(0.001, "less", 0.001, cap=0.001)

    def test_betting_test_update_names_the_observation(self):
        test = sequential_tests.Betting(0.4, "greater", 0.1)
        with pytest.raises(ValueError, match="observation must be finite"):
            test.update(2.0)

    def test_array_tests_start_at_zero_capital_and_peak(self):
        test = sequential_tests.Betting([0.2, 0.5], "less", 0.1)
        assert test.capital.tolist() == [0.0, 0.0]
        assert test.peak.tolist() == [0.0, 0.0]
        assert test.capital.shape == (2,) == test.peak.shape

    def test_a_mixture_over_an_array_null_keeps_array_state(self):
        test = sequential_tests.Mixture([0.2, 0.5], "greater", 0.1)
        assert test.peak.shape == (2,) and test.capital.shape == (2,)
        test.update(0.9)
        assert test.capital.shape == (2,)
        assert numpy.all(test.capital <= test.peak + 1e-15)

    # ---------------------------------------------------------------- golden

    def test_a_betting_test_reproduces_its_recorded_state(self):
        test = sequential_tests.Betting(0.4, "greater", 0.05)
        for value in OBS[:5]:
            test.update(value)
        record = test.encode()
        assert record["count"] == 5 and record["total"] == pytest.approx(2.5)
        assert record["deviation"] == pytest.approx(
            0.2836111111111111, rel=1e-12
        )
        assert record["log_capital"] == pytest.approx(
            0.31820956068636064, rel=1e-12
        )
        assert record["peak"] == pytest.approx(0.3519764231571782, rel=1e-12)
        assert not test.crossed and not test.surpassed
        assert test.evidence == pytest.approx(numpy.exp(record["log_capital"]))

    def test_the_less_direction_bets_the_other_way_with_its_own_cap(self):
        test = sequential_tests.Betting(0.4, "less", 0.1, cap=0.3)
        for value in OBS[:4]:
            test.update(value)
        record = test.encode()
        assert record["cap"] == 0.3 and record["direction"] == "less"
        assert record["log_capital"] == pytest.approx(
            -0.26164889540496505, rel=1e-12
        )
        assert record["peak"] == pytest.approx(0.04879016416943205, rel=1e-12)

    def test_a_betting_test_round_trips_through_its_record(self):
        test = sequential_tests.Betting(0.4, "less", 0.1, cap=0.3)
        for value in OBS[:6]:
            test.update(value)
        again = sequential_tests.Betting.decode(test.encode())
        assert again.encode() == test.encode()
        assert again.cap == 0.3 and again.alpha == 0.1
        again.update(0.5)
        test.update(0.5)
        assert again.encode() == test.encode()

    def test_the_threshold_and_crossing_use_the_level(self):
        test = sequential_tests.Betting(0.1, "greater", 0.05)
        assert test.threshold == pytest.approx(numpy.log(20.0))
        for ignored in range(60):
            test.update(1.0)
        assert test.crossed and test.surpassed

    def test_a_serialized_array_test_is_refused(self):
        with pytest.raises(ValueError, match="only a single test"):
            sequential_tests.Betting([0.2, 0.5], "greater", 0.1).encode()
        with pytest.raises(ValueError, match="only a single test"):
            sequential_tests.Mixture([0.2, 0.5], "greater", 0.1).encode()

    def test_a_mixture_keeps_its_newest_terms_and_weights(self):
        test = sequential_tests.Mixture(0.4, "greater", 0.05, stride=3, terms=2)
        for value in OBS:
            test.update(value)
        record = test.encode()
        assert record["count"] == 12 and record["started"] == 4
        assert record["log_weights"] == pytest.approx(
            [-2.4849066497880004, -2.995732273553991], rel=1e-12
        )
        assert [t["count"] for t in record["inner"]] == [6, 3]
        assert record["inner"][0]["log_capital"] == pytest.approx(
            0.5303032758139856, rel=1e-12
        )
        assert record["log_capital"] == pytest.approx(
            -1.6330567875694775, rel=1e-12
        )
        assert record["peak"] == pytest.approx(0.34904781720202843, rel=1e-12)

    def test_a_mixture_adds_a_term_exactly_every_stride_observations(self):
        test = sequential_tests.Mixture(
            0.4, "greater", 0.05, stride=2, terms=64
        )
        sizes = []
        for value in OBS[:7]:
            test.update(value)
            sizes.append(len(test.inner))
        assert sizes == [1, 1, 2, 2, 3, 3, 4]
        assert test.started == 4 and test.count == 7

    def test_a_mixture_defaults_are_stride_25_and_64_terms(self):
        test = sequential_tests.Mixture(0.4, "greater", 0.05)
        assert (test.stride, test.terms) == (25, 64)
        assert test.cap == sequential_tests.DEFAULT_CAP

    @pytest.mark.parametrize(("stride", "terms"), [(0, 1), (1, 0), (-1, 5)])
    def test_a_mixture_needs_positive_stride_and_terms(self, stride, terms):
        with pytest.raises(
            ValueError, match="stride and terms must be positive"
        ):
            sequential_tests.Mixture(0.4, "greater", 0.05, stride, terms)
        sequential_tests.Mixture(0.4, "greater", 0.05, 1, 1)

    def test_a_mixture_passes_its_level_and_cap_to_every_term(self):
        test = sequential_tests.Mixture(
            0.4, "less", 0.2, stride=1, terms=3, cap=0.25
        )
        for value in OBS[:4]:
            test.update(value)
        assert {t.alpha for t in test.inner} == {0.2}
        assert {t.cap for t in test.inner} == {0.25}
        assert {t.direction for t in test.inner} == {anytime.LESS}
        assert test.threshold == pytest.approx(numpy.log(5.0))

    def test_a_mixture_round_trips_and_continues_identically(self):
        test = sequential_tests.Mixture(
            0.4, "greater", 0.05, stride=3, terms=2, cap=0.3
        )
        for value in OBS[:8]:
            test.update(value)
        again = sequential_tests.Mixture.decode(test.encode())
        assert again.encode() == test.encode()
        assert (again.started, again.cap, again.terms) == (3, 0.3, 2)
        for value in OBS[8:]:
            again.update(value)
            test.update(value)
        assert again.encode() == test.encode()

    # ------------------------------------------------------ confidence sequence

    def test_a_confidence_sequence_needs_three_points(self):
        with pytest.raises(ValueError, match="points must be at least 3"):
            sequential_tests.Confidence(0.1, points=2)
        sequential_tests.Confidence(0.1, points=3)

    def test_the_confidence_grid_sits_strictly_inside_the_unit_interval(self):
        sequence = sequential_tests.Confidence(0.1, points=9)
        assert sequence.alpha == 0.1
        assert sequence.grid.tolist() == pytest.approx(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        assert sequence.upper.alpha == pytest.approx(0.05)
        assert sequence.lower.alpha == pytest.approx(0.05)
        assert sequence.upper.direction is anytime.GREATER
        assert sequence.lower.direction is anytime.LESS
        assert sequence.upper.null.shape == (9,)

    def test_the_confidence_interval_tightens_and_never_widens(self):
        sequence = sequential_tests.Confidence(0.1, points=9)
        last = (0.0, 1.0)
        for value in [0.5, 0.55, 0.45, 0.6, 0.5, 0.52] * 10:
            low, high = sequence.update(value)
            assert last[0] - 1e-12 <= low and high <= last[1] + 1e-12
            last = (low, high)
        assert last == pytest.approx((0.4, 0.6))
        assert sequence.alive.tolist() == [False] * 4 + [True] + [False] * 4

    def test_an_emptied_confidence_sequence_reports_the_empty_interval(self):
        sequence = sequential_tests.Confidence(0.5, points=3)
        for ignored in range(80):
            sequence.update(0.0)
        assert not sequence.alive.any()
        assert sequence.interval == (1.0, 0.0)

    # ---------------------------------------------------------------- the alarm

    def test_a_risk_alarm_rejects_a_null_risk_outside_the_scale(self):
        for risk, tolerance in [
            (0.0, 0.0),
            (1.0, 0.0),
            (1.5, 0.5),
            (0.5, -0.5),
        ]:
            with pytest.raises(ValueError, match="must be in \\(0, scale\\)"):
                sequential_tests.Tripwire(risk, tolerance, 0.05)
        sequential_tests.Tripwire(0.9, 0.09, 0.05)
        sequential_tests.Tripwire(0.1, 0.05, 0.05, scale=2.0)

    def test_a_risk_alarm_clips_and_scales_each_mean_loss(self):
        alarm = sequential_tests.Tripwire(0.1, 0.05, 0.05, scale=2.0)
        for value in [0.3, 0.1, 1.9, 0.5, 2.5, -1.0]:
            alarm.update(value)
        assert alarm.test.count == 6
        assert alarm.test.capital == pytest.approx(2.358465318891925, rel=1e-12)
        assert alarm.test.null == pytest.approx(0.075)

    def test_a_risk_alarm_round_trips_with_its_scale_and_null(self):
        alarm = sequential_tests.Tripwire(0.1, 0.05, 0.05, scale=2.0)
        for value in [0.3, 0.1, 1.9]:
            alarm.update(value)
        again = sequential_tests.Tripwire.decode(alarm.encode())
        assert again.encode() == alarm.encode()
        assert again.scale == 2.0
        assert again.test.null == pytest.approx(0.075)
        again.update(1.0)
        alarm.update(1.0)
        assert again.encode() == alarm.encode()

    def test_a_risk_alarm_alarms_on_a_sustained_rise_and_stays_quiet_below(
        self,
    ):
        quiet = sequential_tests.Tripwire(0.1, 0.05, 0.05)
        loud = sequential_tests.Tripwire(0.1, 0.05, 0.05)
        assert not any(quiet.update(0.05) for ignored in range(200))
        assert any(loud.update(0.6) for ignored in range(200))

    # ------------------------------------------------------- paired e-process

    def test_a_paired_process_needs_a_margin_inside_the_scale(self):
        for scale, margin in [(1.0, 1.0), (1.0, -1.0), (0.0, 0.0), (-1.0, 0.0)]:
            with pytest.raises(ValueError, match="margin must lie strictly"):
                sequential_tests.Comparison(margin, 0.05, scale)
        sequential_tests.Comparison(0.99, 0.05)
        sequential_tests.Comparison(-0.99, 0.05)
        sequential_tests.Comparison(0.0, 0.05, 1e-9)

    def test_a_paired_process_maps_gaps_to_unit_bets_through_the_scale(self):
        process = sequential_tests.Comparison(0.1, 0.05, scale=2.0)
        assert process.test.null == pytest.approx(0.525)
        for gap in [0.5, -1.0, 2.0, 0.1]:
            process.ingest(gap)
        assert process.evidence == pytest.approx(0.5870451355145232, rel=1e-12)
        assert process.test.count == 4
        assert process.margin == 0.1 and process.scale == 2.0

    def test_paired_losses_are_compared_as_first_minus_second(self):
        process = sequential_tests.Comparison(0.0, 0.05)
        process.update(numpy.array([0.5, 1.0]), numpy.array([0.0, 0.5]))
        assert process.evidence == pytest.approx(0.625, rel=1e-12)

    @pytest.mark.parametrize(
        ("first", "second"), [([0.5], [0.5, 0.5]), ([], []), ([0.5], [2.0])]
    )
    def test_misaligned_empty_or_out_of_range_pairs_are_refused(
        self, first, second
    ):
        with pytest.raises(ValueError):
            sequential_tests.Comparison(0.0, 0.05).update(first, second)

    def test_a_single_pair_is_enough_and_names_both_losses(self):
        sequential_tests.Comparison(0.0, 0.05).update([0.5], [0.2])
        with pytest.raises(ValueError, match="champion_loss must be finite"):
            sequential_tests.Comparison(0.0, 0.05).update([2.0], [0.5])
        with pytest.raises(ValueError, match="other_loss must be finite"):
            sequential_tests.Comparison(0.0, 0.05).update([0.5], [2.0])

    def test_a_gap_may_sit_exactly_on_the_scale_but_not_beyond(self):
        process = sequential_tests.Comparison(0.0, 0.05, scale=2.0)
        process.ingest(2.0)
        process.ingest(-2.0)
        for gap in (2.0 + 1e-6, numpy.nan, numpy.inf):
            with pytest.raises(ValueError, match="gap must be finite"):
                process.ingest(gap)

    def test_update_returns_whether_the_process_crossed(self):
        process = sequential_tests.Comparison(0.0, 0.2)
        crossed = [process.ingest(0.9) for ignored in range(40)]
        assert crossed[-1] is True and process.crossed is True
        assert isinstance(crossed[0], bool)
        fresh = sequential_tests.Comparison(0.0, 0.2)
        assert fresh.ingest(0.0) is False

    def test_a_paired_process_round_trips_with_scale_and_level(self):
        process = sequential_tests.Comparison(0.1, 0.05, scale=2.0)
        for gap in [0.5, -1.0, 0.3]:
            process.ingest(gap)
        again = sequential_tests.Comparison.decode(process.encode())
        assert again.encode() == process.encode()
        assert again.scale == 2.0 and again.test.alpha == 0.05

    # ------------------------------------------------------- promotion sequence

    def test_the_promotion_sequence_orders_and_refuses_repeats(self):
        sequence = spending.Sequence("1/20")
        assert [sequence.register(name) for name in "abc"] == [1, 2, 3]
        with pytest.raises(ValueError, match="'a' is already registered"):
            sequence.register("a")
        with pytest.raises(ValueError, match="'z' was not registered"):
            sequence.decide("z", 1.0)
        with pytest.raises(ValueError, match="registration order; 'a' is next"):
            sequence.decide("b", 1.0)
        step = sequence.decide("a", 30.0)
        assert step is sequence.decisions["a"]
        assert str(step.level) == "1/40" and not step.rejected
        assert str(sequence.wealth) == "1/40"
        with pytest.raises(ValueError, match="'a' is already decided"):
            sequence.decide("a", 1.0)
        with pytest.raises(ValueError, match="registration order; 'b' is next"):
            sequence.decide("c", 1.0)
        assert sequence.decide("b", 1e9).rejected
        assert sequence.state is sequence.decisions["b"].state

    def test_the_promotion_sequence_accepts_fractions_and_floats(self):
        assert (
            spending.Sequence(0.05).config.alpha
            == spending.Sequence("1/20").config.alpha
        )

    # ------------------------------------------------------------------ labels

    def test_a_window_of_zero_is_allowed_and_a_negative_one_is_not(self):
        assert labels.Estimate.matured(2, 2, 0)
        assert not labels.Estimate.matured(3, 2, 0)
        with pytest.raises(ValueError, match="window must not be negative"):
            labels.Estimate.matured(0, 1, -1)

    def test_classify_needs_a_positive_epsilon_for_propensity_and_audit(self):
        seen = numpy.array([True, False])
        pi = numpy.array([0.5, 0.5])
        flags = numpy.array([True, False])
        assert (
            labels.Mechanism.classify(seen, pi, flags, 0.0)
            is labels.Mechanism.UNVERIFIED
        )
        assert (
            labels.Mechanism.classify(seen, pi, flags, 0.5)
            is labels.Mechanism.LOGGED_PROPENSITY
        )
        assert (
            labels.Mechanism.classify(seen, pi, flags, 0.6)
            is labels.Mechanism.AUDIT_SLICE
        )
        assert (
            labels.Mechanism.classify(seen, None, flags, 0.1)
            is labels.Mechanism.AUDIT_SLICE
        )
        assert (
            labels.Mechanism.classify(
                seen, None, numpy.array([False, False]), 0.1
            )
            is labels.Mechanism.UNVERIFIED
        )
        assert (
            labels.Mechanism.classify(seen, None, None, 0.1)
            is labels.Mechanism.UNVERIFIED
        )
        assert (
            labels.Mechanism.classify(
                seen, numpy.array([0.5, numpy.nan]), None, 0.1
            )
            is labels.Mechanism.UNVERIFIED
        )
        assert (
            labels.Mechanism.classify(
                numpy.array([True, True]), None, None, 0.0
            )
            is labels.Mechanism.COMPLETE
        )

    def test_estimates_check_alignment_range_and_report_counts(self):
        with pytest.raises(ValueError, match="aligned and non-empty"):
            labels.Estimate.weigh(
                numpy.zeros(0), numpy.zeros(0, bool), None, None, 0.0
            )
        with pytest.raises(ValueError, match="aligned and non-empty"):
            labels.Estimate.weigh(
                numpy.zeros(2), numpy.zeros(3, bool), None, None, 0.0
            )
        estimate = labels.Estimate.weigh(
            numpy.array([0.5]), numpy.array([True]), None, None, 0.0
        )
        assert (estimate.cases, estimate.labelled) == (1, 1)
        with pytest.raises(ValueError, match="propensity must be aligned"):
            labels.Estimate.weigh(
                numpy.zeros(2), numpy.ones(2, bool), numpy.ones(3), None, 0.1
            )
        with pytest.raises(ValueError, match="audit must be aligned"):
            labels.Estimate.weigh(
                numpy.zeros(2),
                numpy.ones(2, bool),
                None,
                numpy.ones(3, bool),
                0.1,
            )
        for bad in (-0.1, 1.1, numpy.nan):
            with pytest.raises(ValueError, match="finite and within"):
                labels.Estimate.weigh(
                    numpy.array([bad, 0.5]),
                    numpy.ones(2, bool),
                    None,
                    None,
                    0.0,
                )
        labels.Estimate.weigh(
            numpy.array([0.0, 1.0]), numpy.ones(2, bool), None, None, 0.0
        )

    def test_signed_estimates_allow_negative_differences_down_to_minus_the_bound(
        self,
    ):
        ok = labels.Estimate.weigh(
            numpy.array([-2.0, 2.0, 0.0]),
            numpy.ones(3, bool),
            None,
            None,
            0.0,
            bound=2.0,
            signed=True,
        )
        assert ok.mean == 0.0 and ok.scale == 2.0
        for bad in (-2.1, 2.1):
            with pytest.raises(ValueError):
                labels.Estimate.weigh(
                    numpy.array([bad]),
                    numpy.ones(1, bool),
                    None,
                    None,
                    0.0,
                    bound=2.0,
                    signed=True,
                )
        with pytest.raises(ValueError):
            labels.Estimate.weigh(
                numpy.array([-0.1]), numpy.ones(1, bool), None, None, 0.0
            )

    def test_an_unverified_batch_reports_cases_zero_labelled_and_its_bound(
        self,
    ):
        estimate = labels.Estimate.weigh(
            numpy.array([numpy.nan, numpy.nan, 0.5]),
            numpy.array([False, False, True]),
            None,
            None,
            0.0,
            bound=3.0,
        )
        assert estimate == labels.Estimate(
            mechanism=labels.Mechanism.UNVERIFIED,
            cases=3,
            labelled=0,
            mean=None,
            scaled=None,
            scale=3.0,
        )

    def test_complete_and_weighted_estimates_report_their_fields(self):
        complete = labels.Estimate.weigh(
            numpy.array([0.5, 1.0]),
            numpy.ones(2, bool),
            None,
            None,
            0.0,
            bound=2.0,
        )
        assert complete == labels.Estimate(
            mechanism=labels.Mechanism.COMPLETE,
            cases=2,
            labelled=2,
            mean=0.75,
            scaled=0.375,
            scale=2.0,
        )
        loss = numpy.array([1.0, 0.0, 1.0, 0.0])
        seen = numpy.array([True, True, False, False])
        weighted = labels.Estimate.weigh(
            loss, seen, numpy.array([0.5, 0.5, 0.25, 0.25]), None, 0.25
        )
        assert weighted == labels.Estimate(
            mechanism=labels.Mechanism.LOGGED_PROPENSITY,
            cases=4,
            labelled=2,
            mean=0.5,
            scaled=0.125,
            scale=4.0,
        )
        audit = labels.Estimate.weigh(
            numpy.array([1.0, 1.0, 0.0, 0.0]),
            numpy.array([True, True, True, False]),
            None,
            numpy.array([True, False, True, False]),
            0.5,
        )
        assert audit == labels.Estimate(
            mechanism=labels.Mechanism.AUDIT_SLICE,
            cases=4,
            labelled=2,
            mean=0.5,
            scaled=0.25,
            scale=2.0,
        )

    def test_a_scaled_estimate_never_exceeds_one(self):
        estimate = labels.Estimate.weigh(
            numpy.ones(2),
            numpy.ones(2, bool),
            numpy.array([0.1, 0.1]),
            None,
            0.5,
        )
        assert estimate.scaled <= 1.0

    def test_randomization_check_reports_its_counts_and_level(self):
        flags = numpy.zeros(1000, bool)
        flags[:100] = True
        ok = labels.Uniformity.test(flags, 0.1)
        assert (ok.audited, ok.cases, ok.rate) == (100, 1000, 0.1)
        assert ok.passed and ok.p_value > 0.9
        flags[:300] = True
        bad = labels.Uniformity.test(flags, 0.1)
        assert not bad.passed and bad.p_value < 1e-6
        for rate in (0.0, 1.0):
            with pytest.raises(
                ValueError, match="rate must be strictly between"
            ):
                labels.Uniformity.test(flags, rate)
        tolerant = labels.Uniformity.test(flags, 0.1, alpha=1e-300)
        assert tolerant.passed == (tolerant.p_value > 1e-300)

    def test_the_stream_mechanism_is_the_weakest_of_its_batches(self):
        def batch(mechanism):
            return labels.Estimate(
                mechanism=mechanism,
                cases=1,
                labelled=1,
                mean=0.0,
                scaled=0.0,
                scale=1.0,
            )

        order = [
            labels.Mechanism.COMPLETE,
            labels.Mechanism.LOGGED_PROPENSITY,
            labels.Mechanism.AUDIT_SLICE,
            labels.Mechanism.UNVERIFIED,
        ]
        assert labels.Mechanism.worst([]) is labels.Mechanism.COMPLETE
        for index, weakest in enumerate(order):
            mixed = [batch(order[0]), batch(weakest), batch(order[index // 2])]
            assert labels.Mechanism.worst(mixed) is weakest
        assert (
            labels.Mechanism.worst(
                [batch(order[2]), batch(order[1]), batch(order[2])]
            )
            is order[2]
        )

    def test_permits_action_is_false_only_for_unverified(self):
        assert [m.actionable for m in labels.Mechanism] == [
            True,
            True,
            True,
            False,
        ]
        assert tuple(m.value for m in labels.Mechanism) == labels.MECHANISMS

    def test_the_feedback_verdict_threshold_is_five_percent_inclusive(self):
        class Result:
            def __init__(self, p_value):
                self.p_value = p_value

        assert (
            labels.Loop(rate=0.3, check=Result(0.05)).verdict == "loop_detected"
        )
        assert (
            labels.Loop(rate=0.3, check=Result(0.0501)).verdict
            == "no_loop_detected"
        )
        assert (
            labels.Loop(rate=0.3, check=Result(None)).verdict
            == "no_loop_detected"
        )
        assert labels.Loop(rate=0.3, check=None).verdict == labels.UNVERIFIED
        assert (
            labels.Loop(rate=0.0, check=Result(0.0)).verdict
            == labels.UNVERIFIED
        )
        assert "randomized bypass slice" in labels.FEEDBACK_UNVERIFIED

    # ------------------------------------------------------------ second round

    def test_a_stride_of_one_starts_a_term_on_every_observation_after_the_first(
        self,
    ):
        test = sequential_tests.Mixture(
            0.4, "greater", 0.05, stride=1, terms=64
        )
        sizes = []
        for value in OBS[:4]:
            test.update(value)
            sizes.append(len(test.inner))
        assert sizes == [1, 2, 3, 4]

    def test_array_mixtures_equal_the_scalar_mixtures_entry_by_entry(self):
        nulls = [0.2, 0.5, 0.8]
        joint = sequential_tests.Mixture(
            nulls, "greater", 0.05, stride=3, terms=3
        )
        singles = [
            sequential_tests.Mixture(null, "greater", 0.05, stride=3, terms=3)
            for null in nulls
        ]
        for value in OBS:
            joint.update(value)
            for single in singles:
                single.update(value)
        assert joint.capital.tolist() == pytest.approx(
            [float(single.capital) for single in singles], rel=1e-12
        )
        assert joint.peak.tolist() == pytest.approx(
            [float(single.peak) for single in singles], rel=1e-12
        )

    def test_a_grid_point_stays_out_after_its_capital_falls_back(self):
        sequence = sequential_tests.Confidence(0.1, points=9)
        last = (0.0, 1.0)
        emptied = False
        for value in [0.0] * 40 + [1.0] * 200:
            low, high = sequence.update(value)
            emptied = emptied or not sequence.alive.any()
            assert (low, high) == (1.0, 0.0) or (
                last[0] - 1e-12 <= low and high <= last[1] + 1e-12
            )
            if (low, high) != (1.0, 0.0):
                last = (low, high)
        assert emptied

    def test_a_round_trip_with_a_small_scale_rebuilds_the_same_alarm(self):
        alarm = sequential_tests.Tripwire(0.1, 0.05, 0.05, scale=0.2)
        for value in [0.02, 0.15, 0.19]:
            alarm.update(value)
        again = sequential_tests.Tripwire.decode(alarm.encode())
        assert again.encode() == alarm.encode()
        unit = sequential_tests.Tripwire(0.1, 0.05, 0.05)
        assert (
            sequential_tests.Tripwire.decode(unit.encode()).encode()
            == unit.encode()
        )

    def test_a_gap_a_hair_beyond_the_scale_is_still_within_the_tolerance(self):
        process = sequential_tests.Comparison(0.0, 0.05, scale=2.0)
        process.ingest(2.0 + 1e-12)
        process.ingest(-2.0 - 1e-12)
        assert process.test.count == 2

    def test_a_propensity_one_epsilon_below_the_floor_is_still_logged(self):
        seen = numpy.array([True, False])
        floor = 0.5 - 1e-12
        mechanism = labels.Mechanism.classify(
            seen, numpy.array([floor, 0.5]), None, 0.5
        )
        assert mechanism is labels.Mechanism.LOGGED_PROPENSITY
        below = labels.Mechanism.classify(
            seen, numpy.array([0.5 - 1e-9, 0.5]), None, 0.5
        )
        assert below is labels.Mechanism.UNVERIFIED

    def test_unobserved_losses_never_enter_the_weighted_total(self):
        seen = numpy.array([True, False, True])
        weighted = labels.Estimate.weigh(
            numpy.array([0.5, numpy.nan, 0.25]),
            seen,
            numpy.array([0.5, 0.5, 0.5]),
            None,
            0.5,
        )
        assert weighted.mean == pytest.approx((1.0 + 0.5) / 3)

    def test_randomization_is_judged_strictly_above_the_level(self):
        flags = numpy.zeros(200, bool)
        flags[:30] = True
        p_value = labels.Uniformity.test(flags, 0.1).p_value
        assert not labels.Uniformity.test(flags, 0.1, alpha=p_value).passed
        assert labels.Uniformity.test(flags, 0.1, alpha=p_value / 2).passed

    def test_the_bypass_test_passes_its_permutations_and_level_on(self):
        rng = numpy.random.default_rng(0)
        bypass = pandas.DataFrame({"z": rng.normal(size=60)})
        model = pandas.DataFrame({"z": rng.normal(0.3, 1, size=60)})
        default = shift.Kernel(seed=1, permutations=199, alpha=0.05).test(
            model, bypass
        )
        few = shift.Kernel(seed=1, permutations=19, alpha=0.05).test(
            model, bypass
        )
        loose = shift.Kernel(seed=1, permutations=199, alpha=0.999).test(
            model, bypass
        )
        assert default.p_value * 200 == pytest.approx(
            round(default.p_value * 200)
        )
        assert few.p_value * 20 == pytest.approx(round(few.p_value * 20))
        assert default.decision != loose.decision

    # ----------------------------------------------- exact messages and dtypes

    @staticmethod
    def raises_exactly(message, call):
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            call()

    def test_every_error_message_is_exact(self):
        self.raises_exactly(
            "alpha must be strictly between 0 and 1",
            lambda: sequential_tests.Betting(0.4, "greater", 1.0),
        )
        self.raises_exactly(
            "cap must be strictly between 0 and 1",
            lambda: sequential_tests.Betting(0.4, "greater", 0.1, 1.0),
        )
        self.raises_exactly(
            "null_mean must be strictly between 0 and 1",
            lambda: sequential_tests.Betting(1.0, "greater", 0.1),
        )
        self.raises_exactly(
            "only a single test can be serialized",
            lambda: sequential_tests.Betting(
                [0.2, 0.4], "greater", 0.1
            ).encode(),
        )
        self.raises_exactly(
            "only a single test can be serialized",
            lambda: sequential_tests.Mixture(
                [0.2, 0.4], "greater", 0.1
            ).encode(),
        )
        self.raises_exactly(
            "stride and terms must be positive",
            lambda: sequential_tests.Mixture(0.4, "greater", 0.1, 0),
        )
        self.raises_exactly(
            "points must be at least 3",
            lambda: sequential_tests.Confidence(0.1, points=2),
        )
        self.raises_exactly(
            "reference_risk + tolerance must be in (0, scale)",
            lambda: sequential_tests.Tripwire(1.0, 0.0, 0.05),
        )
        self.raises_exactly(
            "margin must lie strictly within (-scale, scale)",
            lambda: sequential_tests.Comparison(1.0, 0.05),
        )
        self.raises_exactly(
            "paired losses must be non-empty and aligned",
            lambda: sequential_tests.Comparison(0.0, 0.05).update(
                [0.5], [0.5, 0.5]
            ),
        )
        self.raises_exactly(
            "gap must be finite and within [-scale, scale]",
            lambda: sequential_tests.Comparison(0.0, 0.05).ingest(2.0),
        )
        self.raises_exactly(
            "window must not be negative",
            lambda: labels.Estimate.matured(0, 0, -1),
        )
        self.raises_exactly(
            "loss and observed must be aligned and non-empty",
            lambda: labels.Estimate.weigh(
                numpy.zeros(2), numpy.ones(3, bool), None, None, 0.0
            ),
        )
        self.raises_exactly(
            "propensity must be aligned with the cases",
            lambda: labels.Estimate.weigh(
                numpy.zeros(2), numpy.ones(2, bool), numpy.ones(3), None, 0.1
            ),
        )
        self.raises_exactly(
            "audit must be aligned with the cases",
            lambda: labels.Estimate.weigh(
                numpy.zeros(2),
                numpy.ones(2, bool),
                None,
                numpy.ones(3, bool),
                0.1,
            ),
        )
        self.raises_exactly(
            "observed losses must be finite and within [0, bound]",
            lambda: labels.Estimate.weigh(
                numpy.array([2.0]), numpy.ones(1, bool), None, None, 0.0
            ),
        )
        self.raises_exactly(
            "rate must be strictly between 0 and 1",
            lambda: labels.Uniformity.test(numpy.ones(3, bool), 1.0),
        )
        self.raises_exactly(
            "x must be finite and within [0, 1]",
            lambda: sequential_tests.Betting.validate(2, "x"),
        )

    def test_inputs_are_converted_to_floats_and_masks_to_booleans(self):
        assert (
            sequential_tests.Betting.validate([0, 1], "x").dtype
            == numpy.float64
        )
        test = sequential_tests.Betting(Fraction(2, 5), "greater", 0.1)
        assert test.null.dtype == numpy.float64
        assert sequential_tests.Mixture(
            Fraction(2, 5), "greater", 0.1
        ).null.dtype == (numpy.float64)
        estimate = labels.Estimate.weigh(
            numpy.array([1.0, 0.0, 0.5]), [1, 1, 1], None, None, 0.0
        )
        assert estimate.labelled == 3 and estimate.mean == pytest.approx(0.5)
