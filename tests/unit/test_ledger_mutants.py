"""Exact-value and exact-message tests that pin the ledger's arithmetic.

Each test here exists because a mutation of the code (a flipped comparison,
a changed constant, a dropped argument or a renamed field) survived the
broader tests. They check numbers worked out by hand or by scipy and the
literal text of validation errors.
"""

from fractions import Fraction
import re

import numpy
import pandas
import pytest
from scipy import stats

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import multiplicity
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.budget

ALPHA = Fraction(1, 10)


class TestLedgerMutants:
    """The ledger mutants tests."""

    @staticmethod
    def raises(error, message):
        """`pytest.raises` that matches the whole message."""
        return pytest.raises(error, match=f"^{re.escape(message)}$")

    # --- online_fdr -----------------------------------------------------------

    def test_validation_messages_are_exact(self):
        with self.raises(ValueError, "horizon must be at least 1"):
            online_fdr.Discount(horizon=0)
        with self.raises(ValueError, "index must be at least 1"):
            online_fdr.Discount().weight(0)
        with self.raises(ValueError, "count must be non-negative"):
            online_fdr.Discount().cumulative(-1)
        with self.raises(ValueError, "evidence needs a p-value or an e-value"):
            online_fdr.Evidence()
        with self.raises(ValueError, "p must be within [0, 1]"):
            online_fdr.Evidence(p=2.0)
        with self.raises(ValueError, "e must be a finite number"):
            online_fdr.Evidence(e=float("inf"))
        with self.raises(ValueError, "e must be non-negative"):
            online_fdr.Evidence(e=-1.0)
        with self.raises(ValueError, "p must be within [0, 1]"):
            online_fdr.Calibrator().calibrate(-0.1)
        with self.raises(ValueError, "kappa must be a finite number"):
            online_fdr.Calibrator(kappa=float("nan")).calibrate(0.5)
        with self.raises(ValueError, "kappa must be strictly between 0 and 1"):
            online_fdr.Calibrator(kappa=1.0).calibrate(0.5)
        with self.raises(ValueError, "alpha must be within [0, 1]"):
            online_fdr.Lond(2)
        with self.raises(ValueError, "kappa must be a finite number"):
            online_fdr.Lond(ALPHA, kappa=float("nan"))
        with self.raises(ValueError, "kappa must be strictly between 0 and 1"):
            online_fdr.Lond(ALPHA, kappa=0.0)
        with self.raises(ValueError, "w0 must be within [0, 1]"):
            online_fdr.Lord(ALPHA, w0=2)
        with self.raises(ValueError, "w0 must be within [0, alpha]"):
            online_fdr.Lord(ALPHA, w0=Fraction(1, 5))
        with self.raises(ValueError, "lambda must be a finite number"):
            online_fdr.Saffron(ALPHA, lam=float("nan"))
        with self.raises(ValueError, "lambda must be strictly between 0 and 1"):
            online_fdr.Saffron(ALPHA, lam=1)
        with self.raises(ValueError, "unexpected or missing rule fields"):
            online_fdr.Settings.decode({"rule": "e-lond"})
        with self.raises(
            ValueError,
            "rule must be one of ('e-lond', 'lord++', 'saffron', 'e-bh', "
            "'alpha-spending', 'unadjusted', 'e-value')",
        ):
            online_fdr.Settings(rule="x", alpha=ALPHA)
        with self.raises(ValueError, "lord++ needs a p-value"):
            online_fdr.Lord(ALPHA).step(
                online_fdr.State(), online_fdr.Evidence(e=1.0)
            )

    def test_config_parse_errors_name_the_field(self):
        good = online_fdr.Settings(
            rule=online_fdr.SAFFRON, alpha=ALPHA, w0=Fraction(1, 25)
        ).encode()
        for field, label in (
            ("alpha", "alpha"),
            ("w0", "w0"),
            ("lambda", "lambda"),
        ):
            bad = {**good, field: "not-a-fraction"}
            with self.raises(
                ValueError, f"{label}: invalid fraction 'not-a-fraction'"
            ):
                online_fdr.Settings.decode(bad)

    def test_alpha_one_is_a_valid_level(self):
        rule = online_fdr.Lond(1)
        assert rule.alpha == 1
        assert online_fdr.Lord(1).w0 == Fraction(1, 2)

    def test_only_saffron_reports_candidates(self):
        items = [online_fdr.Evidence(p=0.0)]
        elond = online_fdr.Lond(ALPHA).step(
            online_fdr.State(), online_fdr.Evidence(p=0.0)
        )
        lord = online_fdr.Lord(ALPHA).step(online_fdr.State(), items[0])
        assert elond.candidate is False and lord.candidate is False
        assert (
            online_fdr.Saffron(ALPHA)
            .step(online_fdr.State(), items[0])
            .candidate
            is True
        )

    def test_saffron_boundary_and_wealth_by_hand(self):
        rule = online_fdr.Saffron(
            Fraction(1, 4)
        )  # W_0 = 1/8; first level = (1/2)(1/8)(1/2)
        level = rule.level(online_fdr.State())
        assert level == Fraction(1, 32)
        assert (
            rule.step(
                online_fdr.State(), online_fdr.Evidence(p=1 / 32)
            ).rejected
            is True
        )
        assert (
            rule.step(
                online_fdr.State(), online_fdr.Evidence(p=1 / 32 * 1.001)
            ).rejected
            is False
        )
        # One rejected candidate at lambda = 2/5: credit = W_0 + (alpha - W_0).
        custom = online_fdr.Saffron(ALPHA, lam=Fraction(2, 5))
        step = custom.step(online_fdr.State(), online_fdr.Evidence(p=0.0))
        assert step.wealth_after == Fraction(3, 5) * ALPHA - 0
        assert step.wealth_before == Fraction(3, 5) * Fraction(1, 20)
        # A non-candidate spends its level: wealth falls by exactly that level.
        plain = online_fdr.Saffron(ALPHA)
        miss = plain.step(online_fdr.State(), online_fdr.Evidence(p=0.9))
        assert miss.wealth_before - miss.wealth_after == miss.level

    def test_config_parameters_reach_the_rule(self):
        elond = online_fdr.Settings(
            rule=online_fdr.ELOND, alpha=ALPHA, horizon=4, kappa=0.25
        ).build()
        assert elond.calibrator.kappa == 0.25 and elond.discount.horizon == 4
        assert elond.level(online_fdr.State()) == ALPHA / 4
        lord = online_fdr.Settings(
            rule=online_fdr.LORD_PLUS_PLUS,
            alpha=ALPHA,
            horizon=4,
            w0=Fraction(1, 100),
        ).build()
        assert lord.w0 == Fraction(1, 100) and lord.discount.horizon == 4
        assert lord.level(online_fdr.State()) == Fraction(1, 100) / 4
        saffron = online_fdr.Settings(
            rule=online_fdr.SAFFRON,
            alpha=ALPHA,
            horizon=4,
            w0=Fraction(1, 100),
            lam=Fraction(1, 5),
        ).build()
        assert saffron.lam == Fraction(1, 5) and saffron.w0 == Fraction(1, 100)
        assert saffron.discount.horizon == 4
        assert (
            saffron.level(online_fdr.State())
            == Fraction(4, 5) * Fraction(1, 100) / 4
        )

    def test_calibrator_exact_and_general_forms(self):
        assert online_fdr.Calibrator(kappa=0.5).calibrate(0.25) == 1.0
        assert online_fdr.Calibrator(kappa=0.5).calibrate(0.0625) == 2.0
        assert online_fdr.Calibrator(kappa=0.25).calibrate(
            0.5
        ) == pytest.approx(0.25 * 0.5**-0.75)

    # --- multiplicity -----------------------------------------------------------

    def test_adjustment_carries_its_rule_and_level(self):
        full = multiplicity.Adjustment.compute(
            [0.001, 0.2],
            scmle.assurance.ledger.budget.Correction.BH,
            Fraction(1, 20),
        )
        assert (
            full.rule is scmle.assurance.ledger.budget.Correction.BH
            and full.alpha == Fraction(1, 20)
        )
        empty = multiplicity.Adjustment.compute(
            [], scmle.assurance.ledger.budget.Correction.HOLM, Fraction(1, 10)
        )
        assert (
            empty.rule is scmle.assurance.ledger.budget.Correction.HOLM
            and empty.alpha == Fraction(1, 10)
        )
        assert empty.adjusted == ()

    def test_a_single_hypothesis_family(self):
        for rule in scmle.assurance.ledger.budget.Correction:
            out = multiplicity.Adjustment.compute([0.04], rule, Fraction(1, 20))
            assert out.rejected == (True,)
            assert out.adjusted == (0.04,)
            assert multiplicity.Adjustment.compute(
                [0.06], rule, Fraction(1, 20)
            ).rejected == (False,)

    def test_holm_adjusted_values_are_monotone_in_the_rank(self):
        out = multiplicity.Adjustment.compute(
            [0.02, 0.021],
            scmle.assurance.ledger.budget.Correction.HOLM,
            Fraction(1, 20),
        )
        assert out.adjusted == (0.04, 0.04)
        assert multiplicity.Adjustment.compute(
            [0.021, 0.02],
            scmle.assurance.ledger.budget.Correction.HOLM,
            Fraction(1, 20),
        ).adjusted == (
            0.04,
            0.04,
        )

    def test_multiplicity_messages_are_exact(self):
        with self.raises(ValueError, "rule must be a Correction"):
            multiplicity.Adjustment.compute([0.1], "bh", Fraction(1, 20))  # type: ignore[arg-type]
        with self.raises(ValueError, "alpha must be strictly between 0 and 1"):
            multiplicity.Adjustment.compute(
                [0.1], scmle.assurance.ledger.budget.Correction.BH, Fraction(1)
            )
        with self.raises(ValueError, "p-value must be within [0, 1]"):
            multiplicity.Adjustment.compute(
                [1.5],
                scmle.assurance.ledger.budget.Correction.BH,
                Fraction(1, 20),
            )
        assert (
            multiplicity.Yekutieli().factor(0) == 0
            and multiplicity.Yekutieli().factor(1) == 1
        )

    # --- controls ---------------------------------------------------------------

    def test_the_quantile_index_is_exact_when_q_times_b_plus_one_is_an_integer(
        self,
    ):
        assert controls.Quantile().rank(99) == 94  # 0.95 * 100 = 95 -> the 95th
        assert controls.Quantile().percentile(tuple(range(99))) == 94
        assert (
            controls.Quantile().rank(100) == 95
        )  # ceil(95.95) = 96 -> the 96th

    @pytest.mark.parametrize(
        ("size", "confidence", "expected"),
        [
            (20, 0.9, (16, 19)),
            (40, 0.9, (35, 39)),
            (99, 0.9, (89, 97)),
            (100, 0.9, (90, 98)),
            (40, 0.5, (36, 39)),
            (100, 0.5, (93, 97)),
        ],
    )
    def test_percentile_interval_values(self, size, confidence, expected):
        # Expected values come from scipy's binom.ppf(tail, B, 0.95) and
        # binom.ppf(1 - tail, B, 0.95) + 1, mapped to order statistics (counts
        # equal to their rank, 0-based) and clipped to the range.
        assert (
            controls.Quantile(confidence=confidence).bracket(tuple(range(size)))
            == expected
        )

    def test_percentile_interval_ignores_the_input_order(self):
        counts = tuple(range(40))
        assert controls.Quantile().bracket(
            counts[::-1]
        ) == controls.Quantile().bracket(counts)
        with self.raises(ValueError, "counts must not be empty"):
            controls.Quantile().bracket(())
        with self.raises(ValueError, "counts must not be empty"):
            controls.Quantile().percentile(())

    def test_permute_within_moves_values_inside_every_stratum(self):
        values = numpy.arange(60.0)
        strata = numpy.repeat([0, 1, 2], 20)
        moved = {0: False, 1: False, 2: False}
        for seed in range(5):
            out = controls.Shuffle(
                rng=numpy.random.default_rng(seed), strata=strata
            ).permute(values)
            for label in moved:
                inside = strata == label
                assert sorted(out[inside]) == sorted(values[inside])
                moved[label] |= not numpy.array_equal(
                    out[inside], values[inside]
                )
        assert all(
            moved.values()
        )  # a cut at the wrong place would pin a stratum

    def test_permute_within_accepts_unsorted_labels(self):
        values = numpy.arange(12.0)
        strata = numpy.array([2, 0, 1, 0, 2, 1, 0, 1, 2, 0, 1, 2])
        out = controls.Shuffle(
            rng=numpy.random.default_rng(3), strata=strata
        ).permute(values)
        for label in (0, 1, 2):
            assert sorted(out[strata == label]) == sorted(
                values[strata == label]
            )

    def test_block_labels_are_integers(self):
        labels = controls.Shuffle.block(numpy.arange(10.0), 5)
        assert labels.dtype.kind == "i"
        assert list(labels) == [0] * 5 + [1] * 5

    def test_control_messages_are_exact(self):
        with self.raises(ValueError, "block_size must be at least 2"):
            controls.Shuffle.block(numpy.arange(4.0), 1)
        with self.raises(ValueError, "observed must be non-negative"):
            controls.Control.summarize("x", "strata", -1, (0,) * 20)
        with self.raises(ValueError, "b must be at least 20"):
            controls.Control.placebo(
                lambda f, t: 0,
                pandas.DataFrame({"a": [1.0, 2.0]}),
                pandas.Series([1.0, 2.0]),
                observed=0,
                b=5,
                seed=0,
                strata=None,
            )
        with self.raises(ValueError, "b must be at least 20"):
            controls.Control.resample(
                lambda f, t: 0,
                pandas.DataFrame({"a": [1.0, 2.0]}),
                pandas.Series([1.0, 2.0]),
                observed=0,
                b=5,
                seed=0,
            )
        with self.raises(ValueError, "strata needs one label per row"):
            controls.Shuffle(
                rng=numpy.random.default_rng(), strata=numpy.array([0, 1])
            ).permute(numpy.arange(3.0))

    def test_result_dictionary_keys_and_round_trip_with_exceeds_true(self):
        result = controls.Control.summarize(
            "permuted_target", "strata", 4, (0,) * 20
        )
        record = result.encode()
        assert set(record) == {
            "schema_version",
            "kind",
            "scope",
            "observed",
            "permuted",
            "b",
            "p95",
            "interval",
            "p95_interval_confidence",
            "p95_interval_achieved_confidence",
            "exceedance",
            "exceeds",
            "message",
            "note",
        }
        assert record["b"] == 20 and record["p95_interval_confidence"] == 0.9
        assert record["note"].startswith(
            "The 95th percentile is estimated from B"
        )
        assert controls.Control.decode(record) == result
        assert controls.Control.decode(record).exceeds is True

    def test_default_random_streams_are_the_documented_ones(self):
        features = pandas.DataFrame({"a": numpy.arange(30.0)})
        target = pandas.Series(numpy.arange(30.0))

        def count(frame, shuffled):
            return int(shuffled.iloc[0] % 5)

        default = controls.Control.placebo(
            count, features, target, observed=3, b=25, seed=4, strata=None
        )
        named = controls.Control.placebo(
            count,
            features,
            target,
            observed=3,
            b=25,
            seed=4,
            strata=None,
            component="ledger.control.permuted_target",
        )
        other = controls.Control.placebo(
            count,
            features,
            target,
            observed=3,
            b=25,
            seed=4,
            strata=None,
            component="somewhere.else",
        )
        assert default == named and default.permuted != other.permuted

        def count_columns(frame, y):
            return int(frame["a"].iloc[0] % 5)

        one = controls.Control.resample(
            count_columns, features, target, observed=3, b=25, seed=4
        )
        two = controls.Control.resample(
            count_columns,
            features,
            target,
            observed=3,
            b=25,
            seed=4,
            component="ledger.control.resampling",
        )
        assert one == two

    def test_controls_keep_the_index_and_name_of_what_they_shuffle(self):
        index = pandas.Index([f"r{i}" for i in range(30)])
        features = pandas.DataFrame({"a": numpy.arange(30.0)}, index=index)
        target = pandas.Series(numpy.arange(30.0), index=index, name="outcome")
        seen = []

        def spy(frame, shuffled):
            assert list(frame.index) == list(index)
            assert shuffled.name == "outcome" and list(shuffled.index) == list(
                index
            )
            seen.append(1)
            return 0

        controls.Control.placebo(
            spy, features, target, observed=0, b=20, seed=1, strata=None
        )
        controls.Control.resample(
            spy, features, target, observed=0, b=20, seed=1
        )
        controls.Control.resample(
            spy,
            features,
            target,
            observed=0,
            b=20,
            seed=1,
            mode="blocks",
            blocks=numpy.repeat([0, 1, 2], 10),
        )
        assert len(seen) == 60

    def test_resampling_modes_hand_the_right_frames_to_the_count_function(self):
        features = pandas.DataFrame(
            {"a": numpy.arange(40.0), "b": numpy.arange(40.0) * 2}
        )
        target = pandas.Series(numpy.arange(40.0))
        blocks = numpy.repeat(numpy.arange(4), 10)
        frames = []

        def spy(frame, shuffled):
            assert isinstance(frame, pandas.DataFrame)
            frames.append(frame.copy())
            return 0

        controls.Control.resample(
            spy,
            features,
            target,
            observed=0,
            b=20,
            seed=2,
            mode="blocks",
            blocks=blocks,
        )
        for frame in frames:
            values = frame["a"].to_numpy()
            for start in range(0, 40, 10):
                piece = values[start : start + 10]
                assert list(piece) == list(
                    range(int(piece[0]), int(piece[0]) + 10)
                )
        frames.clear()
        result = controls.Control.resample(
            spy,
            features,
            target,
            observed=0,
            b=20,
            seed=2,
            strata=numpy.repeat([0, 1], 20),
        )
        assert result.scope == "strata"
        for frame in frames:
            assert set(frame["a"][:20]) == set(
                range(20)
            )  # shuffled within strata
        # With labels but the default mode, labels are ignored: columns mode runs.
        frames.clear()
        controls.Control.resample(
            spy, features, target, observed=0, b=20, seed=2, blocks=blocks
        )
        assert any(
            not numpy.array_equal(f["a"][:10], numpy.arange(10.0))
            for f in frames
        )
        assert any(set(f["a"][:10]) != set(range(10)) for f in frames)

    # --- bivariate --------------------------------------------------------------

    def test_untestable_pairs_return_a_complete_outcome(self):
        out = bivariate.Spearman().calculate(
            numpy.array([1.0, 2.0]), numpy.array([1.0, 3.0])
        )
        assert out == bivariate.Outcome(
            p=1.0,
            statistic=0.0,
            effect=0.0,
            n=2,
            note="fewer than three complete pairs",
        )
        constant_y = bivariate.Spearman().calculate(
            numpy.arange(10.0), numpy.ones(10)
        )
        assert constant_y == bivariate.Outcome(
            p=1.0,
            statistic=0.0,
            effect=0.0,
            n=10,
            note="a variable is constant",
        )
        constant_x = bivariate.Kruskal().calculate(
            numpy.ones(8), numpy.array([0, 0, 0, 0, 1, 1, 1, 1])
        )
        assert constant_x == bivariate.Outcome(
            p=1.0, statistic=0.0, effect=0.0, n=8, note="a variable is constant"
        )
        single = bivariate.Kruskal().calculate(
            numpy.arange(5.0), numpy.zeros(5)
        )
        assert single == bivariate.Outcome(
            p=1.0,
            statistic=0.0,
            effect=0.0,
            n=5,
            note="fewer than two classes or three rows",
        )

    def test_a_perfect_relation_reports_its_rho_as_statistic_and_effect(
        self,
        monkeypatch,
    ):
        x = numpy.array([1.0, 2.0, 3.0])
        out = bivariate.Spearman().calculate(x, x)
        assert (out.statistic, out.effect, out.n) == (1.0, 1.0, 3)
        # Rounding can push the computed correlation just past one; it is clipped.
        monkeypatch.setattr(
            bivariate.numpy,
            "corrcoef",
            lambda a, b: numpy.array([[1.0, 1.0000000000000002]] * 2),
        )
        over = bivariate.Spearman().calculate(x, x)
        assert over.statistic == 1.0 and over.effect == 1.0
        monkeypatch.setattr(
            bivariate.numpy,
            "corrcoef",
            lambda a, b: numpy.array([[1.0, -1.0000000000000002]] * 2),
        )
        assert bivariate.Spearman().calculate(x, -x).statistic == -1.0

    def test_kruskal_edge_classes_match_scipy(self):
        x = numpy.array([1.0, 2.0, 3.0, 4.0, 10.0])
        labels = numpy.array([0, 0, 0, 0, 1])
        out = bivariate.Kruskal().calculate(x, labels)
        reference = stats.kruskal(x[:4], x[4:])
        assert out.p == pytest.approx(reference.pvalue, rel=1e-12)
        assert out.statistic == pytest.approx(reference.statistic, rel=1e-12)
        three = bivariate.Kruskal().calculate(
            numpy.array([1.0, 5.0, 3.0]), numpy.array([0, 0, 1])
        )
        ref3 = stats.kruskal([1.0, 5.0], [3.0])
        assert three.p == pytest.approx(ref3.pvalue, rel=1e-12) and three.n == 3
        two = bivariate.Kruskal().calculate(
            numpy.arange(12.0), numpy.repeat([0, 1], 6)
        )
        assert two.p == pytest.approx(
            stats.kruskal(numpy.arange(6.0), numpy.arange(6.0, 12.0)).pvalue,
            rel=1e-12,
        )

    def test_run_statistic_passes_every_argument_through(self):
        rng = numpy.random.default_rng(1)
        x = rng.normal(size=50)
        y = x + rng.normal(size=50)
        assert bivariate.Statistic.named("spearman").calculate(
            x, y, bivariate.GREATER
        ) == bivariate.Spearman().calculate(x, y, bivariate.GREATER)
        assert (
            bivariate.Statistic.named("spearman").calculate(x, y).p
            != bivariate.Statistic.named("spearman")
            .calculate(x, y, bivariate.LESS)
            .p
        )
        labels = (y > numpy.median(y)).astype(float)
        assert bivariate.Statistic.named("kruskal").calculate(
            x, labels
        ) == bivariate.Kruskal().calculate(x, labels)
        with self.raises(
            ValueError, "statistic must be one of ['kruskal', 'spearman']"
        ):
            bivariate.Statistic.named("t").calculate(x, y)
        with self.raises(
            ValueError,
            "direction must be one of ('two-sided', 'greater', 'less')",
        ):
            bivariate.Spearman().calculate(x, y, "up")
        with self.raises(
            ValueError, "kruskal supports only the two-sided alternative"
        ):
            bivariate.Kruskal().calculate(x, labels, bivariate.LESS)
        with self.raises(
            ValueError, "x and y must be one-dimensional and equally long"
        ):
            bivariate.Spearman().calculate(x, y[:5])

    # --- second round of survivors ----------------------------------------------

    def test_p_values_are_calibrated_with_the_rules_own_kappa(self):
        rule = online_fdr.Lond(ALPHA, kappa=0.25)
        step = rule.step(online_fdr.State(), online_fdr.Evidence(p=0.01))
        assert step.e_value == online_fdr.Calibrator(kappa=0.25).calibrate(0.01)
        assert step.e_value != online_fdr.Calibrator().calibrate(0.01)

    def test_harmonic_numbers_are_exact_fractions(self):
        assert isinstance(multiplicity.Yekutieli().factor(0), Fraction)
        assert multiplicity.Yekutieli().factor(4) == Fraction(25, 12)

    def test_percentile_takes_the_requested_quantile(self):
        counts = tuple(range(20))
        assert (
            controls.Quantile(q=0.5).percentile(counts) == 10
        )  # ceil(0.5 * 21) = 11th
        assert controls.Quantile(q=0.95).percentile(counts) == 19

    @pytest.mark.parametrize(
        ("counts", "expected"),
        [((5,), (5, 5)), ((5, 6), (5, 6)), ((5, 6, 7), (6, 7))],
    )
    def test_percentile_interval_for_tiny_samples(self, counts, expected):
        assert controls.Quantile().bracket(counts) == expected

    def test_permute_within_follows_the_stable_order_of_members(self):
        rng_seed = 7
        values = numpy.arange(400.0)
        strata = numpy.tile([3, 1, 2, 1, 3, 2, 2, 3], 50)
        out = controls.Shuffle(
            rng=numpy.random.default_rng(rng_seed), strata=strata
        ).permute(values)
        # Independent construction: members of each label in ascending position,
        # labels visited in ascending order, one permutation of positions each.
        rng = numpy.random.default_rng(rng_seed)
        expected = values.copy()
        for label in sorted(set(strata.tolist())):
            members = numpy.flatnonzero(strata == label)
            expected[members] = values[rng.permutation(members)]
        assert numpy.array_equal(out, expected)

    def test_block_labels_use_a_stable_rank_for_ties(self):
        order = numpy.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0] * 40)
        labels = controls.Shuffle.block(order, 10)
        zeros = numpy.flatnonzero(order == 0.0)
        assert list(labels[zeros][:10]) == [0] * 10  # ties keep row order
        ones = numpy.flatnonzero(order == 1.0)
        assert list(labels[ones]) == sorted(labels[ones])

    def test_shuffle_blocks_is_reproducible_from_a_hand_built_oracle(self):
        features = pandas.DataFrame({"a": numpy.arange(300.0)})
        blocks = numpy.repeat(numpy.arange(30), 10)
        out = controls.Shuffle(rng=numpy.random.default_rng(5)).jumble(
            features, blocks
        )
        rng = numpy.random.default_rng(5)
        pieces = [numpy.flatnonzero(blocks == label) for label in range(30)]
        sequence = numpy.concatenate([pieces[i] for i in rng.permutation(30)])
        expected = numpy.arange(300.0)
        expected[numpy.concatenate(pieces)] = numpy.arange(300.0)[sequence]
        assert numpy.array_equal(out["a"].to_numpy(), expected)

    def test_remaining_control_messages_and_streams_are_exact(self):
        with self.raises(ValueError, "strata needs one label per row"):
            controls.Control.placebo(
                lambda f, t: 0,
                pandas.DataFrame({"a": numpy.arange(5.0)}),
                pandas.Series(numpy.arange(5.0)),
                observed=0,
                b=20,
                seed=0,
                strata=numpy.array([0, 1]),
            )
        features = pandas.DataFrame({"a": numpy.arange(30.0)})
        target = pandas.Series(numpy.arange(30.0))
        with self.raises(ValueError, "mode must be 'columns' or 'blocks'"):
            controls.Control.resample(
                lambda f, t: 0,
                features,
                target,
                observed=0,
                b=20,
                seed=0,
                mode="x",
            )
        with self.raises(ValueError, "blocks mode needs block labels"):
            controls.Control.resample(
                lambda f, t: 0,
                features,
                target,
                observed=0,
                b=20,
                seed=0,
                mode="blocks",
            )
        firsts = []
        controls.Control.resample(
            lambda f, t: firsts.append(float(f["a"].iloc[0])) or 0,
            features,
            target,
            observed=0,
            b=20,
            seed=0,
        )
        assert len(set(firsts)) > 5  # a stream per repeat, not one stream

    def test_a_block_label_array_does_not_switch_the_default_mode(self):
        features = pandas.DataFrame({"a": numpy.arange(60.0)})
        target = pandas.Series(numpy.arange(60.0))
        blocks = numpy.repeat(numpy.arange(6), 10)
        broken = []

        def spy(frame, shuffled):
            values = frame["a"].to_numpy()
            runs = all(
                list(values[s : s + 10])
                == list(range(int(values[s]), int(values[s]) + 10))
                for s in range(0, 60, 10)
            )
            broken.append(not runs)
            return 0

        controls.Control.resample(
            spy, features, target, observed=0, b=20, seed=3, blocks=blocks
        )
        assert all(
            broken
        )  # columns mode shuffles single rows, never whole blocks

    def test_missing_values_given_as_none_are_dropped_not_fatal(self):
        x = [1.0, None, 3.0, 4.0, 5.0, 6.0]
        y = [2.0, 1.0, 5.0, 3.0, 8.0, 9.0]
        out = bivariate.Spearman().calculate(x, y)
        assert out.n == 5 and 0.0 <= out.p <= 1.0
        out2 = bivariate.Kruskal().calculate(x, [0, 0, 0, 1, 1, 1])
        assert out2.n == 5

    def test_kruskal_with_exactly_three_rows_is_tested(self):
        x = numpy.array([1.0, 2.0, 9.0])
        out = bivariate.Kruskal().calculate(x, numpy.array([0, 0, 1]))
        assert out.statistic == pytest.approx(1.5)
        assert out.p == pytest.approx(stats.chi2.sf(1.5, 1))
        assert out.n == 3 and out.effect == pytest.approx(1.5 / 2)

    def test_code_hash_normalises_line_endings(self, monkeypatch):
        import hashlib

        monkeypatch.setattr(
            bivariate.inspect, "getsource", lambda f: "a\r\nb\r\n"
        )
        assert (
            bivariate.Statistic.named("spearman").fingerprint()
            == hashlib.sha256(b"a\nb\n").hexdigest()
        )
