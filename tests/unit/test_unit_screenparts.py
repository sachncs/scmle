"""Behavioural tests of the leakage screen submodules, imported by full name."""

from fractions import Fraction
import math

import numpy
import pandas
import pytest

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import association
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import hypotheses
from scmle.assurance.admissibility.screen import mechanisms
from scmle.assurance.admissibility.screen import outcome
from scmle.assurance.admissibility.screen import pairing
from scmle.assurance.admissibility.screen import permutation
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import records
from scmle.assurance.admissibility.screen import report
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import spelling
from scmle.assurance.admissibility.screen import values
from scmle.assurance.detectors import certificates
from scmle.contracts import errors


class TestUnitScreenparts:
    """The unit screenparts tests."""

    @staticmethod
    def config(**changes):
        values = {"skill": 0.9, "ceiling": 0.5}
        values.update(changes)
        return leakage.Config(**values)

    @staticmethod
    def binary_problem(n=40, folds=4):
        y = pandas.Series([0, 1] * (n // 2))
        return outcome.Problem.form(
            y,
            "classification",
            TestUnitScreenparts.config(folds=folds),
            None,
            None,
        )

    # ---- settings ---------------------------------------------------------------

    def test_the_mechanisms_and_detectors_are_named(self):
        assert settings.DETECTOR_ID == "f4-leakage-screen"
        assert (
            settings.SKILL,
            settings.MISSING,
            settings.PURITY,
            settings.ECHO,
            settings.ENCODING,
            settings.DUPLICATION,
        ) == (
            "skill",
            "missingness",
            "record_purity",
            "echo",
            "encoding",
            "duplication",
        )
        # Echo owns the noisy copy: the label read with errors (hypotheses.py).
        assert settings.MECHANISM_DEFECTS[settings.ECHO] == ("leak_noisy_copy",)
        assert settings.MECHANISM_DEFECTS[settings.PURITY] == (
            "leak_rare_record",
        )
        assert settings.MECHANISM_DEFECTS[settings.ENCODING] == (
            "leak_target_mean",
        )
        assert settings.MECHANISM_DEFECTS[settings.DUPLICATION] == (
            "leak_duplicates",
        )
        assert settings.NATURAL == 1.0
        assert settings.DETECTORS == {
            "binary": "f4-leakage-screen",
            "multiclass": "f4-leakage-screen-multiclass",
            "regression": "f4-leakage-screen-regression",
        }
        assert settings.STORE_PATH.name == "screen_certificates.json"
        assert set(settings.WORDS) == {
            *settings.MECHANISM_DEFECTS,
            settings.DATED,
            settings.DECLARED,
        }

    def test_the_word_pattern_splits_on_underscores_and_punctuation(self):
        assert settings.WORD.findall("closed_the account, 42!") == [
            "closed",
            "the",
            "account",
            "42",
        ]

    @pytest.mark.parametrize(
        ("task", "classes", "expected"),
        [
            ("regression", 0, "regression"),
            ("classification", 2, "binary"),
            ("classification", 3, "multiclass"),
            ("classification", 10, "multiclass"),
            ("classification", 11, None),
            ("classification", 1, None),
        ],
    )
    def test_family_names_the_certified_kind(self, task, classes, expected):
        kind = leakage.Target.named(task)
        assert kind.family(classes, settings.MAX_CERTIFIED_CLASSES) == expected

    def test_allowance_and_share_scale_the_budget(self):
        assert settings.Budget(seconds=None).allowance() is None
        assert settings.Budget(seconds=10.0).allowance() == 37_500
        assert settings.Budget(seconds=0.0001).allowance() == 0
        assert settings.Budget(seconds=None).share() is None
        assert settings.Budget(seconds=100.0).share() == pytest.approx(15.0)

    def test_cost_adds_the_fixed_scan_to_the_per_fit_rate(self):
        assert settings.Cost(rows=1000).scan(
            "classification", 1000
        ) == pytest.approx(1.08)
        assert settings.Cost(rows=1000).scan(
            "regression", 1000
        ) == pytest.approx(1.012)
        assert settings.Cost(rows=0).scan("regression", 5) == 1.0

    # ---- fitting ----------------------------------------------------------------

    def test_a_numeric_column_with_few_values_gets_level_indicators(self):
        out = fitting.Column(
            series=pandas.Series([1.0, 2.0, numpy.nan, 1.0])
        ).basis()
        # levels: "1", "2", "<missing>"
        assert out.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]

    def test_a_rich_numeric_column_gets_hat_functions_summing_to_one(self):
        values = pandas.Series([*list(numpy.arange(20.0)), numpy.nan])
        out = fitting.Column(series=values).basis(4)
        assert out.shape == (21, 6)
        assert numpy.allclose(out.sum(axis=1), 1.0)
        assert out[-1].tolist() == [0, 0, 0, 0, 0, 1]
        assert out[0, 0] == 1.0 and out[19, 4] == 1.0

    def test_a_rich_numeric_column_without_gaps_drops_the_missing_column(self):
        out = fitting.Column(series=pandas.Series(numpy.arange(20.0))).basis(4)
        assert out.shape == (20, 5)

    def test_a_datetime_column_is_read_in_days(self):
        dates = pandas.Series(pandas.to_datetime(["2020-01-01", "2020-01-03"]))
        assert fitting.Column(series=dates).basis().tolist() == [
            [1.0, 0.0],
            [0.0, 1.0],
        ]

    def test_free_text_adds_word_indicators(self):
        texts = [
            f"row {i} closed" if i % 2 else f"row {i} open" for i in range(60)
        ]
        out = fitting.Column(series=pandas.Series(texts)).basis()
        assert out.shape[0] == 60
        assert out.shape[1] == leakage.MAX_LEVELS + 1 + leakage.MAX_LEVELS

    def test_words_marks_the_commonest_case_folded_words(self):
        out = fitting.Column(
            series=pandas.Series(["Aa bb", "aa", "cc aa"])
        ).words()
        assert out.tolist() == [[1, 1, 0], [1, 0, 0], [1, 0, 1]]

    def test_stratify_by_groups_blocks_or_nothing(self):
        assert fitting.Strata.assign(
            3, numpy.array(["b", "a", "b"]), 2
        ).labels.tolist() == [
            0,
            1,
            0,
        ]
        assert fitting.Strata.assign(5, None, 2).labels.tolist() == [
            0,
            0,
            1,
            1,
            2,
        ]
        assert fitting.Strata.assign(3, None, None).labels.tolist() == [0, 0, 0]

    def test_permute_keeps_rows_inside_their_stratum(self):
        strata = numpy.array([1, 0, 1, 0, 1])
        out = fitting.Strata(labels=strata).permute(
            30, numpy.random.default_rng(0)
        )
        assert out.shape == (30, 5)
        for row in out:
            assert sorted(row.tolist()) == [0, 1, 2, 3, 4]
            assert (strata[row] == strata).all()

    def test_crossfit_folds_cover_every_row_once(self):
        splits = leakage.Blocks(groups=None, block=None).carve(
            numpy.zeros(12), leakage.Continuous(), 3, 0
        )
        tests = numpy.concatenate([t for train, t in splits])
        assert sorted(tests.tolist()) == list(range(12))
        blocks = leakage.Blocks(groups=None, block=3).carve(
            numpy.zeros(6), leakage.Continuous(), 2, 0
        )
        assert [t.tolist() for train, t in blocks] == [[0, 1, 2], [3, 4, 5]]

    def test_oof_fit_matches_a_direct_ridge_fit(self):
        rng = numpy.random.default_rng(0)
        phi = rng.normal(size=(12, 2))
        values = rng.normal(size=(2, 12))
        splits = leakage.Blocks(groups=None, block=None).carve(
            numpy.zeros(12), leakage.Continuous(), 3, 0
        )
        out = fitting.Folds(tests=[test for train, test in splits]).fit(
            values, phi
        )
        for train, test in splits:
            for b in range(2):
                mean = values[b, train].mean()
                centred = values[b, train] - mean
                gram = phi[train].T @ phi[train] + settings.RIDGE * numpy.eye(2)
                cols = phi[train].sum(axis=0)
                cross = phi[train].T @ values[b, train] - mean * cols
                beta = numpy.linalg.solve(gram, cross)
                del centred
                assert numpy.allclose(out[b, test], mean + phi[test] @ beta)

    def test_concordance_counts_pairs_within_folds_only(self):
        score = numpy.array([[0.1, 0.9, 0.5, 0.5]])
        positive = numpy.array([[False, True, False, True]])
        tests = [numpy.array([0, 1]), numpy.array([2, 3])]
        wins, pairs = fitting.Folds(tests=tests).concordance(score, positive)
        assert wins.tolist() == [1.5]
        assert pairs.tolist() == [2.0]
        assert fitting.Folds(tests=tests).aucs(score, positive).tolist() == [
            0.75
        ]

    def test_aucs_are_nan_where_no_fold_has_both_classes(self):
        out = fitting.Folds(tests=[numpy.arange(2)]).aucs(
            numpy.array([[0.1, 0.2]]), numpy.array([[True, True]])
        )
        assert math.isnan(out[0])

    def test_encode_codes_classes_and_refuses_a_constant_regression(self):
        problem = self.binary_problem()
        assert problem.classes == 2 and problem.total == 0.0
        assert len(problem.splits) == 4
        regression = outcome.Problem.form(
            pandas.Series([1.0, 2.0, 3.0, 4.0]),
            "regression",
            self.config(folds=2),
            None,
            None,
        )
        assert regression.classes == 0
        assert regression.total == 5.0
        with pytest.raises(errors.InputError, match="constant target"):
            outcome.Problem.form(
                pandas.Series([1.0] * 4),
                "regression",
                self.config(folds=2),
                None,
                None,
            )

    def test_a_copy_of_a_binary_target_has_perfect_skill(self):
        problem = self.binary_problem()
        phi = fitting.Column(series=pandas.Series(problem.y)).basis()
        statistic = problem.quantify(phi)
        assert statistic(problem.y[None, :]).tolist() == [1.0]
        predictions = problem.predict(phi)
        assert len(predictions) == 1
        fold_of = numpy.empty(40, dtype="int64")
        for number, (train, test) in enumerate(problem.splits):
            assert len(train) == 30
            fold_of[test] = number
        assert problem.replicate(predictions, numpy.arange(40), fold_of) == 1.0
        bound = fitting.Bootstrap(rows=len(problem.y)).temper(
            problem, phi, self.config(bootstrap=20), numpy.random.default_rng(0)
        )
        assert bound == 1.0

    def test_a_multiclass_skill_averages_one_versus_rest(self):
        y = pandas.Series([0, 1, 2] * 10)
        problem = outcome.Problem.form(
            y, "classification", self.config(folds=3), None, None
        )
        phi = fitting.Column(series=y).basis()
        statistic = problem.quantify(phi)
        assert statistic(problem.y[None, :])[0] == pytest.approx(1.0)
        assert len(problem.predict(phi)) == 3

    def test_a_regression_skill_is_r_squared(self):
        y = pandas.Series(numpy.arange(30.0))
        problem = outcome.Problem.form(
            y, "regression", self.config(folds=3), None, None
        )
        phi = fitting.Column(series=y).basis()
        value = problem.quantify(phi)(problem.y[None, :])[0]
        assert 0.9 < value <= 1.0
        predictions = problem.predict(phi)
        fold_of = numpy.zeros(30, dtype="int64")
        assert (
            problem.replicate(predictions, numpy.zeros(5, dtype=int), fold_of)
            is None
        )

    def test_replicate_is_none_when_no_fold_has_both_classes(self):
        problem = self.binary_problem()
        predictions = [numpy.zeros(40)]
        fold_of = numpy.zeros(40, dtype="int64")
        assert (
            problem.replicate(predictions, numpy.array([0, 2, 4]), fold_of)
            is None
        )

    def test_skill_bound_is_minus_infinity_without_a_computable_draw(self):
        problem = self.binary_problem()

        class Fixed:
            def integers(self, low, high, size):
                return numpy.zeros(size, dtype=int)

        phi = fitting.Column(series=pandas.Series(problem.y)).basis()
        draws = fitting.Bootstrap(rows=len(problem.y))
        assert (
            draws.temper(problem, phi, self.config(bootstrap=3), Fixed())
            == -math.inf
        )

    def test_pairs_are_formed_of_two_level_columns_in_order(self):
        frame = pandas.DataFrame(
            {
                "a": [0, 1, 0],
                "b": ["x", "y", "y"],
                "c": [1, 2, 3],
                "d": [5, 5, 6],
            }
        )
        assert [
            p.columns for p in pairing.Pair.choose(frame, ["a", "b", "c", "d"])
        ] == [
            ("a", "b"),
            ("a", "d"),
            ("b", "d"),
        ]
        assert pairing.Pair(first="a", second="b").name == "a & b"

    # ---- association ------------------------------------------------------------

    def test_chisquare_matches_the_contingency_formula(self):
        missing = numpy.array([True, True, False, False, False, False])
        labels = numpy.array([[0, 0, 1, 1, 1, 0], [0, 1, 0, 1, 0, 1]])
        totals = numpy.array([3.0, 3.0])
        out = association.Missing(flags=missing).chisquare(labels, totals)
        assert out[0] == pytest.approx(3.0)
        assert out[1] == pytest.approx(0.0)
        v = association.Missing(flags=missing).cramer(totals)(labels)
        assert v.tolist() == pytest.approx([math.sqrt(0.5), 0.0])

    def test_purity_is_the_share_of_the_commonest_recorded_class(self):
        recorded = numpy.array([True, True, True, False])
        statistic = association.Recorded(flags=recorded).assay()
        out = statistic(numpy.array([[0, 0, 1, 1], [2, 2, 2, 0]]))
        # Three classes are seen: class 0 is 2/3 of the recorded rows and half
        # of all, standardized to three equal classes; class 2 holds back every
        # other row.
        assert out.tolist() == pytest.approx([1 - (1 / 3) * (2 / 3) / 0.5, 1.0])
        two = statistic(numpy.array([[0, 0, 1, 1]]))
        assert two.tolist() == pytest.approx([2 / 3])

    def test_purity_is_corrected_for_the_base_rate(self):
        rng = numpy.random.default_rng(0)
        labels = (rng.random(4000) < 0.02).astype("int64")
        recorded = rng.random(4000) < 0.5
        statistic = association.Recorded(flags=recorded).assay()
        raw = float((labels[recorded] == 0).mean())
        assert raw > 0.95
        assert statistic(labels[None, :])[0] < 0.75
        whole = association.Recorded.purge(
            numpy.asarray(0.5), numpy.asarray(1.0), 2
        )
        assert whole == 0.0

    def test_dominance_is_a_clopper_pearson_lower_bound(self):
        recorded = numpy.array([True] * 10 + [False] * 10)
        classes = numpy.array([1] * 10 + [0] * 10)
        cfg = self.config(confidence=0.95)
        low = 0.05 ** (1 / 10)
        assert association.Recorded(flags=recorded).dominance(
            classes, cfg, None
        ) == pytest.approx(low)
        groups = numpy.array([0] * 5 + [1] * 5 + [2] * 10)
        assert association.Recorded(flags=recorded).dominance(
            classes, cfg, groups
        ) == pytest.approx(0.05 ** (1 / 2))
        assert (
            association.Recorded(flags=recorded).dominance(
                classes * 0, cfg, None
            )
            == 0.0
        )

    def test_resample_of_a_perfect_split_is_one_and_degenerate_is_minus_infinity(
        self,
    ):
        missing = numpy.array([True, False] * 10)
        classes = numpy.array([0, 1] * 10)
        bound = association.Missing(flags=missing).resample(
            classes,
            2,
            self.config(bootstrap=20),
            None,
            numpy.random.default_rng(0),
        )
        assert bound == pytest.approx(1.0)
        groups = numpy.arange(20)
        assert association.Missing(flags=missing).resample(
            classes,
            2,
            self.config(bootstrap=20),
            groups,
            numpy.random.default_rng(0),
        ) == pytest.approx(1.0)

        class Fixed:
            def integers(self, low, high, size):
                return numpy.zeros(size, dtype=int)

        assert (
            association.Missing(flags=missing).resample(
                classes, 2, self.config(bootstrap=3), None, Fixed()
            )
            == -math.inf
        )

    # ---- hypotheses -------------------------------------------------------------

    def test_spell_drops_the_decimals_of_whole_numbers(self):
        out = pandas.Series([1.0, 1.5, "a", 2], dtype=object).map(
            spelling.Spelling.write
        )
        assert out.tolist() == ["1", "1.5", "a", "2"]

    def test_forecast_returns_codes_for_an_echoing_label_column(self):
        problem = self.binary_problem()
        outcome = pandas.Series(problem.y)
        series = pandas.Series(problem.y.astype(float))
        codes = mechanisms.Echo(problem=problem).forecast(series, outcome, 0.5)
        assert codes.tolist() == problem.y.tolist()
        constant = pandas.Series([0.0] * 40)
        assert (
            mechanisms.Echo(problem=problem).forecast(constant, outcome, 0.5)
            is None
        )
        unknown = pandas.Series(["z"] * 40)
        assert (
            mechanisms.Echo(problem=problem).forecast(unknown, outcome, 0.5)
            is None
        )

    def test_forecast_of_a_number_checks_mean_and_spread(self):
        y = pandas.Series(numpy.arange(20.0))
        problem = outcome.Problem.form(
            y, "regression", self.config(folds=2), None, None
        )
        assert (
            mechanisms.Echo(problem=problem).forecast(y + 0.1, y, 0.9).tolist()
            == (y + 0.1).tolist()
        )
        assert (
            mechanisms.Echo(problem=problem).forecast(y + 100.0, y, 0.9) is None
        )
        assert (
            mechanisms.Echo(problem=problem).forecast(y * 3.0, y, 0.9) is None
        )
        assert (
            mechanisms.Echo(problem=problem).forecast(y.astype(str), y, 0.9)
            is None
        )
        gappy = y.copy()
        gappy[0] = numpy.nan
        assert mechanisms.Echo(problem=problem).forecast(gappy, y, 0.9) is None

    def test_reflect_measures_agreement_or_unfitted_r_squared(self):
        problem = self.binary_problem(n=4, folds=2)
        statistic = mechanisms.Echo(problem=problem).reflect(
            numpy.array([0, 1, 1, 1])
        )
        assert statistic(problem.y[None, :]).tolist() == [0.75]
        y = pandas.Series([0.0, 1.0, 2.0, 3.0])
        regression = outcome.Problem.form(
            y, "regression", self.config(folds=2), None, None
        )
        statistic = mechanisms.Echo(problem=regression).reflect(
            numpy.array([0.0, 1.0, 2.0, 4.0])
        )
        assert statistic(regression.y[None, :]).tolist() == [0.8]

    def test_hedge_bounds_the_echo_and_skips_constant_draws(self):
        problem = self.binary_problem()
        bound = mechanisms.Echo(problem=problem).hedge(
            problem.y.copy(),
            self.config(bootstrap=10),
            None,
            numpy.random.default_rng(0),
        )
        assert bound == 1.0
        y = pandas.Series([0.0, 1.0, 2.0, 3.0])
        regression = outcome.Problem.form(
            y, "regression", self.config(folds=2), None, None
        )

        class Fixed:
            def integers(self, low, high, size):
                return numpy.zeros(size, dtype=int)

        assert (
            mechanisms.Echo(problem=regression).hedge(
                regression.y, self.config(bootstrap=3), None, Fixed()
            )
            == -math.inf
        )

    def test_gauge_skips_a_single_column_design(self):
        problem = self.binary_problem()
        assert (
            hypotheses.Skill(problem=problem).gauge("c", numpy.ones((40, 1)))
            == []
        )
        [found] = hypotheses.Skill(problem=problem).gauge(
            "c", fitting.Column(series=pandas.Series(problem.y)).basis()
        )
        assert (found.feature, found.mechanism, found.observed) == (
            "c",
            "skill",
            1.0,
        )
        assert found.binned is False

    def test_caps_share_the_association_ceiling(self):
        assert mechanisms.Pending.caps(self.config()) == {
            "skill": 0.9,
            "missingness": 0.5,
            "record_purity": 0.5,
            "echo": 0.5,
            "encoding": 1.0,
            "duplication": 1.0,
        }

    def test_sift_stops_hypotheses_at_or_below_their_ceiling(self):
        cfg = self.config()
        pending = [
            mechanisms.Learned(
                feature="a",
                observed=0.9,
                statistic=abs,
                binned=False,
            ),
            mechanisms.Learned(
                feature="b",
                observed=0.91,
                statistic=abs,
                binned=False,
            ),
            mechanisms.Gap(
                feature="c",
                observed=0.4,
                statistic=None,
                binned=True,
                p_value=0.1,
                active=False,
            ),
            mechanisms.Echoed(
                feature="d",
                observed=0.6,
                statistic=abs,
                binned=False,
            ),
        ]
        assert mechanisms.Pending.sift(pending, cfg) == 2
        assert [h.active for h in pending] == [False, True, False, True]

    def test_tested_lists_candidate_columns_once_in_order(self):
        pending = [
            mechanisms.Learned(
                feature=name,
                observed=0.0,
                statistic=None,
                binned=False,
            )
            for name in ["b", "a & b", "b", "a"]
        ]
        assert mechanisms.Pending.tested(pending, ["a", "b"]) == ("b", "a")

    def test_hypothesize_forms_purity_then_missingness(self):
        n = 40
        outcome = pandas.Series([0, 1] * (n // 2))
        series = pandas.Series(numpy.where(outcome == 1, numpy.nan, 1.0))
        codes, totals = report.Trial.tally(outcome, "classification")
        structured = hypotheses.Proposal(
            task="classification",
            cfg=self.config(),
            codes=codes,
            totals=totals,
            structured=True,
        ).hypothesize("f", series, outcome)
        assert [h.mechanism for h in structured] == [
            "record_purity",
            "missingness",
        ]
        assert structured[0].observed == 1.0
        assert structured[1].observed == pytest.approx(1.0)
        analytic = hypotheses.Proposal(
            task="classification",
            cfg=self.config(),
            codes=codes,
            totals=totals,
            structured=False,
        ).hypothesize("f", series, outcome)
        assert analytic[1].statistic is None and analytic[1].active is False
        assert analytic[1].p_value < 1e-6
        full = pandas.Series(numpy.ones(n))
        assert (
            hypotheses.Proposal(
                task="classification",
                cfg=self.config(),
                codes=codes,
                totals=totals,
                structured=False,
            ).hypothesize("f", full, outcome)
            == []
        )

    def test_propose_notes_too_many_pairs(self):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {f"c{i}": rng.integers(0, 2, 40) for i in range(4)}
        )
        frame["y"] = [0, 1] * 20
        problem = outcome.Problem.form(
            frame["y"], "classification", self.config(folds=4), None, None
        )
        codes, totals = report.Trial.tally(frame["y"], "classification")
        pending, notes = hypotheses.Proposal(
            task=problem.task,
            cfg=self.config(),
            codes=codes,
            totals=totals,
            structured=False,
        ).propose(frame, "y", ["c0", "c1", "c2", "c3"], problem)
        assert len(notes) == 1
        assert notes[0].startswith(
            "6 pairs of two-level columns, more than the 4"
        )
        pending, notes = hypotheses.Proposal(
            task=problem.task,
            cfg=self.config(),
            codes=codes,
            totals=totals,
            structured=False,
        ).propose(frame, "y", ["c0", "c1", "c2"], problem)
        assert notes == ()
        assert {h.feature for h in pending if "&" in h.feature} == {
            "c0 & c1",
            "c0 & c2",
            "c1 & c2",
        }

    def test_floor_routes_each_mechanism_to_its_bound(self):
        n = 40
        labels = pandas.Series([0, 1] * (n // 2))
        frame = pandas.DataFrame(
            {"f": numpy.where(labels == 1, numpy.nan, 1.0)}
        )
        problem = outcome.Problem.form(
            labels, "classification", self.config(folds=4), None, None
        )
        codes, totals = report.Trial.tally(labels, "classification")
        cfg = self.config(bootstrap=20)
        purity = mechanisms.Pure(
            feature="f",
            observed=1.0,
            statistic=None,
            binned=True,
        )
        assert purity.floor(
            problem, frame, codes, totals, cfg, None
        ) == pytest.approx(0.05 ** (1 / 20))
        missing = mechanisms.Gap(
            feature="f",
            observed=1.0,
            statistic=None,
            binned=True,
        )
        assert missing.floor(
            problem, frame, codes, totals, cfg, None
        ) == pytest.approx(1.0)
        echo = mechanisms.Echoed(
            feature="f",
            observed=1.0,
            statistic=None,
            binned=False,
            data=problem.y.copy(),
        )
        assert echo.floor(problem, frame, codes, totals, cfg, None) == 1.0

    # ---- permutation ------------------------------------------------------------

    def test_resamples_is_the_smallest_count_that_reaches_the_level(self):
        assert permutation.Permutations(alpha=Fraction(1, 20)).resamples(0) == 0
        assert (
            permutation.Permutations(alpha=Fraction(1, 20)).resamples(-1) == 0
        )
        assert (
            permutation.Permutations(alpha=Fraction(1, 20)).resamples(1) == 20
        )
        assert (
            permutation.Permutations(alpha=Fraction(1, 20)).resamples(7) == 363
        )
        b = permutation.Permutations(alpha=Fraction(1, 10)).resamples(3)
        assert Fraction(1, b + 1) < Fraction(1, 10) / (3 * Fraction(11, 6))
        assert Fraction(1, b) >= Fraction(1, 10) / (3 * Fraction(11, 6))

    def test_draw_permutations_counts_exceedances_and_stops_hopeless_ones(self):
        labels = numpy.array([0, 1] * 20)

        def agreement(versions):
            return (versions == labels[None, :]).mean(axis=1)

        def constant(versions):
            return numpy.ones(versions.shape[0])

        strong = mechanisms.Learned(
            feature="s",
            observed=1.0,
            statistic=agreement,
            binned=False,
        )
        weak = mechanisms.Learned(
            feature="w",
            observed=0.0,
            statistic=constant,
            binned=True,
        )
        fixed = mechanisms.Gap(
            feature="m",
            observed=0.0,
            statistic=None,
            binned=True,
            p_value=0.5,
            active=False,
        )
        permutation.Permutations(alpha=Fraction(1, 20)).draw(
            [strong, weak, fixed],
            labels,
            labels,
            permutation.Strata(labels=numpy.zeros(40, dtype=int)),
            250,
            0,
        )
        assert strong.drawn == 250 and strong.exceed == 0 and strong.active
        assert weak.drawn == settings.BATCH and not weak.active
        assert weak.exceed == settings.BATCH
        assert (fixed.drawn, fixed.exceed) == (0, 0)

    # ---- planning ---------------------------------------------------------------

    def test_subsample_keeps_everything_for_a_small_table(self):
        drawn = planning.Subsample.draw(settings.MAX_ROWS, None, 7, 0)
        rows, block = drawn.rows, drawn.block
        assert rows.tolist() == list(range(settings.MAX_ROWS))
        assert block == 7

    def test_subsample_strides_time_blocks(self):
        n = settings.MAX_ROWS * 2 + 1
        drawn = planning.Subsample.draw(n, None, 9, 0)
        rows, block = drawn.rows, drawn.block
        assert rows.tolist() == list(range(0, n, 3))
        assert block == 3
        assert planning.Subsample.draw(n, None, 3, 0).block == 2

    def test_subsample_draws_whole_groups_until_enough_rows(self):
        groups = numpy.repeat(numpy.arange(300), 10)
        drawn = planning.Subsample.draw(3000, groups, None, 0)
        rows, block = drawn.rows, drawn.block
        assert len(rows) == settings.MAX_ROWS
        assert list(rows) == sorted(rows)
        chosen = set(groups[rows].tolist())
        assert len(chosen) == 200
        assert block is None

    def test_subsample_draws_random_rows_otherwise(self):
        drawn = planning.Subsample.draw(5000, None, None, 1)
        rows, block = drawn.rows, drawn.block
        assert block is None
        assert len(rows) == settings.MAX_ROWS == len(set(rows.tolist()))
        assert (
            rows.tolist()
            == planning.Subsample.draw(5000, None, None, 1).rows.tolist()
        )

    def test_load_store_returns_none_for_a_missing_or_broken_file(
        self, tmp_path
    ):
        assert (
            planning.Certificates(path=tmp_path / "absent.json").load() is None
        )
        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        assert planning.Certificates(path=broken).load() is None
        assert isinstance(planning.Certificates.bundled(), certificates.Store)

    def test_decline_lists_every_column_as_unchecked(self):
        demand = planning.Demand(
            rows=100,
            family=5,
            permutations=40,
            skill=2,
            work=80,
            columns=("a", "b"),
            seconds=3.25,
        )
        screen = demand.decline(self.config(), 1.5, 10.0)
        assert screen.unchecked == ("a", "b")
        assert screen.rationale == "work limit for a 10 s time budget"
        assert screen.findings == ()
        assert screen.permutations == 0
        assert screen.notes[0].startswith(
            "5 hypotheses need about 80 cross-fitted fits (40 permutations for "
            "2 columns on 100 rows), predicted 3.2 s; the limit is 1.5 s."
        )
        assert set(screen.gates.values()) == {certificates.Authority.GATING}

    def test_arrange_orders_by_time_or_keeps_groups(self):
        frame = pandas.DataFrame({"t": [3, 1, 2] * 20, "g": [1, 2, 3] * 20})

        def scope(rows):
            return planning.Scope(
                frame=rows,
                target="t",
                task="regression",
                cfg=self.config(),
                names=[],
            )

        ordered = scope(frame).arrange(None, "t")
        assert ordered.frame["t"].tolist() == [1] * 20 + [2] * 20 + [3] * 20
        assert ordered.groups is None and ordered.block == 3
        kept = scope(frame).arrange("g", "t")
        assert kept.frame["t"].tolist() == frame["t"].tolist()
        assert kept.groups.tolist() == [str(v) for v in frame["g"]]
        assert kept.block is None
        small = frame.head(5)
        assert scope(small).arrange("absent", "t").block == 2
        assert scope(small).arrange(None, "absent").block is None

    def test_disclose_records_the_probe_and_missed_plants(self):
        demand = planning.Demand(
            rows=10,
            family=1,
            permutations=0,
            skill=0,
            work=0,
            columns=(),
            seconds=0.0,
        )
        base = demand.decline(self.config(), 1.0, 1.0)
        hit = planning.Probe(
            found={"leak_copy": True}, published="published"
        ).disclose(base)
        assert hit.notes[-1] == "published"
        assert dict(hit.probe) == {"leak_copy": True}
        missed = planning.Probe(
            found={"leak_copy": False, "leak_threshold": False},
            published="published",
        ).disclose(base)
        assert missed.notes[-1] == (
            "on these rows the screen did not find the planted leak_copy, "
            "leak_threshold: a leak of that kind may remain undetected"
        )
        skipped = planning.Probe(
            found={}, published="published", left=-1.0, limit=4.0
        ).disclose(base)
        assert skipped.notes[-1] == (
            "probe not run: the planted copy did not fit the 0.0 s left of the "
            "screen's 4.0 s share of the time budget"
        )
        assert dict(skipped.probe) == {}
        assert (
            planning.Probe(found={}, published="p")
            .disclose(base)
            .notes[-1]
            .endswith(
                "fit the 0.0 s left of the screen's 0.0 s share of the time budget"
            )
        )

    # ---- records: target means and copied rows ----------------------------------

    @staticmethod
    def grouped(seed=0, groups=200, size=5, leak=True):
        """Rows in groups of `size` along a source column, with a mean column."""
        rng = numpy.random.default_rng(seed)
        n = groups * size
        source = rng.permutation(n).astype(float)
        y = rng.integers(0, 2, n).astype(float)
        level = (source // size).astype("int64")
        means = pandas.Series(y).groupby(level).transform("mean").to_numpy()
        honest = pandas.Series(rng.random(groups)).iloc[level].to_numpy()
        frame = pandas.DataFrame(
            {"source": source, "mean": means if leak else honest, "y": y}
        )
        keep = rng.random(n) < 0.6
        return frame[keep].reset_index(drop=True)

    @staticmethod
    def screened(frame, columns=("source", "mean")):
        problem = outcome.Problem.form(
            frame["y"],
            "classification",
            TestUnitScreenparts.config(),
            None,
            None,
        )
        return records.Encodings(
            frame=frame, names=list(columns), problem=problem
        ).propose(TestUnitScreenparts.config())

    def test_a_target_mean_fitted_on_all_rows_is_more_precise_than_noise(self):
        found = {h.feature: h for h in self.screened(self.grouped())}
        leak = found["mean"]
        assert leak.mechanism == settings.ENCODING
        assert leak.p_value < 1e-6
        assert leak.bound > settings.NATURAL
        assert leak.floor(None, None, None, None, None, None) == (leak.bound)

    def test_an_honest_group_constant_column_is_not_precise(self):
        p = [
            h.p_value
            for seed in range(20)
            for h in self.screened(self.grouped(seed, leak=False))
            if h.feature == "mean"
        ]
        assert len(p) == 20
        assert sum(value < 0.05 for value in p) <= 3

    def test_columns_off_the_target_scale_are_not_tested(self):
        frame = self.grouped().assign(mean=lambda f: f["mean"] + 2.0)
        assert [h.feature for h in self.screened(frame)] == []

    def test_runs_follow_the_column_the_value_is_constant_along(self):
        values = numpy.repeat([0.2, 0.4, 0.2, 0.6], 3)
        source = numpy.arange(12)
        noise = numpy.random.default_rng(0).permutation(12)
        labels = records.Grouping(values=values, orders=[noise, source]).runs()
        assert len(set(labels.tolist())) == 4
        # An order unrelated to the value gives no runs; its levels are kept.
        assert records.Grouping(values=values, orders=[noise]).runs() is None
        # The column's own key (here the first, then the second) is left out.
        assert (
            len(
                records.Grouping(values=values, orders=[noise, source]).groups(
                    0
                )
            )
            == 2
        )
        assert (
            len(
                records.Grouping(values=values, orders=[noise, source]).groups(
                    1
                )
            )
            == 1
        )

    def test_precision_needs_two_groups_with_spread(self):
        labels = numpy.array([0, 0, 1])
        assert (
            records.Mean.precision(labels, numpy.ones(3), numpy.ones(3)) is None
        )
        ratio, groups, freedom = records.Mean.precision(
            numpy.array([0, 0, 1, 1]),
            numpy.array([0.0, 1.0, 0.0, 1.0]),
            numpy.array([0.5, 0.5, 0.5, 0.5]),
        )
        assert (ratio, groups) == (0.0, 2)
        assert freedom == pytest.approx(2.0)

    def test_the_pair_bound_holds_for_a_population_and_not_for_copies(self):
        assert records.Counts(singles=1000, pairs=10, triples=5).excess(
            1100
        ) == (
            1.0,
            1.0,
        )
        p, ratio = records.Counts(singles=1000, pairs=200, triples=0).excess(
            1400
        )
        assert p < 1e-9 and ratio > 1.0

    def test_copied_rows_are_found_and_natural_repeats_are_not(self):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"x": rng.normal(size=600), "y": rng.integers(0, 2, 600)}
        )
        copied = pandas.concat([frame, frame.sample(180, random_state=0)])
        found = records.Table(frame=copied, names=["x"]).duplication(
            "y", self.config()
        )
        assert found.feature == settings.ROWS
        assert found.p_value < 1e-6 and found.bound > settings.NATURAL
        coarse = pandas.DataFrame(
            {"x": rng.integers(0, 6, 600), "y": rng.integers(0, 2, 600)}
        )
        natural = records.Table(frame=coarse, names=["x"]).duplication(
            "y", self.config()
        )
        assert natural.p_value == 1.0 and natural.bound <= settings.NATURAL
        assert (
            records.Table(frame=frame.head(2), names=["x"]).duplication(
                "y", self.config()
            )
            is None
        )

    def test_the_screen_runs_with_two_rows_of_a_class(self):
        y = numpy.r_[numpy.zeros(198, "int64"), [1, 1]]
        assert outcome.Classes.enough(y)
        assert not outcome.Classes.enough(y[:-1])
        # Fewer rows than `minimum` lower power, not size: screened.
        assert values.Values.enough(y[:50])

    def test_a_tie_with_the_rest_counts_and_a_weaker_column_does_not(self):
        problem = self.binary_problem(n=200)
        perfect = [problem.y.astype(float)]
        rng = numpy.random.default_rng(0)
        draws = fitting.Bootstrap(rows=len(problem.y))
        assert draws.margin(problem, perfect, perfect, self.config(), rng) == 0
        weak = [problem.y + rng.normal(size=200)]
        assert draws.margin(problem, weak, perfect, self.config(), rng) < 0

    # ---- the column's own reading against its rest ------------------------------

    def test_a_numeric_column_has_a_linear_reading_and_a_level_column_none(
        self,
    ):
        values = pandas.Series(numpy.arange(30, dtype=float))
        design = fitting.Column(series=values).line()
        assert design.shape == (30, 1)
        gappy = values.where(values % 7 != 0)
        gaps = fitting.Column(series=gappy).line()
        assert gaps.shape == (30, 2)
        assert gaps[:, 1].tolist() == gappy.isna().astype(float).tolist()
        assert not numpy.isnan(gaps).any()
        days = pandas.Series(pandas.date_range("2020-01-01", periods=30))
        assert fitting.Column(series=days).line()[:, 0].tolist() == list(
            range(30)
        )
        assert (
            fitting.Column(series=pandas.Series([0.0, 1.0] * 15)).line() is None
        )
        assert (
            fitting.Column(series=pandas.Series(list("abc") * 10)).line()
            is None
        )

    def test_a_noisy_class_code_is_read_by_its_line_when_that_scores_higher(
        self,
    ):
        # The binary threshold plant (class code plus a quarter of a standard
        # deviation of noise): its smoother on ten quantile knots scores about
        # 0.993 AUC on breast cancer, its ranking about 0.997 (seed 2 of the
        # certificate), so the margin over its rest reads the line.
        rng = numpy.random.default_rng(0)
        y = numpy.r_[numpy.zeros(300), numpy.ones(300)]
        frame = pandas.DataFrame({"leak": y + 0.25 * rng.normal(size=600)})
        problem = outcome.Problem.form(
            pandas.Series(y.astype("int64")),
            "classification",
            self.config(),
            None,
            None,
        )
        (h,) = hypotheses.Skill(problem=problem).gauge(
            "leak", fitting.Column(series=frame["leak"]).basis()
        )
        read = hypotheses.Skill(problem=problem).reading(h, h.data, frame)
        straight = problem.predict(fitting.Column(series=frame["leak"]).line())
        smooth = problem.predict(h.data)
        score = problem.quantify(fitting.Column(series=frame["leak"]).line())
        if float(score(problem.y[None, :])[0]) > h.observed:
            assert numpy.allclose(read[0], straight[0])
        else:
            assert numpy.allclose(read[0], smooth[0])
        pair = mechanisms.Learned(
            feature="a & b",
            observed=0.9,
            statistic=None,
            binned=False,
            data=h.data,
            columns=("a", "b"),
        )
        assert numpy.allclose(
            hypotheses.Skill(problem=problem).reading(pair, h.data, frame)[0],
            smooth[0],
        )

    # ---- dated columns: values after the declared prediction time ---------------

    @staticmethod
    def closing(cutoff="2020-01-01"):
        start = pandas.Timestamp(cutoff)
        days = pandas.to_timedelta(numpy.arange(40) % 30 + 1, unit="D")
        return pandas.DataFrame(
            {
                "closed": start + days,
                "opened": start - days,
                "amount": numpy.arange(40, dtype=float),
                "y": [0, 1] * 20,
            }
        )

    def test_the_dated_mechanism_is_named_and_its_ceiling_is_zero(self):
        assert settings.DATED == "dated"
        assert settings.DATED_ID == "f4-leakage-dated"
        assert settings.DATED_DEFECT == "leak_dated"
        assert settings.LATE == 0.0
        assert settings.DATED in settings.WORDS

    def test_a_date_after_the_cutoff_is_late_and_one_before_it_is_not(self):
        frame = self.closing()
        found = records.Declarations(
            frame=frame, names=["closed", "opened", "amount"]
        ).dated("2020-01-01")
        assert [f.feature for f in found] == ["closed"]
        (late,) = found
        assert late.mechanism == settings.DATED
        assert late.statistic == 1.0 and late.lower == 1.0
        assert late.suspect and late.blocking and late.significant
        half = records.Declarations(frame=frame, names=["closed"]).dated(
            "2020-01-15"
        )
        assert half[0].statistic == pytest.approx(
            float((frame["closed"] > pandas.Timestamp("2020-01-15")).mean())
        )
        assert (
            records.Declarations(frame=frame, names=["closed"]).dated(
                "2020-03-01"
            )
            == []
        )
        assert (
            records.Declarations(frame=frame, names=["closed"]).dated(None)
            == []
        )

    def test_the_cutoff_meets_a_zoned_column_in_the_column_zone(self):
        frame = self.closing()
        frame["closed"] = frame["closed"].dt.tz_localize("UTC")
        assert [
            f.feature
            for f in records.Declarations(frame=frame, names=["closed"]).dated(
                "2020-01-01"
            )
        ]
        zoned = records.Declarations(frame=frame, names=["opened"]).dated(
            "2020-01-01T00:00:00+00:00"
        )
        assert zoned == []

    def test_a_cutoff_that_is_not_a_moment_is_refused(self):
        with pytest.raises(errors.InputError, match="cutoff"):
            records.Declarations(frame=self.closing(), names=["closed"]).dated(
                "soon"
            )

    def test_a_run_with_a_cutoff_blocks_a_closing_date(self):
        from scmle.assurance.admissibility.screen import vetting

        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"x": rng.normal(size=200), "y": rng.integers(0, 2, 200)}
        )
        frame["closed"] = pandas.Timestamp("2020-01-01") + pandas.to_timedelta(
            rng.integers(1, 30, 200), unit="D"
        )
        names = ["x", "closed"]
        report = vetting.Vetting.certified("y", "classification", 0).vet(
            frame, names, cutoff="2020-01-01"
        )
        assert "closed" in [f.feature for f in report.blocking]
        assert report.gates[settings.DATED] is certificates.Authority.GATING
        assert report.ceilings[settings.DATED] == settings.LATE
        assert any("dated" in s for s in report.sentences())
        plain = vetting.Vetting.certified("y", "classification", 0).vet(
            frame, names
        )
        assert settings.DATED not in plain.gates

    def test_the_prediction_time_is_declared_on_the_data_and_defaults_to_none(
        self,
    ):
        from scmle.contracts import tasks

        assert tasks.Dataset(uri="x", target="y").cutoff is None
        declared = tasks.Dataset(uri="x", target="y", cutoff="2020-01-01")
        assert declared.cutoff == "2020-01-01"
        assert tasks.Dataset.model_validate(declared.model_dump()) == declared
        with pytest.raises(ValueError, match="cutoff"):
            tasks.Dataset(uri="x", target="y", cutoff="soon")

    def test_an_unknown_task_is_refused_by_the_scan_not_raised_by_the_vetting(
        self,
    ):
        from scmle.assurance.admissibility.screen import vetting

        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"x": rng.normal(size=200), "y": rng.integers(0, 2, 200)}
        )
        wiring = vetting.Vetting.certified("y", "ranking", 0)
        assert isinstance(wiring.kind(), leakage.Categorical)
        found = wiring.vet(frame, ["x"])
        assert found.rationale.startswith("screen not run: task must be one of")
        assert any("binary" in note for note in found.notes)
