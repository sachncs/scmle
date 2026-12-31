"""Behavioural tests of the leakage submodules, imported by full name."""

import math

import numpy
import pandas
import pytest

from scmle.assurance.admissibility.leakage import assessment
from scmle.assurance.admissibility.leakage import conditional
from scmle.assurance.admissibility.leakage import fitting
from scmle.assurance.admissibility.leakage import kinds
from scmle.assurance.admissibility.leakage import missingness
from scmle.assurance.admissibility.leakage import settings
from scmle.assurance.admissibility.leakage import skill
from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification


class TestUnitLeakageparts:
    """The unit leakageparts tests."""

    @staticmethod
    def config(**changes):
        values = {"skill": 0.9, "ceiling": 0.5}
        values.update(changes)
        return settings.Config(**values)

    @staticmethod
    def fitter(target, cfg, groups=None):
        return fitting.Fitting(
            target=target, cfg=cfg, blocks=fitting.Blocks(groups=groups)
        )

    # ---- settings ---------------------------------------------------------------

    def test_the_constants_hold_their_registered_values(self):
        assert settings.DETECTOR_ID == "f4-leakage-skill"
        assert settings.TASKS == ("classification", "regression")
        assert settings.MAX_LEVELS == 50
        assert settings.EXPECTED_FISHER == 5.0
        assert settings.TARGET_BINS == 4
        assert settings.MIN_STRATUM_ROWS == 2
        assert settings.SKILL == "leakage.skill"
        assert settings.CONDITIONAL == "leakage.conditional"
        assert settings.MISSING == "leakage.missingness"
        assert settings.MIN_CLASSES == 2
        assert settings.BINARY_CLASSES == 2
        assert len(settings.LEAK_DEFECTS) == 4

    def test_a_default_config_has_the_documented_defaults(self):
        cfg = self.config()
        assert (cfg.alpha, cfg.permutations, cfg.folds) == (0.05, 199, 5)
        assert (cfg.confidence, cfg.bootstrap, cfg.minimum) == (0.95, 200, 100)
        assert (cfg.max_leaf_nodes, cfg.min_samples_leaf) == (8, 5)
        assert (cfg.strata, cfg.seed) == (8, 0)

    def test_the_certified_config_uses_the_certified_ceilings(self):
        assert settings.CERTIFIED.skill == 0.95
        assert settings.CERTIFIED.ceiling == 0.9

    def test_a_ceiling_of_exactly_one_is_accepted(self):
        assert self.config(skill=1.0, ceiling=1.0).skill == 1

    @pytest.mark.parametrize("name", ["skill", "ceiling"])
    @pytest.mark.parametrize("value", [0.0, 1.0000001, -0.1])
    def test_a_ceiling_outside_the_unit_interval_is_refused(self, name, value):
        with pytest.raises(
            errors.InputError, match=rf"^{name} must be within \(0, 1\]$"
        ):
            self.config(**{name: value})

    @pytest.mark.parametrize("name", ["alpha", "confidence"])
    @pytest.mark.parametrize("value", [0.0, 1.0])
    def test_a_level_at_either_end_is_refused(self, name, value):
        with pytest.raises(
            errors.InputError, match=rf"{name} must be within \(0, 1\)"
        ):
            self.config(**{name: value})

    def test_a_boolean_ceiling_is_refused(self):
        with pytest.raises(errors.InputError, match="finite number"):
            self.config(skill=True)

    def test_permutations_below_the_budget_minimum_are_refused(self):
        with pytest.raises(
            errors.InputError, match="permutations must be at least 20"
        ):
            self.config(permutations=19)

    def test_permutations_that_cannot_reach_alpha_are_refused(self):
        with pytest.raises(errors.InputError, match="too few to reach alpha"):
            self.config(alpha=0.01, permutations=98)
        assert self.config(alpha=0.01, permutations=99).permutations == 99

    @pytest.mark.parametrize(
        ("field", "low"),
        [
            ("folds", 1),
            ("bootstrap", 1),
            ("minimum", 0),
            ("max_leaf_nodes", 1),
            ("min_samples_leaf", 0),
            ("strata", 1),
            ("seed", -1),
        ],
    )
    def test_a_count_below_its_minimum_is_refused(self, field, low):
        with pytest.raises(errors.InputError, match=rf"^{field} must be"):
            self.config(**{field: low})
        assert getattr(self.config(**{field: low + 1}), field) == low + 1

    # ---- fitting ----------------------------------------------------------------

    def test_a_numeric_feature_is_one_column_keeping_nan(self):
        out = fitting.Fitting.design(pandas.Series([1.0, numpy.nan, 3.0]))
        assert out.shape == (3, 1)
        assert out[0, 0] == 1.0 and math.isnan(out[1, 0]) and out[2, 0] == 3.0

    def test_a_boolean_feature_is_one_hot_encoded(self):
        out = fitting.Fitting.design(pandas.Series([True, False, True]))
        assert out.tolist() == [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]

    def test_a_categorical_feature_gets_a_missing_level(self):
        out = fitting.Fitting.design(
            pandas.Series(["a", None, "b"], dtype="object")
        )
        # columns sorted: <missing>, a, b
        assert out.tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 1]]

    def test_levels_beyond_the_most_frequent_are_pooled(self):
        values = [f"v{i}" for i in range(60)] + ["v0"] * 5
        out = fitting.Fitting.design(pandas.Series(values))
        assert out.shape == (65, settings.MAX_LEVELS + 1)
        assert out.sum(axis=1).tolist() == [1.0] * 65

    def test_vectorize_encodes_sorted_class_codes(self):
        out = kinds.Target.named("classification").vectorize(
            pandas.Series(["b", "a", "b"])
        )
        assert out.dtype == numpy.int64
        assert out.tolist() == [1, 0, 1]

    def test_vectorize_keeps_a_regression_target_as_floats(self):
        out = kinds.Target.named("regression").vectorize(
            pandas.Series([1, 2, 3])
        )
        assert out.dtype == numpy.float64
        assert out.tolist() == [1.0, 2.0, 3.0]

    def test_vectorize_refuses_an_unknown_task_missing_values_and_one_class(
        self,
    ):
        with pytest.raises(errors.InputError, match="task must be one of"):
            kinds.Target.named("ranking").vectorize(pandas.Series([1, 2]))
        with pytest.raises(errors.InputError, match="missing values"):
            kinds.Target.named("regression").vectorize(
                pandas.Series([1.0, None])
            )
        with pytest.raises(errors.InputError, match="two classes"):
            kinds.Target.named("classification").vectorize(
                pandas.Series([1, 1, 1])
            )

    def test_permute_within_groups_moves_rows_only_inside_their_group(self):
        groups = numpy.array([0, 0, 0, 1, 1, 1, 2, 2])
        rng = numpy.random.default_rng(0)
        order = fitting.Blocks(groups=groups, block=3).permute(8, rng)
        assert sorted(order.tolist()) == list(range(8))
        assert (groups[order] == groups).all()

    def test_permute_within_blocks_keeps_the_ragged_last_block(self):
        rng = numpy.random.default_rng(1)
        order = fitting.Blocks(block=3).permute(7, rng)
        assert sorted(order[:3].tolist()) == [0, 1, 2]
        assert sorted(order[3:6].tolist()) == [3, 4, 5]
        assert order[6] == 6

    def test_permute_without_structure_is_a_global_permutation(self):
        order = fitting.Blocks().permute(50, numpy.random.default_rng(2))
        assert sorted(order.tolist()) == list(range(50))
        expected = numpy.random.default_rng(2).permutation(50)
        assert order.tolist() == expected.tolist()

    def test_carve_caps_group_folds_at_the_group_count(self):
        y = numpy.array([0, 1] * 6)
        groups = numpy.repeat([0, 1, 2], 4)
        splits = fitting.Blocks(groups=groups).carve(
            y, kinds.Categorical(), 5, 0
        )
        assert len(splits) == 3
        for train, test in splits:
            assert set(groups[train]).isdisjoint(set(groups[test]))

    def test_carve_with_blocks_is_contiguous_and_unshuffled(self):
        splits = fitting.Blocks(block=5).carve(
            numpy.arange(10.0), kinds.Continuous(), 2, 0
        )
        assert [t.tolist() for train, t in splits] == [
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9],
        ]

    def test_carve_stratifies_classification_folds(self):
        y = numpy.array([0] * 10 + [1] * 10)
        splits = fitting.Blocks().carve(y, kinds.Categorical(), 5, 3)
        assert len(splits) == 5
        for train, test in splits:
            assert len(train) + len(test) == 20
            assert numpy.bincount(y[test]).tolist() == [2, 2]

    def test_carve_shuffles_regression_folds_reproducibly(self):
        y = numpy.arange(20.0)
        first = fitting.Blocks().carve(y, kinds.Continuous(), 4, 7)
        second = fitting.Blocks().carve(y, kinds.Continuous(), 4, 7)
        assert [t.tolist() for train, t in first] == [
            t.tolist() for train, t in second
        ]
        assert next(t.tolist() for train, t in first) != [0, 1, 2, 3, 4]

    def test_auc_counts_ties_as_half(self):
        truth = numpy.array([0, 1, 0, 1])
        assert (
            kinds.Categorical.auc(truth, numpy.array([0.0, 1.0, 0.0, 1.0]))
            == 1.0
        )
        assert (
            kinds.Categorical.auc(truth, numpy.array([1.0, 0.0, 1.0, 0.0]))
            == 0.0
        )
        assert kinds.Categorical.auc(truth, numpy.ones(4)) == 0.5
        assert kinds.Categorical.auc(
            numpy.array([0, 1, 1]), numpy.array([0.5, 0.5, 1.0])
        ) == (0.75)

    def test_auc_needs_both_classes(self):
        with pytest.raises(errors.InputError, match="both classes are needed"):
            kinds.Categorical.auc(numpy.ones(3, dtype=int), numpy.arange(3.0))

    def test_predictiveness_of_a_regression_is_r_squared(self):
        y = numpy.array([1.0, 2.0, 3.0, 4.0])
        assert kinds.Continuous().skill(y.copy(), y) == 1.0
        assert kinds.Continuous().skill(numpy.full(4, 2.5), y) == 0.0
        pred = numpy.array([1.0, 2.0, 3.0, 5.0])
        assert kinds.Continuous().skill(pred, y) == pytest.approx(0.8)

    def test_predictiveness_of_a_constant_target_is_refused(self):
        with pytest.raises(errors.InputError, match="constant target"):
            kinds.Continuous().skill(numpy.ones(3), numpy.ones(3))

    def test_predictiveness_of_two_classes_uses_the_second_column(self):
        y = numpy.array([0, 1, 0, 1])
        pred = numpy.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
        assert kinds.Categorical().skill(pred, y) == 1.0

    def test_predictiveness_of_three_classes_is_the_macro_auc(self):
        y = numpy.array([0, 1, 2, 0, 1, 2])
        pred = numpy.eye(3)[y]
        assert kinds.Categorical().skill(pred, y) == 1.0

    def test_out_of_fold_fills_absent_classes_with_zero(self):
        x = numpy.arange(6.0).reshape(-1, 1)
        y = numpy.array([0, 0, 0, 1, 1, 2])
        splits = [(numpy.arange(3), numpy.arange(3, 6))]
        out = kinds.Categorical().predict(x, y, splits, self.config(), 0)
        assert out.shape == (6, 3)
        assert out[3:].tolist() == [[1.0, 0.0, 0.0]] * 3
        assert out[:3].tolist() == [[0.0, 0.0, 0.0]] * 3

    def test_out_of_fold_regression_predicts_from_other_folds(self):
        x = numpy.arange(20.0).reshape(-1, 1)
        y = numpy.arange(20.0)
        splits = [(numpy.arange(10), numpy.arange(10, 20))]
        cfg = self.config(min_samples_leaf=10)
        out = kinds.Continuous().predict(x, y, splits, cfg, 0)
        assert out[10:].tolist() == [4.5] * 10
        assert out[:10].tolist() == [0.0] * 10

    def test_crossfit_finds_a_perfect_copy_of_the_target(self):
        y = numpy.array([0, 1] * 50)
        score, pred = self.fitter(kinds.Categorical(), self.config()).crossfit(
            y.reshape(-1, 1).astype(float), y, 0
        )
        assert score == 1.0
        assert pred.shape == (100, 2)

    def test_rescore_returns_none_when_a_resample_misses_a_class(self):
        y = numpy.array([0] * 99 + [1])
        pred = numpy.column_stack([1 - y, y]).astype(float)

        class Fixed:
            def integers(self, low, high, size):
                return numpy.zeros(size, dtype=int)

        assert (
            self.fitter(kinds.Categorical(), self.config()).rescore(
                pred, y, None, Fixed()
            )
            is None
        )

    def test_rescore_resamples_whole_groups(self):
        y = numpy.array([0.0, 1.0, 2.0, 3.0])
        members = [numpy.array([0, 1]), numpy.array([2, 3])]

        class Fixed:
            def integers(self, low, high, size):
                assert (low, high, size) == (0, 2, 2)
                return numpy.array([0, 1])

        assert (
            self.fitter(kinds.Continuous(), self.config()).rescore(
                y.copy(), y, members, Fixed()
            )
            == 1.0
        )

    def test_lower_bound_is_minus_infinity_when_no_draw_is_computable(self):
        y = numpy.ones(10)
        bound = self.fitter(kinds.Continuous(), self.config(bootstrap=5)).hedge(
            y, y, numpy.random.default_rng(0)
        )
        assert bound == -math.inf

    def test_lower_bound_of_perfect_predictions_is_one(self):
        y = numpy.arange(30.0)
        groups = numpy.repeat(numpy.arange(10), 3)
        bound = self.fitter(
            kinds.Continuous(), self.config(bootstrap=10), groups
        ).hedge(y, y, numpy.random.default_rng(0))
        assert bound == 1.0

    def test_build_refuses_groups_together_with_blocks(self):
        with pytest.raises(errors.InputError, match="groups or block_size"):
            fitting.Fitting.build(
                "regression", self.config(), pandas.Series([0]), 2
            )

    def test_build_reads_the_task_and_the_groups(self):
        built = fitting.Fitting.build(
            "classification", self.config(), pandas.Series(["g", "h"])
        )
        assert isinstance(built.target, kinds.Categorical)
        assert built.blocks.groups.tolist() == ["g", "h"]
        assert fitting.Fitting.build(
            "regression", self.config(), None, 2
        ).blocks == (fitting.Blocks(block=2))
        with pytest.raises(errors.InputError, match="task"):
            fitting.Fitting.build("ranking", self.config())

    def test_measure_returns_one_null_skill_per_permutation(self):
        y = numpy.array([0, 1] * 30)
        x = y.reshape(-1, 1).astype(float)
        cfg = self.config(permutations=20, min_samples_leaf=2)

        def draw(rng):
            return x, y[rng.permutation(len(y))]

        observed, pred, null = self.fitter(kinds.Categorical(), cfg).measure(
            x, y, "p", draw
        )
        assert observed == 1.0
        assert pred.shape == (60, 2)
        assert len(null) == 20
        assert max(null) < 1.0

    def test_significance_counts_ties_as_exceeding(self):
        assert fitting.Fitting.significance(0.5, [0.1, 0.5, 0.9]) == 0.75
        assert fitting.Fitting.significance(1.0, [0.1, 0.2, 0.3]) == 0.25
        assert fitting.Fitting.significance(0.0, []) == 1.0

    def test_sufficient_needs_rows_and_enough_of_each_class(self):
        cfg = self.config(minimum=10, folds=3)
        assert not kinds.Continuous().sufficient(numpy.zeros(9), cfg)
        assert kinds.Continuous().sufficient(numpy.zeros(10), cfg)
        assert kinds.Categorical().sufficient(
            numpy.array([0] * 7 + [1] * 3), cfg
        )
        assert not kinds.Categorical().sufficient(
            numpy.array([0] * 8 + [1] * 2), cfg
        )

    # ---- conditional ------------------------------------------------------------

    def test_strata_are_one_when_there_are_no_other_features(self):
        labels = conditional.Conditional.stratify(
            pandas.Series([1.0, 2.0, 3.0]),
            pandas.DataFrame(index=range(3)),
            self.config(),
        )
        assert labels.dtype == numpy.int64
        assert labels.tolist() == [0, 0, 0]

    def test_strata_follow_the_other_features_for_a_numeric_feature(self):
        others = pandas.DataFrame({"z": [0.0] * 10 + [1.0] * 10})
        feature = pandas.Series([0.0] * 10 + [5.0] * 9 + [numpy.nan])
        labels = conditional.Conditional.stratify(
            feature, others, self.config(strata=2)
        )
        assert len(set(labels[:10])) == 1 and len(set(labels[10:])) == 1
        assert labels[0] != labels[10]

    def test_strata_of_a_categorical_feature_come_from_a_classifier(self):
        others = pandas.DataFrame({"z": [0.0] * 10 + [1.0] * 10})
        feature = pandas.Series(["a"] * 10 + ["b"] * 10)
        labels = conditional.Conditional.stratify(
            feature, others, self.config(strata=4)
        )
        assert len(set(labels.tolist())) == 2

    def test_scramble_moves_rows_only_within_their_stratum(self):
        members = [numpy.array([0, 2, 4]), numpy.array([1, 3])]
        order = conditional.Conditional.scramble(
            6, members, numpy.random.default_rng(0)
        )
        assert sorted(order[[0, 2, 4]].tolist()) == [0, 2, 4]
        assert sorted(order[[1, 3]].tolist()) == [1, 3]
        assert order[5] == 5

    # ---- skill ------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("suspect", "low", "gate", "expected"),
        [
            (
                True,
                False,
                certificates.Authority.GATING,
                qualification.Decision.QUARANTINE,
            ),
            (
                True,
                True,
                certificates.Authority.GATING,
                qualification.Decision.QUARANTINE,
            ),
            (
                True,
                False,
                certificates.Authority.DESCRIPTIVE,
                qualification.Decision.WARN,
            ),
            (
                False,
                True,
                certificates.Authority.GATING,
                qualification.Decision.WARN,
            ),
            (
                False,
                False,
                certificates.Authority.GATING,
                qualification.Decision.PASS,
            ),
            (
                False,
                False,
                certificates.Authority.DESCRIPTIVE,
                qualification.Decision.PASS,
            ),
        ],
    )
    def test_decide_picks_and_demotes_the_decision(
        self, suspect, low, gate, expected
    ):
        assert skill.Skill.decide(suspect, low, gate) is expected

    def test_summarize_writes_the_skill_check(self):
        cfg = self.config(seed=3)
        check = skill.Skill.summarize(
            "leakage.skill.f",
            cfg,
            (0.8, [0.4, 0.6], 0.7, 0.05),
            40,
            qualification.Decision.WARN,
            qualification.Subset.CONFIRMATION,
        )
        assert check.identifier == "leakage.skill.f"
        assert check.statistic == 0.8
        assert check.p_value == 0.05
        assert check.interval == (0.7, 0.8)
        assert check.effect == pytest.approx(0.3)
        assert check.n == 40
        assert check.decision is qualification.Decision.WARN
        assert check.subset is qualification.Subset.CONFIRMATION
        assert check.seeds[0] == 3 and check.seeds[2] == 1
        assert check.tier is qualification.Tier.UNVERIFIED
        assert "permuted within its blocks" in check.null

    def test_summarize_drops_the_interval_for_an_infinite_bound(self):
        check = skill.Skill.summarize(
            "p",
            self.config(),
            (0.5, [0.5], -math.inf, 1.0),
            4,
            qualification.Decision.PASS,
            qualification.Subset.EXPLORATION,
        )
        assert check.interval is None
        assert check.effect == 0.0

    def test_summarize_caps_the_interval_below_at_the_bound(self):
        check = skill.Skill.summarize(
            "p",
            self.config(),
            (0.5, [0.0], 0.6, 0.5),
            4,
            qualification.Decision.PASS,
            qualification.Subset.EXPLORATION,
        )
        assert check.interval == (0.6, 0.6)

    # ---- missingness ------------------------------------------------------------

    def test_cramers_v_is_zero_for_empty_or_single_line_tables(self):
        assert missingness.Missingness.associate(numpy.zeros((2, 2))) == 0.0
        assert missingness.Missingness.associate(numpy.array([[3, 4]])) == 0.0
        assert missingness.Missingness.associate(numpy.array([[3], [4]])) == 0.0

    def test_cramers_v_of_a_perfect_and_a_null_association(self):
        assert missingness.Missingness.associate(
            numpy.array([[5, 0], [0, 5]])
        ) == pytest.approx(1.0)
        assert (
            missingness.Missingness.associate(numpy.array([[5, 5], [5, 5]]))
            == 0.0
        )
        # chi2 = 400/21 on 40 rows of a 2x2 table
        v = missingness.Missingness.associate(numpy.array([[10, 10], [5, 15]]))
        assert v == pytest.approx(
            math.sqrt((40 * (150 - 50) ** 2 / (20 * 20 * 15 * 25)) / 40)
        )

    def test_bucket_keeps_classes_and_bins_a_continuous_target(self):
        classes = kinds.Categorical().bucket(pandas.Series([1, 2, 1]))
        assert classes.dtype == object and classes.tolist() == [1, 2, 1]
        bins = kinds.Continuous().bucket(pandas.Series(numpy.arange(8.0)))
        assert bins.nunique() == 4
        constant = kinds.Continuous().bucket(pandas.Series([1.0] * 3 + [2.0]))
        assert constant.nunique() == 2

    def test_missingness_refuses_mismatched_lengths(self):
        with pytest.raises(errors.InputError, match="same length"):
            missingness.Missingness.test(
                pandas.Series([1.0]),
                pandas.Series([1, 2]),
                "classification",
                self.config(),
            )

    def test_missingness_is_none_for_never_or_always_missing_or_one_class(self):
        target = pandas.Series([0, 1, 0, 1])
        full = pandas.Series([1.0, 2.0, 3.0, 4.0])
        empty = pandas.Series([numpy.nan] * 4)
        some = pandas.Series([numpy.nan, 1.0, 2.0, 3.0])
        assert (
            missingness.Missingness.test(
                full, target, "classification", self.config()
            )
            is None
        )
        assert (
            missingness.Missingness.test(
                empty, target, "classification", self.config()
            )
            is None
        )
        assert (
            missingness.Missingness.test(
                some, pandas.Series([1] * 4), "classification", self.config()
            )
            is None
        )

    def test_a_small_table_uses_fisher_and_reports_the_counts(self):
        feature = pandas.Series([numpy.nan, numpy.nan, 1.0, 2.0], name="f")
        target = pandas.Series([1, 1, 0, 0])
        out = missingness.Missingness.test(
            feature, target, "classification", self.config()
        )
        assert out.method == "fisher"
        assert out.p_value == pytest.approx(1 / 3)
        assert out.missing == 2 and out.n == 4
        assert out.feature == "f"
        assert not out.suspect
        assert out.check.identifier == "leakage.missingness.f"
        assert out.check.decision is qualification.Decision.WARN
        assert out.check.seeds[2] == 0
        assert out.check.interval is None
        assert out.check.statistic == out.association == out.check.effect

    def test_a_large_association_is_a_gated_suspect_by_chi_square(self):
        n = 200
        target = pandas.Series([0, 1] * (n // 2))
        feature = pandas.Series(
            numpy.where(target == 1, numpy.nan, 1.0), name="g"
        )
        cfg = self.config(minimum=n)
        out = missingness.Missingness.test(
            feature,
            target,
            "classification",
            cfg,
            certificates.Authority.GATING,
        )
        assert out.method == "chi2"
        assert out.association == pytest.approx(1.0)
        assert out.suspect
        assert out.check.decision is qualification.Decision.QUARANTINE
        demoted = missingness.Missingness.test(
            feature, target, "classification", cfg
        )
        assert demoted.check.decision is qualification.Decision.WARN
        weak = missingness.Missingness.test(
            feature,
            target,
            "classification",
            self.config(minimum=n + 1),
            certificates.Authority.GATING,
        )
        assert not weak.suspect

    def test_an_association_below_the_ceiling_is_not_a_suspect(self):
        rng = numpy.random.default_rng(0)
        target = pandas.Series(rng.integers(0, 2, 400))
        feature = pandas.Series(rng.normal(size=400))
        feature[rng.random(400) < 0.3] = numpy.nan
        out = missingness.Missingness.test(
            feature,
            target,
            "classification",
            self.config(),
            certificates.Authority.GATING,
        )
        assert not out.suspect
        assert out.check.decision is qualification.Decision.PASS

    # ---- assessment -------------------------------------------------------------

    @staticmethod
    def make_check(name):
        return qualification.Check(
            identifier=name,
            null="n",
            statistic=0.0,
            p_value=1.0,
            interval=None,
            effect=0.0,
            n=1,
            decision=qualification.Decision.PASS,
            subset=qualification.Subset.EXPLORATION,
            seeds=(0, name, 0),
            tier=qualification.Tier.UNVERIFIED,
        )

    @staticmethod
    def make_assessment(
        name, bound=0.5, with_missing=True, with_conditional=False
    ):
        test = skill.Skill(
            feature=name,
            skill=0.7,
            null=0.5,
            floor=bound,
            p_value=0.01,
            n=50,
            power=False,
            suspect=True,
            check=TestUnitLeakageparts.make_check(f"s.{name}"),
        )
        cond = (
            conditional.Conditional(
                feature=name,
                skill=0.7,
                null=0.5,
                p_value=0.02,
                strata=3,
                signal=True,
                check=TestUnitLeakageparts.make_check(f"c.{name}"),
            )
            if with_conditional
            else None
        )
        miss = (
            missingness.Missingness(
                feature=name,
                method="chi2",
                p_value=0.03,
                association=0.4,
                missing=5,
                n=50,
                suspect=False,
                check=TestUnitLeakageparts.make_check(f"m.{name}"),
            )
            if with_missing
            else None
        )
        return assessment.Assessment(
            feature=name,
            skill=test,
            conditional=cond,
            missingness=miss,
            suspect=True,
            escalated=with_conditional,
        )

    def test_assessment_checks_skip_the_tests_that_did_not_run(self):
        one = self.make_assessment("a", with_missing=False)
        assert [c.identifier for c in one.checks] == ["s.a"]
        full = self.make_assessment("b", with_conditional=True)
        assert [c.identifier for c in full.checks] == ["s.b", "c.b", "m.b"]

    def test_assessments_report_suspects_checks_and_a_document(self):
        report = assessment.Assessments(
            assessments=(
                self.make_assessment("a", bound=-math.inf, with_missing=False),
                self.make_assessment("b", with_conditional=True),
            ),
            gate=certificates.Authority.DESCRIPTIVE,
        )
        assert report.suspects == {"a": True, "b": True}
        assert [c.identifier for c in report.checks] == [
            "s.a",
            "s.b",
            "c.b",
            "m.b",
        ]
        doc = report.encode()
        assert doc["note"] == "statistical suspicion only; not proof of leakage"
        assert doc["gate"] == "descriptive"
        first, second = doc["features"]
        assert first == {
            "feature": "a",
            "suspect": True,
            "escalated": False,
            "skill": 0.7,
            "skill_lower_bound": None,
            "skill_p_value": 0.01,
            "low_power": False,
            "conditional_p_value": None,
            "missingness_p_value": None,
            "missingness_cramers_v": None,
        }
        assert second["skill_lower_bound"] == 0.5
        assert second["conditional_p_value"] == 0.02
        assert second["missingness_p_value"] == 0.03
        assert second["missingness_cramers_v"] == 0.4
        assert second["escalated"] is True
