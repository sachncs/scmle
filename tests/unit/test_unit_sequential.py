"""Stabilized sequential IPW: declaration, panel, weighting, estimator, report."""

import dataclasses
import math

import numpy
import pandas
import pytest
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.sequential import declaration
from scmle.evaluation.sequential import estimator
from scmle.evaluation.sequential import panel
from scmle.evaluation.sequential import report
from scmle.evaluation.sequential import weighting
from tests.unit.test_sequential_estimation import SequentialEstimation

# The fields of `report.Estimate`, in declaration order.
FIELDS = (
    "regime",
    "treatment",
    "estimate",
    "standard_error",
    "interval",
    "rows",
    "weights",
    "ess",
)


class TestUnitSequential:
    """The unit sequential tests."""

    @staticmethod
    def estimate(*values):
        return report.Estimate(**dict(zip(FIELDS, values, strict=True)))

    @pytest.fixture(scope="module")
    def fitted(self):
        return estimator.Estimator(SequentialEstimation.make_estimand()).fit(
            SequentialEstimation.make_frame()
        )

    # declaration

    def test_the_declaration_constants_are_fixed(self):
        assert declaration.PROPENSITY_CLIP_CEILING == 0.5
        assert declaration.MIN_PERIODS == 2
        assert declaration.REGIME_COUNT == 2
        assert declaration.COVARIANCE_DIMENSION == 2
        assert declaration.SHA256_HEX_LENGTH == 64
        assert declaration.MATRIX_NDIM == 2
        assert {
            "consistency",
            "positivity",
            "sequential_exchangeability",
            "no_unmeasured_time_varying_confounding",
            "time_varying_covariates_are_pre_treatment",
            "complete_follow_up",
        } == declaration.REQUIRED_ASSUMPTIONS

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"name": ""}, "estimand name must not be empty"),
            (
                {"time_varying_covariates": ("",)},
                "column names must be non-empty",
            ),
            (
                {"time_varying_covariates": ("baseline_score",)},
                "columns must be unique",
            ),
            ({"population": " "}, "population must not be empty"),
            ({"assumptions": ()}, "needs explicit assumptions"),
            (
                {"assumptions": ("consistency",)},
                (
                    "missing required assumptions: complete_follow_up, "
                    "no_unmeasured_time_varying_confounding, positivity, "
                    "sequential_exchangeability, "
                    "time_varying_covariates_are_pre_treatment"
                ),
            ),
            ({"target_treatment": 2}, "target_treatment must be 0 or 1"),
            (
                {"comparator_treatment": -1},
                "comparator_treatment must be 0 or 1",
            ),
            (
                {"comparator_treatment": 1},
                "target and comparator treatments must differ",
            ),
        ],
    )
    def test_an_invalid_estimand_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=message):
            dataclasses.replace(SequentialEstimation.make_estimand(), **changes)

    def test_an_estimand_serialises_grouped_keys(self):
        record = SequentialEstimation.make_estimand().encode()
        assert record["covariates"] == {
            "baseline": ("baseline_score",),
            "varying": ("state",),
        }
        assert record["regimes"] == {"target": 1, "comparator": 0}
        assert record["subject"] == "subject_id"

    def test_a_default_config_has_the_documented_policy(self):
        assert declaration.Config().encode() == {
            "confidence": 0.95,
            "clip": 0.01,
            "weight": 20.0,
            "missingness": "reject",
            "seed": 0,
            "tolerance": 1e-08,
            "iterations": 100,
            "reference": 1e-06,
            "trimming": "none",
            "minimums": {"subjects": 30, "arm": 2, "ess": 5.0},
        }

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"confidence": 1.0}, "confidence must lie strictly"),
            ({"clip": 0.5}, "^clip must lie strictly"),
            ({"weight": 1.0}, "^weight must be finite and greater"),
            (
                {"weight": math.inf},
                "^weight must be finite and greater",
            ),
            (
                {"missingness": "x"},
                "missingness must be reject or complete_case",
            ),
            ({"seed": 1.0}, "seed must be a non-negative integer"),
            ({"tolerance": -1.0}, "tolerance must be positive and finite"),
            (
                {"minimum_subjects": 0},
                "minimum_subjects must be a positive integer",
            ),
            (
                {"minimum_arm_rows": False},
                "minimum_arm_rows must be a positive integer",
            ),
            ({"minimum_effective_sample_size": -1.0}, "must be positive"),
        ],
    )
    def test_an_invalid_config_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=message):
            declaration.Config(**changes)

    # panel

    def test_a_conformance_names_every_declared_column(self):
        assert panel.Panel(
            frame=SequentialEstimation.make_frame(),
            estimand=SequentialEstimation.make_estimand(),
        ).conform() == [
            "subject_id",
            "time",
            "treatment",
            "outcome",
            "baseline_score",
            "state",
        ]
        with pytest.raises(
            errors.InputError, match=r"missing columns: \['state'\]"
        ):
            panel.Panel(
                frame=SequentialEstimation.make_frame().drop(columns="state"),
                estimand=SequentialEstimation.make_estimand(),
            ).conform()

    def test_a_situation_rejects_missing_non_finite_and_duplicate_keys(self):
        estimand = SequentialEstimation.make_estimand()
        gap = SequentialEstimation.make_frame().astype({"time": float})
        gap.loc[0, "time"] = numpy.nan
        with pytest.raises(errors.InputError, match="must not be missing"):
            panel.Panel(frame=gap, estimand=estimand).situate()
        endless = SequentialEstimation.make_frame().astype({"time": float})
        endless.loc[0, "time"] = numpy.inf
        with pytest.raises(
            errors.InputError, match="column 'time' contains non-finite"
        ):
            panel.Panel(frame=endless, estimand=estimand).situate()
        doubled = pandas.concat(
            [
                SequentialEstimation.make_frame(),
                SequentialEstimation.make_frame().iloc[[0]],
            ]
        )
        with pytest.raises(
            errors.InputError, match="duplicate subject-time rows"
        ):
            panel.Panel(frame=doubled, estimand=estimand).situate()

    def test_a_chronology_rejects_only_equal_neighbours(self):
        estimand = SequentialEstimation.make_estimand()
        descending = pandas.DataFrame({"subject_id": [1, 1], "time": [2, 1]})
        assert (
            panel.Panel(frame=descending, estimand=estimand).chronologize()
            is None
        )
        with pytest.raises(errors.InputError, match="strictly increasing"):
            panel.Panel.nonrepeating([1, 2, 2])
        assert panel.Panel.nonrepeating([3, 1, 3]) is None

    def test_an_order_sorts_distinct_periods_or_rejects_mixed_types(self):
        frame = pandas.DataFrame({"time": [3, 1, 3, 2]})
        estimand = SequentialEstimation.make_estimand()
        assert panel.Panel(frame=frame, estimand=estimand).order() == [1, 2, 3]
        mixed = pandas.DataFrame({"time": [1, "a"]})
        with pytest.raises(errors.InputError, match="invalid ordering"):
            panel.Panel(frame=mixed, estimand=estimand).order()

    def test_a_preparation_counts_subjects_and_drops_whole_subjects(self):
        raw = SequentialEstimation.make_frame()
        prepared, rows, subjects, dropped = panel.Panel(
            frame=raw, estimand=SequentialEstimation.make_estimand()
        ).prepare(declaration.Config())
        assert (rows, subjects, dropped) == (0, 180, 0)
        assert len(prepared) == len(raw)
        raw.loc[0, "state"] = numpy.nan
        with pytest.raises(
            errors.InputError, match="missing treatment, outcome"
        ):
            panel.Panel(
                frame=raw, estimand=SequentialEstimation.make_estimand()
            ).prepare(declaration.Config())
        prepared, rows, subjects, dropped = panel.Panel(
            frame=raw, estimand=SequentialEstimation.make_estimand()
        ).prepare(declaration.Config(missingness="complete_case"))
        assert (rows, subjects, dropped) == (3, 180, 1)
        assert raw.loc[0, "subject_id"] not in set(prepared["subject_id"])

    def test_a_preparation_rejects_unbalanced_and_small_panels(self):
        estimand = SequentialEstimation.make_estimand()
        with pytest.raises(
            errors.KindError, match="must be a pandas DataFrame"
        ):
            panel.Panel(frame={}, estimand=estimand).prepare(
                declaration.Config()
            )
        with pytest.raises(errors.InputError, match="must not be empty"):
            panel.Panel(frame=pandas.DataFrame(), estimand=estimand).prepare(
                declaration.Config()
            )
        one = SequentialEstimation.make_frame()
        one = one[one.time == 0]
        with pytest.raises(errors.InputError, match="at least two periods"):
            panel.Panel(frame=one, estimand=estimand).prepare(
                declaration.Config()
            )
        holes = SequentialEstimation.make_frame().drop(index=[0])
        with pytest.raises(errors.InputError, match="one row at every period"):
            panel.Panel(frame=holes, estimand=estimand).prepare(
                declaration.Config()
            )
        few = SequentialEstimation.make_frame()
        few = few[few.subject_id < 29]
        with pytest.raises(errors.InputError, match="insufficient subjects"):
            panel.Panel(frame=few, estimand=estimand).prepare(
                declaration.Config()
            )
        binary = SequentialEstimation.make_frame()
        binary.loc[0, "treatment"] = 3
        with pytest.raises(errors.InputError, match="treatment must be binary"):
            panel.Panel(frame=binary, estimand=estimand).prepare(
                declaration.Config()
            )
        gone = SequentialEstimation.make_frame().assign(outcome=numpy.nan)
        with pytest.raises(errors.InputError, match="left no subjects"):
            panel.Panel(frame=gone, estimand=estimand).prepare(
                declaration.Config(missingness="complete_case")
            )

    def test_a_pretreatment_check_rejects_varying_baselines(self):
        varying = SequentialEstimation.make_frame()
        varying.loc[1, "baseline_score"] += 1
        with pytest.raises(
            errors.InputError,
            match="baseline covariate 'baseline_score' varies",
        ):
            panel.Panel(
                frame=varying, estimand=SequentialEstimation.make_estimand()
            ).pretreat()

    def test_a_tabulation_builds_subject_by_period_arrays(self):
        frame = pandas.DataFrame(
            {
                "subject_id": [2, 2, 1, 1],
                "time": [0, 1, 0, 1],
                "treatment": [1.0, 0.0, 0.0, 1.0],
                "outcome": [5.0, 6.0, 7.0, 8.0],
                "baseline_score": [0.5, 0.5, 0.25, 0.25],
                "state": [1.0, 2.0, 3.0, 4.0],
            }
        )
        found = panel.Matrices.arrange(
            frame, SequentialEstimation.make_estimand(), [0, 1], [1, 2]
        )
        assert found.treatment.tolist() == [[0.0, 1.0], [1.0, 0.0]]
        assert found.outcome.tolist() == [[7.0, 8.0], [5.0, 6.0]]
        assert found.baseline.tolist() == [[0.25], [0.5]]
        assert found.varying.tolist() == [[[3.0], [4.0]], [[1.0], [2.0]]]
        tabulated = panel.Matrices.tabulate(
            frame, SequentialEstimation.make_estimand()
        )
        assert (tabulated.periods, tabulated.subjects) == ([0, 1], [1, 2])
        assert tabulated.treatment.tolist() == found.treatment.tolist()

    # weighting

    def test_a_regression_rejects_bad_shapes(self):
        with pytest.raises(errors.InputError, match="two-dimensional"):
            weighting.Logit.fit(
                numpy.zeros(3), numpy.zeros(3), declaration.Config()
            )
        with pytest.raises(errors.InputError, match="matching rows"):
            weighting.Logit.fit(
                numpy.zeros((3, 1)), numpy.zeros(2), declaration.Config()
            )

    def test_a_regression_of_a_constant_treatment_does_not_converge(self):
        with pytest.raises(
            errors.InputError, match="did not converge within policy bound"
        ):
            weighting.Logit.fit(
                numpy.zeros((10, 0)),
                numpy.ones(10),
                declaration.Config(iterations=3),
            )

    def test_a_regression_of_no_features_is_the_mean(self):
        t = numpy.array([1.0, 0.0, 0.0, 1.0, 1.0])
        model = weighting.Logit.fit(
            numpy.zeros((5, 0)), t, declaration.Config()
        )
        numpy.testing.assert_allclose(model.probability, 0.6, atol=1e-7)

    @staticmethod
    def logit(covariates, propensity):
        return weighting.Logit(
            covariates=covariates,
            coefficients=numpy.zeros(covariates.shape[1] + 1),
            probability=propensity,
        )

    def test_an_overlap_check_enforces_the_positivity_support(self):
        # Two groups of 5,000: one inside the support, one far outside it on
        # either side, where the logit's standard error (about 0.1 at 0.02 or
        # 0.98) is small against the gap to the support's logit.
        covariates = numpy.repeat([[0.0], [1.0]], 5000, axis=0)
        inside = numpy.where(covariates[:, 0] == 0.0, 0.5, 0.2)
        assert self.logit(covariates, inside).overlap(0, 0.1, 2) == 0
        low = numpy.where(covariates[:, 0] == 0.0, 0.5, 0.02)
        with pytest.raises(
            errors.InputError,
            match=r"period 4 violates declared positivity support \[0.1, 0.9\]",
        ):
            self.logit(covariates, low).overlap(4, 0.1, 2)
        with pytest.raises(errors.InputError, match="positivity"):
            self.logit(covariates, 1.0 - low).overlap(4, 0.1, 2)

    def test_an_effective_sample_size_is_kish(self):
        assert weighting.Weights(values=numpy.array([2.0, 2.0])).kish() == 2.0
        assert weighting.Weights(values=numpy.array([0.0])).kish() == 0.0

    @staticmethod
    def policy(**changes):
        values = {"minimum_effective_sample_size": 1.0, "minimum_arm_rows": 2}
        values.update(changes)
        return declaration.Config(**values)

    def test_an_average_is_the_weighted_mean_with_influence_error(self):
        mask = numpy.array([True, True, False, True])
        weights = numpy.array([1.0, 3.0, 9.0, 2.0])
        outcome = numpy.array([2.0, 4.0, 100.0, 1.0])
        found = report.Estimate.average(
            "always_treated", 1, mask, weights, outcome, self.policy(), 2.0
        )
        mean = (2 + 12 + 2) / 6
        influence = (
            numpy.array([1.0, 3.0, 2.0])
            * (numpy.array([2.0, 4.0, 1.0]) - mean)
            / 6
        )
        se = math.sqrt((influence**2).sum())
        assert found.estimate == pytest.approx(mean)
        assert found.standard_error == pytest.approx(se)
        assert found.interval == pytest.approx((mean - 2 * se, mean + 2 * se))
        assert found.rows == 3
        assert found.weights == 6.0
        assert found.ess == pytest.approx(36 / 14)
        assert found.treatment == 1
        assert found.regime == "always_treated"

    def test_an_average_rejects_thin_or_weak_support(self):
        weights = numpy.array([1.0, 1.0, 1.0])
        outcome = numpy.zeros(3)
        with pytest.raises(
            errors.InputError,
            match="regime 'r' has insufficient treatment-history",
        ):
            report.Estimate.average(
                "r",
                1,
                numpy.array([True, False, False]),
                weights,
                outcome,
                self.policy(),
                2.0,
            )
        with pytest.raises(errors.InputError, match="no weighted support"):
            report.Estimate.average(
                "r",
                1,
                numpy.array([True, True, False]),
                numpy.zeros(3),
                outcome,
                self.policy(),
                2.0,
            )
        with pytest.raises(
            errors.InputError, match="insufficient effective sample size"
        ):
            report.Estimate.average(
                "r",
                1,
                numpy.array([True, True, False]),
                weights,
                outcome,
                self.policy(minimum_effective_sample_size=2.5),
                2.0,
            )

    @staticmethod
    def regimes():
        target = TestUnitSequential.estimate(
            "always_treated", 1, 2.0, 0.1, (1.8, 2.2), 2, 3.0, 1.8
        )
        comparator = TestUnitSequential.estimate(
            "always_control", 0, 1.0, 0.1, (0.8, 1.2), 2, 2.0, 2.0
        )
        target_mask = numpy.array([True, True, False, False])
        comparator_mask = numpy.array([False, False, True, True])
        weights = numpy.array([1.0, 2.0, 1.0, 1.0])
        outcome = numpy.array([1.0, 2.5, 0.0, 2.0])
        return (
            target_mask,
            comparator_mask,
            weights,
            outcome,
            target,
            comparator,
        )

    def test_a_covariance_is_built_from_regime_influences(self):
        tm, cm, w, y, target, comparator = self.regimes()
        cov = target.covary(comparator, (tm, cm), w, y)
        ti = numpy.array([1.0 * (1 - 2) / 3, 2.0 * (2.5 - 2) / 3])
        ci = numpy.array([(0 - 1) / 2, (2 - 1) / 2])
        assert cov[0, 0] == pytest.approx((ti**2).sum())
        assert cov[1, 1] == pytest.approx((ci**2).sum())
        assert cov[0, 1] == 0.0 and cov[1, 0] == 0.0

    def test_a_period_label_and_imprint_are_stable(self):
        assert (
            panel.Frame.label(pandas.Timestamp("2026-03-04"))
            == "2026-03-04T00:00:00"
        )
        assert panel.Frame.label(numpy.int32(7)) == "7"
        frame = pandas.DataFrame({"a": [1.0]})
        estimand = SequentialEstimation.make_estimand()

        def imprint(value):
            return panel.Panel(frame=value, estimand=estimand).imprint()

        assert imprint(frame) == imprint(frame.copy())
        assert imprint(frame) != imprint(frame.rename(columns={"a": "b"}))
        with pytest.raises(errors.InputError, match="hashable"):
            imprint(pandas.DataFrame({"a": [{1}]}))

    # estimator

    def test_an_estimator_checks_its_arguments(self):
        with pytest.raises(errors.KindError, match="estimand must be Estimand"):
            estimator.Estimator(None)
        with pytest.raises(errors.KindError, match="policy must be Config"):
            estimator.Estimator(SequentialEstimation.make_estimand(), {})
        assert (
            estimator.Estimator(SequentialEstimation.make_estimand()).policy
            == declaration.Config()
        )

    def test_a_fit_contrasts_the_regimes_with_their_covariance(self, fitted):
        target, comparator = fitted.regimes
        assert (
            target.regime == "always_treated"
            and comparator.regime == "always_control"
        )
        assert fitted.contrast.estimate == pytest.approx(
            target.estimate - comparator.estimate
        )
        # The variance of target minus comparator: the regime means share
        # the propensity models, so their covariance is not zero.
        (low, cross), (ignored, high) = fitted.covariance
        se = math.sqrt(low + high - 2 * cross)
        assert fitted.contrast.se == pytest.approx(se)
        z = stats.norm.ppf(0.975)
        assert fitted.contrast.interval[1] == pytest.approx(
            fitted.contrast.estimate + z * se
        )
        assert fitted.subjects == Counts(received=180, used=180, dropped=0)
        assert fitted.rows == Counts(received=540, used=540, dropped=0)
        assert [p.period for p in fitted.periods] == ["0", "1", "2"]
        assert fitted.reference["passed"] is True
        assert fitted.reference["contrast"] == pytest.approx(
            fitted.contrast.estimate
        )

    def test_a_fit_summary_records_the_regime_history(self, fitted):
        summary = fitted.diagnostics
        assert summary["method"] == "cross_fitted_sequential_aipw"
        assert summary["cross_fitting"] == {"folds": 5, "seed": 0}
        assert summary["positivity"]["outside_within_error"] == [0, 0, 0]
        assert summary["period_count"] == 3
        assert summary["subject_count"] == 180
        assert summary["regime_history"] == {
            "target": [1, 1, 1],
            "comparator": [0, 0, 0],
        }
        assert summary["weight_truncation"]["maximum_weight"] == 20.0
        assert summary["weight_truncation"]["fraction_truncated_final"] == (
            fitted.periods[-1].truncated
        )
        assert set(summary["fit_iterations_final_period"]) == {
            "numerator",
            "denominator",
        }
        assert fitted.limitations["missingness"]["subjects_dropped"] == 0

    def test_a_reversed_regime_names_the_target_always_control(self):
        reversed_estimand = dataclasses.replace(
            SequentialEstimation.make_estimand(),
            target_treatment=0,
            comparator_treatment=1,
        )
        found = estimator.Estimator(reversed_estimand).fit(
            SequentialEstimation.make_frame()
        )
        assert [r.regime for r in found.regimes] == [
            "always_control",
            "always_treated",
        ]

    def test_a_record_truncates_and_checks_the_effective_size(self):
        cumulative = numpy.array([1.0, 30.0, 2.0, 1.0])
        found = report.Diagnostics.record(
            5,
            (2, 2),
            (numpy.array([0.4, 0.6]), numpy.array([0.2, 0.7])),
            cumulative,
            self.policy(weight=20.0),
        )
        assert found.period == "5"
        assert found.truncated == 0.25
        assert found.untruncated == 30.0
        assert found.weight == 20.0
        assert found.denominator_propensity_min == 0.2
        assert found.numerator_propensity_max == 0.6
        truncated = numpy.array([1.0, 20.0, 2.0, 1.0])
        assert found.ess == pytest.approx(
            truncated.sum() ** 2 / (truncated**2).sum()
        )
        with pytest.raises(
            errors.InputError,
            match="period 5 has insufficient effective sample size",
        ):
            report.Diagnostics.record(
                5,
                (2, 2),
                (numpy.array([0.4]), numpy.array([0.2])),
                cumulative,
                self.policy(minimum_effective_sample_size=2.0),
            )

    def test_an_accumulation_needs_both_arms_in_every_period(self):
        matrices = panel.Matrices(
            periods=["p"],
            subjects=[0, 1, 2, 3],
            treatment=numpy.array([[1.0], [1.0], [1.0], [0.0]]),
            outcome=numpy.zeros((4, 1)),
            baseline=numpy.zeros((4, 0)),
            varying=numpy.zeros((4, 1, 0)),
        )
        with pytest.raises(
            errors.InputError,
            match="period 'p' has insufficient treatment support",
        ):
            estimator.Stabilized.accumulate(matrices, self.policy())

    def test_the_limitations_name_the_bounded_contract(self):
        limits = estimator.Estimator(
            SequentialEstimation.make_estimand()
        ).qualify(2)
        assert (
            limits["regimes"]
            == "static always-treated versus always-control histories only"
        )
        assert limits["missingness"]["subjects_dropped"] == 2
        assert limits["missingness"]["policy"] == "reject"
        assert (
            "truncation" in limits
            and "uncertainty" in limits
            and "unsupported" in limits
        )

    # report

    def test_a_report_round_trips(self, fitted):
        assert report.Estimation.decode(fitted.encode()) == fitted

    @staticmethod
    def period(**changes):
        values = {
            "period": "0",
            "rows": 4,
            "treated": 2,
            "control": 2,
            "denominator_propensity_min": 0.2,
            "denominator_propensity_max": 0.8,
            "numerator_propensity_min": 0.3,
            "numerator_propensity_max": 0.7,
            "truncated": 0.0,
            "untruncated": 2.0,
            "weight": 2.0,
            "ess": 3.0,
        }
        values.update(changes)
        return report.Diagnostics(**values)

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"period": ""}, "period label must not be empty"),
            ({"control": 0, "rows": 2}, "row counts must be positive"),
            ({"rows": 5}, "reconcile to rows"),
            ({"weight": math.inf}, "maximum_weight must be finite"),
            (
                {"truncated": 1.5},
                "fraction_weight_truncated must lie",
            ),
            (
                {"denominator_propensity_min": 0.0},
                "denominator_propensity_min must lie strictly",
            ),
            (
                {"numerator_propensity_max": 1.0},
                "numerator_propensity_max must lie strictly",
            ),
            ({"untruncated": 0.0}, "weight bounds must be positive"),
            (
                {"ess": 0.0},
                "effective_sample_size must be positive",
            ),
        ],
    )
    def test_an_invalid_period_diagnostic_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=message):
            self.period(**changes)

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            (
                ("", 1, 1.0, 0.1, (0.9, 1.1), 2, 1.0, 1.0),
                "regime name must not be empty",
            ),
            (
                ("r", 2, 1.0, 0.1, (0.9, 1.1), 2, 1.0, 1.0),
                "regime treatment must be 0 or 1",
            ),
            (
                ("r", 1, 1.0, 0.1, (0.9, 1.1), 0, 1.0, 1.0),
                "positive rows and weight sum",
            ),
            (
                ("r", 1, 1.0, 0.1, (0.9, 1.1), 2, 0.0, 1.0),
                "positive rows and weight sum",
            ),
            (
                ("r", 1, 1.0, 0.1, (0.9, 1.1), 2, 1.0, 0.0),
                "effective sample size must be positive",
            ),
            (
                ("r", 1, math.nan, 0.1, (0.9, 1.1), 2, 1.0, 1.0),
                "estimate must be finite",
            ),
            (
                ("r", 1, 1.0, -0.1, (0.9, 1.1), 2, 1.0, 1.0),
                "ordered and non-negative",
            ),
            (
                ("r", 1, 1.0, 0.1, (1.1, 0.9), 2, 1.0, 1.0),
                "ordered and non-negative",
            ),
        ],
    )
    def test_an_invalid_regime_estimate_is_rejected(self, values, message):
        with pytest.raises(errors.InputError, match=message):
            self.estimate(*values)

    def test_an_invalid_contrast_is_rejected(self):
        with pytest.raises(errors.InputError, match="se must not be negative"):
            report.Contrast(estimate=1.0, se=-0.1, interval=(0.0, 2.0))
        with pytest.raises(errors.InputError, match="interval must be ordered"):
            report.Contrast(estimate=1.0, se=0.1, interval=(2.0, 0.0))
        with pytest.raises(errors.InputError, match="must be finite"):
            report.Contrast(estimate=math.inf, se=0.1, interval=(0.0, 2.0))

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            ({"periods": ()}, errors.InputError, "at least two periods"),
            ({"covariance": ((1.0,),)}, errors.InputError, "2 by 2 matrix"),
            (
                {"covariance": ((1.0, 2.0), (0.0, 1.0))},
                errors.InputError,
                "finite and symmetric",
            ),
            ({"contrast": 1.0}, errors.KindError, "contrast must be Contrast"),
            (
                {"subjects": (1, 1, 0)},
                errors.KindError,
                "subjects must be Counts",
            ),
            (
                {"limitations": ()},
                errors.KindError,
                "limitations must be a mapping",
            ),
            (
                {"digests": {"frame": "x", "y": "z"}},
                errors.InputError,
                "exactly the frame",
            ),
        ],
    )
    def test_an_invalid_estimation_is_rejected(
        self, fitted, changes, error, message
    ):
        with pytest.raises(error, match=message):
            dataclasses.replace(fitted, **changes)

    def test_an_estimation_needs_exactly_two_regimes(self, fitted):
        with pytest.raises(
            errors.InputError, match="target and comparator regimes"
        ):
            dataclasses.replace(fitted, regimes=fitted.regimes[:1])
