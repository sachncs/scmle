"""AIPW nuisance models fitted on all rows or cross-fitted by fold."""

import numpy
import pytest
from scipy import special

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import crossfitting
from scmle.evaluation.parameter_estimation import linear
from scmle.evaluation.parameter_estimation import weighting

CAUSAL = ("consistency", "conditional_exchangeability", "positivity")


class TestUnitParametercrossfitting:
    """The unit parametercrossfitting tests."""

    @staticmethod
    def policy(folds=1, clip=0.01):
        return config.Config(
            estimator="aipw_ate",
            covariance="iid",
            treatment=0,
            causal_assumptions=CAUSAL,
            folds=folds,
            clip=clip,
        )

    @staticmethod
    def world(rows=120, seed=0):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        design = numpy.column_stack([numpy.ones(rows), x])
        t = (rng.random(rows) < special.expit(0.5 * x)).astype(float)
        y = 1 + 2 * t + x + rng.normal(scale=0.3, size=rows)
        return design, t, y

    @staticmethod
    def training(design, t, y, folds=1, clip=0.01):
        return crossfitting.Training(
            design=design,
            treatment=t,
            values=y,
            policy=TestUnitParametercrossfitting.policy(folds, clip),
        )

    def test_an_interleave_assigns_rows_modulo_the_fold_count(self):
        assert crossfitting.Training.interleave(5, 2).tolist() == [
            0,
            1,
            0,
            1,
            0,
        ]
        assert crossfitting.Training.interleave(3, 3).tolist() == [0, 1, 2]
        with pytest.raises(errors.InputError, match="at least two folds"):
            crossfitting.Training.interleave(5, 1)
        with pytest.raises(errors.InputError, match="must not exceed rows"):
            crossfitting.Training.interleave(3, 4)

    def test_a_support_check_counts_each_fold(self):
        treatment = numpy.array([1, 0, 1, 0, 1, 0, 1, 0.0])
        folds = crossfitting.Training.interleave(8, 2)
        shifted = numpy.array([0, 0, 1, 1, 0, 0, 1, 1])
        rows = numpy.ones((8, 1))
        support = self.training(rows, treatment, treatment).overlap(shifted, 2)
        assert support[0] == {
            "fold": 0,
            "training_treated_rows": 2,
            "training_control_rows": 2,
            "validation_treated_rows": 2,
            "validation_control_rows": 2,
        }
        with pytest.raises(
            errors.InputError,
            match="both treatment arms in every validation fold",
        ):
            self.training(rows, treatment, treatment).overlap(folds, 2)
        thin = numpy.array([1, 0, 1, 0, 0, 0.0])
        with pytest.raises(
            errors.InputError,
            match="at least two rows per treatment arm in every training",
        ):
            self.training(rows[:6], thin, thin).overlap(
                crossfitting.Training.interleave(6, 3), 3
            )

    def test_the_caveats_add_the_same_row_scoring_note_without_cross_fitting(
        self,
    ):
        crossfit = crossfitting.Nuisance.caveats(crossfit=True)
        assert len(crossfit) == 4
        assert (
            crossfit[0]
            == "propensity and outcome nuisance uncertainty is not propagated"
        )
        assert crossfitting.Nuisance.caveats(crossfit=False) == [
            *crossfit,
            "nuisance models are fitted on the same rows used for scoring",
        ]

    def test_propensities_are_the_clipped_logistic_scores(self):
        design, t, ignored = self.world()
        clipped, raw, diagnostics = self.training(
            design, t, t, clip=0.45
        ).propensities(design[:5])
        coefficients, ignored, expected = linear.Logistic.solve(
            design, t, 100, 1e-8
        )
        numpy.testing.assert_allclose(
            raw, special.expit(design[:5] @ coefficients)
        )
        numpy.testing.assert_allclose(clipped, numpy.clip(raw, 0.45, 0.55))
        assert diagnostics == expected

    def test_a_nuisance_fit_needs_two_rows_per_arm(self):
        design, ignored, y = self.world(rows=6)
        with pytest.raises(
            errors.InputError,
            match="each training fold needs at least two rows",
        ):
            self.training(design, numpy.array([1, 0, 0, 0, 0, 0.0]), y).train(
                design
            )

    def test_a_nuisance_fit_predicts_both_outcomes_and_reports_ranks(self):
        design, t, y = self.world()
        propensity, raw, control, treated, diagnostics = self.training(
            design, t, y
        ).train(design)
        expected_control, expected_treated = weighting.Arms(
            design=design, values=y, treated=t == 1, control=t == 0
        ).predict(design, "x")
        numpy.testing.assert_allclose(control, expected_control)
        numpy.testing.assert_allclose(treated, expected_treated)
        assert diagnostics["treated_rank"] == 2
        assert diagnostics["control_rank"] == 2
        assert propensity.shape == raw.shape == (120,)

    def test_a_single_fit_nuisance_records_disabled_cross_fitting(self):
        design, t, y = self.world()
        fitted = crossfitting.Nuisance.fit(self.training(design, t, y))
        assert fitted.folds.tolist() == [0] * 120
        assert fitted.crossfitting == {
            "status": "disabled",
            "fold_count": 1,
            "assignment_method": "not_applicable",
            "limitations": crossfitting.Nuisance.caveats(crossfit=False),
        }
        records = fitted.records()
        assert records["outcome_models"] == {
            "method": "separate_ordinary_least_squares",
            "treated_rank": 2,
            "control_rank": 2,
        }
        assert records["propensity_model"]["log_likelihood"] == pytest.approx(
            fitted.diagnostics["propensity_log_likelihood"]
        )

    def test_a_cross_fitted_nuisance_scores_each_row_from_its_held_out_fold(
        self,
    ):
        design, t, y = self.world()
        fitted = crossfitting.Nuisance.fit(self.training(design, t, y, folds=3))
        assert fitted.crossfitting["status"] == "enabled"
        assert fitted.crossfitting["assignment_method"] == "row_index_modulo"
        assert fitted.crossfitting["training_rows_by_fold"] == {
            "0": 80,
            "1": 80,
            "2": 80,
        }
        assert fitted.crossfitting["validation_rows_by_fold"] == {
            "0": 40,
            "1": 40,
            "2": 40,
        }
        validation = fitted.folds == 1
        expected = self.training(
            design[~validation], t[~validation], y[~validation], folds=3
        ).train(design[validation])
        numpy.testing.assert_allclose(
            fitted.propensity[validation], expected[0]
        )
        numpy.testing.assert_allclose(fitted.treated[validation], expected[3])
        records = fitted.records()
        assert records["outcome_models"]["treated_rank"] == "recorded_per_fold"
        assert (
            records["propensity_model"]["log_likelihood"] == "recorded_per_fold"
        )
        assert fitted.diagnostics["propensity_iterations"] == max(
            f["propensity_iterations"] for f in fitted.diagnostics["folds"]
        )
        assert [f["validation_rows"] for f in fitted.diagnostics["folds"]] == [
            40,
            40,
            40,
        ]
