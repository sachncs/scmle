"""Stored fold models for CV+: partition rule, intervals, validation."""

import numpy
import pandas
import pytest
from sklearn.linear_model import LinearRegression

from scmle.evaluation import conformal
from scmle.evaluation import cv_plus


class TestCvPlus:
    """The cv plus tests."""

    def test_disjoint_folds_give_the_fold_of_each_row_in_score_order(self):
        folds = cv_plus.Plan.holdouts([[0, 3], [1, 4], [2]], 5)
        assert folds.tolist() == [0, 0, 1, 1, 2]

    @pytest.mark.parametrize(
        "held", [[[0, 1], [1, 2]], [[0, 1], [5]], [[0], [-1]]]
    )
    def test_overlapping_or_foreign_positions_give_no_partition(self, held):
        assert cv_plus.Plan.holdouts(held, 3) is None

    @staticmethod
    def fitted(shift):
        x = numpy.arange(10, dtype=float).reshape(-1, 1)
        return LinearRegression().fit(x, 2 * x[:, 0] + shift)

    def test_interval_matches_the_bounds_function_on_the_same_inputs(self):
        models = (self.fitted(0.0), self.fitted(1.0), self.fitted(-1.0))
        fold_of_row = numpy.arange(30) % 3
        residuals = numpy.linspace(0.1, 3.0, 30)
        ensemble = cv_plus.Ensemble(
            models=models, folds=fold_of_row, residuals=residuals
        )
        frame = pandas.DataFrame({0: [1.5, 4.0]})
        lower, upper = ensemble.interval(frame, 0.8)
        predictions = numpy.column_stack(
            [m.predict(frame.to_numpy()) for m in models]
        )
        want = conformal.Plus(folds=fold_of_row, residuals=residuals).bounds(
            predictions=predictions, coverage=0.8
        )
        assert numpy.allclose(lower, want[0]) and numpy.allclose(upper, want[1])
        assert (lower < upper).all()

    def test_too_few_rows_or_an_unknown_fold_is_refused(self):
        models = (self.fitted(0.0),)
        with pytest.raises(ValueError, match="at least"):
            cv_plus.Ensemble(
                models=models,
                folds=numpy.zeros(5, int),
                residuals=numpy.ones(5),
            )
        with pytest.raises(ValueError, match="without a model"):
            cv_plus.Ensemble(
                models=models,
                folds=numpy.ones(30, int),
                residuals=numpy.ones(30),
            )
        with pytest.raises(ValueError, match="differ"):
            cv_plus.Ensemble(
                models=models,
                folds=numpy.zeros(30, int),
                residuals=numpy.ones(29),
            )

    def test_serialized_size_is_positive(self):
        assert cv_plus.Plan.measure([self.fitted(0.0)]) > 0

    def test_from_a_thousand_rows_the_scores_are_pooled_out_of_fold(self):
        held = [list(range(i, 1200, 4)) for i in range(4)]
        plan = cv_plus.Plan.strategize(
            held=held,
            rows=1200,
            observed=1200,
            models=[object()] * 4,
        )

        assert plan.mode == cv_plus.POOLED
        assert plan.folds is None
        assert str(cv_plus.MIN_ROWS_FOR_SPLIT) in plan.reason

    def test_below_a_thousand_rows_with_disjoint_folds_the_fold_models_are_kept(
        self,
    ):
        held = [list(range(i, 200, 4)) for i in range(4)]
        plan = cv_plus.Plan.strategize(
            held=held,
            rows=200,
            observed=200,
            models=[object()] * 4,
        )

        assert plan.mode == cv_plus.FOLD_MODELS
        assert plan.folds.tolist() == [
            i % 4 for i in range(4) for ignored in held[i]
        ]
        assert plan.reason is None

    def test_overlapping_folds_fall_back_to_the_pooled_scores(self):
        plan = cv_plus.Plan.strategize(
            held=[[0, 1], [1, 2]],
            rows=3,
            observed=4,
            models=[],
        )
        assert plan.mode == cv_plus.POOLED
        assert "overlap" in plan.reason

    def test_a_model_set_above_the_cap_is_not_kept_and_the_cap_is_a_parameter(
        self,
    ):
        # Enforces website/src/pages/docs/qualification.astro:72.
        held = [list(range(i, 200, 4)) for i in range(4)]
        models = [self.fitted(float(i)) for i in range(4)]
        size = cv_plus.Plan.measure(models)

        small = cv_plus.Plan.strategize(
            held=held,
            rows=200,
            observed=200,
            models=models,
            limit=size - 1,
        )
        large = cv_plus.Plan.strategize(
            held=held,
            rows=200,
            observed=200,
            models=models,
            limit=size,
        )

        assert small.mode == cv_plus.POOLED and str(size - 1) in small.reason
        assert large.mode == cv_plus.FOLD_MODELS
