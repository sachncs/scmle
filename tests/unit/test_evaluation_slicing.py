"""Tests for slice discovery (L1, L2) and test adequacy (A8)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import slicing
from scmle.evaluation.holistic import verdict
from tests import planted


class Bare:
    """A fitted classifier without `predict_proba`.

    Attributes:
        base: The fitted model.
        classes_: Its classes.
    """

    def __init__(self, base):
        """Wraps a fitted model.

        Args:
            base: The fitted model.
        """
        self.base = base
        self.classes_ = base.classes_

    def predict(self, features):
        """The base model's labels.

        Args:
            features: Rows to predict.

        Returns:
            The predicted labels.
        """
        return self.base.predict(features)


class TestMisclassified:
    def slice(self, seed):
        """Half the labels flipped where `noise` is high in group 1.

        Args:
            seed: The seed.

        Returns:
            A logistic model that cannot follow the flips there.
        """
        draw = planted.Draw(seed, 400)
        region = ((draw.frame.noise > 0.6) & (draw.frame.group == 1)).to_numpy()
        labels = draw.label(0.5).to_numpy().copy()
        flip = region & (draw.rng.random(800) < 0.5)
        labels[flip] = 1 - labels[flip]
        return planted.Planted.split(
            draw,
            pandas.Series(labels),
            linear_model.LogisticRegression(),
            defect="slice",
            columns=("noise", "group"),
        )

    def run(self, problem, **changes):
        report = slicing.Misclassified().compute(problem.inputs(**changes))
        return verdict.Verdict.decode(report)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_planted_slice_is_discovered(self, seed):
        found = self.run(self.slice(seed))
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > slicing.Slicing.excess
        assert "noise band 4 of 4" in found.detail["slice"]
        assert found.correction is verdict.Correction.BH

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = self.run(planted.Planted.binary(seed=seed))
        assert found.status is verdict.Status.PASS
        assert found.detail["tested"] > 0

    def test_multiclass_clean_twin_passes(self):
        found = self.run(planted.Planted.multiclass())
        assert found.status is verdict.Status.PASS

    def test_raw_worst_group_is_reported(self):
        found = self.run(self.slice(0))
        raw = found.detail["rawworst"]
        assert raw["raw"] > 0.0
        assert " of " in raw["slice"]
        assert all("raw" in row for row in found.detail["worst"])

    def test_labels_name_no_values(self):
        found = self.run(self.slice(0))
        for row in found.detail["worst"]:
            assert " of " in row["slice"]
            assert "." not in row["slice"]

    def test_model_without_probabilities_is_unassessable(self):
        problem = planted.Planted.binary()
        bare = dataclasses.replace(problem, estimator=Bare(problem.estimator))
        found = self.run(bare)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "probabilities" in found.reason

    def test_no_supported_slice_is_unassessable(self):
        found = self.run(planted.Planted.binary(rows=40))
        assert found.status is verdict.Status.UNASSESSABLE
        assert "no slice has" in found.reason

    def test_deadline_mid_search_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.run(self.slice(0), deadline=5.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["complete"] is False
        assert found.detail["planned"] > found.detail["done"] + 1

    def test_an_undiscovered_slice_is_stored_consistent_with_its_bar(self):
        # 300 tested slices; one has relative excess 2.0 with a marginal
        # lower bound 0.52 above the 0.5 bar and p = 0.004, which BH at
        # 0.10 does not discover over 300 tests. The pass must not store
        # an interval its own threshold reads as a breach.
        rows = 100
        mask = numpy.arange(rows) < 50
        tested = [
            (
                slicing.Slice(columns=("c",), label=f"c[{k}]", mask=mask),
                0.0,
                0.05,
                0.5,
            )
            for k in range(299)
        ]
        tested.append(
            (
                slicing.Slice(columns=("w",), label="w[0]", mask=mask),
                0.4,
                0.151,
                0.004,
            )
        )
        loss = slicing.Loss(
            residual=numpy.zeros(rows), raw=numpy.full(rows, 0.2), scale=0.2
        )
        found = slicing.Misclassified().report(tested, loss)
        assert found.detail["discovered"] == 0
        assert found.detail["worst"][0]["low"] > slicing.Slicing.excess
        assert found.status is verdict.Status.PASS
        assert not found.threshold.breached(found.low, found.high)


class TestResidual:
    def test_planted_region_of_large_errors_is_discovered(self):
        draw = planted.Draw(0, 400)
        region = (draw.frame.noise > 0.6).to_numpy()
        noise = draw.rng.normal(0, 0.3, 800) * numpy.where(region, 8.0, 1.0)
        target = pandas.Series(3 * draw.frame.signal + noise)
        problem = planted.Planted.split(
            draw, target, linear_model.Ridge(), tasks.Task.REGRESSION
        )
        found = slicing.Residual().compute(problem.inputs())
        assert found["status"] == "fail"
        assert "noise band 4 of 4" in found["detail"]["slice"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = slicing.Residual().compute(
            planted.Planted.regression(seed=seed).inputs()
        )
        assert found["status"] == "pass"


class TestCells:
    def test_numeric_column_is_cut_into_bands(self):
        values = pandas.Series(numpy.arange(100.0))
        cut = slicing.Cells.learn("x", values, numeric=True, bands=4)
        assert isinstance(cut, slicing.Bands) and cut.count == 4
        codes = cut.assign(pandas.Series([0.0, 99.0, numpy.nan]))
        assert codes.tolist() == [0, 3, -1]
        assert cut.label(1) == "x band 2 of 4"

    def test_few_values_are_levels_and_unseen_is_minus_one(self):
        values = pandas.Series(["b", "a", "b"])
        cut = slicing.Cells.learn("x", values, numeric=False, bands=4)
        assert isinstance(cut, slicing.Levels)
        assert cut.assign(pandas.Series(["a", "c"])).tolist() == [0, -1]

    def test_constant_column_is_not_cut(self):
        values = pandas.Series([1.0] * 10)
        assert slicing.Cells.learn("x", values, numeric=True, bands=4) is None


class TestAdequacy:
    def test_strong_shift_leaves_cells_empty(self):
        found = verdict.Verdict.decode(
            slicing.Adequacy().compute(
                planted.Planted.shifted(shift=3.0).inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.statistic < 1.0
        assert found.detail["empty"]

    def test_dropped_group_is_an_empty_cell(self):
        problem = planted.Planted.binary()
        kept = problem.features.group == 1
        found = slicing.Adequacy().compute(
            dataclasses.replace(
                problem,
                features=problem.features[kept].reset_index(drop=True),
                target=problem.target[kept].reset_index(drop=True),
            ).inputs()
        )
        assert found["status"] == "fail"
        assert "group level 1 of 2" in found["detail"]["empty"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_reaches_every_cell(self, seed):
        found = slicing.Adequacy().compute(
            planted.Planted.binary(seed=seed).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["leaves"] is None

    def test_tree_model_reports_leaf_coverage(self):
        found = slicing.Adequacy().compute(planted.Planted.overfit().inputs())
        assert 0.0 < found["detail"]["leaves"] <= 1.0

    def test_without_development_rows_it_is_unassessable(self):
        found = slicing.Adequacy().compute(
            planted.Planted.binary().inputs(reference=None)
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_columns_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = slicing.Adequacy().compute(
            planted.Planted.binary().inputs(deadline=0.5)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 0
