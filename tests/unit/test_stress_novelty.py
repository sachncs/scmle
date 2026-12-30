"""Tests for the novelty, shift and estimation probes (I8, I2, I10, J5).

- I8: covariate-shifted rows are flagged, the clean twin is not;
- I2: evaluation rows resampled to a positive rate of 0.8 fail, the clean
  twin passes, and a model that cannot be refitted is refused;
- I10: an overconfident model overstates its accuracy and fails, the
  clean twin passes and every verdict carries the caveat;
- J5: a steep model calibrated in distribution grows overconfident under
  input noise and fails; a prior-only model, which reads no input,
  passes.

Each also covers its deadline path.
"""

import dataclasses
import itertools

import numpy
import pytest
from sklearn import dummy
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.stress import novelty
from tests import planted


class Ticking:
    """Replaces the deadline clock with a counter."""

    @pytest.fixture
    def ticking(self, monkeypatch):
        """Makes every clock read one tick later than the last."""
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestDetector:
    def test_pvalues_are_uniform_on_fresh_inliers(self):
        problem = planted.Planted.binary(0, 2000)
        detector = novelty.Detector.fit(
            problem.reference, ("signal", "noise"), 5, 0
        )
        values = detector.pvalues(problem.features)
        assert numpy.mean(values <= 0.1) == pytest.approx(0.1, abs=0.03)

    def test_far_rows_get_the_smallest_pvalue(self):
        problem = planted.Planted.binary()
        detector = novelty.Detector.fit(
            problem.reference, ("signal", "noise"), 5, 0
        )
        far = problem.features.head(3).assign(signal=1000.0)
        smallest = 1 / (1 + len(detector.calibration))
        assert detector.pvalues(far).tolist() == pytest.approx([smallest] * 3)


class TestOutliers(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_shifted_rows_are_flagged(self, seed):
        found = novelty.Outliers().compute(
            planted.Planted.shifted(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["detail"]["flagged"] > 0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = novelty.Outliers().compute(
            planted.Planted.binary(seed).inputs()
        )
        assert found["status"] == "pass"

    def test_no_development_rows_is_unassessable(self):
        found = novelty.Outliers().compute(
            planted.Planted.binary().inputs(reference=None)
        )
        assert found["status"] == "unassessable"

    def test_too_few_development_rows_is_unassessable(self):
        found = novelty.Outliers().compute(
            planted.Planted.binary(0, 30).inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_after_fitting_truncates(self, ticking):
        found = novelty.Outliers().compute(
            planted.Planted.binary().inputs(deadline=0.5)
        )
        assert found["status"] == "truncated"


class TestPrior(Ticking):
    @staticmethod
    def shifted(seed):
        """The clean problem with evaluation rows resampled to 80% positive.

        Args:
            seed: The seed.

        Returns:
            The planted problem (P(x | y) unchanged).
        """
        clean = planted.Planted.binary(seed)
        positive = numpy.flatnonzero(clean.target == 1)
        negative = numpy.flatnonzero(clean.target == 0)
        rng = numpy.random.default_rng(seed)
        chosen = numpy.r_[rng.choice(positive, 320), rng.choice(negative, 80)]
        return dataclasses.replace(
            clean,
            features=clean.features.iloc[chosen].reset_index(drop=True),
            target=clean.target.iloc[chosen].reset_index(drop=True),
            defect="prior",
        )

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_prior_shift_fails_and_is_estimated(self, seed):
        found = novelty.Prior().compute(self.shifted(seed).inputs())
        assert found["status"] == "fail"
        largest = found["detail"]["largest"]
        column = largest["column"]
        realised = (
            found["detail"]["realised"][column]
            - found["detail"]["source"][column]
        )
        assert largest["low"] < realised < largest["high"]

    @pytest.mark.parametrize(
        "builder", [planted.Planted.binary, planted.Planted.multiclass]
    )
    @pytest.mark.parametrize("seed", [0, 3, 4])
    def test_clean_twin_passes(self, builder, seed):
        assert (
            novelty.Prior().compute(builder(seed).inputs())["status"] == "pass"
        )

    def test_model_that_cannot_be_refitted_is_unassessable(self):
        found = novelty.Prior().compute(
            planted.Planted.miscalibrated().inputs()
        )
        assert found["status"] == "unassessable"
        assert "refitted" in found["reason"]

    def test_no_development_labels_is_unassessable(self):
        found = novelty.Prior().compute(
            planted.Planted.binary().inputs(labels=None)
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_folds_truncates(self, ticking):
        found = novelty.Prior().compute(
            planted.Planted.binary().inputs(deadline=2)
        )
        assert found["status"] == "truncated"

    def test_deadline_in_the_bootstrap_truncates(self, ticking):
        found = novelty.Prior().compute(
            planted.Planted.binary().inputs(deadline=40)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["attempted"] < found["detail"]["planned"]


class TestEstimate(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_overconfident_model_fails(self, seed):
        found = novelty.Estimate().compute(
            planted.Planted.miscalibrated(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["detail"]["estimated"] > found["detail"]["realised"]

    @pytest.mark.parametrize(
        "builder", [planted.Planted.binary, planted.Planted.shifted]
    )
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, builder, seed):
        found = novelty.Estimate().compute(builder(seed).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["caveat"] == novelty.Estimate.caveat

    def test_regression_is_unassessable(self):
        found = novelty.Estimate().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, ticking):
        found = novelty.Estimate().compute(
            planted.Planted.miscalibrated().inputs(deadline=30)
        )
        assert found["status"] == "truncated"


class TestDrifting(Ticking):
    @staticmethod
    def steep(seed):
        """A steep logistic model of a nearly noiseless label.

        It is calibrated in distribution and overconfident once its
        inputs are noisy.

        Args:
            seed: The seed.

        Returns:
            The planted problem.
        """
        draw = planted.Draw(seed, 400)
        model = linear_model.LogisticRegression(C=100.0)
        return planted.Planted.split(
            draw, draw.label(0.1), model, defect="steep"
        )

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_steep_model_grows_overconfident(self, seed):
        found = novelty.Drifting().compute(self.steep(seed).inputs())
        assert found["status"] == "fail"
        errors = found["detail"]["errors"]
        assert errors["5"] > errors["0"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_model_reading_no_input_passes(self, seed):
        problem = planted.Planted.binary(seed)
        model = dummy.DummyClassifier(strategy="prior").fit(
            problem.reference, problem.labels
        )
        found = novelty.Drifting().compute(problem.inputs(estimator=model))
        assert found["status"] == "pass"

    def test_regression_is_unassessable(self):
        found = novelty.Drifting().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_severities_truncates(self, ticking):
        found = novelty.Drifting().compute(self.steep(0).inputs(deadline=1.5))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < len(novelty.Drifting.severities)
