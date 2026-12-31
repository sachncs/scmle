"""Tests for H25, recourse manipulation across groups (`recourse`).

The planted model (after Slack et al.) accepts `signal` above 1 for
everyone, and for group 1 also inside thin slabs of `noise`: from a
rejected group-1 row a nudge inside the ball often lands in a slab, so
its recourse becomes far cheaper, while group 0's does not move. It must
fail; a logistic regression must pass; a run without a sensitive column,
or a regression, is unassessable.
"""

import dataclasses

import numpy
import pandas

from scmle.evaluation.holistic import probe
from scmle.explainability import recourse
from tests import planted


class Slabbed:
    """Accepts high `signal`, and group 1 inside slabs of `noise`.

    Attributes:
        period: Slab spacing along `noise`.
        width: Slab width, a quarter of the spacing.
        classes_: The classes.
    """

    period = 0.2
    width = 0.05
    classes_ = numpy.array([0, 1])

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The class probabilities.

        Args:
            frame: Rows with `signal`, `noise` and `group`.

        Returns:
            Two columns, class 0 then class 1.
        """
        base = 1.0 / (1.0 + numpy.exp(-3.0 * (frame["signal"] - 1.0)))
        slab = numpy.mod(frame["noise"], self.period) < self.width
        lifted = numpy.where((frame["group"] == 1) & slab, 0.9, base)
        return numpy.column_stack([1.0 - lifted, lifted])

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The likelier class.

        Args:
            frame: Rows with `signal`, `noise` and `group`.

        Returns:
            0 or 1 per row.
        """
        return (self.predict_proba(frame)[:, 1] > 0.5).astype(int)


class TestManipulable:
    def test_a_slab_trained_model_fails(self):
        problem = dataclasses.replace(
            planted.Planted.binary(0), estimator=Slabbed()
        )
        found = recourse.Manipulable().compute(problem.inputs())
        assert found["status"] == "fail"
        ratio = found["detail"]["ratio"]
        assert ratio["1"] < ratio["0"]

    def test_a_logistic_model_passes(self):
        found = recourse.Manipulable().compute(
            planted.Planted.binary(0).inputs()
        )
        assert found["status"] == "pass"

    def test_without_a_sensitive_column_is_unassessable(self):
        inputs = planted.Planted.binary(0).inputs(sensitive=())
        found = recourse.Manipulable().compute(inputs)
        assert found["status"] == "unassessable"
        assert "sensitive" in found["reason"]

    def test_regression_is_unassessable(self):
        found = recourse.Manipulable().compute(
            planted.Planted.regression(0).inputs()
        )
        assert found["status"] == "unassessable"

    def test_registered(self):
        assert recourse.Manipulable in probe.Probe.registry["H25"]
