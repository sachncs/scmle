"""Learning-curve edges: the class-count bound and the flat tolerance."""

import numpy
import pandas
from sklearn import dummy

from scmle.evaluation import learning_curve

ROWS = 100


class TestMutationLearningCurve:
    """The mutation learning curve tests."""

    @staticmethod
    def scorer(fitted, features, target) -> float:
        return float(len(features))

    def test_a_loss_of_exactly_the_tolerance_is_a_plateau(self) -> None:
        assert learning_curve.Curve.judge([0.0, 0.0, -0.002]) == (
            "plateau",
            -0.002,
            -0.002,
        )

    def test_a_curve_record_lists_its_points(self) -> None:
        curve = learning_curve.Curve(
            sizes=(10, 20),
            scores=(0.5, 0.6),
            verdict="plateau",
            last=0.1,
            total=0.1,
        )
        assert curve.encode() == {
            "sizes": [10, 20],
            "scores": [0.5, 0.6],
            "verdict": "plateau",
            "gains": {"last": 0.1, "total": 0.1},
        }

    def test_twenty_classes_must_all_appear_in_a_prefix(self) -> None:
        positions = numpy.arange(ROWS)
        labels = numpy.where(positions < 20, positions % 2, positions % 20)
        features = pandas.DataFrame({"x": positions.astype(float)})
        found = learning_curve.Curve.compute(
            dummy.DummyClassifier(),
            features,
            pandas.Series(labels),
            positions,
            positions[:10],
            self.scorer,
            True,
        )
        assert found is not None
        assert found.sizes == (40, 60, 80, 100)
