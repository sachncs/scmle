"""A weight column steers training and is optional at prediction time."""

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.preparation import weighting


class TestWeights:
    """The weights tests."""

    @staticmethod
    def conflicting_frame(rows=800, seed=0):
        """Same feature, opposite labels in two groups; weights pick the winner."""
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        other = rng.normal(size=rows)
        first = numpy.arange(rows) % 2 == 0
        y = numpy.where(first, x > 0, x <= 0).astype(int)
        return pandas.DataFrame(
            {"x": x, "other": other, "first": first, "y": y}
        )

    @staticmethod
    def run(frame, tmp_path, **kwargs):
        return support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            models=tasks.Candidates(families=["deep_learning"]),
            **kwargs,
        ).run()

    def test_weights_are_training_only_and_not_needed_to_predict(
        self, tmp_path
    ):
        frame = self.conflicting_frame()
        frame["w"] = numpy.where(frame["first"], 1.0, 0.01)
        probe = pandas.DataFrame({"x": [2.0, -2.0], "other": [0.0, 0.0]})

        result = self.run(frame, tmp_path, weight="w", excluded=["first"])

        assert isinstance(result.bundle.pipeline, weighting.Classifier)
        assert result.bundle.pipeline.column == "w"
        assert "w" not in result.bundle.features
        assert len(result.bundle.predict(probe)) == 2

    def test_bad_weights_are_refused_with_a_clear_message(self, tmp_path):
        frame = self.conflicting_frame(200)
        frame["w"] = -1.0

        with pytest.raises(errors.DataError, match="non-negative"):
            self.run(frame, tmp_path, weight="w")

    def test_weighted_test_metrics_are_reported_beside_the_plain_ones(
        self, tmp_path
    ):
        frame = self.conflicting_frame()
        frame["w"] = numpy.where(frame["first"], 1.0, 0.01)

        weighted = self.run(
            frame, tmp_path / "w", weight="w", excluded=["first"]
        )
        plain = self.run(frame, tmp_path / "p", excluded=["first", "w"])

        assert set(weighted.evaluation["weighted"]) == set(
            weighted.evaluation["metrics"]
        )
        assert plain.evaluation["weighted"] is None

    @staticmethod
    def weights_frame(rows=700, seed=3):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"x": rng.normal(size=rows), "other": rng.normal(size=rows)}
        )
        frame["y"] = (frame.x + rng.normal(0, 1.0, rows) > 0).astype(int)
        frame["w"] = rng.uniform(0.1, 5.0, rows)
        return frame

    def test_validation_scores_are_weighted_and_say_so(self, tmp_path):
        result = self.run(self.weights_frame(), tmp_path, weight="w")

        configs = [t.evaluation for t in result.trials if t.evaluation]
        assert configs and all(c["weighted"] for c in configs)

    def test_unit_weights_give_exactly_the_unweighted_scores(self, tmp_path):
        frame = self.weights_frame()
        frame["w"] = 1.0

        weighted = self.run(frame, tmp_path / "w", weight="w")
        plain = self.run(frame.drop(columns=["w"]), tmp_path / "p")

        def scores(result):
            return {
                (t.model, t.strategy): t.folds for t in result.trials if t.folds
            }

        left, right = scores(weighted), scores(plain)
        # Only models whose `fit` takes weights see unit weights as no weights.
        exact = {
            key
            for key in left.keys() & right.keys()
            if key[0] in {"dummy", "logistic_regression"}
        }
        assert exact
        for key in exact:
            assert left[key] == pytest.approx(right[key])

    def test_selection_can_opt_out_of_weighted_scores(self, tmp_path):
        result = self.run(
            self.weights_frame(),
            tmp_path,
            weight="w",
            selection=tasks.Selection(weighted=False),
        )

        configs = [t.evaluation for t in result.trials if t.evaluation]
        assert configs and not any(c["weighted"] for c in configs)
