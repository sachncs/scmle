"""Tests for out-of-distribution detection."""

import numpy
import pandas

from scmle.inference import novelty


class TestNovelty:
    """The novelty tests."""

    @staticmethod
    def training_frame(rows=1500, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y"], rows),
            }
        )

    def test_rows_far_from_the_training_data_are_flagged_and_typical_rows_are_not(
        self,
    ):
        train = self.training_frame()
        detector = novelty.Strangeness.fit(train, ("a", "b"), ("c",))
        typical = self.training_frame(rows=500, seed=1)
        strange = pandas.DataFrame(
            {
                "a": [12.0, -15.0, 20.0],
                "b": [-14.0, 18.0, 16.0],
                "c": ["x", "y", "x"],
            }
        )

        assert detector.score(strange)["out_of_distribution"].all()
        assert detector.score(typical)["out_of_distribution"].mean() < 0.06
        scores = detector.score(pandas.concat([typical.head(3), strange]))
        assert (
            scores["novelty_score"].iloc[3:].min()
            > scores["novelty_score"].iloc[:3].max()
        )

    def test_unseen_categories_do_not_break_scoring(self):
        detector = novelty.Strangeness.fit(
            self.training_frame(), ("a", "b"), ("c",)
        )
        odd = pandas.DataFrame({"a": [0.0], "b": [0.0], "c": ["never seen"]})

        assert len(detector.score(odd)) == 1

    def test_there_is_nothing_to_learn_without_numeric_or_categorical_columns(
        self,
    ):
        assert novelty.Strangeness.fit(self.training_frame(), (), ()) is None

    def test_a_single_wild_value_is_flagged_and_the_feature_is_named(self):
        detector = novelty.Strangeness.fit(
            self.training_frame(), ("a", "b"), ("c",)
        )
        row = pandas.DataFrame({"a": [0.1], "b": [500.0], "c": ["x"]})

        scored = detector.score(row)

        assert bool(scored["out_of_distribution"].iloc[0]) is True
        assert scored["out_of_range_features"].iloc[0] == ["b"]
        inside = detector.score(
            pandas.DataFrame({"a": [0.1], "b": [0.2], "c": ["x"]})
        )
        assert inside["out_of_range_features"].iloc[0] == []
