"""Tests for user-facing recommendations."""

import numpy
import pandas

from scmle.contracts import tasks
import scmle.contracts.data
import scmle.data.validation.target
from scmle.pipeline import profiler
from scmle.pipeline import recommendations


class TestRecommendations:
    """The recommendations tests."""

    @staticmethod
    def profile_of(frame, **spec_fields):
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"), **spec_fields
        )
        task = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame["y"]
        )
        manifest = scmle.contracts.data.Manifest(
            identifier="d",
            digests={"schema": "s", "data": "h"},
            rows=len(frame),
            columns=frame.shape[1],
            target="y",
        )
        return spec, profiler.Profiler(spec).profile(frame, manifest, task, 0.0)

    @staticmethod
    def rare_frame(rows=800):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame({"a": rng.normal(size=rows)})
        frame["y"] = (rng.random(rows) < 0.04).astype(int)
        return frame

    def test_severe_imbalance_suggests_metric_and_threshold(self):
        spec, profile = self.profile_of(self.rare_frame())

        topics = {
            (r.topic, r.setting)
            for r in recommendations.Advisor.recommend(profile, spec)
        }

        assert ("imbalance", "metric") in topics
        assert ("imbalance", "decision.objective") in topics

    def test_a_chosen_threshold_objective_is_not_suggested_again(self):
        spec, profile = self.profile_of(
            self.rare_frame(),
            decision=tasks.Threshold(objective="f1"),
        )

        settings = {
            r.setting for r in recommendations.Advisor.recommend(profile, spec)
        }

        assert "decision.objective" not in settings

    def test_balanced_clean_data_gets_no_imbalance_or_missing_advice(self):
        rng = numpy.random.default_rng(1)
        frame = pandas.DataFrame({"a": rng.normal(size=900)})
        frame["y"] = (frame.a + rng.normal(size=900) > 0).astype(int)
        spec, profile = self.profile_of(frame)

        topics = {
            r.topic for r in recommendations.Advisor.recommend(profile, spec)
        }

        assert topics.isdisjoint({"imbalance", "missing values", "leakage"})

    def test_small_data_and_duplicates_are_flagged(self):
        frame = self.rare_frame(120)
        frame = pandas.concat([frame, frame.head(60)], ignore_index=True)
        spec, profile = self.profile_of(frame)

        topics = {
            r.topic for r in recommendations.Advisor.recommend(profile, spec)
        }

        assert {"small data", "duplicates"} <= topics
