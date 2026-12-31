"""Tests for dataset fingerprints and the meta-learner."""

import dataclasses

import numpy
import pandas
import pytest

from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.pipeline import knowledge
from scmle.pipeline import profiler


class TestKnowledge:
    """The knowledge tests."""

    @staticmethod
    def profile_of(frame):
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )

    @staticmethod
    def run_record(
        model, fp, dataset="d", data_hash="h", task="binary_classification"
    ):
        return experiments.Precedent(
            run=f"run_{model}_{dataset}",
            dataset=dataset,
            digest=data_hash,
            task=task,
            metric="roc_auc",
            fingerprint=fp,
            model=model,
            strategy="default",
            score=0.9,
        )

    @staticmethod
    def fp(**overrides):
        base = dict.fromkeys(knowledge.FIELDS, 1.0)
        return {**base, **overrides}

    def test_fingerprint_describes_shape_types_and_balance(self):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "a": rng.exponential(size=1000),
                "b": rng.normal(size=1000),
                "c": rng.choice(list("xyz"), 1000),
            }
        )
        frame["y"] = (rng.random(1000) < 0.1).astype(int)
        result = knowledge.Recommender.fingerprint(self.profile_of(frame))
        assert set(result) == set(knowledge.FIELDS)
        assert result["log_rows"] == pytest.approx(3.0)
        assert result["categorical_share"] == pytest.approx(1 / 3)
        assert result["log_imbalance"] > 0.8 and result["mean_abs_skew"] > 0.3

    def test_fingerprint_has_a_defined_missing_rate_without_features(self):
        """An empty feature plan remains finite and warning-free."""
        profile = self.profile_of(
            pandas.DataFrame(
                {"feature": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}
            )
        )
        empty_plan = dataclasses.replace(
            profile.plan, numeric=(), categorical=(), text=()
        )
        profile = dataclasses.replace(profile, plan=empty_plan)

        result = knowledge.Recommender.fingerprint(profile)

        assert result["missing_rate"] == 0.0

    def test_nearest_datasets_vote_for_their_winners(self):
        history = [
            self.run_record(
                "random_forest", self.fp(log_rows=5.0), "big1", "h1"
            ),
            self.run_record("lightgbm", self.fp(log_rows=5.1), "big2", "h2"),
            self.run_record("ridge", self.fp(log_rows=1.0), "small", "h3"),
        ]
        learner = knowledge.Recommender(history, neighbors=2)
        near_big = learner.recommend(
            self.fp(log_rows=5.0), tasks.Task.BINARY, "new", "hn"
        )
        assert [pair[0] for pair in near_big] == ["random_forest", "lightgbm"]
        near_small = knowledge.Recommender(history, neighbors=1).recommend(
            self.fp(log_rows=1.1), tasks.Task.BINARY, "new", "hn"
        )
        assert near_small[0][0] == "ridge"

    def test_same_dataset_and_other_tasks_are_excluded(self):
        history = [
            self.run_record("random_forest", self.fp(), "self", "same"),
            self.run_record(
                "ridge", self.fp(), "other", "o", task="regression"
            ),
        ]
        learner = knowledge.Recommender(history)
        assert (
            learner.recommend(
                self.fp(), tasks.Task.BINARY, "self", "different-hash"
            )
            == []
        )
        assert (
            learner.recommend(self.fp(), tasks.Task.BINARY, "new", "same") == []
        )
        others = learner.recommend(self.fp(), tasks.Task.BINARY, "new", "hn")
        assert [model for model, weight in others] == [
            "random_forest"
        ]  # not ridge

    def test_weights_accumulate_and_empty_history_is_safe(self):
        history = [
            self.run_record("lightgbm", self.fp(), f"d{i}", f"h{i}")
            for i in range(3)
        ]
        ((model, weight),) = knowledge.Recommender(history).recommend(
            self.fp(), tasks.Task.BINARY, "n", "x"
        )
        assert model == "lightgbm" and weight == pytest.approx(3.0)
        assert (
            knowledge.Recommender([]).recommend(
                self.fp(), tasks.Task.BINARY, "n", "x"
            )
            == []
        )
