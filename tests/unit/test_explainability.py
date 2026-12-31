"""Tests for the explanation layer."""

import dataclasses
import time

import numpy
import pandas
import test_diagnostics

from scmle.contracts import tasks
from scmle.explainability import dependence
from scmle.explainability import importance
from scmle.explainability import interaction
from scmle.explainability import local
from scmle.pipeline import suite


class TestExplainability:
    """The explainability tests."""

    def test_occlusion_attributes_the_prediction_to_the_feature_that_drives_it(
        self,
    ):
        rng = numpy.random.default_rng(0)
        rows = pandas.DataFrame(
            {"signal": rng.normal(size=20), "noise": rng.normal(size=20)}
        )
        background = pandas.DataFrame(
            {"signal": rng.normal(size=50), "noise": rng.normal(size=50)}
        )
        explainer = local.Occlusion(
            lambda frame: 3 * frame["signal"].to_numpy(), ["signal", "noise"]
        )

        table = explainer.explain(rows, background)

        assert numpy.allclose(table["noise"], 0.0)
        expected = 3 * (rows["signal"] - background["signal"].mean())
        assert numpy.allclose(table["signal"], expected)
        assert numpy.allclose(table["prediction"], 3 * rows["signal"])

    def test_partial_dependence_follows_the_driving_feature(self):
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.REGRESSION)

        report = dependence.Dependence().compute(inputs)["features"]

        curve = report["signal"]["mean_prediction"]
        assert curve == sorted(curve) and curve[-1] - curve[0] > 3.0
        flat = report["noise"]["mean_prediction"]
        assert max(flat) - min(flat) < 1.0

    def test_partial_dependence_for_binary_is_a_probability_curve(self):
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)

        report = dependence.Dependence().compute(inputs)["features"]

        curve = report["signal"]["mean_prediction"]
        assert all(0.0 <= value <= 1.0 for value in curve)
        assert curve[-1] > curve[0] + 0.3

    def test_pairwise_interaction_is_bounded_and_deterministic(self):
        """Interaction evidence reports a stable second-order model effect."""
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.REGRESSION)

        first = interaction.Pairwise().compute(inputs)
        second = interaction.Pairwise().compute(inputs)

        assert first == second
        assert first["features_considered"] == ["signal", "noise"]
        assert first["features"]
        assert first["features"][0]["features"] == ["signal", "noise"]
        assert first["features"][0]["mean_absolute_interaction"] >= 0.0
        assert first["truncated"] is False

    def test_pairwise_interaction_respects_the_shared_deadline(self):
        """A spent diagnostic budget produces explicit partial evidence."""
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)
        expired = dataclasses.replace(inputs, deadline=time.monotonic() - 1.0)

        report = interaction.Pairwise().compute(expired)

        assert report["truncated"] is True
        assert report["features"] == []

    def test_importance_stops_at_its_deadline_and_says_it_was_partial(self):
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)
        expired = dataclasses.replace(inputs, deadline=time.monotonic() - 1.0)

        report = importance.Importance().compute(expired)

        assert report["truncated"] is True and report["features_measured"] == 0
        full = importance.Importance().compute(inputs)
        assert full["truncated"] is False
        assert full["features_measured"] == full["features_total"]

    def test_importance_is_deterministic_and_ranks_the_signal_first(self):
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.REGRESSION)

        first = importance.Importance().compute(inputs)
        second = importance.Importance().compute(inputs)

        assert first == second and first["features"][0]["feature"] == "signal"

    def test_importance_is_unavailable_when_the_metric_is_undefined(self):
        # A binary run with two minority rows keeps both for development, so
        # the evaluation rows hold one class and ROC AUC is undefined there.
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)
        kept = inputs.target == inputs.target.iloc[0]
        single = dataclasses.replace(
            inputs, features=inputs.features[kept], target=inputs.target[kept]
        )

        report = importance.Importance().compute(single)

        assert report["available"] is False
        assert "undefined" in report["reason"]
        assert "features" not in report

    def test_a_suite_shares_its_time_allowance_among_diagnostics(self):
        inputs = test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY)

        reports = suite.Suite.lineup(total=0.0).run(inputs)

        # No time at all: the diagnostic is not started and says why.
        assert reports["permutation_importance"]["skipped"] is True
