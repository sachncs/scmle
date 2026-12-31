"""Guarantees of docs/OPERATIONS.md that no other test enforced."""

import pytest

from scmle.operations import classify
from scmle.operations import continuous
from scmle.operations import signals
from tests import support_ops
from tests.unit import test_continuous_evaluation
from tests.unit import test_operations_telemetry


class TestDocOperations:
    """The doc operations tests."""

    def test_only_feature_rows_are_sampled(self):
        """Enforces docs/OPERATIONS.md:29.

        Also enforces website/src/learn/observability.html:14.
        """
        watch = signals.Monitor(
            signals.Window(sampling=0.1, seed=3),
            profile=support_ops.SupportOps.profile(),
        )
        support_ops.SupportOps.healthy_traffic(watch, count=200)
        watch.observe(support_ops.START, [0.0] * 100)
        kept = watch.sense(
            support_ops.START, support_ops.SupportOps.frame(1000, seed=1)
        )
        rows = watch.evaluate(support_ops.START + 20)
        assert 50 < kept < 150
        assert (
            support_ops.SupportOps.named(rows, "server_error_rate").samples
            == 200
        )
        assert (
            support_ops.SupportOps.named(rows, "windowed_loss").samples == 100
        )

    @pytest.mark.parametrize(
        "name",
        [
            "invalid_request_rate",
            "feature_missing_increase",
            "unseen_category_rate",
            "feature_psi_max",
        ],
    )
    def test_each_data_signal_alone_is_a_data_quality_fault(self, name):
        """Enforces docs/OPERATIONS.md:39.

        Also enforces website/src/learn/observability.html:18.
        """
        verdict = classify.Classification.classify(
            test_operations_telemetry.OperationsTelemetry.window(
                **{name: "breach"}
            )
        ).verdict
        assert verdict is classify.Verdict.DATA_QUALITY

    @pytest.mark.parametrize(
        ("changes", "overall"),
        [
            ({"shift_conv": 0.12}, "helped"),
            ({"shift_conv": 0.12, "shift_latency": 40.0}, "harmed"),
            ({"seed": 5}, "inconclusive"),
        ],
    )
    def test_every_answer_says_two_periods_cannot_separate_the_model(
        self, changes, overall
    ):
        """Enforces docs/OPERATIONS.md:95.

        Also enforces website/src/learn/observability.html:34.
        """
        before, after = test_continuous_evaluation.ContinuousEvaluation.periods(
            **changes
        )
        result = continuous.Scorecard(
            specs=test_continuous_evaluation.SPECS
        ).reassess(before, after)
        assert result["overall"] == overall
        assert "cannot separate the model" in result["statement"]
