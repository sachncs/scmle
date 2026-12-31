"""Tests for project-to-release policy construction."""

import pytest

from scmle.contracts import evaluation
from scmle.contracts import tasks
from scmle.evaluation import policies


class TestEvaluationPolicies:
    """The evaluation policies tests."""

    def test_empty_criteria_do_not_invent_release_thresholds(self):
        assert (
            policies.Policy(
                task=tasks.Task.BINARY,
                metric="roc_auc",
                greater=True,
                criteria={},
            ).derive()
            is None
        )

    def test_criteria_become_directional_metric_and_evidence_gates(self):
        policy = policies.Policy(
            task=tasks.Task.BINARY,
            metric="roc_auc",
            greater=True,
            criteria={"roc_auc": 0.8, "log_loss": 0.4},
        ).derive()

        assert policy is not None
        assert policy.metric == "roc_auc"
        assert [gate.metric for gate in policy.release.metrics] == [
            "roc_auc",
            "log_loss",
        ]
        assert policy.release.metrics[1].direction is (
            evaluation.Orientation.MINIMIZE
        )
        assert "diagnostics/metric_uncertainty.json" in (
            policy.release.evidence
        )

    def test_unknown_metric_direction_fails_closed(self):
        with pytest.raises(
            evaluation.UnsupportedError,
            match="no declared release direction",
        ):
            policies.Policy(
                task=tasks.Task.BINARY,
                metric="roc_auc",
                greater=True,
                criteria={"unknown": 0.8},
            ).derive()
