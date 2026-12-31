"""Tests for deterministic explanation quality measures."""

import pytest

from scmle.explainability import quality


class ExplanationQuality:
    """Fixtures and helpers the explanation quality tests share."""

    @staticmethod
    def report(*features: str) -> dict[str, object]:
        """Build a compact permutation-style explanation report."""
        return {
            "features": [
                {"feature": feature, "importance": 1.0 / (index + 1)}
                for index, feature in enumerate(features)
            ]
        }


class TestExplanationQuality:
    """The explanation quality tests."""

    def test_ranking_stability_measures_top_k_overlap(self):
        score = quality.Ranking.overlap(
            (
                ExplanationQuality.report("signal", "age", "noise"),
                ExplanationQuality.report("signal", "noise", "age"),
            ),
            top=2,
        )

        assert score == pytest.approx(1.0 / 3.0)

    def test_linear_contribution_report_is_ranked_and_json_native(self):
        result = quality.Ranking.decompose(
            "sample-1",
            ("signal", "noise", "age"),
            (2.0, 10.0, -1.0),
            (0.5, 0.01, -2.0),
            top=2,
        )

        assert result == {
            "sample_id": "sample-1",
            "features": [
                {"feature": "age", "importance": 2.0},
                {"feature": "signal", "importance": 1.0},
            ],
            "terms": [["age", 2.0], ["signal", 1.0]],
        }

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: quality.Ranking.decompose("", ("signal",), (1.0,), (1.0,)),
            lambda: quality.Ranking.decompose(
                "sample", ("signal",), (1.0,), (1.0,), top=2
            ),
            lambda: quality.Ranking.decompose(
                "sample", ("signal",), (1.0,), (1.0, 2.0)
            ),
        ],
    )
    def test_linear_contribution_report_rejects_incomplete_contract(
        self, factory
    ):
        with pytest.raises(ValueError):
            factory()

    def test_fidelity_scores_reconstruction_against_mean_baseline(self):
        assert (
            quality.Evaluation.fidelity((0.0, 1.0, 2.0), (0.0, 1.0, 2.0)) == 1.0
        )
        assert (
            quality.Evaluation.fidelity((0.0, 1.0, 2.0), (1.0, 1.0, 1.0)) == 0.0
        )

    def test_quality_evaluation_fails_closed_for_missing_required_measure(self):
        result = quality.Evaluation.assess(
            "permutation_importance",
            samples=2,
            thresholds=quality.Thresholds(stability=0.8),
        )

        assert result.passed is False
        assert result.findings == ("stability evidence is missing",)

    def test_quality_evaluation_passes_declared_measures(self):
        result = quality.Evaluation.assess(
            "permutation_importance",
            samples=2,
            thresholds=quality.Thresholds(stability=0.8, minimum=0.9),
            stability=0.95,
            fidelity=0.92,
        )

        assert result.passed is True
        assert result.encode()["thresholds"] == {
            "stability": 0.8,
            "fidelity": 0.9,
        }

    def test_independent_ground_truth_evaluation_is_explicit_and_deterministic(
        self,
    ):
        """Reference rankings are compared without making causal claims."""
        ground_truth = quality.Truth(
            method="annotated_feature_reference",
            reference="tests/fixtures/explanation-reference-v1.json",
            features=("signal", "age"),
            overlap=1.0,
            limitations=("The reference covers this synthetic fixture only.",),
        )

        result = quality.Comparison.judge(
            ground_truth,
            ExplanationQuality.report("signal", "age", "noise"),
            "sample-1",
        )

        assert result.passed is True
        assert result.score == 1.0
        assert result.encode()["status"] == "available"
        assert result.encode()["reference"] == (
            "tests/fixtures/explanation-reference-v1.json"
        )

    def test_independent_ground_truth_evaluation_fails_on_mismatched_ranking(
        self,
    ):
        """A supplied reference cannot be silently treated as satisfied."""
        ground_truth = quality.Truth(
            method="annotated_feature_reference",
            reference="fixture://reference",
            features=("signal", "age"),
        )

        result = quality.Comparison.judge(
            ground_truth,
            ExplanationQuality.report("noise", "age", "signal"),
            "sample-1",
        )

        assert result.passed is False
        assert result.score == 0.5
        assert result.findings == (
            "independent explanation reference overlap is below threshold",
        )

    def test_independent_ground_truth_suite_fails_closed_for_partial_references(
        self,
    ):
        """A suite cannot pass when only part of the held-out set is referenced."""
        ground_truth = quality.Truth(
            method="synthetic_oracle",
            reference="fixture://reference",
            features=("signal",),
        )

        result = quality.Suite.referee(
            count=2,
            references=(
                (
                    ground_truth,
                    ExplanationQuality.report("signal", "noise"),
                    "sample-1",
                ),
            ),
        )

        assert result.status == "partial"
        assert result.passed is False
        assert result.encode()["minimum_overlap_score"] == 1.0

    @pytest.mark.parametrize(
        "factory",
        [
            quality.Thresholds,
            lambda: quality.Evaluation.fidelity((1.0,), (1.0, 2.0)),
            lambda: quality.Ranking.overlap(
                (ExplanationQuality.report("signal"),)
            ),
        ],
    )
    def test_quality_contract_rejects_incomplete_evidence(self, factory):
        with pytest.raises(ValueError):
            factory()
