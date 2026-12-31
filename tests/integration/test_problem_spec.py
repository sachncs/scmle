"""A run is judged against the success criteria its problem statement set."""

import json

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors
from scmle.contracts import evidence
from scmle.contracts import tasks
from scmle.governance import attestation


class TestProblemSpec:
    """The problem spec tests."""

    @staticmethod
    def frame(rows=700, seed=0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        data["y"] = (data.a + rng.normal(0, 0.4, rows) > 0).astype(int)
        return data

    @staticmethod
    def run(tmp_path, criteria):
        return support.make_project(
            TestProblemSpec.frame(),
            "y",
            budget=300,
            directory=tmp_path,
            problem=tasks.Problem(
                decision="approve or decline",
                population="applicants",
                criteria=criteria,
            ),
        ).run()

    def test_met_criteria_are_reported_and_the_summary_says_so(self, tmp_path):
        result = self.run(tmp_path, {"roc_auc": 0.8})

        assert result.accomplished
        assert result.evaluation["criteria"][0]["met"]
        assert not result.evaluation["release"]["evaluation"]["passed"]
        assert any(
            finding["kind"] == "reliability"
            for finding in result.evaluation["release"]["evaluation"][
                "findings"
            ]
        )
        assert result.evaluation["explanations"]
        assert result.evaluation["provenance"]["config_hash"]
        assert result.evaluation["provenance"]["dataset"]["snapshot_id"]
        assert result.evaluation["provenance"]["model"]["manifest_sha256"]
        assert (result.directory / "provenance.json").exists()
        assert result.evaluation["sbom"]["bomFormat"] == "CycloneDX"
        assert (result.directory / "sbom.json").exists()
        assert (
            result.evaluation["release"]["attestation"]["schema_version"] == 2
        )
        assert (result.directory / "release_attestation.json").exists()
        assert result.evaluation["reliability"]["release_blocked"] is True
        assert (result.directory / "fault_injection_plan.json").exists()
        source_registry = json.loads(
            (result.directory / "source_registry.json").read_text()
        )
        assert source_registry["schema_compatibility"]["status"] == "initial"
        model_card = json.loads(
            (result.directory / "model_card.json").read_text()
        )
        assert (
            model_card["snapshot"]
            == result.evaluation["provenance"]["dataset"]["snapshot_id"]
        )
        assert model_card["review"] == "machine_generated_unreviewed"
        assert (
            result.directory / "explanations/permutation_importance.json"
        ).exists()
        explanation_html = (
            result.directory / "explanations/permutation_importance.html"
        )
        assert explanation_html.exists()
        assert "Explanation output" in explanation_html.read_text()
        run_report = (result.directory / "report.html").read_text()
        assert 'href="explanations/permutation_importance.html"' in run_report
        assert (result.directory / "capability_registry.json").exists()
        capability_registry = json.loads(
            (result.directory / "capability_registry.json").read_text()
        )
        assert capability_registry["schema_version"] == 2
        assert any(
            family["family"] == "jepa" and family["status"] == "experimental"
            for family in capability_registry["model_families"]
        )
        assert (result.directory / "evaluation_policy.json").exists()
        assert (result.directory / "release_evidence.json").exists()
        assert "success criteria met" in result.summary()

    def test_missed_criteria_are_named_with_the_gap(self, tmp_path):
        result = self.run(tmp_path, {"roc_auc": 0.9999, "log_loss": 0.0001})

        assert not result.accomplished
        assert not result.evaluation["release"]["evaluation"]["passed"]
        assert result.evaluation["release"]["evaluation"]["blocked"]
        text = result.summary()
        assert "NOT met" in text and "roc_auc" in text and "log_loss" in text

    def test_no_criteria_means_nothing_to_miss(self, tmp_path):
        result = self.run(tmp_path, {})

        assert result.accomplished and result.evaluation["criteria"] == []
        assert result.evaluation["release"]["evaluation"]["status"] == (
            "policy_not_declared"
        )
        assert "criteria" not in result.summary()

    def test_a_misspelled_metric_stops_the_run_before_the_test_is_opened(
        self, tmp_path
    ):
        with pytest.raises(errors.ConfigError, match="unreported metrics"):
            self.run(tmp_path, {"rocauc": 0.8})

    def test_packaged_release_attestation_is_signed_when_key_is_configured(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("SCMLE_SIGNING_KEY", "release-key")

        result = self.run(tmp_path, {"roc_auc": 0.8})
        record = attestation.Attestation.decode(
            result.evaluation["release"]["attestation"]
        )

        assert record.signature
        assert record.verify(
            result.evaluation["provenance"],
            result.evaluation["sbom"],
            signing_key="release-key",
        )
        evidence_index = evidence.Index.decode(
            result.evaluation["release"]["evidence"]
        )
        assert evidence_index.verify("release-key")
        assert (result.directory / "release_evidence.json").exists()
        assert not any(
            finding["kind"] == "security"
            for finding in result.evaluation["release"]["evaluation"][
                "findings"
            ]
        )
