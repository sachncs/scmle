"""`evaluation.json` and five write-only kinds write single-word keys (phase 5).

`evaluation.json` is at version 2 (`schema_version` 2): the run builds it
under the long names of its parts and `results.Evaluation.write` spells it
in single words; `results.Evaluation.read` refuses any other version. The
F6 kinds (the non-tabular `Scope`, the bundle `Manifest`, the claims-audit
`Verification`, the inference `Link` and the retry policy `Retries`) write
single-word keys.
"""

import pytest

from scmle.api import non_tabular
from scmle.artifacts import results
from scmle.artifacts.bundle import provenance
from scmle.artifacts.claims_audit import verdict
from scmle.contracts import records
from scmle.inference import evidence
from scmle.runtime import retry

NOW = "2026-01-01T00:00:00+00:00"
DIGEST = "a" * 64
LINK_DIGEST = "7ce5adbe5f79c2e07aff5c1a7cae04c461a734612d856fd38032530e7e147302"


class TestEvaluationKeys:
    """The evaluation keys tests."""

    @staticmethod
    def original() -> dict:
        """An evaluation under the long names the run builds it with."""
        return {
            "run_id": "run-1",
            "task": "binary",
            "metric": "roc_auc",
            "metric_greater_is_better": True,
            "selection_policy": "best mean",
            "selected_model": "logistic",
            "selected_trial_id": "trial_0001",
            "selected_params": {"C": 1.0},
            "selected_strategy": "default",
            "selected_cv_score": 0.8,
            "selected_cv_std": 0.01,
            "fit_health": {"verdict": "healthy", "note": "fine"},
            "cv_confidence": {"interval": [0.7, 0.9]},
            "baseline_cv_score": 0.5,
            "test_metrics": {"roc_auc": 0.81},
            "weighted_test_metrics": None,
            "semi_supervised": None,
            "fairness_mitigation": None,
            "execution_backend": "local",
            "pareto_front": [],
            "evaluation_prevalence": {"natural": True},
            "success_criteria": [],
            "streamed_locked": None,
            "uplift": None,
            "n_dev": 80,
            "n_test": 20,
            "split_fingerprint": "sha256:split",
            "split_strategy": "stratified",
            "decision": None,
            "net_benefit": None,
            "resources": {},
            "resource_limits": {},
            "skipped_for_time": [],
            "test_set_opened": 1,
            "diagnostics": [],
            "elapsed_seconds": 3.5,
            "reproducibility": "same seed",
            "learning_curve": None,
            "nested_cv": None,
            "bias_variance": None,
            "sensitivity": None,
            "forecast_backtest": None,
            "quantile_coverage": None,
            "model_card": {"schema_version": 2},
            "reliability_plan": {},
            "sbom": {},
            "provenance": {},
            "release_attestation": {"signed": False},
            "release_policy": None,
            "release_evaluation": {"status": "policy_not_declared"},
            "release_evidence": {"records": [], "ready": False},
            "explanation_evidence": {},
            "artifact_verification": {"passed": True},
        }

    @staticmethod
    def current() -> dict:
        """The same record at version 2."""
        return {
            "schema_version": 2,
            "run": "run-1",
            "task": "binary",
            "metric": "roc_auc",
            "direction": "higher",
            "policy": "best mean",
            "selected": {
                "model": "logistic",
                "trial": "trial_0001",
                "params": {"C": 1.0},
                "strategy": "default",
                "score": 0.8,
                "deviation": 0.01,
            },
            "health": {"verdict": "healthy", "note": "fine"},
            "confidence": {"interval": [0.7, 0.9]},
            "baseline": 0.5,
            "metrics": {"roc_auc": 0.81},
            "weighted": None,
            "unlabeled": None,
            "mitigation": None,
            "backend": "local",
            "pareto": [],
            "prevalence": {"natural": True},
            "criteria": [],
            "streamed": None,
            "uplift": None,
            "rows": {"development": 80, "test": 20},
            "digests": {"split": "sha256:split"},
            "validation": "stratified",
            "decision": None,
            "benefit": None,
            "resources": {},
            "limits": {},
            "skipped": [],
            "opened": 1,
            "diagnostics": [],
            "elapsed": 3.5,
            "reproducibility": "same seed",
            "learning": None,
            "nested": None,
            "decomposition": None,
            "sensitivity": None,
            "backtest": None,
            "quantiles": None,
            "card": {"schema_version": 2},
            "reliability": {},
            "sbom": {},
            "provenance": {},
            "release": {
                "attestation": {"signed": False},
                "policy": None,
                "evaluation": {"status": "policy_not_declared"},
                "evidence": {"records": [], "ready": False},
            },
            "explanations": {},
            "verification": {"passed": True},
        }

    def test_evaluation_reads_version_two_unchanged(self):
        assert results.Evaluation.read(self.current()) == self.current()

    def test_evaluation_writes_the_long_names_in_single_words(self):
        assert results.Evaluation.write(self.original()) == self.current()

    def test_evaluation_direction_is_lower_for_a_loss(self):
        record = self.original() | {"metric_greater_is_better": False}
        assert results.Evaluation.write(record)["direction"] == "lower"

    @pytest.mark.parametrize("version", [1, 3])
    def test_evaluation_refuses_another_version(self, version):
        with pytest.raises(ValueError, match="reads only version 2"):
            results.Evaluation.read(
                self.current() | {"schema_version": version}
            )

    def test_evaluation_keys_are_single_words(self):
        stored = results.Evaluation.write(self.original())
        groups = ("selected", "rows", "digests", "release")
        keys = [*stored, *(key for name in groups for key in stored[name])]
        assert [k for k in keys if "_" in k] == [records.KEY]

    def test_scope_writes_single_word_keys(self):
        scope = non_tabular.Scope(
            modality="image",
            representation="pixels",
            policy="caller decodes",
            limitations=("small",),
        )
        written = scope.encode()
        assert written["decoder"] == "caller decodes"
        assert written["family"] == scope.family
        assert "decoder_policy" not in written
        assert "model_family" not in written
        assert non_tabular.Scope.spelling.read(written) == {
            "modality": "image",
            "representation": "pixels",
            "decoder_policy": "caller decodes",
            "model_family": scope.family,
            "status": "experimental",
            "limitations": ["small"],
        }

    @staticmethod
    def manifest() -> provenance.Manifest:
        return provenance.Manifest(
            model="logistic",
            version="v1",
            metric="roc_auc",
            params={"C": 1.0},
            threshold=0.4,
        )

    def test_manifest_writes_single_word_keys(self):
        written = self.manifest().encode()
        assert written["model"] == "logistic"
        assert written["version"] == "v1"
        assert written["params"] == {"C": 1.0}
        assert written["threshold"] == 0.4
        assert "scmle" in written
        for old in (
            "model_name",
            "model_version",
            "scmle_version",
            "model_params",
            "decision_threshold",
        ):
            assert old not in written

    def test_verification_writes_directory(self):
        written = verdict.Verification(
            directory="runs/r1", findings=()
        ).encode()
        assert written["directory"] == "runs/r1"
        assert "run_dir" not in written

    @staticmethod
    def link() -> evidence.Link:
        return evidence.Link(
            event="e1",
            payload="sha256:" + "a" * 64,
            prediction="sha256:" + "b" * 64,
            bundle="sha256:" + "c" * 64,
            timestamp=NOW,
            graph="sha256:" + "d" * 64,
        )

    def test_link_writes_digests(self):
        assert self.link().encode() == {
            "event": "e1",
            "digests": {
                "payload": "sha256:" + "a" * 64,
                "prediction": "sha256:" + "b" * 64,
                "bundle": "sha256:" + "c" * 64,
                "graph": "sha256:" + "d" * 64,
            },
            "timestamp": NOW,
        }

    def test_retries_writes_single_word_keys(self):
        written = retry.Retries(
            attempts=4,
            base_delay_seconds=0.25,
            factor=3.0,
            max_delay_seconds=9.0,
        ).encode()
        assert written == {
            "attempts": 4,
            "delays": {"base": 0.25, "cap": 9.0},
            "factor": 3.0,
        }
