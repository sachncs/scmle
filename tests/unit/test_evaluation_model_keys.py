"""Single-word keys on the write-only evaluation and model records (phase 5, F5).

Each record writes its new keys, and a record with a reader refuses the
layout the previous writer produced (spelled out here by hand): stored
records are read only at their current version.
"""

import hashlib
import json

import numpy
import pytest
from sklearn.linear_model import LogisticRegression

from scmle.contracts import errors
from scmle.evaluation import bias_variance
from scmle.evaluation import criteria
from scmle.evaluation import fit_health
from scmle.evaluation import learning_curve
from scmle.evaluation import nested
from scmle.evaluation import parameter_estimation
from scmle.evaluation import resources
from scmle.evaluation import sequential
from scmle.evaluation import uplift
from scmle.evaluation.longitudinal import declaration
from scmle.evaluation.release import assessment
from scmle.evaluation.release.finding import Finding
from scmle.evaluation.release.finding import Kind
from scmle.evaluation.release.finding import Tally
from scmle.evaluation.release.verdict import Verdict
from scmle.explainability import quality
from scmle.models import documents
from scmle.models import images
from scmle.models.deeplearning import contracts
from tests.unit.test_parameter_estimation import ParameterEstimation

DIGEST = "a" * 64


LONGITUDINAL = {
    "consistency",
    "positivity",
    "conditional_exchangeability",
    "no_unmeasured_time_varying_confounding",
    "no_time_varying_covariates",
}


SEQUENTIAL = {
    "consistency",
    "positivity",
    "sequential_exchangeability",
    "no_unmeasured_time_varying_confounding",
    "time_varying_covariates_are_pre_treatment",
    "complete_follow_up",
}


class TestEvaluationModelKeys:
    """The evaluation model keys tests."""

    @staticmethod
    def writes(record, old, new):
        """Asserts that `record` writes `new` and that `old` is not read.

        Args:
            record: The record.
            old: Its layout as the previous writer produced it.
            new: Its layout as the current writer produces it.
        """
        assert record.encode() == new
        if old != new:
            TestEvaluationModelKeys.refused(type(record), old)

    @staticmethod
    def refused(kind, old):
        """Asserts that a kind with a reader refuses the previous layout.

        Args:
            kind: A record class.
            old: The layout the previous writer produced.
        """
        decode = getattr(kind, "decode", None)
        if decode is None:
            return
        with pytest.raises((TypeError, ValueError, KeyError)):
            decode(dict(old))

    def test_a_decomposition_writes_confounded_and_share(self):
        record = bias_variance.Decomposition(
            kind="squared_error",
            replicates=10,
            rows=50,
            confounded=0.3,
            noise=0.1,
            bias=0.2,
            variance=0.4,
            total=0.7,
            share=0.6,
            verdict="balanced",
            advice="x",
        )
        common = {
            "kind": "squared_error",
            "replicates": 10,
            "rows": 50,
            "noise": 0.1,
            "bias": 0.2,
            "variance": 0.4,
            "total": 0.7,
            "verdict": "balanced",
            "advice": "x",
        }
        self.writes(
            record,
            {**common, "bias_plus_noise": 0.3, "variance_share": 0.6},
            {**common, "confounded": 0.3, "share": 0.6},
        )

    @pytest.mark.parametrize(
        ("higher", "word"), [(True, "higher"), (False, "lower")]
    )
    def test_a_criterion_names_its_direction(self, higher, word):
        record = criteria.Criterion(
            metric="roc_auc",
            required=0.8,
            achieved=0.9,
            direction=higher,
            met=True,
        )
        common = {"metric": "roc_auc", "required": 0.8, "achieved": 0.9}
        self.writes(
            record,
            {**common, "higher_is_better": higher, "met": True},
            {**common, "direction": word, "met": True},
        )

    def test_a_health_writes_gains_and_noise(self):
        record = fit_health.Health(
            verdict="healthy",
            training=0.3,
            validation=0.2,
            retained=0.66,
            noise=0.1,
            note="fine",
        )
        self.writes(
            record,
            {
                "verdict": "healthy",
                "train_gain": 0.3,
                "validation_gain": 0.2,
                "retained": 0.66,
                "noise_share": 0.1,
                "note": "fine",
            },
            {
                "verdict": "healthy",
                "retained": 0.66,
                "noise": 0.1,
                "note": "fine",
                "gains": {"training": 0.3, "validation": 0.2},
            },
        )

    def test_a_curve_writes_its_gains(self):
        record = learning_curve.Curve(
            sizes=(10, 20),
            scores=(0.5, 0.6),
            verdict="plateau",
            last=0.1,
            total=0.2,
        )
        common = {"sizes": [10, 20], "scores": [0.5, 0.6], "verdict": "plateau"}
        self.writes(
            record,
            {**common, "last_gain": 0.1, "total_gain": 0.2},
            {**common, "gains": {"last": 0.1, "total": 0.2}},
        )

    def test_nested_scores_write_outer_and_inner(self):
        record = nested.Scores(
            outer=(0.7, 0.8),
            inner=(0.9, 0.85),
            mean=0.75,
            optimism=0.125,
            folds=2,
            configurations=4,
        )
        common = {
            "mean": 0.75,
            "optimism": 0.125,
            "folds": 2,
            "configurations": 4,
        }
        self.writes(
            record,
            {**common, "outer_scores": (0.7, 0.8), "inner_scores": (0.9, 0.85)},
            {**common, "outer": (0.7, 0.8), "inner": (0.9, 0.85)},
        )

    def test_a_usage_writes_size_latency_and_timed(self):
        self.writes(
            resources.Usage(size=1.5, latency=2.5, timed=30, machine="m"),
            {
                "model_mb": 1.5,
                "p95_latency_ms": 2.5,
                "rows_timed": 30,
                "machine": "m",
            },
            {"size": 1.5, "latency": 2.5, "timed": 30, "machine": "m"},
        )

    def test_a_propensity_writes_treated_and_balance(self):
        record = uplift.Propensity(
            treated=0.5,
            auc=0.52,
            randomized=True,
            note="n",
            balance_p_value=0.4,
        )
        common = {"auc": 0.52, "randomized": True, "note": "n"}
        self.writes(
            record,
            {**common, "treated_share": 0.5, "balance_p_value": 0.4},
            {**common, "treated": 0.5, "balance": 0.4},
        )

    @staticmethod
    def finding(kind, passed, blocking=True):
        """A release finding of `kind`."""
        return Finding(
            kind=kind,
            name=f"{kind.value}.x",
            passed=passed,
            blocking=blocking,
            reason="why",
        )

    def test_a_tally_writes_blockers(self):
        record = Tally(total=3, passed=1, failed=2, blocking=2, failures=1)
        common = {"total": 3, "passed": 1, "failed": 2, "blocking": 2}
        self.writes(
            record,
            {**common, "blocking_failures": 1},
            {**common, "blockers": 1},
        )

    def test_a_verdict_and_its_scorecard_write_single_words(self):
        findings = (
            self.finding(Kind.METRIC, False),
            self.finding(Kind.INPUT, False, blocking=False),
            self.finding(Kind.INPUT, True),
        )
        verdict = Verdict(
            task="binary",
            policy=3,
            passed=False,
            findings=findings,
            reasons=("why",),
        )
        layout = verdict.encode()
        assert layout["policy"] == 3
        assert layout["blockers"] == ["why"]
        readiness = layout["readiness"]
        assert readiness["findings"] == {
            "total": 3,
            "passed": 1,
            "failed": 2,
            "blocking": 2,
        }
        assert (readiness["blockers"], readiness["warnings"]) == (1, 1)
        assert readiness["kinds"]["input"]["blockers"] == 0

    def test_release_grades_both_quality_layouts(self):
        assert (
            assessment.Diagnostics.grade(
                {"quality": {"stability": 0.9}}, "stability"
            )
            == 0.9
        )
        legacy = {"quality": {"fidelity_score": 0.8}}
        assert assessment.Diagnostics.grade(legacy, "fidelity") == 0.8

    def test_explanation_thresholds_and_evaluation_write_single_words(self):
        thresholds = quality.Thresholds(stability=0.8, minimum=0.9)
        assert thresholds.encode() == {"stability": 0.8, "fidelity": 0.9}
        record = quality.Evaluation(
            method="m",
            samples=2,
            stability=0.95,
            score=0.92,
            thresholds=thresholds,
            passed=True,
            findings=("ok",),
        )
        common = {"method": "m", "passed": True, "findings": ["ok"]}
        self.writes(
            record,
            {
                **common,
                "sample_count": 2,
                "stability_score": 0.95,
                "fidelity_score": 0.92,
                "thresholds": {
                    "stability_minimum": 0.8,
                    "fidelity_minimum": 0.9,
                },
            },
            {
                **common,
                "samples": 2,
                "stability": 0.95,
                "fidelity": 0.92,
                "thresholds": {"stability": 0.8, "fidelity": 0.9},
            },
        )

    def test_a_truth_writes_expected_and_overlap(self):
        common = {"method": "m", "reference": "r", "limitations": []}
        self.writes(
            quality.Truth(
                method="m", reference="r", features=("a", "b"), overlap=0.5
            ),
            {**common, "expected_features": ["a", "b"], "minimum_overlap": 0.5},
            {**common, "expected": ["a", "b"], "overlap": 0.5},
        )

    @staticmethod
    def comparison():
        """A passing comparison of two features."""
        return quality.Comparison(
            sample="s1",
            method="m",
            reference="r",
            features=("a", "b"),
            observed=("a", "c"),
            score=0.5,
            overlap=0.5,
            passed=True,
            findings=("ok",),
            limitations=(),
        )

    def test_a_comparison_and_its_suite_write_single_words(self):
        common = {
            "status": "available",
            "method": "m",
            "reference": "r",
            "passed": True,
            "findings": ["ok"],
            "limitations": [],
        }
        old = {
            **common,
            "sample_id": "s1",
            "expected_features": ["a", "b"],
            "observed_features": ["a", "c"],
            "overlap_score": 0.5,
            "minimum_overlap": 0.5,
        }
        new = {
            **common,
            "sample": "s1",
            "expected": ["a", "b"],
            "observed": ["a", "c"],
            "agreement": 0.5,
            "overlap": 0.5,
        }
        self.writes(self.comparison(), old, new)
        suite = quality.Suite(
            samples=2,
            references=1,
            evaluations=(self.comparison(),),
            passed=False,
            findings=("partial",),
        )
        layout = suite.encode()
        assert (layout["samples"], layout["references"]) == (2, 1)
        assert layout["evaluations"] == [new]

    def test_a_deep_learning_boundary_writes_single_words(self):
        boundary = contracts.TABULAR_TRANSFORMER_CONTRACT
        layout = boundary.encode()
        assert layout["family"] == boundary.family
        assert layout["extras"] == list(boundary.extras)
        assert {"trusted", "atomic", "schema_version"} <= set(
            layout["checkpoint"]
        )
        assert {"rank", "dtype"} <= set(layout["inference"])

    def test_a_contribution_writes_features(self):
        record = contracts.Contribution(
            values=numpy.zeros((1, 2)), method="m", target="t", features=2
        )
        common = {
            "method": "m",
            "target": "t",
            "row_count": 1,
            "values": [[0, 0]],
        }
        self.writes(
            record, {**common, "feature_count": 2}, {**common, "features": 2}
        )

    @pytest.mark.parametrize("module", [documents, images])
    def test_model_evaluations_and_explanations_write_single_words(
        self, module
    ):
        evaluation = module.Evaluation(
            samples=4,
            accuracy=0.75,
            macro_f1=0.7,
            log_loss=0.5,
            labels=("a", "b"),
        )
        common = {
            "accuracy": 0.75,
            "macro_f1": 0.7,
            "log_loss": 0.5,
            "labels": ("a", "b"),
        }
        self.writes(
            evaluation, {**common, "sample_count": 4}, {**common, "samples": 4}
        )
        explanation = module.Explanation(
            digest=DIGEST,
            input_hash="b" * 64,
            method="m",
            terms=(("x", 1.0),),
            limitations=(),
        )
        layout = explanation.encode()
        assert layout["digests"] == {"model": DIGEST, "payload": "b" * 64}

    def test_a_document_drift_writes_digests_and_signals(self):
        record = documents.Drift(
            reference_hash=DIGEST,
            observed_hash="b" * 64,
            language=0.1,
            characters=-0.2,
            duplicates=0.05,
            threshold=0.25,
        )
        old = {
            "reference_hash": DIGEST,
            "observed_hash": "b" * 64,
            "language_distance": 0.1,
            "mean_character_delta": -0.2,
            "duplicate_rate": 0.05,
            "threshold": 0.25,
            "shifted": False,
        }
        new = {
            "digests": {"reference": DIGEST, "observed": "b" * 64},
            "language": 0.1,
            "characters": -0.2,
            "duplicates": 0.05,
            "threshold": 0.25,
            "shifted": False,
        }
        self.writes(record, old, new)

    def test_an_image_drift_writes_digests_and_signals(self):
        record = images.Drift(
            reference_hash=DIGEST,
            observed_hash="b" * 64,
            pixels=0.3,
            duplicates=0.05,
            threshold=0.25,
        )
        old = {
            "reference_hash": DIGEST,
            "observed_hash": "b" * 64,
            "mean_pixel_distance": 0.3,
            "duplicate_rate": 0.05,
            "threshold": 0.25,
            "shifted": True,
        }
        new = {
            "digests": {"reference": DIGEST, "observed": "b" * 64},
            "pixels": 0.3,
            "duplicates": 0.05,
            "threshold": 0.25,
            "shifted": True,
        }
        self.writes(record, old, new)

    @staticmethod
    def fitted():
        """An image classifier fitted by hand on two flattened 2 by 2 pixels."""
        classifier = images.Classifier(images.Config(size=(2, 2)))
        features = numpy.array([[0.0] * 12, [1.0] * 12, [0.1] * 12, [0.9] * 12])
        classifier.estimator = LogisticRegression().fit(
            features, ["red", "blue", "red", "blue"]
        )
        classifier.names = tuple(f"p{index}" for index in range(12))
        return classifier

    def test_an_image_config_writes_size_and_keeps_its_model_digest(self):
        config = images.Config(size=(2, 2), max_iter=200)
        assert config.encode()["size"] == [2, 2]
        classifier = self.fitted()
        estimator = classifier.estimator
        state = {
            "config": classifier.config.encode(),
            "feature_names": classifier.names,
            "classes": estimator.classes_.tolist(),
            "coef": estimator.coef_.tolist(),
            "intercept": estimator.intercept_.tolist(),
        }
        assert "size" in state["config"]
        encoded = json.dumps(
            state, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        assert classifier.digest == hashlib.sha256(encoded).hexdigest()

    def test_an_image_package_writes_version_two_and_refuses_version_one(
        self, tmp_path
    ):
        classifier = self.fitted()
        classifier.save(tmp_path / "new", signing_key="k")
        manifest = json.loads((tmp_path / "new" / "manifest.json").read_text())
        assert manifest["schema_version"] == images.archive.MANIFEST == 2
        assert manifest["config"]["size"] == [2, 2]
        loaded = images.Classifier.load(tmp_path / "new", signing_key="k")
        assert loaded.digest == classifier.digest
        older = tmp_path / "old"
        older.mkdir()
        (older / "model.joblib").write_bytes(
            (tmp_path / "new" / "model.joblib").read_bytes()
        )
        manifest = {
            key: value
            for key, value in manifest.items()
            if key in ("model_path", "artifact_digest", "model_digest")
        }
        manifest["schema_version"] = 1
        manifest["config"] = classifier.config.encode()
        (older / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(
            errors.InputError, match="unsupported image model package version"
        ):
            images.Classifier.load(older, trusted=True)

    def test_longitudinal_declarations_write_single_words(self):
        estimand = declaration.Estimand(
            name="e",
            subject="id",
            time="t",
            treatment="a",
            outcome="y",
            covariates=("x",),
            population="p",
            assumptions=tuple(sorted(LONGITUDINAL)),
        )
        layout = estimand.encode()
        assert (layout["subject"], layout["time"], layout["treatment"]) == (
            "id",
            "t",
            "a",
        )
        policy = declaration.Config().encode()
        assert policy["minimums"] == {"period": 8, "arm": 2, "ess": 2.0}
        assert (policy["confidence"], policy["clip"]) == (0.95, 0.01)
        assert (policy["iterations"], policy["reference"]) == (100, 1e-6)
        period = declaration.Period(
            period="1",
            estimate=0.5,
            standard_error=0.1,
            interval=(0.3, 0.7),
            rows=10,
            treated=4,
            control=6,
            propensity_min=0.2,
            propensity_max=0.8,
            clipped=0.0,
            effective_sample_size_treated=3.5,
            effective_sample_size_control=5.5,
            converged=True,
            iterations=4,
        )
        layout = period.encode()
        assert (layout["se"], layout["treated"], layout["control"]) == (
            0.1,
            4,
            6,
        )
        assert layout["propensity"] == {"low": 0.2, "high": 0.8}
        assert layout["ess"] == {"treated": 3.5, "control": 5.5}
        assert layout["clipped"] == 0.0

    def test_sequential_declarations_write_single_words(self):
        estimand = sequential.Estimand(
            name="e",
            subject="id",
            time="t",
            treatment="a",
            outcome="y",
            baseline_covariates=("x",),
            time_varying_covariates=("z",),
            population="p",
            assumptions=tuple(sorted(SEQUENTIAL)),
        )
        layout = estimand.encode()
        assert layout["covariates"] == {"baseline": ("x",), "varying": ("z",)}
        assert layout["regimes"] == {"target": 1, "comparator": 0}
        policy = sequential.Config().encode()
        assert policy["minimums"] == {"subjects": 30, "arm": 2, "ess": 5.0}
        assert policy["weight"] == 20.0
        period = sequential.Diagnostics(
            period="1",
            rows=10,
            treated=4,
            control=6,
            denominator_propensity_min=0.2,
            denominator_propensity_max=0.8,
            numerator_propensity_min=0.3,
            numerator_propensity_max=0.7,
            truncated=0.1,
            untruncated=25.0,
            weight=20.0,
            ess=7.5,
        )
        layout = period.encode()
        assert layout["denominator"] == {"low": 0.2, "high": 0.8}
        assert layout["numerator"] == {"low": 0.3, "high": 0.7}
        assert (layout["truncated"], layout["untruncated"]) == (0.1, 25.0)
        assert (layout["weight"], layout["ess"]) == (20.0, 7.5)
        regime = sequential.Estimate(
            regime="always_treated",
            treatment=1,
            estimate=0.5,
            standard_error=0.1,
            interval=(0.3, 0.7),
            rows=5,
            weights=6.0,
            ess=4.5,
        )
        layout = regime.encode()
        assert (layout["se"], layout["weights"], layout["ess"]) == (
            0.1,
            6.0,
            4.5,
        )

    def test_parameter_declarations_write_single_words(self):
        estimand = parameter_estimation.Estimand(
            name="e",
            outcome="y",
            population="p",
            likelihood="gaussian",
            features=("x", "z"),
            assumptions=("a",),
        )
        layout = estimand.encode()
        assert (
            layout["features"] == ("x", "z") and "feature_names" not in layout
        )
        estimate = parameter_estimation.Estimate(
            name="x",
            estimate=0.5,
            standard_error=0.1,
            interval=(0.3, 0.7),
            p_value=0.01,
        )
        layout = estimate.encode()
        assert (layout["se"], layout["p_value"]) == (0.1, 0.01)
        policy = ParameterEstimation.continuous_treatment_policy("clustered")
        layout = policy.encode()
        assert layout["cluster"] == "site_id"
        assert (layout["treatment"], layout["cap"]) == (0, 8.0)
        assert layout["assumptions"] == {
            "continuous": policy.continuous_treatment_assumptions
        }
        assert layout["confidence"] == 0.95
        plain = parameter_estimation.Config(estimator="linear").encode()
        assert "assumptions" not in plain
