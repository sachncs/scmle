"""Tests for the PyTorch model families."""

import dataclasses
import importlib.util
import io
import pathlib
import subprocess
import sys
import textwrap

import joblib
import numpy
import pytest
from scipy import sparse
import support

import scmle.artifacts.bundle
from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models import registry
from scmle.models.deeplearning import contracts
from scmle.models.deeplearning import torch
from scmle.runtime import worker

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)

REGISTRY = registry.Catalog.stock()
FAST = {"epochs": 60, "patience": 6}


class TestDeeplearning:
    """The deeplearning tests."""

    @staticmethod
    def separable(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        features = rng.normal(size=(rows, 4))
        labels = numpy.where(features[:, 0] + features[:, 1] > 0, "yes", "no")
        return features.astype(numpy.float32), labels

    def test_classifier_learns_and_keeps_string_labels(self):
        features, labels = self.separable()
        model = torch.Classifier(**FAST).fit(features, labels)

        assert set(model.classes_) == {"no", "yes"}
        assert (model.predict(features) == labels).mean() > 0.9
        probabilities = model.predict_proba(features)
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)

    def test_regressor_recovers_a_linear_signal_in_original_units(self):
        rng = numpy.random.default_rng(1)
        features = rng.normal(size=(400, 3)).astype(numpy.float32)
        target = 50 + 10 * features[:, 0] - 4 * features[:, 1]

        model = torch.Regressor(**FAST).fit(features, target)

        residual = target - model.predict(features)
        assert 1 - residual.var() / target.var() > 0.9

    def test_residual_architecture_learns_too(self):
        features, labels = self.separable()
        model = torch.Classifier(
            architecture="residual", hidden_sizes=(32, 32), **FAST
        ).fit(features, labels)

        assert (model.predict(features) == labels).mean() > 0.9

    def test_same_seed_gives_the_same_network(self):
        features, labels = self.separable()
        first = torch.Classifier(random_state=3, **FAST).fit(features, labels)
        second = torch.Classifier(random_state=3, **FAST).fit(features, labels)

        numpy.testing.assert_allclose(
            first.predict_proba(features), second.predict_proba(features)
        )

    def test_pickling_keeps_predictions_and_leaves_the_live_model_intact(self):
        features, labels = self.separable()
        model = torch.Classifier(**FAST).fit(features, labels)
        before = model.predict_proba(features)

        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)

        numpy.testing.assert_allclose(restored.predict_proba(features), before)
        numpy.testing.assert_allclose(model.predict_proba(features), before)

    def test_early_stopping_ends_training_before_the_epoch_limit(self):
        features, labels = self.separable()
        model = torch.Classifier(
            epochs=300, patience=3, learning_rate=1e-2
        ).fit(features, labels)

        assert model.n_iter_ < 300

    def test_balanced_class_weight_raises_minority_probability(self):
        rng = numpy.random.default_rng(2)
        features = rng.normal(size=(600, 3)).astype(numpy.float32)
        labels = (features[:, 0] + rng.normal(0, 1.5, 600) > 1.8).astype(int)
        plain = torch.Classifier(**FAST).fit(features, labels)
        balanced = torch.Classifier(class_weight="balanced", **FAST).fit(
            features, labels
        )

        assert (
            balanced.predict_proba(features)[:, 1].mean()
            > plain.predict_proba(features)[:, 1].mean()
        )

    def test_sparse_input_and_sample_weights_are_accepted(self):
        features, labels = self.separable()
        weights = numpy.where(labels == "yes", 2.0, 1.0)

        model = torch.Classifier(**FAST).fit(
            sparse.csr_matrix(features), labels, sample_weight=weights
        )

        assert len(model.predict(sparse.csr_matrix(features))) == len(labels)

    def test_unknown_architecture_is_a_configuration_error(self):
        features, labels = self.separable()
        with pytest.raises(worker.WorkerError, match="unknown architecture"):
            torch.Classifier(architecture="transformer").fit(features, labels)

    @pytest.mark.parametrize("name", ["torch_mlp", "torch_residual"])
    def test_adapters_pass_conformance_and_support_every_task(self, name):
        adapter = REGISTRY.get(name)

        conformance.Audit(adapter).comply()

        assert adapter.capabilities.tasks == tasks.STANDARD_TASKS
        assert adapter.objection(tasks.Task.BINARY) is None

    def test_a_pytorch_model_family_trains_packages_and_predicts(
        self, binary_frame, tmp_path
    ):
        project = support.make_project(
            binary_frame,
            "y",
            budget=600,
            directory=tmp_path,
            enforcement="hard",
            models=tasks.Candidates(),
        )
        plan = project.plan()
        only_torch = dataclasses.replace(
            plan, candidates=("dummy", "torch_residual")
        )

        result = project.run(only_torch)

        assert result.model == "torch_residual"
        features = binary_frame.drop(columns="y").head(20)
        result.bundle.save(tmp_path / "net")
        reloaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "net", trusted=True
        )
        numpy.testing.assert_array_equal(
            reloaded.predict(features), result.bundle.predict(features)
        )
        assert reloaded.predict_proba(features).shape == (20, 2)

    def test_serving_limits_are_checked_for_a_pytorch_candidate(
        self, binary_frame, tmp_path
    ):
        project = support.make_project(
            binary_frame,
            "y",
            budget=600,
            directory=tmp_path,
            enforcement="hard",
            models=tasks.Candidates(),
            selection=tasks.Selection(size=50.0),
        )
        only_torch = dataclasses.replace(
            project.plan(), candidates=("torch_mlp",)
        )

        result = project.run(only_torch)

        assert result.model == "torch_mlp"
        log = (
            result.directory / "diagnostics" / "decision_log.json"
        ).read_text()
        assert "within serving limits" in log

    def test_the_framework_process_never_imports_torch(self):
        # Enforces docs/DEPENDENCIES.md:34.
        program = textwrap.dedent(
            """
        import sys
        import numpy as np
        from scmle.models.deeplearning import torch
        features = np.random.rand(120, 3).astype("float32")
        target = (features[:, 0] > 0.5).astype(int)
        model = torch.Classifier(epochs=5).fit(features, target)
        model.predict_proba(features)
        assert "torch" not in sys.modules
        """
        )
        completed = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr[-800:]

    def test_the_test_process_never_loads_torch_beside_the_boosters(self):
        """Torch loaded into a process that fits LightGBM crashes or hangs.

        Torch, scikit-learn and LightGBM each bundle their own libomp. On macOS
        a process holding torch's copy next to LightGBM's segfaults in
        `__kmp_suspend_initialize_thread`, or hangs, on the first fit. Test
        files that need torch's presence only to decide whether to skip must
        ask `importlib.util.find_spec`, never import it.
        """
        program = textwrap.dedent(
            """
        import sys
        import pytest
        code = pytest.main(
            ["-q", "-p", "no:cacheprovider", "tests/integration/test_capability_gate.py"]
        )
        assert code == 0, code
        assert "torch" not in sys.modules
        """
        )
        completed = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            check=False,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )

        assert completed.returncode == 0, (completed.stdout + completed.stderr)[
            -800:
        ]

    def test_torch_shares_a_process_with_xgboost_and_lightgbm(self):
        xgboost = pytest.importorskip("xgboost")
        lightgbm = pytest.importorskip("lightgbm")
        features, labels = self.separable()
        numeric = (labels == "yes").astype(int)

        network = torch.Classifier(**FAST).fit(features, labels)
        xgboost.XGBClassifier(n_estimators=10).fit(features, numeric)
        lightgbm.LGBMClassifier(n_estimators=10, verbose=-1).fit(
            features, numeric
        )

        assert (network.predict(features) == labels).mean() > 0.9

    def test_a_killed_worker_is_restarted_on_the_next_request(self):
        features, labels = self.separable()
        model = torch.Classifier(**FAST).fit(features, labels)
        before = model.predict_proba(features)

        worker.Client.shared().process.kill()
        worker.Client.shared().process.wait()

        numpy.testing.assert_allclose(model.predict_proba(features), before)

    def test_training_reports_its_health_and_clips_gradients(self):
        features, labels = self.separable()

        model = torch.Classifier(**FAST).fit(features, labels)

        report = model.training_report_
        assert report["verdict"] in {"ok", "stalled"} and report["steps"] > 0
        assert report["peak_gradient_norm"] >= report["median_gradient_norm"]

    def test_a_huge_learning_rate_is_caught_instead_of_silently_accepted(self):
        features, labels = self.separable()
        unstable = torch.Classifier(
            learning_rate=1e6,
            max_grad_norm=None,
            epochs=20,
            hidden_sizes=(256,),
        ).fit(features * 1e3, labels)

        assert unstable.training_report_["verdict"] in {
            "diverged",
            "exploding",
            "stalled",
        }
        assert unstable.training_report_["verdict"] != "ok"

    def test_auto_batch_size_and_both_schedules_train(self):
        features, labels = self.separable()

        for schedule in ("cosine", "constant"):
            model = torch.Classifier(
                batch_size="auto", schedule=schedule, **FAST
            ).fit(features, labels)
            assert (model.predict(features) == labels).mean() > 0.85

    @pytest.mark.parametrize(
        ("architecture", "sizes"),
        [
            ("tabm", (64,)),
            ("ft_transformer", (32,)),
            ("robust_mlp", (64,)),
        ],
    )
    def test_modern_architectures_learn_classification(
        self, architecture, sizes
    ):
        features, labels = self.separable()
        model = torch.Classifier(
            architecture=architecture, hidden_sizes=sizes, **FAST
        ).fit(features, labels)

        assert (model.predict(features) == labels).mean() > 0.9
        probabilities = model.predict_proba(features)
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)

    @pytest.mark.parametrize(
        "architecture", ["tabm", "ft_transformer", "robust_mlp"]
    )
    def test_modern_architectures_learn_regression(self, architecture):
        rng = numpy.random.default_rng(3)
        features = rng.normal(size=(400, 4)).astype(numpy.float32)
        target = 20 + 5 * features[:, 0] - 3 * features[:, 2]

        model = torch.Regressor(
            architecture=architecture,
            hidden_sizes=(32,) if architecture == "ft_transformer" else (64,),
            **FAST,
        ).fit(features, target)

        residual = target - model.predict(features)
        assert 1 - residual.var() / target.var() > 0.85

    def test_the_ensemble_architecture_averages_several_members(self):
        features, labels = self.separable()
        model = torch.Classifier(architecture="tabm", **FAST).fit(
            features, labels
        )

        raw = worker.Client.shared().request(
            "call",
            (
                model.engine,
                model.token_,
                model.state_,
                "emit",
                contracts.Boundary.dense(features),
            ),
        )

        assert raw.shape == (len(features), 8, 2)
