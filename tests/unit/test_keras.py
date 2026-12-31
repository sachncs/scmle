"""The Keras family: trained in the PyTorch worker, pickled as numpy."""

import importlib.util
import io

import joblib
import numpy
import pytest

from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models.deeplearning import keras
import scmle.models.registry

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("keras") is None,
    reason="torch and keras are not installed",
)

FAST = {"epochs": 40, "patience": 5}


class TestKeras:
    """The keras tests."""

    @staticmethod
    def separable(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        features = rng.normal(size=(rows, 4)).astype(numpy.float32)
        labels = numpy.where(features[:, 0] + features[:, 1] > 0, "yes", "no")
        return features, labels

    def test_the_keras_estimator_declares_its_dense_architecture_contract(self):
        model = keras.Classifier(**FAST)

        assert model.architecture == "mlp"

    def test_the_classifier_learns_and_keeps_string_labels(self):
        features, labels = self.separable()

        model = keras.Classifier(**FAST).fit(features, labels)

        assert set(model.classes_) == {"no", "yes"}
        assert (model.predict(features) == labels).mean() > 0.9
        numpy.testing.assert_allclose(
            model.predict_proba(features).sum(axis=1), 1.0, rtol=1e-5
        )

    def test_the_regressor_recovers_a_linear_signal_in_original_units(self):
        rng = numpy.random.default_rng(1)
        features = rng.normal(size=(400, 3)).astype(numpy.float32)
        target = 50 + 10 * features[:, 0] - 4 * features[:, 1]

        model = keras.Regressor(**FAST).fit(features, target)

        residual = target - model.predict(features)
        assert 1 - residual.var() / target.var() > 0.9

    def test_sample_weights_reach_the_network(self):
        features, labels = self.separable()
        weights = numpy.where(labels == "yes", 1.0, 0.0)

        model = keras.Classifier(**FAST).fit(
            features, labels, sample_weight=weights
        )

        assert (model.predict(features) == "yes").mean() > 0.9

    def test_a_pickled_model_predicts_the_same_in_a_new_session(self):
        features, labels = self.separable()
        model = keras.Classifier(**FAST).fit(features, labels)
        expected = model.predict_proba(features)

        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)

        numpy.testing.assert_allclose(
            restored.predict_proba(features), expected
        )
        assert restored.training_report_["verdict"] in {"ok", "stalled"}

    def test_the_adapter_passes_conformance_for_every_standard_task(self):
        adapter = scmle.models.registry.Catalog.stock().get("keras_mlp")

        conformance.Audit(adapter).comply()

        assert adapter.capabilities.tasks == tasks.STANDARD_TASKS

    def test_no_standard_adapter_claims_survival_except_the_baseline_and_survival_models(
        self,
    ):
        registry = scmle.models.registry.Catalog.stock()

        claiming = {
            name
            for name, adapter in registry.adapters.items()
            if tasks.Task.SURVIVAL in adapter.capabilities.tasks
        }

        assert claiming == {"dummy", "cox_ph", "discrete_time_boosting"}
