"""Optimizer, loss and accumulation options of the PyTorch networks."""

import importlib.util

import numpy
import pytest

from scmle.contracts import errors
from scmle.models.deeplearning import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)

FAST = {"epochs": 60, "patience": 8}


class TestOptimizers:
    """The optimizers tests."""

    @staticmethod
    def separable(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        features = rng.normal(size=(rows, 4)).astype(numpy.float32)
        labels = numpy.where(features[:, 0] + features[:, 1] > 0, "yes", "no")
        return features, labels

    @staticmethod
    def linear(rows=400, seed=1):
        rng = numpy.random.default_rng(seed)
        features = rng.normal(size=(rows, 3)).astype(numpy.float32)
        return features, 4 + 3 * features[:, 0] - 2 * features[:, 1]

    @pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd", "rmsprop"])
    def test_every_first_order_optimizer_learns(self, optimizer):
        features, labels = self.separable()
        rate = 5e-2 if optimizer == "sgd" else 1e-2

        model = torch.Classifier(
            optimizer=optimizer, learning_rate=rate, **FAST
        ).fit(features, labels)

        assert (model.predict(features) == labels).mean() > 0.9
        assert model.training_report_["verdict"] in {"ok", "stalled"}

    def test_lbfgs_takes_full_batch_second_order_steps(self):
        features, target = self.linear()

        model = torch.Regressor(optimizer="lbfgs", epochs=25, patience=8).fit(
            features, target
        )

        residual = target - model.predict(features)
        assert 1 - residual.var() / target.var() > 0.9

    def test_accumulating_gradients_trains_like_a_larger_batch(self):
        features, labels = self.separable()

        model = torch.Classifier(
            batch_size=32, accumulation_steps=4, **FAST
        ).fit(features, labels)

        assert (model.predict(features) == labels).mean() > 0.9

    def test_focal_loss_and_label_smoothing_still_learn_and_soften_confidence(
        self,
    ):
        features, labels = self.separable()
        plain = torch.Classifier(**FAST).fit(features, labels)

        smooth = torch.Classifier(label_smoothing=0.2, **FAST).fit(
            features, labels
        )
        focal = torch.Classifier(loss="focal", **FAST).fit(features, labels)

        assert (smooth.predict(features) == labels).mean() > 0.9
        assert (focal.predict(features) == labels).mean() > 0.9
        assert (
            smooth.predict_proba(features).max(axis=1).mean()
            < plain.predict_proba(features).max(axis=1).mean()
        )

    def test_huber_loss_resists_outliers_that_pull_the_squared_loss(self):
        features, target = self.linear()
        corrupted = target.copy()
        corrupted[:20] += 80.0

        squared = torch.Regressor(epochs=80, patience=10).fit(
            features, corrupted
        )
        huber = torch.Regressor(
            loss="huber", huber_delta=0.5, epochs=80, patience=10
        ).fit(features, corrupted)

        clean = slice(20, None)
        error_squared = numpy.abs(
            squared.predict(features)[clean] - target[clean]
        ).mean()
        error_huber = numpy.abs(
            huber.predict(features)[clean] - target[clean]
        ).mean()
        assert error_huber < error_squared

    @pytest.mark.parametrize(
        ("kind", "settings"),
        [
            (torch.Classifier, {"optimizer": "newton"}),
            (torch.Classifier, {"loss": "huber"}),
            (torch.Regressor, {"loss": "focal"}),
            (torch.Classifier, {"accumulation_steps": 0}),
        ],
    )
    def test_unknown_options_are_refused_before_training(self, kind, settings):
        features, labels = self.separable()

        with pytest.raises(Exception, match=r"unknown|accumulation") as caught:
            kind(**settings).fit(features, labels)

        assert "ConfigError" in type(caught.value).__name__ or isinstance(
            caught.value, errors.ScmleError
        )
