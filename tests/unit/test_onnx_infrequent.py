"""ONNX export reproduces an encoder that groups infrequent levels.

The default one-hot encoder groups levels under its minimum frequency, and
unseen levels at scoring, into one infrequent column. The converter cannot
express that grouping, so the export maps those levels to one sentinel
before the graph; the divergence gate on held-out rows that carry a rare
level and an unseen level is the proof the two agree.

onnxruntime has no wheel for free-threaded CPython, so these tests skip
there; they run in an isolated 3.13 environment with the `onnx` extra
(`uv run --isolated --python 3.13 --extra onnx --with pytest pytest ...`).
"""

import importlib.util

import pytest
import test_onnx_export

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.inference import export

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("skl2onnx") is None
    or importlib.util.find_spec("onnxruntime") is None,
    reason="the onnx extra is not installed",
)

RARE = "rare"
"""A level seen once in training, under the encoder's minimum frequency."""
UNSEEN = "unseen"
"""A level never seen in training."""


class TestOnnxInfrequent:
    """The onnx infrequent tests."""

    @staticmethod
    def training():
        """Training rows in which `RARE` falls under the minimum frequency."""
        features = test_onnx_export.OnnxExport.frame(rows=400, seed=0)
        features.loc[3, "cat"] = RARE
        return features

    @staticmethod
    def held_out():
        """Held-out rows carrying the rare level, an unseen level and missing."""
        rows = test_onnx_export.OnnxExport.frame(rows=export.ROWS + 1, seed=7)
        rows.loc[::10, "cat"] = RARE
        rows.loc[5::10, "cat"] = UNSEEN
        rows.loc[7::30, "cat"] = None
        return rows

    @staticmethod
    def encoder(bundle):
        """The fitted one-hot encoder of the categorical block."""
        model = bundle.pipeline
        while not hasattr(model, "named_steps"):
            model = model.estimator_
        for ignored, step, cols in model.named_steps["prep"].transformers_:
            if list(cols) == ["cat"]:
                return step.named_steps["encode"]
        raise AssertionError("no categorical block")

    @pytest.mark.parametrize(
        ("name", "task"),
        [
            ("logistic_regression", tasks.Task.BINARY),
            ("random_forest", tasks.Task.BINARY),
            ("ridge", tasks.Task.REGRESSION),
        ],
        ids=lambda value: getattr(value, "value", value),
    )
    def test_infrequent_and_unseen_levels_export_and_match(
        self, name, task, tmp_path
    ):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            name, task, self.training()
        )[0]
        # The rare level reaches the encoder as its anonymity token, and the
        # encoder groups it as infrequent.
        assert len(self.encoder(bundle).infrequent_categories_[0]) == 1

        path = bundle.export(tmp_path / "m.onnx", check=self.held_out())
        report = export.Gate(bundle).verify(path, self.held_out())

        assert report["max_difference"] <= export.DEFAULT_TOLERANCE
        assert report["label_agreement"] == 1.0

    def test_the_grouped_column_still_carries_signal(self, tmp_path):
        """A drifted coefficient on the infrequent column is caught."""
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY, self.training()
        )[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)
        model = bundle.pipeline.steps[-1][1]
        while not hasattr(model, "coef_"):
            model = model.estimator_
        model.coef_[:, -1] = model.coef_[:, -1] + 5.0

        with pytest.raises(errors.BlockedError, match="differs"):
            export.Gate(bundle).verify(path, self.held_out())
