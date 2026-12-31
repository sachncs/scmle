"""The ONNX divergence gate blocks an export that differs from the model."""

import importlib.util
import math

import numpy
import pytest
from sklearn import preprocessing
import test_onnx_export

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.inference import export

needs_onnx = pytest.mark.skipif(
    importlib.util.find_spec("skl2onnx") is None
    or importlib.util.find_spec("onnxruntime") is None,
    reason="the onnx extra is not installed",
)


class TestOnnxDivergence:
    """The onnx divergence tests."""

    @staticmethod
    def held_out(rows=export.ROWS):
        """Rows drawn apart from the training rows (another seed)."""
        return test_onnx_export.OnnxExport.frame(rows=rows, seed=7)

    def test_the_tolerance_is_the_float32_rounding_bound_and_not_weaker(self):
        unit = numpy.finfo(numpy.float32).eps / 2
        gamma = export.OPERATIONS * unit
        assert pytest.approx(gamma / (1 - gamma)) == export.DEFAULT_TOLERANCE
        # The previous fixed tolerance was 1e-4; the derived one is tighter.
        assert export.DEFAULT_TOLERANCE <= 1e-4

    def test_the_row_minimum_rules_out_the_divergence_rate_at_the_confidence(
        self,
    ):
        miss = 1 - export.RATE
        assert miss**export.ROWS <= 1 - export.CONFIDENCE
        assert miss ** (export.ROWS - 1) > 1 - export.CONFIDENCE
        assert (
            math.ceil(math.log(1 - export.CONFIDENCE) / math.log(miss))
            == export.ROWS
        )

    @needs_onnx
    def test_held_out_rows_with_infinities_reach_the_graph_as_missing(
        self, tmp_path
    ):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)
        rows = self.held_out()
        rows.loc[::20, "num"] = numpy.inf
        rows.loc[1::20, "num"] = -numpy.inf

        report = export.Gate(bundle).verify(path, rows)

        assert report["max_difference"] <= export.DEFAULT_TOLERANCE
        assert report["label_agreement"] == 1.0

    @needs_onnx
    @pytest.mark.parametrize(
        "task",
        [tasks.Task.BINARY, tasks.Task.REGRESSION],
        ids=lambda t: t.value,
    )
    def test_an_export_that_drifted_from_the_model_is_blocked(
        self, task, tmp_path
    ):
        name = "logistic_regression" if task.classification else "ridge"
        bundle = test_onnx_export.OnnxExport.make_bundle(name, task)[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)
        model = bundle.pipeline.steps[-1][1]
        while not hasattr(model, "coef_"):
            model = model.estimator_
        model.coef_ = model.coef_ * 1.5

        with pytest.raises(errors.BlockedError, match="differs"):
            export.Gate(bundle).verify(path, self.held_out())

    @needs_onnx
    def test_a_larger_tolerance_is_the_override(self, tmp_path):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)
        bundle.pipeline.steps[-1][1].coef_ = (
            bundle.pipeline.steps[-1][1].coef_ * 1.01
        )

        report = export.Gate(bundle).verify(
            path, self.held_out(), tolerance=1.0
        )

        assert 0 < report["max_difference"] <= 1.0

    @needs_onnx
    def test_fewer_held_out_rows_than_the_minimum_are_blocked(self, tmp_path):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)

        with pytest.raises(errors.BlockedError, match=f"{export.ROWS} rows"):
            export.Gate(bundle).verify(path, self.held_out(export.ROWS - 1))

    @needs_onnx
    def test_labels_that_disagree_away_from_the_boundary_are_blocked(
        self, monkeypatch, tmp_path
    ):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        path = bundle.export(tmp_path / "m.onnx", unverified=True)
        flipped = {"no": "yes", "yes": "no"}
        monkeypatch.setattr(
            export.Gate,
            "decode",
            lambda self, session, labels: numpy.array(
                [flipped[str(label)] for label in labels], dtype=object
            ),
        )

        with pytest.raises(errors.BlockedError, match="labels"):
            export.Gate(bundle).verify(path, self.held_out())

    @needs_onnx
    def test_a_function_the_graph_cannot_express_is_refused_by_name(
        self, tmp_path
    ):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        numeric = bundle.pipeline.steps[0][1].transformers_[0][1]
        numeric.steps[0] = (
            "cast",
            preprocessing.FunctionTransformer(numpy.log1p).fit(
                numpy.ones((1, 2))
            ),
        )

        with pytest.raises(errors.ArtifactError, match="log1p"):
            bundle.export(tmp_path / "m.onnx", check=self.held_out())

    def test_too_few_held_out_rows_are_refused_before_the_converter_loads(
        self, monkeypatch, tmp_path
    ):
        bundle = test_onnx_export.OnnxExport.make_bundle(
            "logistic_regression", tasks.Task.BINARY
        )[0]
        loads = []
        monkeypatch.setattr(
            export.Runtime, "load", classmethod(lambda cls: loads.append(1))
        )

        for rows in (None, self.held_out(export.ROWS - 1)):
            with pytest.raises(errors.BlockedError, match="at least"):
                bundle.export(tmp_path / "m.onnx", check=rows)

        assert loads == []
        assert not (tmp_path / "m.onnx").exists()
