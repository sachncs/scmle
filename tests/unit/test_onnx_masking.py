"""ONNX export reproduces a pipeline whose encoders sit behind `Mask`."""

import importlib.util

import numpy
import pandas
import pytest

import scmle.artifacts.bundle
from scmle.contracts import artifacts
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.inference import export
from scmle.inference import lowering
from scmle.models import registry
from scmle.preparation import anonymity
from scmle.preparation import preprocessing

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("skl2onnx") is None
    or importlib.util.find_spec("onnxruntime") is None,
    reason="the onnx extra is not installed",
)

PLAN = data.Blueprint(numeric=("num",), categorical=("cat", "kind"))
REGISTRY = registry.Catalog.stock()
COMMON = ("a", "b", "c")
RARE = tuple(f"r{n}" for n in range(12))


class TestOnnxMasking:
    """The onnx masking tests."""

    @staticmethod
    def frame(rows=600, seed=0):
        """Rows whose `cat` column has levels seen fewer than FLOOR times."""
        rng = numpy.random.default_rng(seed)
        cat = rng.choice(COMMON, rows).astype(object)
        # Each rare level appears in fewer rows than the anonymity floor.
        for index, level in enumerate(RARE):
            cat[index * 7 : index * 7 + artifacts.FLOOR - 1] = level
        cat[::31] = None
        return pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "cat": cat,
                "kind": rng.choice(["x", "y"], rows),
            }
        )

    @staticmethod
    def make_bundle(name, task, features):
        rare = features.cat.isin(RARE)
        if task is tasks.Task.REGRESSION:
            target = features.num + rare * 4.0 + (features.kind == "x")
        else:
            target = pandas.Series(
                numpy.where(features.num + rare * 3 > 0.5, "yes", "no")
            )
        fitted = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(REGISTRY.get(name), task, 0)
            .fit(features, target)
        )
        return scmle.artifacts.bundle.Bundle.create(
            fitted, PLAN, features, "y", task.value, "roc_auc", name
        )

    def test_the_fitted_pipeline_hides_rare_levels(self):
        features = self.frame()
        bundle = self.make_bundle(
            "logistic_regression", tasks.Task.BINARY, features
        )

        found = lowering.Graph.unwrap(bundle.pipeline).masks()

        assert found
        hidden = {
            h for mask, ignored in found for h in mask.hidden.get("cat", [])
        }
        assert len(hidden) == len(RARE)

    @pytest.mark.parametrize(
        "name", ["logistic_regression", "random_forest", "decision_tree"]
    )
    def test_classifiers_with_rare_levels_match_within_tolerance(
        self, name, tmp_path
    ):
        features = self.frame()
        bundle = self.make_bundle(name, tasks.Task.BINARY, features)
        held = self.frame(seed=1)

        path = bundle.export(tmp_path / "m.onnx", check=held)
        report = export.Gate(bundle).verify(path, held)

        assert report["max_difference"] <= export.DEFAULT_TOLERANCE
        assert report["label_agreement"] >= 0.99

    def test_a_regressor_with_rare_levels_matches_within_tolerance(
        self, tmp_path
    ):
        features = self.frame()
        bundle = self.make_bundle("ridge", tasks.Task.REGRESSION, features)
        held = self.frame(seed=2)

        path = bundle.export(tmp_path / "m.onnx", check=held)
        report = export.Gate(bundle).verify(path, held)

        assert report["max_difference"] <= export.DEFAULT_TOLERANCE

    def test_rare_and_unseen_levels_reach_the_graph_masked(self):
        features = self.frame()
        bundle = self.make_bundle(
            "logistic_regression", tasks.Task.BINARY, features
        )
        rows = pandas.DataFrame(
            {"num": [0.0, 0.0, 0.0], "cat": ["r3", "never", "a"], "kind": "x"}
        )

        fed = export.Exporter(bundle).feed(rows)["cat"].ravel()

        found = lowering.Graph.unwrap(bundle.pipeline).masks()
        mask = next(m for m, names in found if "cat" in names)
        assert fed[0] == artifacts.Cloak(key=mask.salt).token("r3")
        assert fed[0] in mask.hidden["cat"]
        assert fed[1] == "never"
        assert fed[2] == "a"

    def test_a_column_under_two_different_masks_is_refused(self):
        features = self.frame()
        bundle = self.make_bundle(
            "logistic_regression", tasks.Task.BINARY, features
        )
        fitted = lowering.Graph.unwrap(bundle.pipeline)
        other = anonymity.Mask(floor=artifacts.FLOOR + 50).fit(
            features[["cat"]]
        )
        first, names = fitted.masks()[0]
        assert "cat" in names

        with pytest.raises(errors.ArtifactError, match="cat"):
            lowering.Graph.agree([(first, names), (other, ["cat"])])
