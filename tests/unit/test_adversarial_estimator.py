"""Tests for the decisions, the ART bridge and its D0 conformance check."""

import copy
import dataclasses
import itertools
import pathlib
import subprocess  # nosec B404 -- runs this interpreter on fixed code
import sys

import numpy
import pytest
from sklearn import ensemble
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import verdict
from tests import planted

ROOT = pathlib.Path(__file__).resolve().parents[2]
# The LightGBM check, run in a fresh interpreter (see the test).
LIGHTGBM = """
import lightgbm
from scmle.evaluation.adversarial import estimator
from tests import planted
import dataclasses
for build in (planted.Planted.multiclass, planted.Planted.binary):
    problem = build(0, 100)
    model = lightgbm.LGBMClassifier(n_estimators=5, verbose=-1)
    model.fit(problem.reference, problem.labels)
    inputs = dataclasses.replace(problem, estimator=model).inputs()
    bridge = estimator.Bridge.wrap(inputs)
    found = estimator.Conformance().compute(inputs)
    print(type(bridge).__name__, bridge.trees, found["status"])
"""


class Broken:
    """A planted D0 defect: a bridge that forgets to move the intercept."""

    def build(self) -> object:
        """Copies the logistic model with scaled weights but no centring.

        Returns:
            ART's logistic regression on the mis-scaled copy.
        """
        source = self.decision.estimator
        scaled = copy.deepcopy(source)
        scaled.coef_ = source.coef_ * numpy.asarray(self.decision.space.scale)
        del scaled.feature_names_in_
        scikitlearn = library.Library.load(
            "art.estimators.classification.scikitlearn"
        )
        return scikitlearn.ScikitlearnLogisticRegression(
            model=scaled, clip_values=self.constraints.clip()
        )


class TestDecision:
    def test_classes_measure_only_correct_rows(self):
        problem = planted.Planted.binary(0)
        decision = decisions.Decision.build(problem.inputs())
        matrix = decision.space.matrix(problem.features)
        clean = decision.labels(matrix)
        eligible = decision.eligible(problem.target, clean)
        predicted = problem.estimator.predict(problem.features)
        assert eligible.tolist() == (predicted == problem.target).tolist()

    def test_regression_is_thresholded_at_the_median(self):
        problem = planted.Planted.regression(0)
        decision = decisions.Decision.build(problem.inputs())
        assert isinstance(decision, decisions.Thresholded)
        labels = decision.labels(decision.space.matrix(problem.features))
        assert labels.mean() == pytest.approx(0.5, abs=0.01)
        assert decision.eligible(problem.target, labels).all()
        assert "median" in decision.meaning

    def test_uncovered_task_is_refused(self):
        problem = planted.Planted.binary(0)
        inputs = dataclasses.replace(
            problem.inputs(), task=tasks.Task.MULTILABEL
        )
        with pytest.raises(decisions.errors.InputError):
            decisions.Decision.build(inputs)

    def test_targets_average_ignores_other_rows(self):
        problem = planted.Planted.binary(0, 50)
        decision = decisions.Decision.build(problem.inputs())
        targets = decisions.Targets.pick(
            problem.inputs(), decision, 10, numpy.random.default_rng(0)
        )
        values = numpy.arange(len(targets), dtype=float)
        outside = numpy.setdiff1d(numpy.arange(50), targets.positions)
        assert targets.average(values, outside) is None
        both = numpy.concatenate([targets.positions[:2], outside[:5]])
        assert targets.average(values, both) == pytest.approx(0.5)


class TestBridge:
    @pytest.mark.parametrize(
        ("model", "kind"),
        [
            (None, estimator.Linear),
            (tree.DecisionTreeClassifier(max_depth=3), estimator.Tree),
            (ensemble.RandomForestClassifier(n_estimators=5), estimator.Forest),
            (
                pipeline.make_pipeline(
                    preprocessing.StandardScaler(),
                    tree.DecisionTreeClassifier(max_depth=2),
                ),
                estimator.Opaque,
            ),
        ],
    )
    def test_routing_follows_capability(self, model, kind):
        problem = planted.Planted.binary(0, 100)
        if model is not None:
            fitted = model.fit(problem.reference, problem.labels)
            problem = dataclasses.replace(problem, estimator=fitted)
        bridge = estimator.Bridge.wrap(problem.inputs())
        assert type(bridge) is kind
        assert bridge.gradient == (kind is estimator.Linear)

    def test_lightgbm_routes_to_its_wrapper(self):
        # torch, which ART imports, crashes a later LightGBM fit in the same
        # process on macOS (two OpenMP runtimes), so the check runs in a
        # fresh interpreter that loads LightGBM first. A binary booster is
        # a black box: ART 1.20 refuses its single output.
        pytest.importorskip("lightgbm")
        found = subprocess.run(  # nosec B603 -- fixed arguments
            [sys.executable, "-c", LIGHTGBM],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
            timeout=120,
        )
        assert found.returncode == 0, found.stderr[-2000:]
        assert found.stdout.split() == [
            "Lightgbm",
            "True",
            "pass",
            "Opaque",
            "False",
            "pass",
        ]

    def test_seeding_restores_the_global_generator(self):
        state = numpy.random.get_state()[1].copy()  # noqa: NPY002 -- the check
        with estimator.Bridge.seeded(5):
            numpy.random.random()  # noqa: NPY002 -- draws as ART does
        after = numpy.random.get_state()[1]  # noqa: NPY002 -- the check
        assert (after == state).all()


class TestConformance:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize(
        "build", [planted.Planted.binary, planted.Planted.multiclass]
    )
    def test_clean_bridge_passes(self, build, seed):
        found = estimator.Conformance().compute(build(seed, 100).inputs())
        assert found["status"] == "pass"
        assert found["statistic"] < estimator.Conformance.tolerance

    @pytest.mark.parametrize(
        "build",
        [planted.Planted.regression, planted.Planted.shortcut],
    )
    def test_opaque_and_tree_bridges_pass(self, build):
        found = estimator.Conformance().compute(build(0, 100).inputs())
        assert found["status"] == "pass"

    def test_planted_scaling_error_fails(self, monkeypatch):
        monkeypatch.setattr(estimator.Linear, "build", Broken.build)
        found = estimator.Conformance().compute(
            planted.Planted.binary(0, 100).inputs()
        )
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "tolerance"

    def test_uncovered_task_is_unassessable(self):
        problem = planted.Planted.binary(0, 100)
        inputs = dataclasses.replace(
            problem.inputs(), task=tasks.Task.MULTILABEL
        )
        found = estimator.Conformance().compute(inputs)
        assert found["status"] == "unassessable"

    def test_past_deadline_is_skipped(self, monkeypatch):
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )
        problem = planted.Planted.binary(0, 100)
        found = estimator.Conformance().compute(problem.inputs(deadline=-1.0))
        assert found["status"] == verdict.Status.SKIPPED
