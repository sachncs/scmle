"""Tests that the holistic probes keep torch out of the framework process.

torch's OpenMP runtime crashes a later LightGBM fit in the same process, and
ART and POT import torch whenever it is installed. `library.Library` hides
it while they import. The end-to-end check runs in a fresh interpreter, so
no module another test loaded can hide or cause the hazard: it imports every
R1 package, runs an ART evasion probe and an ART membership probe on a
planted problem, requires that torch was never imported, then fits LightGBM.
"""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

from scmle.evaluation.holistic import library

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGES = (
    "scmle.evaluation.holistic",
    "scmle.evaluation.fairness",
    "scmle.evaluation.adversarial",
    "scmle.evaluation.privacy",
    "scmle.evaluation.behaviour",
    "scmle.evaluation.stress",
    "scmle.evaluation.performance",
)
MODULES = (
    "scmle.evaluation.slicing",
    "scmle.evaluation.calibration.sweep",
    "scmle.evaluation.calibration.groups",
    "scmle.evaluation.calibration.survival",
    "scmle.evaluation.calibration.selective",
    "scmle.explainability.shapley",
    "scmle.explainability.sanity",
    "scmle.explainability.faithfulness",
    "scmle.explainability.shadows",
    "scmle.explainability.stability",
    "scmle.explainability.ale",
    "scmle.explainability.surrogate",
    "scmle.explainability.anchors",
    "scmle.explainability.disagreement",
)
SCRIPT = """
import importlib
import importlib.util
import pkgutil
import sys

for name in {packages!r}:
    package = importlib.import_module(name)
    for found in pkgutil.iter_modules(package.__path__):
        importlib.import_module(name + "." + found.name)
for name in {modules!r}:
    importlib.import_module(name)

from scmle.evaluation.adversarial import evasion
from scmle.evaluation.privacy import membership
from tests import planted

evasion.Jump.sample = 10
attacked = evasion.Jump().compute(planted.Planted.binary(0).inputs())
assert attacked["status"] in ("pass", "fail"), attacked
inferred = membership.Shadow().compute(planted.Planted.overfit(0).inputs())
assert inferred["status"] in ("pass", "fail"), inferred
assert "torch" not in sys.modules, "torch was imported"
print("torchless")
if importlib.util.find_spec("lightgbm") is not None:
    import lightgbm

    problem = planted.Planted.binary(0)
    lightgbm.LGBMClassifier(n_estimators=20, verbose=-1).fit(
        problem.reference, problem.labels
    )
    print("lightgbm")
"""


class TestProcess:
    def test_probes_leave_torch_out_and_lightgbm_fits(self):
        script = SCRIPT.format(packages=PACKAGES, modules=MODULES)
        done = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert "torchless" in done.stdout
        if importlib.util.find_spec("lightgbm") is None:
            pytest.skip("lightgbm is not installed: the fit was not run")
        assert "lightgbm" in done.stdout


class TestLibrary:
    def test_hidden_lookup_answers_none_for_blocked_names(self):
        guard = library.Library(importlib.util.find_spec)
        assert guard.hide("torch") is None
        assert guard.hide("keras.layers") is None
        assert guard.hide("json") is not None

    def test_finder_refuses_blocked_names_and_defers_others(self):
        guard = library.Library(importlib.util.find_spec)
        with pytest.raises(ModuleNotFoundError, match="tensorflow"):
            guard.refuse("tensorflow.python")
        assert guard.refuse("numpy") is None

    def test_hooks_are_restored_after_a_load(self):
        lookup = importlib.util.find_spec
        finders = list(sys.meta_path)
        module = library.Library.load("art.metrics")
        assert module.__name__ == "art.metrics"
        assert importlib.util.find_spec is lookup
        assert sys.meta_path == finders
