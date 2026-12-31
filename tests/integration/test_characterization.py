"""Characterization goldens for whole runs (register task 0.3).

The restructure (plan stage B) must not change what a run produces except
where a commit says so. For one run per task type this test records the run
directory's file list, the key structure and value types of every JSON file
in it, and the headline metrics, and compares them with
`tests/fixtures/run_goldens.json`.

A deliberate change regenerates the goldens in the same commit, naming the
register rows it closes (plan section 8, the rewrite rule):

    SCMLE_WRITE_GOLDENS=1 uv run pytest tests/integration/test_characterization.py
"""

import json
import math
import os
import pathlib

import numpy
import pandas
import pytest
from sklearn import naive_bayes
import support

from scmle.contracts import tasks
from scmle.models import custom
from scmle.models import registry
from scmle.runtime import plugins

GOLDENS = (
    pathlib.Path(__file__).resolve().parents[1]
    / "fixtures"
    / "run_goldens.json"
)
WRITE = os.environ.get("SCMLE_WRITE_GOLDENS") == "1"
# Metrics may move by this much without a change in behaviour: seeds fix
# the data and the splits, and only floating-point order differs between
# platforms. Policy: far below any difference a model change would make.
TOLERANCE = 1e-6
# Models an optional extra adds; excluded so the goldens hold whichever
# extras are installed (the CI jobs install different sets).
OPTIONAL = ["lightgbm", "xgboost", "catboost"]
# Keys whose mapping lists the installed packages or the loaded math
# libraries (`threads`: OpenMP, OpenBLAS, MKL ...), which vary by environment.
INSTALLED = frozenset(
    {"environment", "libraries", "packages", "dependencies", "threads"}
)


class TestCharacterization:
    """The characterization tests."""

    @staticmethod
    def table(task, rows=240, seed=7):
        """A seeded synthetic table with a learnable target."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "x0": rng.normal(size=rows),
                "x1": rng.normal(size=rows),
                "x2": rng.choice(["a", "b", "c"], rows),
            }
        )
        signal = (
            frame["x0"] + 0.5 * frame["x1"] + rng.normal(scale=0.5, size=rows)
        )
        if task == "binary":
            frame["y"] = (signal > 0).astype(int)
        elif task == "multiclass":
            frame["y"] = pandas.cut(
                signal, 3, labels=["low", "mid", "high"]
            ).astype(str)
        else:
            frame["y"] = signal
        return frame

    @staticmethod
    def shape(value):
        """The structure of a JSON value: key trees with value type names.

        A mapping listed under a key in `INSTALLED` names the packages of the
        environment the run happened in, so only its presence is recorded.
        """
        if isinstance(value, dict):
            return {
                str(k): "installed"
                if k in INSTALLED
                else TestCharacterization.shape(v)
                for k, v in sorted(value.items())
            }
        if isinstance(value, list):
            return [TestCharacterization.shape(value[0])] if value else []
        return type(value).__name__

    @staticmethod
    def headline(run_dir):
        """The metrics the goldens hold: selection and test scores."""
        evaluation = json.loads((run_dir / "evaluation.json").read_text())
        found = {"selected_cv_score": evaluation["selected"]["score"]}
        for name, score in sorted(evaluation.get("metrics", {}).items()):
            if isinstance(score, int | float):
                found[f"test.{name}"] = score
        return found

    @staticmethod
    def capture(run_dir):
        """Everything a golden records about one run directory."""
        files = sorted(
            p.relative_to(run_dir).as_posix()
            for p in run_dir.rglob("*")
            if p.is_file()
        )
        structure = {}
        for name in files:
            if name.endswith(".json"):
                try:
                    structure[name] = TestCharacterization.shape(
                        json.loads((run_dir / name).read_text())
                    )
                except json.JSONDecodeError:
                    structure[name] = "unreadable"
        return {
            "files": files,
            "structure": structure,
            "metrics": TestCharacterization.headline(run_dir),
        }

    @staticmethod
    def produce(task, folder):
        """Runs one task's characterization table on the built-in catalog."""
        options = {"task": "regression"} if task == "regression" else {}
        models = tasks.Candidates(
            families=support.FAST_MODELS.families,
            models=OPTIONAL,
        )
        project = support.make_project(
            TestCharacterization.table(task),
            "y",
            directory=folder,
            models=models,
            **options,
        )
        # The goldens record the built-in catalog. Estimators registered in this
        # process (`custom.Registration.register`, or a plugin enrolled by an earlier test's
        # `load_plugins`) join every later stock catalog and would add trials.
        project.orchestrator.registry = registry.Catalog.stock(user=False)
        result = project.run()
        return TestCharacterization.capture(pathlib.Path(result.directory))

    @staticmethod
    def compare(found, expected):
        """Asserts a capture equals a golden, metrics within `TOLERANCE`."""
        assert found["files"] == expected["files"]
        assert found["structure"] == expected["structure"]
        assert set(found["metrics"]) == set(expected["metrics"])
        for name, value in expected["metrics"].items():
            actual = found["metrics"][name]
            if value is None or actual is None:
                assert actual == value, name
            else:
                assert math.isclose(
                    actual, value, rel_tol=TOLERANCE, abs_tol=TOLERANCE
                ), name

    @pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
    def test_a_run_produces_what_its_golden_records(self, task, tmp_path):
        found = self.produce(task, tmp_path)
        goldens = json.loads(GOLDENS.read_text()) if GOLDENS.exists() else {}
        if WRITE:
            goldens[task] = found
            GOLDENS.write_text(
                json.dumps(goldens, indent=1, sort_keys=True) + "\n"
            )
            return
        self.compare(found, goldens[task])

    def test_an_estimator_enrolled_in_the_process_leaves_the_golden_alone(
        self, tmp_path, monkeypatch
    ):
        # tests/docs/test_doc_readme.py enrols `plugin_nb` through
        # `load_plugins`; in the same process it added a trial to the binary and
        # multiclass runs (trial_010.json) until the run pinned its catalog.
        shared = plugins.Registry()
        adapter = custom.Registration(
            name="plugin_nb", classifier=naive_bayes.GaussianNB, cost=1
        ).adapter()
        shared.enrol(plugins.Kind.ESTIMATORS, adapter.name, adapter)
        monkeypatch.setattr(plugins, "REGISTRY", shared)
        assert "plugin_nb" in registry.Catalog.stock().adapters

        found = self.produce("binary", tmp_path)

        self.compare(found, json.loads(GOLDENS.read_text())["binary"])
