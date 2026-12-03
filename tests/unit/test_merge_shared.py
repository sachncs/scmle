"""Shared-file merges: split notes, boosting holdout, CLI table, naming."""

import importlib.util
import pathlib
import sys
import types

import numpy
import pandas
import pytest

from scmle import cli
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from scmle.models.boosting import early_stopping
from scmle.pipeline.kinds import rows


def test_a_cohort_split_discloses_the_support_notes(monkeypatch):
    note = "class rare has 1 test row: unscored"
    monkeypatch.setattr(
        splitters.Splitter, "support", lambda self, frame, part: [note]
    )
    generator = numpy.random.default_rng(0)
    frame = pandas.DataFrame(
        {"x": generator.normal(size=200), "y": [0, 1] * 100}
    )
    labels = numpy.arange(200) // 2
    spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
    split = rows.Cohorts(spec, tasks.Task.BINARY, None).group(
        spec, frame, labels
    )
    assert note in split.manifest.notes


def test_a_class_of_one_row_is_kept_for_the_booster():
    # Seed 8 holds out row 0 in an unstratified 15 percent split of 200
    # rows, so the class of that single row is lost unless kept in training.
    lightgbm = pytest.importorskip("lightgbm")
    generator = numpy.random.default_rng(1)
    features = generator.normal(size=(200, 3))
    target = numpy.array([2] + [0, 1] * 99 + [0])
    model = early_stopping.Holdout(
        lightgbm.LGBMClassifier(n_estimators=20, verbose=-1, n_jobs=1),
        random_state=8,
    ).fit(features, target)
    assert model.predict_proba(features).shape == (200, 3)


def test_the_backtest_command_is_registered():
    assert "backtest" in {command.name for command in cli.COMMANDS}


SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"


def load(name):
    """Imports a script as a module, since `scripts/` is not a package."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_all_caps_name_is_one_word_unless_joined_by_underscores():
    module = load("structure")
    assert not module.compound("KEYS")
    assert not module.compound("_FAIL")
    assert module.compound("NOT_FALSIFIED")
    assert module.compound("DROP_COLUMN")


def test_a_file_deleted_mid_run_is_not_a_rename_candidate(tmp_path):
    (tmp_path / "kept.py").write_text("old = 1\n", encoding="utf-8")
    index = types.SimpleNamespace(root=tmp_path, files=["kept.py", "gone.py"])
    word = types.SimpleNamespace(word="old")
    assert load("rename").candidates(index, [word]) == {"kept.py": "old = 1\n"}
