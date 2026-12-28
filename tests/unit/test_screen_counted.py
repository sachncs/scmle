"""The screen counts duplicates on every row the split saw; rare classes stay.

The duplication test reads every row the split saw (`vetting.Vetting.vet`'s
`counted`), so a planted copy and its source on opposite sides of the split
are the pair they are (plan/claims/c2.md, cause 1). The screen's subsample
tops each rare class up to `SCARCE` rows (cause 3).
"""

import dataclasses
import math

import numpy
import pandas
import pytest
from sklearn import model_selection

from benchmarks.evidence import leakage
from benchmarks.evidence.refusal import cache
import scmle.assurance.admissibility.leakage
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
import scmle.data.validation.target
from scmle.pipeline import profiler


class TestSubsample:
    """The random draw keeps every rare class up to `SCARCE` rows."""

    def test_the_floor_is_its_stated_derivation(self):
        folds, alpha = (
            scmle.assurance.admissibility.leakage.CERTIFIED.folds,
            settings.SCARCE_ALPHA,
        )
        assert settings.SCARCE == 14
        assert (1 - 1 / folds) ** settings.SCARCE <= alpha
        assert (1 - 1 / folds) ** (settings.SCARCE - 1) > alpha
        derived = math.ceil(math.log(alpha) / math.log(1 - 1 / folds))
        assert derived == settings.SCARCE

    def test_a_rare_class_is_topped_up_and_the_draw_is_kept(self):
        n = 5000
        labels = numpy.zeros(n, dtype=int)
        labels[:30] = 1
        labels[30:35] = 2
        uniform = planning.Subsample.draw(n, None, None, 1).rows
        drawn = planning.Subsample.draw(n, None, None, 1, labels)
        rows, block = drawn.rows, drawn.block
        assert block is None
        assert set(uniform.tolist()) <= set(rows.tolist())
        assert rows.tolist() == sorted(set(rows.tolist()))
        kept = numpy.bincount(labels[rows], minlength=3)
        assert kept[1] >= settings.SCARCE
        assert kept[2] == 5
        assert len(rows) <= settings.MAX_ROWS + 2 * settings.SCARCE

    def test_the_draw_is_repeatable(self):
        labels = numpy.arange(5000) % 400
        first = planning.Subsample.draw(5000, None, None, 3, labels).rows
        again = planning.Subsample.draw(5000, None, None, 3, labels).rows
        assert first.tolist() == again.tolist()

    def test_no_labels_draws_as_before(self):
        rows = planning.Subsample.draw(5000, None, None, 1, None).rows
        assert len(rows) == settings.MAX_ROWS

    def test_a_class_the_draw_thins_is_screened_not_abstained(self):
        # Seed 0 draws one of rows 18-20, so a class of those three rows
        # would be left under `HELD`, and the screen would abstain.
        n = 3200
        labels = numpy.zeros(n, dtype=int)
        labels[18:21] = 1
        uniform = planning.Subsample.draw(n, None, None, 0).rows
        assert numpy.count_nonzero(labels[uniform]) < settings.HELD
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=n), "b": rng.normal(size=n), "y": labels}
        )
        cfg = dataclasses.replace(
            scmle.assurance.admissibility.leakage.CERTIFIED, seed=0
        )
        found = scanner.Scanner(
            target="y", task="classification", cfg=cfg
        ).screen(frame, ["a", "b"])
        assert "too few rows of a class" not in found.rationale
        assert found.findings


class TestCounted:
    """The duplication test counts the rows it is given, not the sample."""

    def test_counted_rows_must_hold_the_screened_columns(self):
        frame = pandas.DataFrame(
            {"a": numpy.arange(40.0), "y": numpy.arange(40) % 2}
        )
        with pytest.raises(errors.InputError, match="counted rows lack"):
            scanner.Scanner(
                target="y",
                task="classification",
                cfg=scmle.assurance.admissibility.leakage.CERTIFIED,
            ).screen(frame, ["a"], counted=frame[["y"]])

    def test_the_profiler_passes_every_row_to_the_screen(self, monkeypatch):
        rng = numpy.random.default_rng(0)
        whole = pandas.DataFrame(
            {"a": rng.normal(size=300), "y": rng.integers(0, 2, 300)}
        )
        development = whole.iloc[:240]
        seen = {}
        vet = vetting.Vetting.vet

        def record(*args, **kwargs):
            seen["counted"] = kwargs.get("counted")
            return vet(*args, **kwargs)

        monkeypatch.setattr(vetting.Vetting, "vet", record)
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        resolver = scmle.data.validation.target.Resolver.choose(spec)
        task = resolver.resolve(development["y"])
        manifest = tabular.Snapshot(frame=development).manifest("y")
        profiler.Profiler(spec).profile(
            development, manifest, task, 0.0, len(whole), whole
        )
        assert seen["counted"] is whole


class TestPlantedDuplicates:
    """The three C2 duplicate leaks it missed block on every row."""

    @pytest.mark.parametrize(
        "source", ["openml_1464", "openml_1067", "openml_195"]
    )
    def test_a_planted_copy_straddling_the_split_blocks(self, source):
        case = leakage.catalog()[f"leak/{source}/duplicates"]
        if not cache.cached(case.table.source):
            pytest.skip(f"OpenML {case.table.source} is not cached")
        frame = leakage.build(case)
        target = case.table.target
        classes = case.table.task == "classification"
        development = model_selection.train_test_split(
            frame,
            test_size=0.2,
            random_state=0,
            stratify=frame[target] if classes else None,
        )[0]
        features = [c for c in frame.columns if c != target]
        report = vetting.Vetting.certified(target, case.table.task, 0).vet(
            development, features, counted=frame
        )
        assert settings.ROWS in [f.feature for f in report.blocking]
