"""Golden tests: the profiler and its column inspection (deferred).

`scmle/pipeline/profiler.py` and `scmle/pipeline/inspection.py` are being
edited elsewhere, so their expected files are not recorded yet: each test
is skipped until a recording run (SCMLE_GOLDEN_RECORD=1) writes its file.
"""

import os
import pathlib

import numpy
import pandas
import pytest

from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.data.validation import columns
from scmle.pipeline import inspection
from scmle.pipeline import profiler

DATA = pathlib.Path(__file__).parent / "data"
RECORD = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"
SHAPES = ((100, 3, 2), (5_000, 40, 0), (200_000, 300, 12))
BUDGETS = (10.0, 60.0, 3600.0)


class Deferral:
    """Skips deferred tests and builds their tables."""

    @staticmethod
    def deferred(stem):
        """Skips a deferred test until its expected file is recorded."""
        return pytest.mark.skipif(
            not (DATA / f"{stem}.json").exists() and not RECORD,
            reason="deferred: the module is being edited; record it later",
        )

    @staticmethod
    def table(rows=240, seed=11):
        """A seeded table with a numeric, a categorical and a constant column."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.choice(["x", "y", "z"], rows),
                "c": 1.0,
                "d": rng.lognormal(size=rows),
            }
        )
        frame.loc[::9, "a"] = numpy.nan
        frame["y"] = (frame["a"].fillna(0) + rng.normal(size=rows) > 0).astype(
            int
        )
        return frame


class TestForecast:
    """The profiler's time-cost models."""

    @Deferral.deferred("TestForecast.test_costs")
    def test_costs(self, golden):
        out = {}
        for rows, width, classes in SHAPES:
            for budget in BUDGETS:
                key = f"{rows}x{width}x{classes}@{budget}"
                out[key] = {
                    "rest": profiler.rest(rows, width),
                    "sift": profiler.sift(rows, width, classes, budget),
                    "declines": profiler.declines(width, budget),
                    "dismiss": profiler.dismiss(width, classes),
                    "spare": profiler.spare(rows, width, classes, budget),
                    "gauge": profiler.gauge(rows, width, classes, budget),
                    "noise": profiler.noise(rows, width, classes, budget),
                    "estimate": profiler.estimate(rows, width, classes, budget),
                    "point": profiler.Profiler.point(
                        rows, width, classes, budget
                    ),
                }
        out["cap"] = [profiler.cap(1), profiler.cap(4)]
        golden.check(out)


class TestProfiler:
    """Target summaries, rare levels and the profile of a table."""

    @Deferral.deferred("TestProfiler.test_summaries")
    def test_summaries(self, golden):
        frame = Deferral.table()
        golden.check(
            {
                "summarize": {
                    "binary": profiler.summarize(frame["y"], tasks.Task.BINARY),
                    "multiclass": profiler.summarize(
                        frame["b"], tasks.Task.MULTICLASS
                    ),
                    "regression": profiler.summarize(
                        frame["d"], tasks.Task.REGRESSION
                    ),
                },
                "withhold": [
                    profiler.withhold({"a": 100, "b": 2, "c": 40}),
                    profiler.withhold({}),
                ],
                "allot": [
                    profiler.allot(
                        tasks.Config(data=tasks.Dataset(uri="m", target="y")),
                        frame,
                        tasks.Task.BINARY,
                        total,
                    )
                    for total in (None, 240, 10_000)
                ],
            }
        )

    @Deferral.deferred("TestProfiler.test_profile")
    def test_profile(self, golden):
        frame = Deferral.table()
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.manifested(frame, "y")
        portrait = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY, 0.25
        )
        golden.check(portrait)


class TestInspection:
    """Why a column cannot be a feature."""

    @Deferral.deferred("TestInspection.test_disqualify")
    def test_disqualify(self, golden):
        frame = Deferral.table()
        out = {}
        for kind in columns.KINDS:
            for name in ("a", "b", "c", "d"):
                series = frame[name]
                stats = {
                    "missing_rate": float(series.isna().mean()),
                    "n_unique": int(series.nunique()),
                }
                out[f"{kind.name}/{name}"] = inspection.disqualify(
                    kind, series, stats
                )
        out["missing"] = inspection.disqualify(
            columns.KINDS[0],
            frame["a"],
            {"missing_rate": 0.99, "n_unique": 5},
        )
        golden.check(out)

    @Deferral.deferred("TestInspection.test_checks")
    def test_checks(self, golden):
        frame = Deferral.table()
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        inspector = profiler.Profiler(spec)
        golden.check(
            {
                "exclude": inspector.exclude(frame),
                "count": inspector.count(frame),
                "balance": inspection.Inspection.balance(
                    frame["y"], tasks.Task.BINARY
                ),
            }
        )
