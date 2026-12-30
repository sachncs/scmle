"""Golden tests: the profiler and its column inspection.

`scmle/pipeline/profiler.py` and `scmle/pipeline/inspection.py`.
"""

import pathlib

import numpy
import pandas

from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.data.validation import columns
from scmle.pipeline import inspection
from scmle.pipeline import pricing
from scmle.pipeline import profiler

DATA = pathlib.Path(__file__).parent / "data"
SHAPES = ((100, 3, 2), (5_000, 40, 0), (200_000, 300, 12))
BUDGETS = (10.0, 60.0, 3600.0)


class Deferral:
    """Builds the tables of the profiler tests."""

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

    def test_costs(self, golden):
        out = {}
        for rows, width, classes in SHAPES:
            for budget in BUDGETS:
                key = f"{rows}x{width}x{classes}@{budget}"
                out[key] = {
                    "rest": pricing.Price(rows=rows, columns=width).rest(),
                    "sift": pricing.Price(
                        rows=rows, columns=width, classes=classes, budget=budget
                    ).sift(),
                    "declines": pricing.Price(
                        columns=width, budget=budget
                    ).declines(),
                    "dismiss": pricing.Price(
                        columns=width, classes=classes
                    ).dismiss(),
                    "spare": pricing.Price(
                        rows=rows, columns=width, classes=classes, budget=budget
                    ).spare(),
                    "gauge": pricing.Price(
                        rows=rows, columns=width, classes=classes, budget=budget
                    ).gauge(),
                    "noise": pricing.Price(
                        rows=rows, columns=width, classes=classes, budget=budget
                    ).noise(),
                    "estimate": pricing.Price.estimate(
                        rows, width, classes, budget
                    ),
                    "point": pricing.Price.point(rows, width, classes, budget),
                }
        out["cap"] = [profiler.Profiler.cap(1), profiler.Profiler.cap(4)]
        golden.check(out)


class TestProfiler:
    """Target summaries, rare levels and the profile of a table."""

    def test_summaries(self, golden):
        frame = Deferral.table()
        golden.check(
            {
                "summarize": {
                    "binary": profiler.Assay.summarize(
                        frame["y"], tasks.Task.BINARY
                    ),
                    "multiclass": profiler.Assay.summarize(
                        frame["b"], tasks.Task.MULTICLASS
                    ),
                    "regression": profiler.Assay.summarize(
                        frame["d"], tasks.Task.REGRESSION
                    ),
                },
                "withhold": [
                    profiler.Assay.withhold({"a": 100, "b": 2, "c": 40}),
                    profiler.Assay.withhold({}),
                ],
                "allot": [
                    pricing.Price.allot(
                        tasks.Config(data=tasks.Dataset(uri="m", target="y")),
                        frame,
                        tasks.Task.BINARY,
                        total,
                    )
                    for total in (None, 240, 10_000)
                ],
            }
        )

    def test_profile(self, golden):
        frame = Deferral.table()
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        portrait = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY, 0.25
        )
        golden.check(portrait)


class TestInspection:
    """Why a column cannot be a feature."""

    def test_disqualify(self, golden):
        frame = Deferral.table()
        out = {}
        for kind in columns.Family.kinds:
            for name in ("a", "b", "c", "d"):
                series = frame[name]
                stats = {
                    "missing_rate": float(series.isna().mean()),
                    "n_unique": int(series.nunique()),
                }
                out[f"{kind.name}/{name}"] = inspection.Inspection.disqualify(
                    kind, series, stats
                )
        out["missing"] = inspection.Inspection.disqualify(
            columns.Family.kinds[0],
            frame["a"],
            {"missing_rate": 0.99, "n_unique": 5},
        )
        golden.check(out)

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
