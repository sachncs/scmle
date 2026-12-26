"""Golden tests: products, the run archive, the journal, the stage roster,
the diagnostics suite and the dataset fingerprint."""

import json

import numpy
import pandas

from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.evaluation import resources
from scmle.pipeline import archive
from scmle.pipeline import fingerprint
from scmle.pipeline import journal
from scmle.pipeline import products
from scmle.pipeline import strategy_search
from scmle.pipeline import suite
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import pacing
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import scoring
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training
from scmle.runtime import state

TASKS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)


class Tables:
    """Seeded tables of the fingerprint tests."""

    @staticmethod
    def frame(rows=200, seed=3):
        """A seeded table with a trend, a near-copy, missing values and text."""
        rng = numpy.random.default_rng(seed)
        base = rng.normal(size=rows)
        data = pandas.DataFrame(
            {
                "a": base,
                "b": base * 3 + rng.normal(scale=0.01, size=rows),
                "c": rng.normal(size=rows) + numpy.linspace(0, 4, rows),
                "d": rng.lognormal(sigma=2.0, size=rows) * 1e4,
                "e": rng.choice(["red", "green", "blue"], rows),
                "f": [
                    f"free text entry number {i} with words"
                    for i in range(rows)
                ],
            }
        )
        data.loc[::7, "a"] = numpy.nan
        data.loc[::7, "c"] = numpy.nan
        data.loc[::11, "e"] = None
        data["y"] = (base + rng.normal(scale=0.5, size=rows) > 0).astype(int)
        return data


class TestProducts:
    """The product record helpers."""

    def test_helpers(self, golden):
        nested = {
            "score": 0.5,
            "fit_seconds": 1.2,
            "elapsed": 3.0,
            "inner": [{"latency": 2, "keep": "x", "time": "t"}],
            "skipped": [
                {"work": "tuning", "reason": "needs about 0.2 s but 0.0 s"}
            ],
            "trial": {"status": "skipped", "error": "budget 12.5 s left"},
        }
        golden.check(
            {
                "untimed": products.untimed(nested),
                "describe": products.describe(
                    {"a": (1, 2), "b": experiments.Termination.OK, 3: None}
                ),
                "undescribable": golden.attempt(products.describe, object()),
                "canonize": [
                    products.canonize(nested),
                    products.canonize({"score": 0.5}),
                ],
                "mask": [
                    products.mask("needs about 0.2 s but 0.0 s remain"),
                    products.mask("12 rows timed in 3.75 s"),
                    products.mask("no figures"),
                ],
                "settle": products.settle(nested),
                "require": [
                    golden.attempt(products.require, 0, "zero"),
                    golden.attempt(products.require, None, "plan"),
                ],
                "digest": products.digest(b"scmle"),
            },
            plain=True,
        )


class TestArchive:
    """The stage records, checkpoints and completion marker of a run."""

    def test_records(self, golden, tmp_path):
        spec = tasks.Config(data=tasks.Dataset(uri="m.csv", target="y"))
        (tmp_path / "config.json").write_text(spec.canonize(), "utf-8")
        directory = archive.Directory(tmp_path, spec.digest())
        written = [
            directory.record(0, "Ingest", state.Progress.VALIDATING, 0.5),
            directory.record(
                1,
                "Profiling",
                state.Progress.PROFILING,
                1.5,
                needs={"Ingest": None},
            ),
        ]
        trials = tmp_path / "trials"
        trials.mkdir()
        trial = experiments.Trial(
            identifier="trial_0001",
            model="dummy",
            status=experiments.Termination.OK,
            metric="roc_auc",
            score=0.5,
        )
        (trials / "trial_0001.json").write_text(
            json.dumps(trial.to_dict()), "utf-8"
        )
        out = {
            "hash": archive.digest({"b": 1, "a": [1, 2]}),
            "saved": archive.saved(tmp_path).digest() == spec.digest(),
            "path": [
                directory.path(3, "Training"),
                directory.path(3, "Training", archive.SUFFIX),
            ],
            "written": written,
            "read": directory.read(),
            "plan": directory.plan(),
            "complete": [directory.complete()],
            "trials": directory.trials(),
            "recoverable": directory.recoverable(),
        }
        directory.finish()
        out["complete"].append(directory.complete())
        out["open"] = golden.attempt(archive.Directory.open, tmp_path, spec)
        golden.place(tmp_path)
        golden.check(out, masked=("digest",))

    def test_tampered(self, golden, tmp_path):
        spec = tasks.Config(data=tasks.Dataset(uri="m.csv", target="y"))
        directory = archive.Directory(tmp_path, spec.digest())
        directory.record(0, "Ingest", state.Progress.VALIDATING, 0.5)
        path = directory.path(0, "Ingest")
        body = json.loads(path.read_text("utf-8"))
        body["seconds"] = 9.0
        path.write_text(json.dumps(body), "utf-8")
        other = archive.Directory(tmp_path, "another")
        golden.place(tmp_path)
        golden.check(
            {
                "edited": golden.attempt(directory.read),
                "config": golden.attempt(other.read),
            }
        )


class TestJournal:
    """The run journal of a preview (no store, no log)."""

    def test_preview(self, golden):
        spec = tasks.Config(data=tasks.Dataset(uri="m.csv", target="y"))
        record = journal.Journal(spec)
        record.write("x.json", {"a": 1})
        record.write_text("x.txt", "text")
        record.forgo("tuning", "needs about 3.5 s but 1.0 s remain")
        allotted = record.allocate(3)
        trial = experiments.Trial(
            identifier=allotted[0],
            model="dummy",
            status=experiments.Termination.OK,
            metric="roc_auc",
            score=0.5,
        )
        record.transcribe(trial)
        record.track(stage="test")
        golden.check(
            {
                "allocate": allotted,
                "more": record.allocate(1),
                "skipped": record.skipped,
                "trials": record.trials,
                "counter": record.counter,
            }
        )


class TestLineup:
    """The stage sequence and the diagnostics lineups."""

    def test_sequence(self, golden):
        golden.check(
            [
                {
                    "class": type(stage),
                    "state": stage.state,
                    "makes": getattr(stage, "makes", None),
                    "needs": list(getattr(stage, "needs", ()) or ()),
                }
                for stage in defaults.sequence()
            ]
        )

    def test_suite(self, golden):
        def names(lineup):
            return [
                [type(item), getattr(item, "name", None)] for item in lineup
            ]

        try:
            raise ValueError("cell value 42") from KeyError("k")
        except ValueError as error:
            failed = suite.record("calibration", error)
        failed["failure"]["frames"] = [
            frame["function"] for frame in failed["failure"]["frames"]
        ]
        golden.check(
            {
                "lineup": names(suite.lineup()),
                "panoply": names(suite.panoply()),
                "record": failed,
            }
        )

    def test_rules(self, golden):
        golden.check(
            {
                "governing": [
                    exploration.governing("rule", "a", None, "d"),
                    golden.attempt(
                        exploration.governing, "rule", "a", "c", "d"
                    ),
                    exploration.governing("rule", "d", "c", "d"),
                    golden.attempt(
                        exploration.governing, "rule", "a", "c", "a"
                    ),
                ],
                "now": isinstance(pacing.now(), float),
            }
        )


class TestFingerprint:
    """The dataset fingerprint and its parts."""

    def test_costs(self, golden):
        golden.check(
            {
                "ways": [fingerprint.ways(k) for k in range(6)],
                "cost": {
                    f"{r}x{c}x{k}": fingerprint.cost(r, c, k)
                    for r in (100, 10_000, 1_000_000)
                    for c in (3, 50)
                    for k in (0, 2, 7)
                },
                "affordable": {
                    f"{c}x{k}@{a}": fingerprint.affordable(c, k, a)
                    for c in (3, 50)
                    for k in (0, 2, 7)
                    for a in (0.1, 2.0, 30.0)
                },
                "contenders": {
                    task.value: [
                        fingerprint.contenders(task)[0],
                        {
                            name: type(model)
                            for name, model in fingerprint.contenders(task)[
                                1
                            ].items()
                        },
                    ]
                    for task in TASKS
                },
            }
        )

    def test_frame(self, golden):
        data = Tables.frame()
        numeric = ("a", "b", "c", "d")
        features = data.drop(columns=["y"])
        golden.check(
            {
                "redundant": fingerprint.redundant(data, numeric),
                "ordering": fingerprint.ordering(data, numeric),
                "summarise": fingerprint.summarise(features),
                "magnitudes": fingerprint.magnitudes(data, numeric),
                "absence": fingerprint.absence(features),
                "aim": {
                    "binary": fingerprint.aim(data["y"], tasks.Task.BINARY),
                    "regression": fingerprint.aim(
                        data["d"], tasks.Task.REGRESSION
                    ),
                },
            }
        )

    def test_imprint(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        spec = board.services.spec
        data = partition.split.features.assign(y=partition.split.target)
        plan = partition.profile.plan
        statistics = dict(partition.profile.statistics)
        golden.check(
            {
                "texts": fingerprint.texts(data, plan),
                "structure": fingerprint.structure(data, spec),
                "tally": fingerprint.tally(data, spec, plan, statistics),
                "characterise": fingerprint.characterise(
                    data, plan, statistics
                ),
                "relate": fingerprint.relate(data, plan, statistics),
                "gauge": fingerprint.gauge(data, spec, partition.task, plan),
                "crossval": fingerprint.crossval(
                    fingerprint.contenders(partition.task)[1],
                    plan,
                    data[list(plan.features)],
                    data["y"],
                    fingerprint.contenders(partition.task)[0],
                ),
                "imprint": fingerprint.imprint(
                    data, spec, partition.task, plan, statistics, 2, 0.25, 1
                ),
            }
        )


class Ticker:
    """A fake monotonic clock that advances by fixed steps."""

    def __init__(self, step: float) -> None:
        self.step = step
        self.value = 100.0

    def __call__(self) -> float:
        self.value += self.step
        return self.value


class TestStages:
    """Stage helpers that need no board."""

    def test_watch(self, golden):
        notes = []
        watch = pacing.Watch(
            "Training",
            120.0,
            lambda work, reason: notes.append([work, reason]),
            Ticker(2.5),
        )
        watch.run("fit", lambda: None)
        with watch.lap("score"):
            pass
        golden.check(
            {
                "laps": watch.laps,
                "admit": [
                    watch.admit("refit", 1.0, "skipped"),
                    watch.admit("refit", 30.0, "skipped"),
                ],
                "close": watch.close(),
                "notes": notes,
                "unbounded": pacing.Watch(
                    "Packaging", None, lambda *ignored: None, Ticker(1.0)
                ).close(),
            },
            plain=True,
        )

    def test_selection(self, golden):
        trials = [
            experiments.Trial(
                identifier=f"t{index}",
                model=model,
                status=experiments.Termination.OK,
                metric="roc_auc",
                score=score,
                params={"depth": index},
            )
            for index, (model, score) in enumerate(
                [("dummy", 0.5), ("tree", 0.8), ("forest", 0.85)]
            )
        ]
        usages = [
            resources.Usage(
                size=size, latency=latency, timed=10, machine="fixture"
            )
            for size, latency in [(0.01, 0.001), (0.2, 0.002), (5.0, 0.01)]
        ]
        rows = [
            selecting.Candidate(trial, None, usage, [])
            for trial, usage in zip(trials, usages, strict=True)
        ]
        golden.check(
            {
                "pin": [
                    scoring.pin(trials[1], None),
                    scoring.pin(trials[1], {"threshold": 0.4}),
                ],
                "frontier": selecting.frontier(rows, rows[1], 1.0),
                "plain": [strategy_search.plain(trial) for trial in trials],
                "odds": strategy_search.odds(trials[2], trials[1], 1),
                "starved": training.starved(trials),
            },
            plain=True,
        )
