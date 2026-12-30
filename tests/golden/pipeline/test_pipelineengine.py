"""Golden tests: the pipeline engine on fake stages and the stock order."""

import contextlib
import json

from scmle.contracts import errors
from scmle.contracts import events
from scmle.pipeline import engine
from scmle.pipeline import services
from scmle.pipeline.stages import defaults
from scmle.runtime import state


class Regulator:
    """A thread cap that caps nothing."""

    def cap(self):
        return contextlib.nullcontext()


class Holder:
    """Stands in for the run's board: a cancel flag and a thread cap."""

    def __init__(self, cancelled=False):
        self.cancelled = cancelled
        self.ran = []
        self.regulator = Regulator()

    def check(self):
        if self.cancelled:
            raise errors.CancelledError("cancelled")


class Fake:
    """Builds fake stage classes that note when they run."""

    @staticmethod
    def stage(name, progress, needs=(), effect=None):
        def execute(self, context):
            context.ran.append(name)
            if effect is not None:
                effect(context)

        return type(
            name,
            (),
            {
                "state": progress,
                "requires": needs,
                "makes": None,
                "describe": lambda self, context: f"enter {name}",
                "execute": execute,
            },
        )

    @staticmethod
    def chain(effect=None):
        first = Fake.stage("First", state.Progress.VALIDATING)
        second = Fake.stage("Second", state.Progress.VALIDATING, (first,))
        third = Fake.stage("Third", state.Progress.PROFILING, (first,), effect)
        return first(), second(), third()


class Events:
    """Reads event logs."""

    @staticmethod
    def kinds(path):
        """The event kinds of an event log."""
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line)["kind"] for line in handle]


class TestEngine:
    """Stage order, state moves, reviews, `until` and failures."""

    def test_advance(self, golden, tmp_path):
        holder = Holder()
        log = events.Log(tmp_path / "events.jsonl")
        tracker = state.Tracker("r1", log)
        reviewed = []
        pipeline = engine.Pipeline(tuple(reversed(Fake.chain())))
        pipeline.advance(
            holder, tracker, lambda gate, context: reviewed.append(gate)
        )
        partial = Holder()
        first, second, third = Fake.chain()
        engine.Pipeline((first, second, third)).advance(
            partial, until=type(third)
        )
        golden.check(
            {
                "order": [type(stage).__name__ for stage in pipeline.stages],
                "ran": holder.ran,
                "events": Events.kinds(tmp_path / "events.jsonl"),
                "reviewed": reviewed,
                "timed": sorted(pipeline.timings),
                "until": partial.ran,
                "select": [
                    type(stage).__name__
                    for stage in engine.Pipeline((first, second, third)).select(
                        type(second)
                    )
                ],
            }
        )

    def test_refusals(self, golden, tmp_path):
        first, second, third = Fake.chain()
        left = Fake.stage("Left", state.Progress.VALIDATING)
        right = Fake.stage("Right", state.Progress.VALIDATING, (left,))
        left.requires = (right,)

        def fail(context):
            raise errors.BlockedError("blocked by a gate")

        failing = engine.Pipeline(Fake.chain(fail))
        log = events.Log(tmp_path / "events.jsonl")
        golden.check(
            {
                "missing": golden.attempt(engine.Pipeline, (second, third)),
                "duplicate": golden.attempt(engine.Pipeline, (first, first)),
                "cycle": golden.attempt(engine.Pipeline, (left(), right())),
                "cancelled": golden.attempt(
                    engine.Pipeline((first, second, third)).advance,
                    Holder(cancelled=True),
                ),
                "blocked": golden.attempt(
                    failing.run,
                    Holder(),
                    state.Tracker("r2", log),
                    lambda gate, context: None,
                    lambda: {"run_dir": "d"},
                ),
                "events": Events.kinds(tmp_path / "events.jsonl"),
            }
        )

    def test_stock(self, golden):
        pipeline = engine.Pipeline(defaults.Confined.sequence())
        golden.check(
            {
                "order": [type(stage).__name__ for stage in pipeline.stages],
                "until": {
                    type(target).__name__: [
                        type(stage).__name__
                        for stage in pipeline.select(type(target))
                    ]
                    for target in pipeline.stages
                },
            }
        )

    def test_services(self, golden):
        clock = services.Clock()
        random = services.Random()
        golden.check(
            {
                "clock": [
                    isinstance(clock.monotonic(), float),
                    clock.now().tzinfo is not None,
                ],
                "random": [
                    random.generator(7, "trial").random(3),
                    random.generator(7, "trial", 2).random(3),
                ],
            }
        )
