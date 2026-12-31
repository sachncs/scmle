"""Command line: event-log features at prediction cutoffs.

    python -m scmle.data.events features EVENTS... --queries FILE
        --window SPEC [--window SPEC ...] [--lateness 1h|auto]
        [--policy drop|accept|reject] [--output FILE]
    python -m scmle.data.events follow EVENTS.jsonl --queries FILE
        --window SPEC ... [--lateness 1h|auto] [--poll 1] [--idle 30]
    python -m scmle.data.events lateness EVENTS... [--coverage 0.99]
        [--confidence 0.95]

`features` reads whole event files (`-` is JSON lines on standard input,
such as another program's output piped in) and writes one row per query (CSV on
standard output, or CSV, Parquet or JSON lines by the `--output` suffix).
`follow` reads a JSON-lines file as another process appends to it and
prints each query as one JSON line the moment its cutoff passes the
watermark; when no event has arrived for `--idle` seconds it prints the
queries still open, marked `"final": false`, and stops. Under
`--policy accept` no answer is ever final, since an event of any age may
still revise it, so `follow` answers every query only once the log goes
idle, each marked `"final": false`. `lateness`
estimates a lateness bound from the files' delays. `--lateness auto` uses
that estimate, made from the events read before the first query is
answered. Each command writes a JSON summary to standard error and exits
2 on an input or data error.
"""

import abc
import argparse
from collections.abc import Iterable
from collections.abc import Sequence
import json
import logging
import math
import pathlib
import sys
import time
from typing import ClassVar

import pandas

from scmle.contracts import errors
from scmle.data.events import event
from scmle.data.events import lateness
from scmle.data.events import sources
from scmle.data.events import store
from scmle.data.events import windows
from scmle.data.readers import tabular
from scmle.data.readers.incremental.timeline import Lateness

logger = logging.getLogger(__name__)

# Exit codes, kept equal to `scmle.cli.command.EXIT_OK` and `EXIT_BLOCKED`
# (the source of truth). The layer contract forbids `scmle.data` importing
# `scmle.cli`, so the values are restated here and a test pins them equal.
EXIT_OK = 0
EXIT_INPUT = 2
# The writer key of standard output, which no file suffix can equal.
STDOUT = "-"


class Writer(abc.ABC):
    """Where `features` writes its answers, chosen by the output's suffix.

    Defining a subclass with its own `suffixes` makes it available to
    `--output`, with no table to edit.

    Attributes:
        suffixes: The output suffixes the writer serves; `STDOUT` is
            standard output.
        registry: Every writer by suffix, filled as each one is defined.
        path: The output file, or None for standard output.
    """

    suffixes: ClassVar[frozenset[str]]
    registry: ClassVar[dict[str, type["Writer"]]] = {}

    def __init_subclass__(cls, **keywords: object) -> None:
        """Registers a writer under each of its suffixes.

        Args:
            **keywords: Passed to the parent class.
        """
        super().__init_subclass__(**keywords)
        for suffix in cls.suffixes:
            Writer.registry[suffix] = cls

    def __init__(self, path: pathlib.Path | None) -> None:
        """Builds the writer.

        Args:
            path: The output file, or None for standard output.
        """
        self.path = path

    @classmethod
    def at(cls, path: pathlib.Path | None) -> "Writer":
        """The writer an output path names.

        Args:
            path: CSV, Parquet or JSON-lines file; None is CSV on standard
                output.

        Returns:
            The writer for the path.

        Raises:
            InputError: If the suffix is none of those.
        """
        key = STDOUT if path is None else path.suffix
        if key not in cls.registry:
            logger.debug("output refused: unknown suffix %r", key)
            raise errors.InputError(
                f"--output must end in .csv, .parquet or .jsonl: {path}"
            )
        return cls.registry[key](path)

    @abc.abstractmethod
    def write(self, frame: pandas.DataFrame) -> None:
        """Writes the answered queries.

        Args:
            frame: The answers.
        """


class Stdout(Writer):
    """CSV on standard output."""

    suffixes = frozenset({STDOUT})

    def write(self, frame: pandas.DataFrame) -> None:
        """Writes the answers as CSV to standard output.

        Args:
            frame: The answers.
        """
        frame.to_csv(sys.stdout, index=False)


class Csv(Writer):
    """A CSV file."""

    suffixes = frozenset({".csv"})

    def write(self, frame: pandas.DataFrame) -> None:
        """Writes the answers as CSV.

        Args:
            frame: The answers.
        """
        frame.to_csv(self.path, index=False)


class Parquet(Writer):
    """A Parquet file."""

    suffixes = frozenset({".parquet"})

    def write(self, frame: pandas.DataFrame) -> None:
        """Writes the answers as Parquet.

        Args:
            frame: The answers.
        """
        frame.to_parquet(self.path, index=False)


class Jsonl(Writer):
    """A JSON-lines file."""

    suffixes = frozenset({".jsonl", ".ndjson"})

    def write(self, frame: pandas.DataFrame) -> None:
        """Writes the answers as one JSON object per line.

        Args:
            frame: The answers.
        """
        frame.to_json(
            self.path, orient="records", lines=True, date_format="iso"
        )


class Command(abc.ABC):
    """One action of the event command line.

    Defining a subclass with its own `name` adds an action to the parser,
    with no table to edit.

    Attributes:
        name: The action's name on the command line.
        text: The action's one-line help.
        arity: How many event paths the action takes (an `nargs` value).
        registry: Every action by name, filled as each one is defined.
        options: The parsed command line.
        columns: Where each record keeps each part of an event.
    """

    name: ClassVar[str]
    text: ClassVar[str]
    arity: ClassVar[int | str] = "+"
    registry: ClassVar[dict[str, type["Command"]]] = {}

    def __init_subclass__(cls, **keywords: object) -> None:
        """Registers an action that defines its own name.

        Args:
            **keywords: Passed to the parent class.
        """
        super().__init_subclass__(**keywords)
        if "name" in vars(cls):
            Command.registry[cls.name] = cls

    def __init__(self, options: argparse.Namespace) -> None:
        """Builds the action.

        Args:
            options: The parsed command line.
        """
        self.options = options
        self.columns = event.Columns(
            entity=options.entity,
            time=options.time,
            kind=options.type,
            payload=options.payload,
        )

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        """The command line's parser.

        Returns:
            A parser with one sub-command per registered action.
        """
        found = argparse.ArgumentParser(prog="python -m scmle.data.events")
        actions = found.add_subparsers(dest="action", required=True)
        for name, kind in cls.registry.items():
            kind.arguments(
                actions.add_parser(name, help=kind.text, description=kind.text)
            )
        return found

    @classmethod
    def arguments(cls, action: argparse.ArgumentParser) -> None:
        """Adds the action's arguments to its sub-parser.

        Args:
            action: The action's sub-parser.
        """
        action.add_argument("events", nargs=cls.arity, type=pathlib.Path)
        for flag, default in (
            ("--entity", "entity"),
            ("--time", "time"),
            ("--type", "type"),
            ("--payload", "payload"),
        ):
            action.add_argument(
                flag, default=default, help=f"event field (default {default})"
            )
        action.add_argument(
            "--lenient",
            action="store_true",
            help="skip malformed records instead of stopping",
        )

    @abc.abstractmethod
    def run(self) -> int:
        """Runs the action.

        Returns:
            The exit code.
        """

    def inputs(self) -> list[sources.Source]:
        """The sources the event paths name.

        Returns:
            One source per path, in order.
        """
        return [
            sources.Source.supply(
                path, self.columns, strict=not self.options.lenient
            )
            for path in self.options.events
        ]

    @staticmethod
    def emit(text: str, *, error: bool = False) -> None:
        """Writes one line and flushes it, so a reader of a pipe sees it now.

        Args:
            text: The line, without its newline.
            error: Whether it goes to standard error instead of standard
                output.
        """
        stream = sys.stderr if error else sys.stdout
        stream.write(text + "\n")
        stream.flush()

    def report(self, found: store.Store, skipped: int) -> None:
        """Writes a store's summary to standard error.

        Args:
            found: The store.
            skipped: Malformed records skipped.
        """
        self.emit(json.dumps(found.summary(skipped)), error=True)

    @classmethod
    def main(cls, arguments: Iterable[str] | None = None) -> int:
        """Runs the command line.

        Args:
            arguments: The arguments; None reads `sys.argv`.

        Returns:
            The exit code.
        """
        options = cls.parser().parse_args(
            None if arguments is None else list(arguments)
        )
        logger.info("events %s started", options.action)
        try:
            return cls.registry[options.action](options).run()
        except errors.DataError as error:
            # handled: printed as a JSON error record with the input exit code
            logger.debug(
                "events %s refused: %s", options.action, type(error).__name__
            )
            cls.emit(json.dumps({"error": str(error)}), error=True)
            return EXIT_INPUT


class Windowed(Command):
    """An action that answers queries with windowed features."""

    @classmethod
    def arguments(cls, action: argparse.ArgumentParser) -> None:
        """Adds the query, window and lateness arguments.

        Args:
            action: The action's sub-parser.
        """
        super().arguments(action)
        action.add_argument("--queries", type=pathlib.Path, required=True)
        action.add_argument(
            "--cutoff", default="cutoff", help="query column of the cutoff"
        )
        action.add_argument(
            "--window",
            action="append",
            required=True,
            help="KIND[.FIELD]:STATISTIC:SPAN, as in purchase.amount:total:7d",
        )
        action.add_argument("--lateness", default="0s")
        action.add_argument(
            "--policy", choices=[p.value for p in Lateness], default="drop"
        )

    def bounded(self, backlog: Sequence[event.Event]) -> store.Store:
        """Builds the store the options describe and fills it with a backlog.

        Args:
            backlog: The events read before any query is answered.

        Returns:
            The store holding the backlog.
        """
        spans = [windows.Window.parse(text) for text in self.options.window]
        if self.options.lateness == "auto":
            bound = lateness.Bound().estimate([item.time for item in backlog])
        else:
            bound = event.Event.duration(self.options.lateness)
        found = store.Store(spans, bound, Lateness(self.options.policy))
        found.extend(backlog)
        logger.info("store filled with a backlog of %d events", len(backlog))
        return found


class Features(Windowed):
    """`features`: windowed features and snapshots at query cutoffs."""

    name = "features"
    text = "windowed features and snapshots at query cutoffs"

    @classmethod
    def arguments(cls, action: argparse.ArgumentParser) -> None:
        """Adds the output argument.

        Args:
            action: The action's sub-parser.
        """
        super().arguments(action)
        action.add_argument("--output", type=pathlib.Path)

    def run(self) -> int:
        """Answers every query from whole event files.

        Returns:
            The exit code.
        """
        files = self.inputs()
        backlog = [item for source in files for item in source.events()]
        found = self.bounded(backlog)
        queries = tabular.Loader().load(self.options.queries)
        answers = found.frame(queries, self.options.entity, self.options.cutoff)
        Writer.at(self.options.output).write(answers)
        self.report(found, sum(len(source.skipped) for source in files))
        return EXIT_OK


class Follow(Windowed):
    """`follow`: answers queries as a growing JSON-lines log passes them."""

    name = "follow"
    text = "answer queries as a growing JSON-lines log passes them"
    arity = 1

    @classmethod
    def arguments(cls, action: argparse.ArgumentParser) -> None:
        """Adds the polling arguments.

        Args:
            action: The action's sub-parser.
        """
        super().arguments(action)
        action.add_argument("--poll", type=float, default=1.0)
        action.add_argument("--idle", type=float, default=30.0)

    @staticmethod
    def plain(value: object) -> object:
        """Makes a feature value JSON-ready: NaN becomes null.

        Args:
            value: A feature or state value.

        Returns:
            The value, with NaN as None and numpy scalars as Python ones.
        """
        item = getattr(value, "item", None)
        if item is not None:
            value = item()
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    @classmethod
    def answer(cls, found: store.Store, entity: str, cutoff: object) -> str:
        """One query's answer as a JSON line.

        Args:
            found: The store.
            entity: The entity.
            cutoff: The cutoff as the queries file holds it.

        Returns:
            The JSON object text.
        """
        snapshot = found.snapshot(entity, event.Event.instant(cutoff))
        return json.dumps(
            {
                "entity": entity,
                "cutoff": pandas.Timestamp(
                    snapshot.cutoff, tz="UTC"
                ).isoformat(),
                **{k: cls.plain(v) for k, v in snapshot.features.items()},
                **{k: cls.plain(v) for k, v in snapshot.state.items()},
                "final": snapshot.final,
            }
        )

    def run(self) -> int:
        """Answers each query once the growing log makes it final.

        Returns:
            The exit code.

        Raises:
            EventError: If the queries lack the entity or cutoff column.
        """
        options = self.options
        source = sources.Tail(
            options.events[0], self.columns, strict=not options.lenient
        )
        found = self.bounded(list(source.events()))
        queries = tabular.Loader().load(options.queries)
        for column in (options.entity, options.cutoff):
            if column not in queries.columns:
                raise event.EventError(f"the queries need a {column!r} column")
        pending = sorted(
            (
                (event.Event.instant(when), event.Event.identity(who), when)
                for who, when in zip(
                    queries[options.entity].tolist(),
                    queries[options.cutoff].tolist(),
                    strict=True,
                )
            ),
            key=lambda query: query[0],
        )
        quiet = time.monotonic()
        while pending:
            while pending and found.final(pending[0][0]):
                self.emit(self.answer(found, pending[0][1], pending[0][2]))
                pending.pop(0)
            if not pending or time.monotonic() - quiet > options.idle:
                break
            time.sleep(options.poll)
            if sum(found.extend(source.events()).values()):
                quiet = time.monotonic()
        logger.info("follow stopped with %d queries still open", len(pending))
        for query in pending:
            self.emit(self.answer(found, query[1], query[2]))
        self.report(found, len(source.skipped))
        return EXIT_OK


class Estimate(Command):
    """`lateness`: estimates a lateness bound from observed delays."""

    name = "lateness"
    text = "estimate a lateness bound from observed delays"

    @classmethod
    def arguments(cls, action: argparse.ArgumentParser) -> None:
        """Adds the coverage and confidence arguments.

        Args:
            action: The action's sub-parser.
        """
        super().arguments(action)
        action.add_argument("--coverage", type=float, default=lateness.COVERAGE)
        action.add_argument(
            "--confidence", type=float, default=lateness.CONFIDENCE
        )

    def run(self) -> int:
        """Estimates the bound from every event path.

        Returns:
            The exit code.
        """
        options = self.options
        times: list[int] = []
        skipped = 0
        for source in self.inputs():
            times.extend(item.time for item in source.events())
            skipped += len(source.skipped)
        bound = lateness.Bound(
            coverage=options.coverage, confidence=options.confidence
        ).estimate(times)
        self.emit(
            json.dumps(
                {
                    "lateness": str(pandas.Timedelta(bound)),
                    "lateness_seconds": bound / windows.NANOSECONDS,
                    "coverage": options.coverage,
                    "confidence": options.confidence,
                    "events": len(times),
                    "skipped": skipped,
                }
            )
        )
        return EXIT_OK


if __name__ == "__main__":
    sys.exit(Command.main())
