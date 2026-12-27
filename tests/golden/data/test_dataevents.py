"""Golden tests of `scmle.data.events`: events, lateness, sources, store, CLI."""

import argparse
import io
import json

import pandas

from scmle.data.events import event
from scmle.data.events import lateness
from scmle.data.events import sources
from scmle.data.events import store
from scmle.data.events import windows
import scmle.data.events.__main__
from scmle.data.readers.incremental.timeline import Lateness

RECORDS = [
    {
        "entity": "a",
        "time": "2026-01-01T00:00:00Z",
        "type": "buy",
        "payload": {"amount": 10},
    },
    {
        "entity": "a",
        "time": "2026-01-01T02:00:00Z",
        "type": "buy",
        "payload": {"amount": 5},
    },
    {
        "entity": "b",
        "time": "2026-01-01T01:00:00Z",
        "type": "buy",
        "payload": {"amount": 7},
    },
    {
        "entity": "a",
        "time": "2026-01-01T00:30:00Z",
        "type": "buy",
        "payload": {"amount": 1000},
    },
    {
        "entity": "a",
        "time": "2026-01-01T03:00:00Z",
        "type": "login",
        "payload": {"channel": "app", "meta": {"os": "x"}},
    },
]
QUERIES = "entity,cutoff\na,2026-01-01T02:00:00Z\nb,2026-01-01T02:00:00Z\na,2026-01-01T09:00:00Z\n"
WINDOWS = [
    "buy.amount:total:3h",
    "*:count:1d",
    "buy.amount:mean:1d",
    "login.channel:last:1d",
    "buy.amount:min:1d",
    "buy.amount:max:1d",
    "buy.amount:distinct:1d",
    "buy:recency:1d",
]


class Log:
    """Writes the shared event log and query table."""

    @staticmethod
    def lines(records=None):
        """The records as JSON lines."""
        return "".join(
            json.dumps(record) + "\n" for record in records or RECORDS
        )

    @staticmethod
    def files(directory):
        """Writes the log and queries and returns their paths."""
        log = directory / "events.jsonl"
        log.write_text(Log.lines() + "not json\n", encoding="utf-8")
        clean = directory / "clean.jsonl"
        clean.write_text(Log.lines(), encoding="utf-8")
        queries = directory / "queries.csv"
        queries.write_text(QUERIES, encoding="utf-8")
        return log, clean, queries


class TestEvent:
    """`event`: parsing of times, spans, payloads and records."""

    def testevent(self, golden):
        columns = event.Columns()
        observed = {
            "instant": [
                golden.capture(event.Event.instant, value)
                for value in (
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T01:00:00+01:00",
                    1_700_000_000,
                    pandas.Timestamp("2026-01-01", tz="UTC"),
                    "2026-01-01",
                    "nonsense",
                    None,
                    1.5,
                )
            ],
            "span": [
                golden.capture(event.Event.duration, value)
                for value in (
                    "7d",
                    "3h",
                    "15m",
                    "10s",
                    "0s",
                    "1w",
                    5,
                    "-1d",
                    "bad",
                    pandas.Timedelta("2h"),
                )
            ],
            "missing": [
                event.Event.missing(value)
                for value in (None, float("nan"), pandas.NaT, 0, "", "x")
            ],
            "flatten": [
                golden.capture(event.Event.flatten, value)
                for value in (
                    {"a": 1, "b": {"c": "x", "d": {"e": 2.5}}},
                    {"flag": True},
                    {"list": [1, 2]},
                    {},
                )
            ],
            "contents": [
                golden.capture(event.Event.contents, value)
                for value in (
                    {"a": 1},
                    '{"a": 2}',
                    "[1]",
                    None,
                    float("nan"),
                    3,
                    "",
                )
            ],
            "identity": [
                golden.capture(event.Event.identity, value)
                for value in ("a", 1, 1.0, 2.5, True, None)
            ],
            "parse": [
                golden.capture(event.Event.parse, record, columns)
                for record in RECORDS
            ]
            + [
                golden.capture(
                    event.Event.parse,
                    {"entity": "a", "time": "2026-01-01", "type": "t", "x": 1},
                    columns,
                ),
                golden.capture(
                    event.Event.parse,
                    {"entity": None, "time": "2026-01-01", "type": "t"},
                    columns,
                ),
                golden.capture(
                    event.Event.parse, {"entity": "a", "type": "t"}, columns
                ),
                golden.capture(
                    event.Event.parse,
                    {"who": "a", "when": 5, "what": "t", "data": {}},
                    event.Columns(
                        entity="who", time="when", kind="what", payload="data"
                    ),
                ),
            ],
        }
        golden.check("event", observed)


class TestLateness:
    """`lateness`: delay measures and the bound estimate."""

    def testlateness(self, golden):
        times = [0, 10, 5, 20, 12, 30, 29, 40, 1, 50] * 60
        observed = {
            "delays": lateness.Bound.delays([0, 10, 5, 20, 12, 30]),
            "needed": [
                golden.capture(
                    lambda c, k: lateness.Bound(
                        coverage=c, confidence=k
                    ).needed(),
                    c,
                    k,
                )
                for c, k in ((0.99, 0.95), (0.9, 0.9), (0.5, 0.5), (1.5, 0.9))
            ],
            "bound": [
                golden.capture(lateness.Bound().estimate, times),
                golden.capture(
                    lateness.Bound(coverage=0.9, confidence=0.9).estimate, times
                ),
                golden.capture(lateness.Bound().estimate, [1, 2, 3]),
            ],
            "constants": [lateness.COVERAGE, lateness.CONFIDENCE],
        }
        golden.check("lateness", observed)


class TestWindows:
    """`windows`: statistics and window specifications."""

    def testwindows(self, golden):
        times = [10**9, 2 * 10**9, 3 * 10**9]
        values = [1, "x", 2.5]
        observed = {
            "numbers": windows.Statistic.numbers(
                [1, 2.5, True, "x", None, float("nan")]
            ),
            "every": [cls.__name__ for cls in windows.Statistic.every()],
            "named": [
                golden.capture(
                    lambda n: type(windows.Statistic.named(n)).__name__, n
                )
                for n in (
                    "count",
                    "total",
                    "mean",
                    "min",
                    "max",
                    "last",
                    "distinct",
                    "recency",
                    "bogus",
                )
            ],
            "measure": {
                cls.__name__: golden.capture(
                    cls().measure, times, values, 4 * 10**9
                )
                for cls in windows.Statistic.every()
            },
            "empty": {
                cls.__name__: golden.capture(cls().measure, [], [], 4 * 10**9)
                for cls in windows.Statistic.every()
            },
            "parse": [
                golden.capture(
                    lambda t: (
                        windows.Window.parse(t).name,
                        windows.Window.parse(t).span,
                    ),
                    text,
                )
                for text in [
                    *WINDOWS,
                    "a.b.c:count:1h",
                    "bad",
                    "a.:count:1h",
                    "a:nope:1h",
                    "a:count:0s",
                ]
            ],
        }
        golden.check("windows", observed)


class TestStore:
    """`store`: arrivals, snapshots and query tables."""

    def testpolicies(self, golden):
        parsed = [
            event.Event.parse(record, event.Columns()) for record in RECORDS
        ]
        observed = {}
        for policy in Lateness:
            for bound in (0, event.Event.duration("1h")):
                found = store.Store(
                    [windows.Window.parse(text) for text in WINDOWS],
                    bound,
                    policy,
                )
                arrivals = [
                    golden.capture(
                        lambda item, found=found: found.add(item).value, item
                    )
                    for item in parsed
                ]
                queries = pandas.read_csv(io.StringIO(QUERIES))
                observed[f"{policy.value}-{bound}"] = {
                    "arrivals": arrivals,
                    "watermark": found.watermark,
                    "frontier": found.frontier,
                    "tally": {
                        key.value: value for key, value in found.tally.items()
                    },
                    "classify": found.classify(
                        event.Event.instant("2026-01-01T00:00:00Z")
                    ).value,
                    "final": found.final(
                        event.Event.instant("2026-01-01T01:00:00Z")
                    ),
                    "snapshot": found.snapshot(
                        "a", event.Event.instant("2026-01-01T02:00:00Z")
                    ),
                    "frame": found.frame(queries),
                }
        observed["errors"] = [
            golden.capture(store.Store, (), -1),
            golden.capture(
                store.Store, [windows.Window.parse("a:count:1h")] * 2
            ),
            golden.capture(store.Store().frame, pandas.DataFrame({"x": [1]})),
        ]
        extended = store.Store()
        observed["extend"] = {
            key.value: value for key, value in extended.extend(parsed).items()
        }
        series = store.Series()
        for time, rank, value in ((3, 0, "c"), (1, 1, "a"), (2, 2, "b")):
            series.insert(time, rank, value)
        observed["series"] = {
            "slice": series.slice(1, 3),
            "latest": [series.latest(t) for t in (0, 1, 2, 5)],
        }
        observed["arrival"] = [item.value for item in store.Arrival]
        golden.check("policies", observed)


class TestSources:
    """`sources`: file, stream and tail readers."""

    def testsources(self, golden, tmp_path):
        log, clean = Log.files(tmp_path)[:2]
        observed = {
            "decode": [
                sources.Source.decode(line)
                for line in ('{"a": 1}', "[1]", "nope", "")
            ],
            "readable": [
                golden.capture(sources.Source.readable, value)
                for value in ({"a": 1}, "broken")
            ],
            "file": [
                golden.capture(lambda: list(sources.File(clean).events()))
            ],
            "filestrict": golden.capture(
                lambda: list(sources.File(log).events())
            ),
            "filelenient": golden.capture(
                lambda: list(sources.File(log, strict=False).events())
            ),
            "lines": golden.capture(
                lambda: list(sources.Lines(io.StringIO(Log.lines())).records())
            ),
            "lineslenient": golden.capture(
                lambda: list(
                    sources.Lines(
                        io.StringIO("bad\n" + Log.lines()), strict=False
                    ).events()
                )
            ),
            "tail": golden.capture(lambda: list(sources.Tail(clean).events())),
            "tailmissing": golden.capture(
                lambda: list(sources.Tail(tmp_path / "none.jsonl").events())
            ),
        }
        golden.check("sources", observed)


class TestCommand:
    """`__main__`: the event command line and its helpers."""

    def testhelpers(self, golden, tmp_path, capsys):
        clean = Log.files(tmp_path)[1]
        parsed = [
            event.Event.parse(record, event.Columns()) for record in RECORDS
        ]
        options = scmle.data.events.__main__.Command.parser().parse_args(
            [
                "features",
                str(clean),
                "--queries",
                "q.csv",
                "--window",
                "buy.amount:total:3h",
                "--lateness",
                "1h",
            ]
        )
        found = scmle.data.events.__main__.Features(options).bounded(parsed)
        scmle.data.events.__main__.Command.emit("hello")
        scmle.data.events.__main__.Command.emit("oops", error=True)
        scmle.data.events.__main__.Features(options).report(found, 2)
        scmle.data.events.__main__.Writer.at(None).write(
            pandas.DataFrame({"a": [1.5], "b": ["x"]})
        )
        for suffix in (".csv", ".jsonl"):
            scmle.data.events.__main__.Writer.at(
                tmp_path / f"out{suffix}"
            ).write(pandas.DataFrame({"a": [1.5], "b": ["x"]}))
        written = {
            suffix: (tmp_path / f"out{suffix}").read_text()
            for suffix in (".csv", ".jsonl")
        }
        written["json"] = golden.capture(
            lambda: scmle.data.events.__main__.Writer.at(
                tmp_path / "out.json"
            ).write(pandas.DataFrame({"a": [1]}))
        )
        streams = capsys.readouterr()
        observed = {
            "parser": {
                action: vars(
                    scmle.data.events.__main__.Command.parser().parse_args(
                        arguments
                    )
                )
                for action, arguments in (
                    (
                        "features",
                        [
                            "features",
                            "e.jsonl",
                            "--queries",
                            "q.csv",
                            "--window",
                            "a:count:1h",
                        ],
                    ),
                    (
                        "follow",
                        [
                            "follow",
                            "e.jsonl",
                            "--queries",
                            "q.csv",
                            "--window",
                            "a:count:1h",
                        ],
                    ),
                    ("lateness", ["lateness", "e.jsonl", "f.jsonl"]),
                )
            },
            "plain": [
                scmle.data.events.__main__.Follow.plain(value)
                for value in (1, 2.5, float("nan"), "x", None, True)
            ],
            "summary": found.summary(3),
            "answer": scmle.data.events.__main__.Follow.answer(
                found, "a", "2026-01-01T02:00:00Z"
            ),
            "supply": type(
                sources.Source.supply(clean, event.Columns(), strict=True)
            ).__name__,
            "supplylines": type(
                sources.Source.supply(
                    tmp_path / "x.jsonl", event.Columns(), strict=False
                )
            ).__name__,
            "stdout": streams.out,
            "stderr": streams.err,
            "written": written,
            "codes": [
                scmle.data.events.__main__.EXIT_OK,
                scmle.data.events.__main__.EXIT_INPUT,
            ],
        }
        golden.check("helpers", observed)

    def testmain(self, golden, tmp_path, capsys):
        log, clean, queries = Log.files(tmp_path)
        output = tmp_path / "features.csv"
        runs = {
            "features": [
                "features",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy.amount:total:3h",
                "--window",
                "*:count:1d",
                "--lateness",
                "1h",
                "--output",
                str(output),
            ],
            "featuresstdout": [
                "features",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
                "--policy",
                "accept",
            ],
            "strict": [
                "features",
                str(log),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
            ],
            "lenient": [
                "features",
                str(log),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
                "--lenient",
            ],
            "reject": [
                "features",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
                "--policy",
                "reject",
            ],
            "badwindow": [
                "features",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "nonsense",
            ],
            "lateness": ["lateness", str(clean)],
            "follow": [
                "follow",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
                "--poll",
                "0.01",
                "--idle",
                "0.05",
            ],
        }
        observed = {}
        for name, arguments in runs.items():
            code = golden.capture(
                scmle.data.events.__main__.Command.main, arguments
            )
            streams = capsys.readouterr()
            observed[name] = {
                "code": code,
                "stdout": streams.out,
                "stderr": streams.err,
            }
        observed["output"] = output.read_text()
        golden.check("main", observed)

    def testactions(self, golden, tmp_path, capsys):
        clean, queries = Log.files(tmp_path)[1:]
        namespace = argparse.Namespace(
            events=[clean],
            entity="entity",
            time="time",
            type="type",
            payload="payload",
            lenient=False,
            coverage=0.9,
            confidence=0.9,
        )
        estimated = golden.capture(
            lambda: scmle.data.events.__main__.Estimate(namespace).run()
        )
        estimates = capsys.readouterr()
        parsed = scmle.data.events.__main__.Command.parser().parse_args(
            [
                "features",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
            ]
        )
        featured = golden.capture(
            scmle.data.events.__main__.Features(parsed).run
        )
        features = capsys.readouterr()
        parsed = scmle.data.events.__main__.Command.parser().parse_args(
            [
                "follow",
                str(clean),
                "--queries",
                str(queries),
                "--window",
                "buy:count:1d",
                "--poll",
                "0.01",
                "--idle",
                "0.05",
            ]
        )
        followed = golden.capture(scmle.data.events.__main__.Follow(parsed).run)
        follows = capsys.readouterr()
        golden.check(
            "actions",
            {
                "estimate": [estimated, estimates.out, estimates.err],
                "features": [featured, features.out, features.err],
                "follow": [followed, follows.out, follows.err],
            },
        )
