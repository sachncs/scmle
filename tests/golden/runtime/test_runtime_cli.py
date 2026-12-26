"""Golden tests: the command-line registry, parsers, dispatcher and commands."""

import argparse
import json
import logging
import pathlib
import shutil

import pandas
import pytest

from scmle import cli
from scmle.cli import command
from scmle.cli import erasure
from scmle.cli import maintenance
from scmle.cli import training
from scmle.contracts import errors

SAMPLE = pathlib.Path(__file__).parents[2] / "fixtures" / "trail_sample"
DATA = pathlib.Path(__file__).parent / "data"


class Parsers:
    """Describes argparse parsers as data."""

    @staticmethod
    def describe(parser):
        actions = []
        for action in vars(parser)["_actions"]:
            if action.nargs == 0 and action.dest == "help":
                continue
            entry = {
                "kind": type(action).__name__,
                "options": list(action.option_strings),
                "dest": action.dest,
                "required": action.required,
                "nargs": action.nargs,
                "default": Parsers.value(action.default),
                "const": Parsers.value(action.const),
                "choices": None,
                "type": getattr(action.type, "__name__", None)
                if action.type
                else None,
                "help": action.help,
                "metavar": action.metavar,
            }
            if action.nargs == argparse.PARSER:
                entry["choices"] = {
                    name: Parsers.describe(sub)
                    for name, sub in action.choices.items()
                }
            elif action.choices is not None:
                entry["choices"] = [Parsers.value(c) for c in action.choices]
            actions.append(entry)
        return {"prog": parser.prog, "actions": actions}

    @staticmethod
    def value(value):
        if value is argparse.SUPPRESS:
            return "<suppress>"
        if isinstance(
            value, (str, int, float, bool, type(None), list, tuple, dict)
        ):
            return value
        return f"<{type(value).__name__}>"


class Runs:
    """Runs `cli.main` and captures what it printed and logged."""

    @staticmethod
    def main(argv, capsys, caplog):
        capsys.readouterr()
        caplog.clear()
        try:
            code = cli.main(argv)
        except SystemExit as stop:
            code = f"exit {stop.code}"
        captured = capsys.readouterr()
        err = captured.err.splitlines()
        if "Traceback (most recent call last):" in err:
            err = err[: err.index("Traceback (most recent call last):")]
            err.append("<traceback>")
        logged = [
            f"{r.levelname} {r.getMessage().splitlines()[0]}"
            for r in caplog.records
            if r.levelno >= logging.WARNING
        ]
        return {
            "code": code,
            "out": captured.out.splitlines(),
            "err": err,
            "log": logged,
        }


class TestRegistry:
    """The command registry, selection and parsers."""

    def test_registry(self, golden):
        golden.check(
            {
                "registry": cli.REGISTRY,
                "extras": cli.EXTRAS,
                "names": [c.name for c in cli.COMMANDS],
                "helps": {c.name: c.help for c in cli.COMMANDS},
                "classes": {c.name: type(c).__name__ for c in cli.COMMANDS},
                "exits": [
                    command.EXIT_OK,
                    command.EXIT_FAILED,
                    command.EXIT_BLOCKED,
                    command.EXIT_USAGE,
                    command.EXIT_INTERNAL,
                ],
                "builder": cli.Builder.__name__,
                "missing": golden.attempt(getattr, cli, "Nonexistent"),
            }
        )

    def test_select(self, golden):
        cases = [
            [],
            ["run", "x.csv"],
            ["--log-level", "DEBUG", "serve"],
            ["--log-level=DEBUG", "trail"],
            ["--log", "INFO", "plan"],
            ["--debug", "records", "upgrade"],
            ["--help", "serve"],
            ["-h"],
            ["--he", "run"],
            ["unknown"],
            ["--", "run"],
            ["--log-json", "--trace", "store"],
        ]
        golden.check({" ".join(c) or "<empty>": cli.select(c) for c in cases})

    def test_parsers(self, golden):
        parser = cli.build()
        golden.check(Parsers.describe(parser))

    def test_single(self, golden):
        parser = cli.build("trail")
        golden.check(
            {
                "commands": next(
                    list(action.choices)
                    for action in vars(parser)["_actions"]
                    if action.nargs == argparse.PARSER
                ),
                "parsed": vars(
                    parser.parse_args(
                        ["--log-level", "WARNING", "trail", "verify", "t"]
                    )
                ),
            }
        )

    def test_helpers(self, golden, tmp_path):
        parser = command.Parser(prog="x")
        command.validators(parser)
        with pytest.warns(FutureWarning) as caught:
            parsed = parser.parse_args(["--test-fraction", "0.3"])
        keyfile = tmp_path / "key"
        keyfile.write_text("  secret \n")
        golden.check(
            {
                "validators": Parsers.describe(parser),
                "alias": vars(parsed),
                "warning": [str(w.message) for w in caught],
                "parse": training.parse(["a=1", "b=22"]),
                "badparse": golden.attempt(training.parse, ["a=x"]),
                "key": [
                    erasure.key(None),
                    erasure.key(str(keyfile)),
                    golden.attempt(erasure.key, str(tmp_path / "none")),
                ],
            }
        )


class TestMain:
    """The dispatcher's exit codes and messages."""

    def test_usage(self, golden, capsys, caplog, monkeypatch):
        monkeypatch.setenv("COLUMNS", "100")
        golden.check(
            {
                "unknown": Runs.main(["no-such-command"], capsys, caplog),
                "missing": Runs.main([], capsys, caplog),
                "badoption": Runs.main(["trail", "--nope"], capsys, caplog),
                "help": Runs.main(["--help"], capsys, caplog),
                "commandhelp": Runs.main(["trail", "--help"], capsys, caplog),
                "frame": Runs.main(["frame", "req.txt"], capsys, caplog),
            }
        )

    def test_failures(self, golden, capsys, caplog, monkeypatch):
        trail = cli.instance("trail")
        outcomes = {}
        for name, error in {
            "blocked": errors.BlockedError("refused"),
            "leak": errors.LeakageError("leaked"),
            "config": errors.ConfigError("bad config"),
            "input": errors.InputError("bad input"),
            "value": ValueError("defect"),
        }.items():

            def explode(args, error=error):
                raise error

            monkeypatch.setattr(trail, "execute", explode)
            plain = Runs.main(["trail", "show", "t"], capsys, caplog)
            debug = Runs.main(["--debug", "trail", "show", "t"], capsys, caplog)
            outcomes[name] = {
                "plain": plain,
                "debugcode": debug["code"],
                "debugfirst": debug["log"][:1],
            }
        golden.check(outcomes)


class TestCommands:
    """Commands that run quickly on small fixtures."""

    def test_trail(self, golden, tmp_path, capsys, caplog):
        folder = tmp_path / "trail"
        shutil.copytree(SAMPLE / "trail", folder)
        keys = str(SAMPLE / "keys.json")
        golden.place(folder, "<trail>")
        golden.check(
            {
                "verify": Runs.main(
                    ["trail", "verify", str(folder), "--keys", keys],
                    capsys,
                    caplog,
                ),
                "verifyjson": Runs.main(
                    ["trail", "verify", str(folder), "--keys", keys, "--json"],
                    capsys,
                    caplog,
                ),
                "show": Runs.main(
                    ["trail", "show", str(folder)], capsys, caplog
                ),
                "absent": Runs.main(
                    ["trail", "verify", str(tmp_path / "none"), "--keys", keys],
                    capsys,
                    caplog,
                ),
            }
        )

    def test_store(self, golden, tmp_path, capsys, caplog):
        root = tmp_path / "store"
        (root / "a").mkdir(parents=True)
        (root / "a" / "x.json").write_text("{}")
        (root / "top.txt").write_text("t")
        golden.check(
            {
                "adopt": Runs.main(
                    ["store", "adopt", "--root", str(root), "--tenant", "acme"],
                    capsys,
                    caplog,
                ),
                "again": Runs.main(
                    ["store", "adopt", "--root", str(root), "--tenant", "acme"],
                    capsys,
                    caplog,
                ),
                "files": sorted(
                    str(p.relative_to(root))
                    for p in root.rglob("*")
                    if p.is_file()
                ),
                "badtenant": Runs.main(
                    [
                        "store",
                        "adopt",
                        "--root",
                        str(root),
                        "--tenant",
                        "Bad Name",
                    ],
                    capsys,
                    caplog,
                ),
            }
        )

    def test_intake(self, golden, tmp_path, capsys, caplog):
        charter = tmp_path / "charter.json"
        table = tmp_path / "t.csv"
        pandas.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]}).to_csv(
            table, index=False
        )
        out = {
            "charterinit": Runs.main(
                ["charter", "init", str(charter)], capsys, caplog
            ),
            "charter": json.loads(charter.read_text()),
            "charteragain": Runs.main(
                ["charter", "init", str(charter)], capsys, caplog
            ),
            "catalog": Runs.main(["catalog", str(table)], capsys, caplog),
            "catalogneither": Runs.main(["catalog"], capsys, caplog),
        }
        catalog = json.loads("\n".join(out["catalog"]["out"]))
        catalog["digest"] = "<depends on the path>"
        catalog["source"]["identity"] = "<depends on the path>"
        out["catalog"]["out"] = catalog
        golden.check(out)

    def test_records(self, golden, tmp_path, capsys, caplog):
        run = tmp_path / "run"
        shutil.copytree(SAMPLE / "trail" / "retained" / "run", run)
        golden.place(run, "<run>")
        found = maintenance.inventory(run)
        golden.check(
            {
                "inventory": [str(p.relative_to(run)) for p in found],
                "kinds": sorted(maintenance.KINDS),
                "verify": golden.attempt(maintenance.verify, run, None),
                "dryrun": Runs.main(
                    ["records", "upgrade", str(run), "--dry-run"],
                    capsys,
                    caplog,
                ),
                "missing": Runs.main(
                    ["records", "upgrade", str(tmp_path / "none")],
                    capsys,
                    caplog,
                ),
            }
        )


@pytest.mark.skipif(
    not any(DATA.glob("cli.TestDeferred.*")),
    reason="deferred: cluster, predict and export save or load bundles "
    "(scmle/artifacts/bundle is modified in the tree); serve is serving",
)
class TestDeferred:
    """Commands whose behaviour runs through deferred modules."""

    def test_cluster(self, golden, tmp_path, capsys, caplog):
        table = tmp_path / "rows.csv"
        pandas.DataFrame(
            {
                "a": [0.0, 0.1, 5.0, 5.1, 0.2, 5.2],
                "b": [0.0, 0.2, 5.0, 5.3, 0.1, 5.1],
            }
        ).to_csv(table, index=False)
        golden.check(
            Runs.main(
                [
                    "cluster",
                    str(table),
                    "--output",
                    str(tmp_path / "bundle"),
                    "--counts",
                    "2",
                ],
                capsys,
                caplog,
            )
        )
