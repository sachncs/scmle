"""Command-line interface.

Each sub-command is a `Command` subclass that registers its own arguments and
executes itself, so adding a command never touches the dispatcher. The
commands live in modules grouped by what they work on; this module holds the
registry and the dispatcher, and names every command.

The command modules are imported on first use, not with this package: a run
loads only the module of the command it runs, so `scmle serve` loads the
serving code alone (about 1,930 modules and 231 MiB resident) rather than
every command's dependencies (about 2,520 modules and 270 MiB).
`COMMANDS`, each command class and each command module remain attributes
of this package, reached through `__getattr__`; they are left out of
`__all__` because they do not exist until first used.
"""

import argparse
from collections.abc import Sequence
import importlib
import logging
import os
import sys
from typing import Any

from scmle.cli.command import Command
from scmle.cli.command import EXIT_BLOCKED
from scmle.cli.command import EXIT_FAILED
from scmle.cli.command import EXIT_INTERNAL
from scmle.cli.command import EXIT_OK
from scmle.cli.command import EXIT_USAGE
from scmle.cli.command import Parser
from scmle.cli.command import validators
from scmle.contracts import errors
from scmle.runtime import logs
from scmle.runtime import tracing

__all__ = [
    "EXIT_BLOCKED",
    "EXIT_FAILED",
    "EXIT_INTERNAL",
    "EXIT_OK",
    "EXIT_USAGE",
    "LOGGER",
    "REGISTRY",
    "Command",
    "Parser",
    "build",
    "main",
    "report",
    "select",
    "validators",
]

LOGGER = logging.getLogger(__name__)

# Each command as (name on the command line, module under `scmle.cli`,
# class), in the order `scmle --help` lists them. A test checks each name
# against its class's own `name`.
REGISTRY: tuple[tuple[str, str, str], ...] = (
    ("plan", "training", "Plan"),
    ("run", "training", "Run"),
    ("resume", "training", "Resumption"),
    ("estimate", "training", "Estimation"),
    ("backtest", "training", "Backtest"),
    ("catalog", "intake", "Cataloging"),
    ("predict", "delivery", "Prediction"),
    ("batch", "delivery", "Batch"),
    ("serve", "delivery", "Serve"),
    ("export-onnx", "delivery", "Export"),
    ("package", "delivery", "Packaging"),
    ("ingest", "intake", "Ingest"),
    ("charter", "intake", "Charter"),
    ("claims", "governance", "Claims"),
    ("frame", "intake", "Frame"),
    ("loop", "governance", "Loop"),
    ("operate", "rollout", "Operation"),
    ("deploy", "rollout", "Deployment"),
    ("trail", "governance", "Trail"),
    ("records", "maintenance", "Records"),
    ("cluster", "clustering", "Clustering"),
    ("forget", "erasure", "Forgetting"),
    ("retire", "erasure", "Retirement"),
    ("delete", "erasure", "Deletion"),
    ("store", "storage", "Storage"),
)

# Classes this package names that no command is registered under.
EXTRAS = {"Builder": "training"}

# The global options that take a value, by their full spelling; argparse
# also accepts any unambiguous prefix of a long option.
VALUED = ("--log-level",)

# The global help option; given before the command, it lists every command.
HELP = "--help"

# The command instances made so far, by command-line name.
INSTANCES: dict[str, Command] = {}


def load(module: str, name: str) -> Any:
    """Imports a command module and returns one of its attributes.

    Args:
        module: The module's name under `scmle.cli`.
        name: The attribute.

    Returns:
        The attribute.
    """
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def instance(name: str) -> Command:
    """Returns the command registered under a command-line name.

    Args:
        name: The command's name on the command line.

    Returns:
        The command, made (and its module imported) on first use.
    """
    if name not in INSTANCES:
        module, kind = next((m, k) for n, m, k in REGISTRY if n == name)
        INSTANCES[name] = load(module, kind)()
    return INSTANCES[name]


def __getattr__(name: str) -> Any:
    """Imports a command module when one of its names is first used.

    Args:
        name: `COMMANDS`, a command module or a command class.

    Returns:
        Every registered command, the module, or the class.

    Raises:
        AttributeError: If this package names nothing by that name.
    """
    if name == "COMMANDS":
        return tuple(instance(n) for n, ignored, unused in REGISTRY)
    if any(module == name for ignored, module, unused in REGISTRY):
        return importlib.import_module(f"{__name__}.{name}")
    for ignored, module, kind in REGISTRY:
        if kind == name:
            return load(module, kind)
    if name in EXTRAS:
        return load(EXTRAS[name], name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def select(argv: Sequence[str]) -> str | None:
    """Finds the command a command line runs, without parsing it.

    Args:
        argv: The arguments.

    Returns:
        The registered command named by the first argument that is neither
        a global option nor an option's value, or None if there is none or
        help is asked for before it (as for `scmle --help serve`), so the
        full parser handles it.
    """
    names = {n for n, ignored, unused in REGISTRY}
    arguments = iter(argv)
    for argument in arguments:
        if argument == "--":
            break
        if not argument.startswith("-"):
            return argument if argument in names else None
        spelled = argument.split("=", 1)[0]
        long = spelled.startswith("--")
        if spelled == "-h" or (long and HELP.startswith(spelled)):
            return None
        valued = any(option.startswith(spelled) for option in VALUED)
        if long and valued and "=" not in argument:
            next(arguments, None)
    return None


def build(name: str | None = None) -> argparse.ArgumentParser:
    """Builds the argument parser from the registered commands.

    Args:
        name: The one command to register, importing only its module;
            every registered command if omitted.

    Returns:
        The parser, with a sub-command for each registered command.
    """
    parser = Parser(prog="scmle")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="verbosity of the log written to standard error",
    )
    parser.add_argument(
        "--log-json",
        action="store_true",
        help="write the log as one JSON object per line, with run and "
        "request ids",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="export OpenTelemetry spans of requests, scoring and pipeline "
        "stages over OTLP (needs the tracing extra; also SCMLE_TRACING)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="on failure, show the traceback, the cause chain and details",
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, parser_class=Parser
    )
    chosen = [n for n, ignored, unused in REGISTRY if name in (None, n)]
    for command in (instance(n) for n in chosen):
        command.configure(
            subparsers.add_parser(command.name, help=command.help)
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parses the arguments, runs the chosen command and returns its status.

    Args:
        argv: Arguments; defaults to `sys.argv[1:]`.

    Returns:
        The command's own status on success; `EXIT_BLOCKED` if it was refused
        (a `BlockedError` or `LeakageError`); `EXIT_FAILED` for any other
        `ScmleError`; `EXIT_INTERNAL` for any other exception, which is a
        defect. A bad command line exits with `EXIT_USAGE`. With `--debug`
        every failure is logged with its traceback, causes and details.
    """
    tokens = sys.argv[1:] if argv is None else list(argv)
    args = build(select(tokens)).parse_args(tokens)
    level = logging.DEBUG if args.debug else args.log_level
    logs.Handler.configure(level, structured=args.log_json)
    if args.trace or os.environ.get(tracing.SWITCH):
        tracing.TRACING.enable()
    command = instance(args.command)
    try:
        return command.execute(args)
    except (errors.BlockedError, errors.LeakageError) as error:
        # handled: logged by `report`, exit code EXIT_BLOCKED
        report("blocked", error, debug=args.debug)
        return EXIT_BLOCKED
    except errors.ScmleError as error:
        # handled: logged by `report`, exit code EXIT_FAILED. This also
        # catches `InputError` (and `KindError`, `OrderError`), which were
        # bare ValueError/TypeError/RuntimeError raises exiting 70 before
        # ERR-20. Kept on purpose: docs/CLI.md gives bad data exit 1, and
        # exit 70 means a defect; a bare ValueError still exits 70.
        report(f"{error.category} error", error, debug=args.debug)
        return EXIT_FAILED
    except Exception as error:  # noqa: BLE001 -- the process boundary: any other failure is a defect, reported with its traceback
        # handled: logged with its traceback by `report`, EXIT_INTERNAL
        report("internal error (a defect; please report it)", error, debug=True)
        return EXIT_INTERNAL
    finally:
        tracing.TRACING.disable()


def report(label: str, error: BaseException, *, debug: bool) -> None:
    """Logs a failure: one line, or the whole story with `--debug`.

    Args:
        label: What kind of failure it is.
        error: The failure.
        debug: Whether to add the traceback, the causes and the details.
    """
    if not debug:
        LOGGER.error("%s: %s", label, error)
        return
    failure = errors.Failure.of(error)
    details = getattr(error, "details", None) or {}
    LOGGER.error(
        "%s: %s\ncauses: %s\ndetails: %s\n%s",
        label,
        error,
        list(failure.causes) or "none",
        details or "none",
        failure.trace,
    )
