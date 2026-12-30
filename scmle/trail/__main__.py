"""Command line: check a bundle's trace, or rebuild it on a fresh environment.

    python -m scmle.trail trace BUNDLE [--run RUN] [--repository REPO]
        [--data FILE]
    python -m scmle.trail rebuild BUNDLE [--run RUN] [--repository REPO]
        [--data FILE] [--workspace DIR] [--tolerance VALUE]

Each prints its JSON record and exits 1 when the bundle does not trace or
is not reproduced, and 2 on an input or artifact error. The signing key is
read from ``$SCMLE_SIGNING_KEY``.
"""

import abc
import argparse
import json
import logging
import sys
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.trail import origin
from scmle.trail import replica

logger = logging.getLogger(__name__)


class Action(abc.ABC):
    """One action of the command line.

    Each subclass registers under its `name` in `known`.
    """

    known: ClassVar[dict[str, type["Action"]]] = {}
    name: ClassVar[str]
    text: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an action under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Action.known[cls.name] = cls

    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds the action's arguments.

        Args:
            parser: The action's parser.
        """
        parser.add_argument("bundle", help="bundle directory")
        parser.add_argument("--run", help="run directory that built it")
        parser.add_argument("--repository", help="git repository of the commit")
        parser.add_argument("--data", help="data file, if the source moved")

    @abc.abstractmethod
    def perform(self, args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
        """Runs the action.

        Args:
            args: The parsed arguments.

        Returns:
            The JSON record to print and whether the bundle passed.
        """


class Trace(Action):
    """Checks that a bundle traces to its four fields."""

    name = "trace"
    text = (
        "check that a bundle traces to data, configuration, commit and "
        "environment"
    )

    def perform(self, args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
        """Traces the bundle.

        Args:
            args: The parsed arguments.

        Returns:
            The trace record and whether the bundle traces.
        """
        report = origin.Report.trace(
            args.bundle,
            run=args.run,
            repository=args.repository,
            data=args.data,
        )
        return report.encode(), report.traced


class Rebuild(Action):
    """Rebuilds a bundle's environment, retrains and compares."""

    name = "rebuild"
    text = "rebuild the environment from the manifest, retrain and compare"

    def options(self, parser: argparse.ArgumentParser) -> None:
        """Adds the common arguments, the workspace and the tolerance.

        Args:
            parser: The action's parser.
        """
        super().options(parser)
        parser.add_argument(
            "--workspace", help="keep the rebuild in this folder"
        )
        parser.add_argument(
            "--tolerance", type=float, default=replica.TOLERANCE
        )

    def perform(self, args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
        """Rebuilds the bundle.

        Args:
            args: The parsed arguments.

        Returns:
            The rebuild record and whether the bundle was reproduced.
        """
        rebuilt = replica.Rebuilt.rebuild(
            args.bundle,
            run=args.run,
            repository=args.repository,
            data=args.data,
            workspace=args.workspace,
            tolerance=args.tolerance,
        )
        return rebuilt.encode(), rebuilt.reproduced


class Command:
    """The ``python -m scmle.trail`` command line."""

    @classmethod
    def parser(cls) -> argparse.ArgumentParser:
        """The command line's parser.

        Returns:
            A parser with one subcommand per registered `Action`.
        """
        found = argparse.ArgumentParser(prog="python -m scmle.trail")
        actions = found.add_subparsers(dest="action", required=True)
        for name, kind in Action.known.items():
            kind().options(actions.add_parser(name, help=kind.text))
        return found

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Runs one action.

        Args:
            arguments: The command-line arguments; `sys.argv` when None.

        Returns:
            0 when the bundle traces or is reproduced, 1 when not, 2 on error.
        """
        args = cls.parser().parse_args(arguments)
        try:
            record, passed = Action.known[args.action]().perform(args)
        except (errors.InputError, errors.ArtifactError) as error:
            # handled: printed to stderr with exit code 2
            sys.stderr.write(f"error: {error}\n")
            return 2
        sys.stdout.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(Command.main())
