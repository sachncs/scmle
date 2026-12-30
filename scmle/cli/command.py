"""The sub-command interface, the exit codes and the usage-error parser.

A `Command` is one sub-command; a `Group` is a command made of `Action`
subclasses (`scmle loop init`), each registered with its group through the
class statement (`class Init(command.Action, group=Loop)`).
"""

import abc
import argparse
import logging
import pathlib
import sys
from typing import Any
from typing import ClassVar
from typing import NoReturn

from scmle.contracts import errors

logger = logging.getLogger(__name__)

# Exit codes (ERR-21): each outcome has its own, so a script can tell a
# refused run from a failed one, a wrong command line and a defect. Usage and
# internal errors take the conventional sysexits values.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BLOCKED = 2
EXIT_USAGE = 64
EXIT_INTERNAL = 70


class Parser(argparse.ArgumentParser):
    """The argument parser, exiting with `EXIT_USAGE` on a bad command line.

    argparse exits 2 by default, which is the code for a blocked run here.
    """

    def error(self, message: str) -> NoReturn:
        """Reports a usage error and exits with `EXIT_USAGE`.

        Args:
            message: What is wrong with the command line.
        """
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


class Command(abc.ABC):
    """A CLI sub-command.

    Attributes:
        name: Sub-command name.
        help: One-line description.
    """

    name: ClassVar[str]
    help: ClassVar[str]

    @abc.abstractmethod
    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds this command's arguments to `parser`.

        Args:
            parser: The argument parser of this command.
        """

    @abc.abstractmethod
    def execute(self, args: argparse.Namespace) -> int:
        """Runs the command.

        Args:
            args: Parsed arguments.

        Returns:
            Process exit code.
        """

    @staticmethod
    def validators(parser: argparse.ArgumentParser) -> None:
        """Adds the validation strategy, fold, test-split and window options.

        Args:
            parser: The argument parser of the command.
        """
        parser.add_argument(
            "--validation",
            choices=[
                "auto",
                "stratified",
                "stratified_events",
                "multilabel_stratified",
                "treatment_stratified",
                "random",
                "group",
                "temporal",
                "rolling",
                "grouped_temporal",
                "spatial_block",
            ],
            default="auto",
        )
        parser.add_argument("--folds", type=int, default=5)
        parser.add_argument(
            "--test",
            type=float,
            default=0.2,
            help="share of rows locked away for the final test",
        )
        parser.add_argument(
            "--rolling-horizon",
            type=int,
            help="rolling validation: rows in each validation window",
        )
        parser.add_argument(
            "--rolling-window",
            type=int,
            help="rolling validation: rows in each training window",
        )

    @staticmethod
    def secret(path: str) -> str:
        """Reads a key or token from a file (never from the command line).

        Args:
            path: The file.

        Returns:
            The secret, with surrounding whitespace removed.

        Raises:
            ConfigError: If the file cannot be read or holds nothing.
        """
        try:
            secret = pathlib.Path(path).read_text(encoding="utf-8").strip()
        except OSError as error:
            raise errors.ConfigError(
                f"cannot read the key file {path}: {error.strerror}"
            ) from error
        if not secret:
            raise errors.ConfigError(f"{path} holds no key")
        return secret


class Group(Command):
    """A command made of actions, such as `init` in `scmle loop init`.

    Each action is an `Action` subclass declared with this group
    (`class Init(command.Action, group=Loop)`); the group adds one
    sub-parser per action, in the order they are declared, and runs the
    chosen one.

    Attributes:
        dest: The parsed-argument attribute holding the chosen action.
        actions: The action classes by name, filled as they are declared.
    """

    dest: ClassVar[str]
    actions: ClassVar[dict[str, type["Action"]]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Gives each group its own, empty table of actions.

        Args:
            **kwargs: Passed on to the parent class.
        """
        super().__init_subclass__(**kwargs)
        cls.actions = {}

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds one sub-parser per action, each with its own arguments.

        Args:
            parser: The argument parser of this command.
        """
        choices = parser.add_subparsers(dest=self.dest, required=True)
        for name, kind in self.actions.items():
            kind().configure(choices.add_parser(name, help=kind.help))

    def execute(self, args: argparse.Namespace) -> int:
        """Runs the chosen action.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status of the chosen action.
        """
        return self.actions[getattr(args, self.dest)]().execute(args)


class Action(Command):
    """One action of a `Group`, registered with it by its class statement."""

    def __init_subclass__(
        cls, group: type[Group] | None = None, **kwargs: Any
    ) -> None:
        """Registers the action with its group under its name.

        Args:
            group: The group the action belongs to; None for a base class
                that only shares code between actions.
            **kwargs: Passed on to the parent class.
        """
        super().__init_subclass__(**kwargs)
        if group is not None:
            group.actions[cls.name] = cls
