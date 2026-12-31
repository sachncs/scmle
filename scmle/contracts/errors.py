"""Error taxonomy.

Every framework failure derives from `ScmleError` and carries a stable
`category` plus an optional structured `details` mapping so callers can react
programmatically instead of parsing messages.
"""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import logging
import os
from pathlib import Path
import re
import site
import sysconfig
import traceback
from typing import Any

logger = logging.getLogger(__name__)

# Bounds on what a stored failure keeps: the last characters of the
# traceback (the innermost frames, where the failure is) and the nearest
# causes. Policy: enough to diagnose, small enough for a run record.
TRACE = 8000
CAUSES = 5

# A traceback's frame header, `File "<path>", line N, in name`, whose path
# is the file name the interpreter recorded (absolute for imported code).
FRAME = re.compile(r'File "([^"]+)"')


class ScmleError(Exception):
    """Base class for all framework errors.

    Attributes:
        category: Stable machine-readable error category.
        disclosed: Whether the whole text may be shown to a caller outside
            the process (a public endpoint, a stored failed attempt). A
            subclass whose message can carry the caller's own paths or
            values sets it to False.
        details: Structured context for the failure.
    """

    category = "internal"
    disclosed = True

    def __init__(
        self, message: str = "", details: dict[str, Any] | None = None
    ) -> None:
        """Initializes the error.

        Args:
            message: Human-readable description.
            details: Structured context (for example the run directory).
        """
        super().__init__(message)
        self.details: dict[str, Any] = details or {}

    @classmethod
    def disclose(cls, error: BaseException) -> str:
        """Turns any exception into the reason a caller may be shown.

        Args:
            error: The exception.

        Returns:
            `<category>: <message>` for an error whose class is `disclosed`,
            with the message passed through `REDACTOR`; the type name alone
            for any other error, a framework one included, so its message
            stays private.
        """
        if isinstance(error, ScmleError) and error.disclosed:
            return f"{error.category}: {REDACTOR.text(str(error))}"
        return type(error).__name__


class ConfigError(ScmleError):
    """The project configuration is invalid or inconsistent."""

    category = "config"


class DataError(ScmleError):
    """The dataset cannot be read or is malformed."""

    category = "data"


class InputError(DataError, ValueError):
    """The input is unusable for this step: a user or data problem, not a bug.

    It is also a `ValueError`, so code that catches `ValueError` still works
    while a module moves to it; a gate catches `InputError` alone and lets a
    plain `ValueError`, which marks a defect, propagate (ERR-20). Its
    message names the caller's values and paths, so it is not `disclosed`.
    """

    category = "input"
    disclosed = False


class KindError(InputError, TypeError):
    """An input of the wrong kind: a user problem, not a bug.

    It is also a `TypeError`, so code that catches `TypeError` still works,
    and an `InputError`, so a gate treats it like any other bad input
    (ERR-20).
    """


class OrderError(InputError, RuntimeError):
    """A step was called before the step it needs: a caller's mistake.

    Predicting before fitting is one example; it is not a bug. It is also
    a `RuntimeError`, so code that catches `RuntimeError` still works
    (ERR-20). A plain `RuntimeError` is kept for real defects.
    """


class SchemaError(DataError):
    """Input data does not match the schema a model was trained on."""

    category = "schema"


class BlockedError(ScmleError):
    """The framework cannot safely continue automatically."""

    category = "blocked"


class LeakageError(ScmleError):
    """An operation would violate a data-leakage invariant."""

    category = "leakage"


class ArtifactError(ScmleError):
    """A saved artifact is missing, corrupt, or incompatible."""

    category = "artifact"


class CancelledError(ScmleError):
    """The run was cancelled before completion."""

    category = "cancelled"


class ReliabilityError(ScmleError):
    """A fault-injection execution cannot produce trustworthy evidence."""

    category = "reliability"


class Redactor:
    """Removes the machine's own paths from text that a record stores.

    A traceback names each file by its absolute path, which holds the
    checkout's location and so the user's home directory and name; a run
    record that keeps it is neither private nor portable. Each frame's file
    becomes relative to the root it lies under: the directory holding the
    `scmle` package for its frames, a site-packages directory for a
    third-party library's, the standard library's for its own; a file under
    none of them keeps only its base name. Any other mention of a root (in a
    message, say) is cut the same way and the home directory becomes `~`.

    Attributes:
        roots: The directories cut from paths, longest first, so a
            site-packages directory inside the checkout wins over the
            checkout.
        home: The home directory written as `~`, or "" for none.
    """

    def __init__(
        self, roots: Iterable[str] | None = None, home: str | None = None
    ) -> None:
        """Initializes the redactor.

        Args:
            roots: The directories to cut; None for those of this
                interpreter (`Redactor.locate`).
            home: The home directory; None for the current user's.
        """
        found = Redactor.locate() if roots is None else roots
        self.roots = sorted(
            {root.rstrip("/\\") for root in found if root},
            key=len,
            reverse=True,
        )
        home = str(Path.home()) if home is None else home
        # A home of "/" (some containers) would rewrite every path.
        self.home = home.rstrip("/\\")

    @staticmethod
    def locate() -> list[str]:
        """Lists the directories this interpreter loads code from.

        Returns:
            The directory holding the `scmle` package, every site-packages
            directory and the standard library's, each as named and with
            its links resolved (a traceback uses the name the import used).
        """
        paths = sysconfig.get_paths()
        named = [
            str(Path(__file__).parents[2]),
            *site.getsitepackages(),
            site.getusersitepackages(),
            paths["purelib"],
            paths["platlib"],
            paths["stdlib"],
        ]
        return [
            form
            for name in named
            for form in (str(Path(name).absolute()), str(Path(name).resolve()))
        ]

    def path(self, name: str) -> str:
        """Makes one file name relative to the root it lies under.

        Args:
            name: The file name, as a traceback records it.

        Returns:
            The name relative to its root, the base name of an absolute
            name under no root, or a relative name unchanged.
        """
        if not Path(name).is_absolute():
            return name
        for root in self.roots:
            for separator in {os.sep, "/"}:
                if name.startswith(root + separator):
                    return name[len(root) + 1 :]
        return Path(name).name

    def text(self, text: str) -> str:
        """Removes the machine's paths from a traceback or a message.

        Args:
            text: The text.

        Returns:
            The text with each frame's file made relative (`path`), every
            other mention of a root cut and the home directory as `~`.
        """
        text = FRAME.sub(
            lambda match: f'File "{self.path(match.group(1))}"', text
        )
        for root in self.roots:
            for separator in {os.sep, "/"}:
                text = text.replace(root + separator, "")
        if self.home:
            # Only the whole directory: /Users/ab must not rewrite /Users/abc.
            text = re.sub(
                re.escape(self.home) + r"(?=$|[\s/\\\"':,;)\]]|\.(?:\s|$))",
                "~",
                text,
            )
        return text


REDACTOR = Redactor()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Failure:
    """A stored failure: what was raised, where, and what caused it.

    Records that keep only `"Type: message"` lose the traceback and the
    cause, so a failure found in a run record cannot be diagnosed (ERR-19).
    Every place that stores a failure stores this instead.

    Attributes:
        kind: The exception's qualified type name.
        message: Its message.
        trace: The formatted traceback, innermost frame last, with the
            machine's paths removed (`Redactor`) and cut to its last
            `TRACE` characters; the whole redacted traceback goes to the
            debug log only.
        causes: `"Type: message"` of each explicit cause or implicit
            context, nearest first.
    """

    kind: str
    message: str
    trace: str = ""
    causes: tuple[str, ...] = ()

    @classmethod
    def of(cls, error: BaseException) -> "Failure":
        """Captures a raised exception.

        Args:
            error: The exception, ideally inside its `except` block so its
                traceback is attached.

        Returns:
            The failure, with the traceback and the chain of causes. An
            error that carries a failure from another process in
            `details["failure"]` (as `scmle.runtime.limits` and the
            deep-learning worker raise) gets that failure as its first cause
            and the remote traceback appended, so the child's frames are not
            lost. The message, causes and traceback pass through `REDACTOR`.
        """
        causes: list[str] = []
        full = "".join(traceback.format_exception(error))
        remote = getattr(error, "details", {}).get("failure")
        if isinstance(remote, Mapping):
            causes.append(
                REDACTOR.text(f"{remote.get('kind')}: {remote.get('message')}")
            )
            full += "\n-- in the child process --\n" + str(
                remote.get("trace", "")
            )
        link = error.__cause__ or error.__context__
        while link is not None and len(causes) < CAUSES:
            causes.append(REDACTOR.text(f"{type(link).__qualname__}: {link}"))
            link = link.__cause__ or link.__context__
        logger.debug(
            "captured %s with %d causes:\n%s",
            type(error).__qualname__,
            len(causes),
            REDACTOR.text(full),
        )
        return cls(
            kind=type(error).__qualname__,
            message=REDACTOR.text(str(error)),
            trace=REDACTOR.text(full)[-TRACE:],
            causes=tuple(causes),
        )

    @property
    def text(self) -> str:
        """The one-line form, `"Type: message"`, for messages and logs."""
        return f"{self.kind}: {self.message}"

    def encode(self) -> Mapping[str, object]:
        """Returns a JSON-ready record of every field.

        Returns:
            The kind, message, trace and causes.
        """
        return {
            "kind": self.kind,
            "message": self.message,
            "trace": self.trace,
            "causes": list(self.causes),
        }
