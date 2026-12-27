"""The package logging convention (task 2.1, ERR-24, ERR-22).

- One logger per module: `logger = logging.getLogger(__name__)`.
- Every record carries the run id and the request id in scope. The run
  binds its id for the length of the run and the server binds each request's
  id while it handles it (`Stamp.bind`); `Stamp` copies both onto every
  record a handler sees, so they appear in the text and the JSON formats
  alike.
- A WARNING at every swallow, fallback and gate downgrade, so the change is
  visible in the log as well as in the returned notes.
- A degraded optional path (an optional dependency missing, a cheaper method
  substituted) also raises `Degraded` through `warnings.warn`
  (`Degraded.warn`), which callers and tests can filter or turn into errors.
- An `except` that neither re-raises nor logs carries a
  `# handled: <where the error goes>` marker (tests/unit/test_handlers.py).

The library never installs handlers on import; the CLI (or an embedding
application) calls `Handler.configure` once.
"""

from collections.abc import Iterator
import contextlib
import contextvars
import json
import logging
from typing import IO
import warnings

logger = logging.getLogger(__name__)

RUN: contextvars.ContextVar[str] = contextvars.ContextVar("run", default="")
REQUEST: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request", default=""
)
PACKAGE = "scmle"
TEXT = (
    "%(asctime)s %(levelname)s %(name)s "
    "[run=%(run)s request=%(request)s]: %(message)s"
)
# `Degraded.warn` is called from a method on behalf of that method's caller:
# 1 is `Degraded.warn`, 2 the method, 3 the code that chose the degraded
# path.
CALLER = 3


class Degraded(UserWarning):
    """An optional path ran in a reduced form."""

    @classmethod
    def warn(cls, log: logging.Logger, message: str, *args: object) -> None:
        """Reports a degraded optional path: a WARNING and a `Degraded` warning.

        Args:
            log: The calling module's logger.
            message: A %-style message naming what was lost and what
                replaced it.
            *args: The message's arguments.
        """
        log.warning(message, *args)
        warnings.warn(message % args if args else message, cls, CALLER)


class Stamp(logging.Filter):
    """Copies the run id and request id in scope onto every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Adds `run` and `request` attributes to `record`.

        Args:
            record: The record being handled.

        Returns:
            True: the filter never drops a record.
        """
        record.run = RUN.get()
        record.request = REQUEST.get()
        return True

    @staticmethod
    @contextlib.contextmanager
    def bind(
        run: str | None = None, request: str | None = None
    ) -> Iterator[None]:
        """Puts a run id and/or request id in scope for the enclosed block.

        Context variables follow the thread and the asyncio task, so
        concurrent requests do not see each other's ids. An argument left as
        None keeps the id already in scope.

        Args:
            run: The run id.
            request: The request id.

        Yields:
            None, with the ids in scope until the block exits.
        """
        tokens = [
            (variable, variable.set(value))
            for variable, value in ((RUN, run), (REQUEST, request))
            if value is not None
        ]
        try:
            yield
        finally:
            for variable, token in reversed(tokens):
                variable.reset(token)


class Lines(logging.Formatter):
    """Formats a record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Returns `record` as a JSON line.

        Args:
            record: The record to format.

        Returns:
            One line of JSON with the time, level, logger, message, run id,
            request id and, when an exception is attached, its traceback.
        """
        document = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run": getattr(record, "run", RUN.get()),
            "request": getattr(record, "request", REQUEST.get()),
        }
        if record.exc_info:
            document["traceback"] = self.formatException(record.exc_info)
        return json.dumps(document, default=str)


class Handler(logging.StreamHandler):  # type: ignore[type-arg]
    """A stream handler that stamps the ids and formats records.

    Attributes:
        convention: True only on the handler `configure` installs, so a
            later call replaces it and leaves every other handler alone.
    """

    def __init__(
        self, structured: bool = False, stream: IO[str] | None = None
    ) -> None:
        """Builds the handler with a `Stamp` filter and the chosen formatter.

        Args:
            structured: JSON lines when True, the `TEXT` format otherwise.
            stream: Where records go; standard error by default.
        """
        super().__init__(stream)
        self.convention = False
        self.addFilter(Stamp())
        self.setFormatter(Lines() if structured else logging.Formatter(TEXT))

    @classmethod
    def configure(cls, level: int | str, structured: bool = False) -> "Handler":
        """Installs the convention's handler on the package logger.

        Calling it again replaces the handler it installed before, so
        repeated calls (tests, an embedding application) never duplicate
        records.

        Args:
            level: The package logger's level.
            structured: JSON lines when True, text otherwise.

        Returns:
            The installed handler.
        """
        package = logging.getLogger(PACKAGE)
        for old in [h for h in package.handlers if getattr(h, "convention", 0)]:
            package.removeHandler(old)
        installed = cls(structured)
        installed.convention = True
        package.addHandler(installed)
        package.setLevel(level)
        logger.debug("logging configured at %s", level)
        return installed
