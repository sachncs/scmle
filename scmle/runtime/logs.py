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
- Never a row value, a category level or a secret in a message: a message
  names columns, counts and kinds, never cell contents. `Redact`, on every
  handler `Handler` builds, is the second line: it replaces a data
  container passed as an argument (a frame, series, index or array) by its
  type and shape, and masks secrets (a `password=` style pair, a password in
  a URL and an API-key-shaped token) in the message and the traceback.
  tests/unit/test_log_redaction.py plants each in a run and checks that no
  record and no run file carries it.

The library never installs handlers on import; the CLI (or an embedding
application) calls `Handler.configure` once.
"""

from collections.abc import Generator
import contextlib
import contextvars
import json
import logging
import re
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
# What `Redact` writes in place of a secret.
REDACTED = "[redacted]"
# A name that marks the value after it as a secret: `password=hunter2`,
# `api_key: abc`, `"token": "abc"`.
PAIR = re.compile(
    r"(?i)\b((?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key"
    r"|authorization|credential)s?[\"']?\s*[=:]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;)\]}]+)"
)
# A password in the user part of a URL: `scheme://user:password@host`.
USERINFO = re.compile(r"(://[^/\s:@]*:)[^@\s/]+@")
# A provider key by its published prefix (OpenAI and Anthropic `sk-`,
# Stripe `pk_`/`rk_`, GitHub `ghp_`/`gho_`/`ghs_`, Slack `xox?-`, AWS access
# key ids `AKIA`/`ASIA`, Google `AIza`) followed by `KEY` key characters.
PREFIXED = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghs|xox[abprs]|AKIA|ASIA|AIza)[-_A-Za-z0-9]{12,}"
)
# The shortest unprefixed token taken for a key. 32 characters drawn from
# the 62 letters and digits carry about 190 bits, more than any identifier
# or column name holds in practice, and every common provider secret body
# is longer (AWS secret keys 40, GitHub tokens 36, OpenAI keys 48). A token
# must also mix upper case, lower case and digits, so a hexadecimal digest
# (lower case only) is never masked.
KEY = 32
MIXED = re.compile(
    r"\b(?=[-_A-Za-z0-9]*[A-Z])(?=[-_A-Za-z0-9]*[a-z])(?=[-_A-Za-z0-9]*[0-9])"
    rf"[-_A-Za-z0-9]{{{KEY},}}"
)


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
    ) -> Generator[None, None, None]:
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


class Redact(logging.Filter):
    """Masks data containers and secrets in a record before it is written.

    It cannot recognise a single cell value passed as text, so it does not
    replace the rule that messages never hold one; it stops a whole frame,
    series or array argument and the secrets that have a recognisable shape.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrites `record`'s message and traceback with the masks applied.

        Args:
            record: The record being handled.

        Returns:
            True: the filter never drops a record.
        """
        if isinstance(record.args, tuple):
            record.args = tuple(self.summarize(item) for item in record.args)
        record.msg = self.scrub(record.getMessage())
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(
                record.exc_info
            )
        if record.exc_text:
            record.exc_text = self.scrub(record.exc_text)
        if record.stack_info:
            record.stack_info = self.scrub(record.stack_info)
        return True

    @staticmethod
    def summarize(item: object) -> object:
        """Replaces a data container by its type and shape.

        Args:
            item: One argument of a log call.

        Returns:
            `<type shape=(...)>` for an object with a `shape` and a `dtype`
            or `dtypes` (a pandas frame, series or index, a numpy array),
            otherwise `item` unchanged.
        """
        shape = getattr(item, "shape", None)
        if shape is None or not (
            hasattr(item, "dtype") or hasattr(item, "dtypes")
        ):
            return item
        return f"<{type(item).__name__} shape={tuple(shape)}>"

    @staticmethod
    def scrub(text: str) -> str:
        """Masks the secrets `PAIR`, `USERINFO`, `PREFIXED` and `MIXED` find.

        Args:
            text: A formatted message or traceback.

        Returns:
            `text` with each secret replaced by `REDACTED`.
        """
        text = PAIR.sub(rf"\g<1>{REDACTED}", text)
        text = USERINFO.sub(rf"\g<1>{REDACTED}@", text)
        text = PREFIXED.sub(REDACTED, text)
        return MIXED.sub(REDACTED, text)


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
        """Builds the handler with `Stamp` and `Redact` and a formatter.

        Args:
            structured: JSON lines when True, the `TEXT` format otherwise.
            stream: Where records go; standard error by default.
        """
        super().__init__(stream)
        self.convention = False
        self.addFilter(Stamp())
        self.addFilter(Redact())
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
