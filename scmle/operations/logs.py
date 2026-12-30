"""Structured JSON logs with trace correlation and model attribution.

Every line is one JSON object with a fixed set of keys: ``ts``, ``level``,
``message``, ``service``, ``trace_id``, ``model_version`` and
``artifact_digest``. A request carries a W3C ``traceparent`` header or gets a
new trace id; the same id appears on the request log, on the response and in
anything written for that request, so a line can be joined to an alert, an
audit row or a downstream service.

Fields whose names look like credentials are replaced, never written. Request
bodies are not logged: the caller passes only counts and fingerprints.
"""

from collections.abc import Callable
from collections.abc import Mapping
import http
import json
import logging
import pathlib
import re
import secrets
import threading
import time
from typing import Any

from scmle import durability
from scmle.contracts import errors

logger = logging.getLogger(__name__)

LEVELS = ("debug", "info", "warning", "error", "critical")
RESERVED = frozenset(
    {
        "ts",
        "level",
        "message",
        "service",
        "trace_id",
        "model_version",
        "artifact_digest",
    }
)
SECRET_NAME = re.compile(
    r"(secret|token|password|passwd|authorization|api[_-]?key|credential)",
    re.IGNORECASE,
)
REDACTED = "[redacted]"
TRACEPARENT = re.compile(
    r"^00-(?P<trace>[0-9a-f]{32})-(?P<span>[0-9a-f]{16})-[0-9a-f]{2}$"
)
ZERO_TRACE = "0" * 32


class Trace(str):
    """A W3C trace id: 32 lowercase hex digits, never all zeros."""

    __slots__ = ()

    @classmethod
    def new(cls) -> "Trace":
        """A random 128-bit trace id.

        Returns:
            A trace id that is not the all-zero invalid id.
        """
        while True:
            found = secrets.token_hex(16)
            if found != ZERO_TRACE:
                return cls(found)

    @classmethod
    def parse(cls, header: str | None) -> "Trace | None":
        """The trace id of a valid W3C ``traceparent`` header, else None.

        Args:
            header: The header value, or None.

        Returns:
            The trace id, or None if the header is absent, malformed or
            carries the all-zero trace id.
        """
        if not header:
            return None
        match = TRACEPARENT.match(header.strip())
        if match is None or match.group("trace") == ZERO_TRACE:
            logger.debug("ignored a malformed traceparent header")
            return None
        return cls(match.group("trace"))

    @classmethod
    def propagate(cls, header: str | None) -> "Trace":
        """The incoming trace id, or a new one when the header is absent/bad.

        Args:
            header: The incoming ``traceparent`` header, or None.

        Returns:
            The header's trace id if valid, else a new trace id.
        """
        return cls.parse(header) or cls.new()

    def header(self) -> str:
        """A ``traceparent`` header for this trace id with a fresh span id.

        Returns:
            The header, with sampling flag set.

        Raises:
            ValueError: If the id is not 32 lowercase hex digits or is all
                zeros.
        """
        if not re.fullmatch(r"[0-9a-f]{32}", self) or self == ZERO_TRACE:
            raise errors.InputError("trace_id must be 32 lowercase hex digits")
        return f"00-{self}-{secrets.token_hex(8)}-01"


class Journal:
    """Writes JSON lines to a file or a callable."""

    def __init__(
        self,
        service: str,
        model_version: str,
        artifact_digest: str,
        *,
        path: str | pathlib.Path | None = None,
        sink: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Creates a log bound to one model.

        Args:
            service: Service name.
            model_version: Version of the served model.
            artifact_digest: Digest of the served artifact.
            path: File that lines are appended to.
            sink: Called with each line instead (for tests and shippers).
            clock: Callable that returns the current time in epoch seconds.

        Raises:
            ValueError: If neither or both of ``path`` and ``sink`` are given.
        """
        if (path is None) == (sink is None):
            raise errors.InputError("give exactly one of path and sink")
        self.service = service
        self.version = model_version
        self.digest = artifact_digest
        self.path = None if path is None else pathlib.Path(path)
        self.sink = sink
        self.clock = clock
        self.lock = threading.Lock()

    def scrub(self, value: Any) -> Any:
        """Replaces values under credential-like names, recursively.

        Args:
            value: A value, possibly a nested mapping, list or tuple.

        Returns:
            The structure with the values of credential-like keys replaced
            by a redaction marker. Mappings become dicts with string keys
            and tuples become lists; other values, including sets, are
            returned unchanged.
        """
        if isinstance(value, Mapping):
            return {
                str(key): (
                    REDACTED
                    if SECRET_NAME.search(str(key))
                    else self.scrub(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list | tuple):
            return [self.scrub(item) for item in value]
        return value

    def emit(
        self,
        level: str,
        message: str,
        trace_id: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Writes one line and returns the record.

        Args:
            level: The log level; one of the allowed levels.
            message: The message.
            trace_id: Trace id for the line; a new one if None or empty.
            **fields: Extra fields, scrubbed of credential-like values.

        Returns:
            The record that was written.

        Raises:
            ValueError: If the level is unknown or a field name is reserved.
        """
        if level not in LEVELS:
            raise errors.InputError(f"level must be one of {LEVELS}")
        clash = RESERVED & set(fields)
        if clash:
            raise errors.InputError(f"reserved field names: {sorted(clash)}")
        record = {
            "ts": round(self.clock(), 3),
            "level": level,
            "message": message,
            "service": self.service,
            "trace_id": trace_id or Trace.new(),
            "model_version": self.version,
            "artifact_digest": self.digest,
            **self.scrub(fields),
        }
        line = json.dumps(record, sort_keys=True, default=str)
        with self.lock:
            if self.sink is not None:
                self.sink(line)
            elif self.path is not None:
                durability.disk.append(self.path, line + "\n")
        return record

    def request(
        self,
        trace_id: str,
        route: str,
        status: int,
        seconds: float,
        **fields: Any,
    ) -> dict[str, Any]:
        """Writes the line for one finished request.

        Args:
            trace_id: Trace id of the request.
            route: The route served.
            status: The HTTP status; 500 and above logs at error level.
            seconds: Duration of the request in seconds.
            **fields: Extra fields, passed on to `emit`; they must not use a
                reserved name or ``route``, ``status`` or ``duration_ms``.

        Returns:
            The record that was written.
        """
        level = (
            "error"
            if status >= http.HTTPStatus.INTERNAL_SERVER_ERROR
            else "info"
        )
        return self.emit(
            level,
            "request",
            trace_id,
            route=route,
            status=status,
            duration_ms=round(seconds * 1000.0, 3),
            **fields,
        )
