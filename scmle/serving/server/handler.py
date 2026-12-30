"""The request handlers behind `Service`."""

from __future__ import annotations

import abc
import contextlib
from http import server
import json
import logging
import time
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import serving
from scmle.inference import guard
from scmle.runtime import logs
from scmle.runtime import tracing
from scmle.security import access

logger = logging.getLogger(__name__)
# Probes are polled every few seconds and carry no work worth a span.
PROBES = frozenset({"/livez", "/readyz"})

if TYPE_CHECKING:
    from scmle.serving.server import web


class Exchange(server.BaseHTTPRequestHandler):
    """Reads one request and answers it with safe JSON and its request ID.

    Attributes:
        adapter: The serving adapter whose bundle, limits and gateway answer
            the requests.
        identifier: The ID of the request being handled.
        started: Monotonic time at which the current request began.
    """

    identifier = ""
    started = 0.0

    def __init__(self, *args: Any, adapter: web.Service, **kwargs: Any) -> None:
        """Binds the handler to its adapter and handles the request.

        Args:
            *args: The request, client address and server that the socket
                server passes to every handler.
            adapter: The serving adapter that answers the request.
            **kwargs: Further keyword arguments of the base handler.
        """
        self.adapter = adapter
        super().__init__(*args, **kwargs)

    def setup(self) -> None:
        """Applies the request I/O timeout to the connection."""
        super().setup()
        self.connection.settimeout(self.adapter.timeout)

    def version_string(self) -> str:
        """Names the server without leaking library versions.

        Returns:
            The fixed server name.
        """
        return "scmle-reference"

    def transmit(
        self,
        status: int,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        """Sends a JSON response with safe headers and records the request.

        Args:
            status: HTTP status code.
            payload: Response body; the request ID is added to it.
            headers: Extra response headers.
        """
        body = json.dumps({**payload, "request_id": self.identifier}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Request-ID", self.identifier)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        tracing.TRACING.annotate("http.response.status_code", status)
        self.adapter.observe(self.path, status, time.monotonic() - self.started)

    def fail(
        self,
        status: int,
        message: str,
        category: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Sends a structured error response.

        Args:
            status: HTTP status code.
            message: Human-readable reason.
            category: Machine-readable error category.
            details: Extra evidence, included when not None.
            headers: Extra response headers.
        """
        payload: dict[str, Any] = {
            "schema_version": serving.SCHEMA_VERSION,
            "error": message,
            "category": category,
        }
        if details is not None:
            payload["details"] = details
        self.transmit(status, payload, headers)

    def identify(self) -> bool:
        """Resolves the request ID and rejects an invalid caller ID.

        Returns:
            True when the request may continue; False after a 400 was sent
            for an invalid `X-Request-ID`.
        """
        self.started = time.monotonic()
        caller = self.headers.get("X-Request-ID")
        if caller is None:
            self.identifier = guard.Ticket.mint()
            return True
        self.identifier = (
            caller if guard.Ticket.wellformed(caller) else guard.Ticket.mint()
        )
        if self.identifier != caller:
            self.fail(
                400,
                "X-Request-ID must be 1-128 ASCII characters from "
                "A-Z, a-z, 0-9, '.', '_', ':', or '-': "
                "request rejected",
                "request",
            )
            return False
        return True

    def authorize(self, method: str) -> bool:
        """Applies the gateway; answers a refusal with a safe body.

        Args:
            method: The HTTP method.

        Returns:
            True when the request may proceed (no gateway, or the gateway
            accepted it); False after a refusal was sent.
        """
        gateway = self.adapter.gateway
        if gateway is None:
            return True
        try:
            gateway.check(
                method,
                self.path,
                self.headers.get("Authorization"),
                self.client_address[0],
                self.identifier,
            )
        except access.DeniedError as denied:
            # handled: gateway denial sent as refusal response; returns False
            self.fail(
                denied.status,
                denied.body["error"],
                denied.body["category"],
                None,
                denied.headers,
            )
            return False
        return True

    def traced(self) -> contextlib.AbstractContextManager[None]:
        """The `request` span of this request, continuing the caller's trace.

        Returns:
            The span's context manager; a no-op one for the probes.
        """
        if self.path in PROBES:
            return contextlib.nullcontext()
        return tracing.TRACING.span(
            "request",
            {"http.request.method": self.command, "url.path": self.path},
            carrier=self.headers,
        )

    def log_message(
        self,
        format: str,  # noqa: A002 -- name fixed by BaseHTTPRequestHandler
        *args: Any,
    ) -> None:
        """Silences per-request logging.

        Args:
            format: Unused log format string.
            *args: Unused format arguments.
        """


class Responder(Exchange):
    """Handles the requests of one `Service` adapter."""

    def do_GET(self) -> None:
        """Serves the probes, health and schema endpoints."""
        with self.traced():
            if not self.identify() or not self.authorize("GET"):
                return
            with logs.Stamp.bind(request=self.identifier):
                self.probe()

    def probe(self) -> None:
        """Answers a GET for the probes, health and schema endpoints.

        The probes answer whatever the readiness; every other path, the
        unknown ones included, answers 503 while the service is not ready.
        """
        readiness = self.adapter.health()
        probe = Probe.routes.get(self.path, Missing)(exchange=self)
        if probe.gated and not readiness["ready"]:
            self.fail(
                503,
                "service is not ready",
                "not_ready",
                dict(readiness),
                {"Retry-After": "1"},
            )
            return
        probe.respond(readiness)

    def receive(self) -> bytes | None:
        """Reads the request body after checking its headers.

        Returns:
            The body, or None after an error response was sent for a wrong
            `Content-Type`, a missing, malformed or oversized
            `Content-Length`, an incomplete body, or a body not received
            within the request I/O timeout (408).
        """
        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().lower() != (
            "application/json"
        ):
            self.fail(415, "Content-Type must be application/json", "request")
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self.fail(411, "Content-Length is required", "request")
            return None
        try:
            length = int(raw_length)
        except ValueError:
            # handled: non-integer Content-Length answered with HTTP 400
            self.fail(400, "Content-Length must be an integer", "request")
            return None
        if length < 0 or length > self.adapter.payload:
            self.fail(
                413,
                f"request body exceeds {self.adapter.payload} bytes",
                "request",
            )
            return None
        return self.collect(length)

    def collect(self, length: int) -> bytes | None:
        """Reads exactly `length` bytes of body within the I/O timeout.

        Args:
            length: The declared `Content-Length`.

        Returns:
            The body, or None after a 408 (not received within the request
            I/O timeout) or a 400 (the connection ended early) was sent, or
            after the caller reset the connection (logged, nothing sent).
        """
        try:
            body = self.rfile.read(length)
        except TimeoutError:
            # handled: a body slower than the request I/O timeout gets a 408
            self.fail(408, "request body not received in time", "request")
            return None
        except OSError:
            # handled: the caller reset or broke the connection mid-body;
            # nobody is left to answer, so the connection is dropped
            logger.info("request body read failed")
            self.close_connection = True
            return None
        if len(body) != length:
            self.fail(400, "request body is incomplete", "request")
            return None
        return body

    def do_POST(self) -> None:
        """Scores a prediction request under the admission limit."""
        with self.traced():
            if not self.identify() or not self.authorize("POST"):
                return
            with logs.Stamp.bind(request=self.identifier):
                self.accept()

    def accept(self) -> None:
        """Routes a POST to scoring under the admission limit."""
        adapter = self.adapter
        if self.path not in serving.PREDICT_PATHS:
            self.fail(404, "not found", "request")
            return
        # Not `health`: draining takes the service out of rotation, but a
        # request accepted before the drain began is still finished.
        readiness = adapter.capacity.assess(adapter.readiness)
        if not readiness["ready"]:
            self.fail(
                503,
                "service is not ready",
                "not_ready",
                dict(readiness),
                {"Retry-After": "1"},
            )
            return
        # The body is read before a slot is taken: a client that sends it
        # slowly holds its own thread for the I/O timeout, never a slot.
        body = self.receive()
        if body is None:
            return
        try:
            with adapter.admission.admit():
                self.predict(body)
        except guard.OverloadedError as error:
            # handled: admission overload answered with HTTP 429 and Retry-After
            self.fail(
                429,
                str(error),
                error.category,
                None,
                {"Retry-After": "1"},
            )

    def predict(self, body: bytes) -> None:
        """Scores the request and answers it, mapping failures to statuses.

        The `ScmleError` family is answered by `settle`; what is left is an
        overflow (413), a malformed request (400) or a server defect (500).

        Args:
            body: The request body, already read.
        """
        try:
            self.settle(body)
        except OverflowError as error:
            # handled: overflow answered with HTTP 413
            self.fail(413, str(error), "request")
        except (KeyError, ValueError, TypeError) as error:
            # handled: malformed request answered with HTTP 400 naming the error
            self.fail(400, f"malformed request: {error}", "request")
        except Exception:
            logger.exception("internal serving failure")
            self.fail(500, "internal serving failure", "internal")

    def settle(self, body: bytes) -> None:
        """Scores the request, answering each `ScmleError` with its status.

        Args:
            body: The request body, already read.
        """
        try:
            self.answer(body)
        except guard.DeadlineError as error:
            # handled: scoring deadline exceeded answered with HTTP 504
            self.fail(504, str(error), error.category)
        except guard.UnreadyError as error:
            # handled: not-ready scorer answered with HTTP 503
            self.fail(503, str(error), error.category)
        except serving.MismatchError as error:
            # handled: schema change answered with HTTP 409 and details
            self.fail(409, str(error), error.category, error.details)
        except errors.OrderError:
            # ERR-20: a step called out of order inside the server was a
            # RuntimeError, answered 500 before it became an InputError;
            # it is still a server defect, not the caller's input.
            logger.exception("internal serving failure")
            self.fail(500, "internal serving failure", "internal")
        except errors.InputError as error:
            # ERR-20: these were ValueError or TypeError and answered 400
            # as malformed; the DataError branch below would make them 422,
            # which the service documents only for schema and policy.
            # handled: malformed request answered with HTTP 400
            self.fail(400, f"malformed request: {error}", "request")
        except errors.DataError as error:
            # Rows that break the schema are well-formed requests the
            # server cannot process: 422.
            # handled: data error answered with HTTP 422
            self.fail(422, str(error), error.category, error.details)
        except errors.ScmleError as error:
            # handled: any other scmle error answered with HTTP 400
            self.fail(400, str(error), error.category, error.details)

    def answer(self, body: bytes) -> None:
        """Parses and scores the request body and sends the answer.

        An error response is sent, and nothing is scored, when the body is
        not JSON. Other failures propagate to `settle` and `predict`.

        Args:
            body: The request body, already read.
        """
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as error:
            # handled: invalid JSON body answered with HTTP 400, documented
            self.fail(400, f"invalid JSON request: {error.msg}", "request")
            return
        adapter = self.adapter
        request = serving.Inquiry.parse(payload, adapter.batch)
        response = adapter.admission.run(lambda: adapter.score(request))
        response["request_id"] = self.identifier
        self.transmit(200, response)


class Probe(abc.ABC):
    """One GET endpoint of `Service`.

    Each subclass with a `path` registers itself under it; a path no
    subclass claims is answered by `Missing`.

    Attributes:
        routes: Each served path to its probe class.
        path: The path the probe answers.
        gated: Whether the probe answers only once the service is ready.
        exchange: The handler of the request being answered.
    """

    routes: ClassVar[dict[str, type[Probe]]] = {}
    path: ClassVar[str]
    gated: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a probe under its path, if it names one.

        Args:
            **kwargs: Passed to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        if "path" in vars(cls):
            Probe.routes[cls.path] = cls

    def __init__(self, exchange: Responder) -> None:
        """Binds the probe to the request handler.

        Args:
            exchange: The handler of the request being answered.
        """
        self.exchange = exchange

    @abc.abstractmethod
    def respond(self, readiness: dict[str, Any]) -> None:
        """Sends the answer.

        Args:
            readiness: The service's readiness report (`Service.health`).
        """


class Live(Probe):
    """`GET /livez`: 503 once the scoring workers are wedged."""

    path = "/livez"
    gated = False

    def respond(self, readiness: dict[str, Any]) -> None:
        """Sends whether the scoring workers are alive.

        Args:
            readiness: Unused; liveness does not depend on readiness.
        """
        del readiness
        adapter = self.exchange.adapter
        alive = adapter.capacity.alive()
        self.exchange.transmit(
            200 if alive else 503,
            {
                "status": "alive" if alive else "wedged",
                **adapter.admission.state(),
            },
        )


class Ready(Probe):
    """`GET /readyz`: 503 with `Retry-After` while not ready."""

    path = "/readyz"
    gated = False

    def respond(self, readiness: dict[str, Any]) -> None:
        """Sends the readiness report and the served model's identity.

        Args:
            readiness: The service's readiness report.
        """
        ready = readiness["ready"]
        self.exchange.transmit(
            200 if ready else 503,
            {**readiness, **self.exchange.adapter.identity()},
            None if ready else {"Retry-After": "1"},
        )


class Health(Probe):
    """`GET /health`: the served model's version and digests."""

    path = "/health"

    def respond(self, readiness: dict[str, Any]) -> None:
        """Sends the model version, model file digest, artifact digest, task.

        Args:
            readiness: Unused; the probe is gated on readiness.
        """
        del readiness
        adapter = self.exchange.adapter
        info = adapter.bundle.info
        self.exchange.transmit(
            200,
            {
                "status": "ok",
                "model_version": info.version,
                "model_sha256": info.files.get(
                    scmle.artifacts.bundle.MODEL_FILE, ""
                ),
                "artifact_digest": adapter.digest,
                "task": adapter.bundle.schema.task,
            },
        )


class Schema(Probe):
    """`GET /schema`: the input schema, the JSON schemas and the limits."""

    path = "/schema"

    def respond(self, readiness: dict[str, Any]) -> None:
        """Sends the schema, its digest, the request and response schemas.

        Args:
            readiness: Unused; the probe is gated on readiness.
        """
        del readiness
        adapter = self.exchange.adapter
        self.exchange.transmit(
            200,
            {
                "schema_version": serving.SCHEMA_VERSION,
                "schema": adapter.bundle.schema.encode(),
                "schema_digest": adapter.layout,
                "request_schema": serving.REQUEST_JSON_SCHEMA,
                "response_schema": serving.RESPONSE_JSON_SCHEMA,
                "limits": adapter.limits(),
                **adapter.identity(),
            },
        )


class Missing(Probe):
    """Any other GET path: 404 once the service is ready."""

    def respond(self, readiness: dict[str, Any]) -> None:
        """Refuses the unknown path.

        Args:
            readiness: Unused; the probe is gated on readiness.
        """
        del readiness
        self.exchange.fail(404, "not found", "request")
