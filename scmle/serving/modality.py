"""Reference HTTP serving for signed experimental modality packages.

The core package does not guess how an arbitrary document, image, audio file,
video container, graph, or geospatial object should be decoded. A caller-owned
``Decoder`` makes that trust boundary explicit while this module
provides the same bounded, inspectable HTTP surface as tabular serving. The
decoder turns a request's raw payload (file contents carried in JSON) into
samples, and a `Scorer` scores them: the kinds path's `kinds.package.Model`,
which featurises them through the preparer it was trained from.
"""

from __future__ import annotations

import abc
import functools
from http import server
import json
import logging
import threading
from typing import Any
from typing import ClassVar
from typing import Protocol
from typing import TYPE_CHECKING

import numpy

from scmle.contracts import errors
from scmle.contracts import serving
from scmle.inference import guard
from scmle.security import access

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

MAX_MODALITY_REQUEST_BYTES = 16 * 1024 * 1024
MAX_MODALITY_REQUEST_SAMPLES = 10_000


class Scorer(Protocol):
    """A verified modality package that predicts from decoded samples.

    The kinds path's `kinds.package.Model` is one: it turns samples into
    feature rows through the preparer it was trained from and scores them
    with the signed bundle.
    """

    @property
    def report(self) -> str | None:
        """Digest of a verified report of the run, or None."""
        ...

    @property
    def names(self) -> tuple[str, ...]:
        """The feature names the package reads."""
        ...

    @property
    def modality(self) -> str:
        """The serialized modality of the package."""
        ...

    @property
    def digest(self) -> str:
        """The SHA-256 digest that identifies the package."""
        ...

    def predict(self, samples: Sequence[Any]) -> Any:
        """Predicts a label per sample.

        Args:
            samples: The decoded samples.

        Returns:
            One label per sample.
        """
        ...

    def predict_proba(self, samples: Sequence[Any]) -> Any:
        """Predicts class probabilities per sample.

        Args:
            samples: The decoded samples.

        Returns:
            One row of class probabilities per sample.
        """
        ...

    def health(self) -> Mapping[str, object]:
        """Machine-readable evidence that the package is verified."""
        ...


class Decoder(abc.ABC):
    """Decodes one request payload into caller-owned modality samples."""

    @abc.abstractmethod
    def decode(self, payload: object) -> tuple[Any, ...]:
        """Decodes and validates a JSON payload into finite sample objects.

        Args:
            payload: The parsed JSON request body.

        Returns:
            The decoded samples, one object per sample.
        """

    @abc.abstractmethod
    def schema(self) -> dict[str, object]:
        """Describes the decoder's input contract as JSON evidence.

        Returns:
            A JSON-serializable description of the accepted input.
        """


class Service:
    """Serves a verified modality predictor over a bounded HTTP reference API.

    Endpoints are ``GET /livez``, ``GET /readyz``, ``GET /health``,
    ``GET /schema``, and ``POST /predict`` with ``{"samples": ...}``. The
    predictor is verified when it is loaded, so the service is ready once
    constructed; the warm-up step is recorded as skipped because a caller-owned
    decoder has no synthetic sample. At most 8 requests run at once (429
    beyond) and a scoring call past 30 seconds answers 504; while it still
    runs ``/readyz`` and ``/predict`` answer 503, and `guard.STRIKES`
    timeouts in a row make ``/livez`` answer 503. Every response
    carries the schema version and the package digest, which doubles as the
    model version because modality packages carry no separate label.
    Authentication, TLS, transport-specific decoding, and operational paging
    remain deployment-owner responsibilities.
    """

    def __init__(
        self,
        predictor: Scorer,
        decoder: Decoder,
        host: str = "127.0.0.1",
        port: int = 0,
        payload: int = MAX_MODALITY_REQUEST_BYTES,
        batch: int = MAX_MODALITY_REQUEST_SAMPLES,
        audited: bool = False,
    ) -> None:
        """Binds a verified predictor and an explicit sample decoder.

        Marks the verify, load and warm-up steps complete at once. Sets the
        admission limits to 8 requests in flight and a 30 second scoring
        time. Authentication is added with `protect`, and `start`
        refuses a non-loopback ``host`` without one.

        Args:
            predictor: The verified modality package (`Scorer`).
            decoder: Caller-owned decoder for request payloads.
            host: Interface to bind.
            port: Port to bind; 0 picks a free port.
            payload: Largest accepted request body, in bytes.
            batch: Largest accepted number of samples per request.
            audited: Whether to enable the
                production-boundary mode, in which the predictor must carry
                the digest of a verified, identity-matching signed report
                (`Scorer.report`). The deleted modality lifecycle set one;
                no `kinds.package.Model` does yet, so audited serving
                refuses every package until a run report is bound.

        Raises:
            ValueError: If a request bound is below 1, or
                `audited` is set and the predictor carries
                no report digest.
        """
        if payload < 1 or batch < 1:
            raise errors.InputError("request bounds must be positive")
        self.gateway: access.Gateway | None = None
        if audited and (predictor.report is None):
            raise errors.InputError(
                "release-bound serving requires a verified lifecycle report"
            )
        self.predictor = predictor
        self.decoder = decoder
        self.host = host
        self.port = port
        self.payload = payload
        self.batch = batch
        self.audited = audited
        self.admission = guard.Admission(8, 30.0)
        self.readiness = guard.Readiness()
        for step in guard.STEPS[:2]:
            self.readiness.begin(step)
            self.readiness.complete(step, "verified when the predictor loaded")
        self.readiness.begin(guard.Phase.WARMING)
        self.readiness.complete(
            guard.Phase.WARMING, "skipped: the decoder is owned by the caller"
        )
        self.httpd: server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def protect(self, gateway: access.Gateway | None) -> None:
        """Sets the gateway that guards every request except the probes.

        Args:
            gateway: Authenticates, authorizes, rate-limits and audits
                requests (`GET /livez` and `GET /readyz` stay public); None
                removes authentication.
        """
        self.gateway = gateway

    @property
    def address(self) -> str:
        """The base URL of the running server.

        Raises:
            ScmleError: If the server is not running.
        """
        if self.httpd is None:
            raise errors.ScmleError("server is not running")
        return f"http://{self.host}:{self.httpd.server_address[1]}"

    @property
    def digest(self) -> str:
        """The `sha256:` digest of the verified model package."""
        return "sha256:" + self.predictor.digest

    def response(self, payload: object) -> dict[str, object]:
        """Decodes samples and returns predictions with their probabilities.

        The predictor is read-only, so concurrent calls run in parallel.

        Args:
            payload: The parsed JSON request body.

        Returns:
            The response body: schema and model versions, the package
            digest, modality, predictions and probabilities as lists, the
            sample count, and the verification flags.

        Raises:
            ValueError: If the decoder returns no samples.
            OverflowError: If there are more samples than `batch`.
                Errors raised by the decoder or the predictor also
                propagate.
        """
        samples = self.decoder.decode(payload)
        if not samples:
            raise errors.InputError("samples must not be empty")
        if len(samples) > self.batch:
            raise OverflowError(
                f"request contains more than {self.batch} samples"
            )
        predictions = self.predictor.predict(samples)
        probabilities = self.predictor.predict_proba(samples)
        return {
            "schema_version": serving.SCHEMA_VERSION,
            "model_version": self.digest,
            "artifact_digest": self.digest,
            "modality": self.predictor.modality,
            "predictions": numpy.asarray(predictions).tolist(),
            "probabilities": numpy.asarray(probabilities).tolist(),
            "sample_count": len(samples),
            "package_verified": True,
            "lifecycle_report_verified": (self.predictor.report is not None),
            "lifecycle_report_digest": self.predictor.report,
        }

    def gate(self) -> tuple[int, Mapping[str, object]]:
        """Answers the readiness gate in front of `/predict`.

        Returns:
            The status and body: 503 and the readiness state while not ready,
            including while a timed-out call still runs (SRV-1); 200 and an
            empty body when ready: go on and score.
        """
        state = self.readiness.assess(self.admission)
        if state["ready"]:
            return 200, {}
        return 503, {
            "error": "service is not ready",
            "category": "not_ready",
            "details": dict(state),
        }

    def start(self) -> None:
        """Binds the socket and serves in a daemon thread.

        A non-loopback host without a gateway is refused with a
        `ConfigError` by `access.Address.insist`.

        Raises:
            ScmleError: If the server is already running.
        """
        if self.httpd is not None:
            raise errors.ScmleError("server is already running")
        handler = functools.partial(Responder, adapter=self)
        logger.info("starting the modality reference server")
        access.Address(host=self.host).insist(self.gateway)
        self.httpd = server.ThreadingHTTPServer((self.host, self.port), handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        """Shuts down the server, joins its thread and closes the pool."""
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.admission.close()
        self.httpd = None
        self.thread = None


class RejectedError(Exception):
    """Raised when a request is refused with a client-error status.

    Attributes:
        status: The HTTP status code to answer with.
    """

    def __init__(self, status: int, message: str) -> None:
        """Creates the error.

        Args:
            status: The HTTP status code to answer with.
            message: Explanation sent to the caller.
        """
        super().__init__(message)
        self.status = status


class Endpoint(abc.ABC):
    """One GET endpoint of the modality reference server.

    Each subclass with a `path` registers itself under it; a path no
    subclass claims is answered by `Missing`.

    Attributes:
        routes: Each served path to its endpoint class.
        path: The path the endpoint answers.
        adapter: The serving adapter whose state answers the request.
    """

    routes: ClassVar[dict[str, type[Endpoint]]] = {}
    path: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an endpoint under its path, if it names one.

        Args:
            **kwargs: Passed to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        if "path" in vars(cls):
            Endpoint.routes[cls.path] = cls

    def __init__(self, adapter: Service) -> None:
        """Binds the endpoint to its adapter.

        Args:
            adapter: The serving adapter that answers the request.
        """
        self.adapter = adapter

    @abc.abstractmethod
    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Builds the response.

        Returns:
            The HTTP status and the JSON body.
        """


class Live(Endpoint):
    """`GET /livez`: 503 once `guard.STRIKES` calls in a row timed out."""

    path = "/livez"

    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Reports whether the scoring workers are alive.

        Returns:
            200 and `alive`, or 503 and `wedged`, with the admission state.
        """
        admission = self.adapter.admission
        alive = admission.alive
        return 200 if alive else 503, {
            "status": "alive" if alive else "wedged",
            **admission.state(),
        }


class Ready(Endpoint):
    """`GET /readyz`: 503 while not ready or a timed-out call still runs."""

    path = "/readyz"

    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Reports the readiness state and the package digest.

        Returns:
            200 when ready, else 503, with the readiness state.
        """
        adapter = self.adapter
        state = adapter.readiness.assess(adapter.admission)
        return 200 if state["ready"] else 503, {
            **state,
            "artifact_digest": adapter.digest,
        }


class Health(Endpoint):
    """`GET /health`: the package's evidence that it is verified."""

    path = "/health"

    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Reports the predictor's health evidence.

        Returns:
            200 and the health evidence with the package digest.
        """
        adapter = self.adapter
        return 200, {
            **adapter.predictor.health(),
            "artifact_digest": adapter.digest,
        }


class Schema(Endpoint):
    """`GET /schema`: the decoder's input contract and the feature names."""

    path = "/schema"

    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Describes the accepted input.

        Returns:
            200 and the schema version, modality, decoder contract and
            feature names.
        """
        adapter = self.adapter
        return 200, {
            "schema_version": serving.SCHEMA_VERSION,
            "modality": adapter.predictor.modality,
            "decoder": adapter.decoder.schema(),
            "feature_names": list(adapter.predictor.names),
        }


class Missing(Endpoint):
    """Any other GET path: 404."""

    def answer(self) -> tuple[int, Mapping[str, object]]:
        """Refuses the unknown path.

        Returns:
            404 and an error body.
        """
        return 404, {"error": "not found"}


class Responder(server.BaseHTTPRequestHandler):
    """Handles one modality reference-server request.

    Attributes:
        adapter: The serving adapter whose predictor, gateway and limits
            answer the requests.
    """

    def __init__(self, *args: Any, adapter: Service, **kwargs: Any) -> None:
        """Binds the handler to its adapter and handles the request.

        Args:
            *args: The request, client address and server that the socket
                server passes to every handler.
            adapter: The serving adapter that answers the request.
            **kwargs: Further keyword arguments of the base handler.
        """
        self.adapter = adapter
        super().__init__(*args, **kwargs)

    def identify(self) -> tuple[str, str | None]:
        """Resolves the request ID of the current request.

        Returns:
            The caller's `X-Request-ID` when it is valid, else a new
            server ID, and an error message when the caller's ID was
            invalid (None otherwise).
        """
        caller = self.headers.get("X-Request-ID")
        if caller is None:
            return guard.Ticket.mint(), None
        if guard.Ticket.wellformed(caller):
            return caller, None
        return (
            guard.Ticket.mint(),
            (
                "X-Request-ID must be 1-128 ASCII characters from "
                "A-Z, a-z, 0-9, '.', '_', ':', or '-': request rejected"
            ),
        )

    def transmit(
        self,
        status: int,
        payload: Mapping[str, object],
        request_id: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Sends a JSON response with safe reference-server headers.

        Args:
            status: HTTP status code.
            payload: Response body; `request_id` is added to it.
            request_id: The ID echoed in the body and header.
            headers: Extra response headers.
        """
        body = json.dumps({**payload, "request_id": request_id}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Request-ID", request_id)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def authorized(self, method: str, request_id: str) -> bool:
        """Applies the gateway; answers a refusal with a safe body.

        Args:
            method: The HTTP method.
            request_id: The ID of the current request.

        Returns:
            True when the request may proceed (no gateway, or the
            gateway accepted it); False after a refusal was sent.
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
                request_id,
            )
        except access.DeniedError as denied:
            # handled: denied response sent to client
            self.transmit(
                denied.status, denied.body, request_id, denied.headers
            )
            return False
        return True

    def screen(self, method: str) -> str | None:
        """Resolves the request ID and applies the gateway.

        Args:
            method: The HTTP method.

        Returns:
            The request ID when the request may proceed; None after a 400
            for an invalid `X-Request-ID` or a gateway refusal was sent.
        """
        request_id, identity_error = self.identify()
        if identity_error is not None:
            self.transmit(
                400,
                {"error": identity_error, "category": "request"},
                request_id,
            )
            return None
        if not self.authorized(method, request_id):
            return None
        return request_id

    def do_GET(self) -> None:
        """Serves the probes, health and decoder-schema endpoints.

        An invalid `X-Request-ID` is answered with 400, a refused
        gateway check with its own status, and any other path
        with 404.
        """
        request_id = self.screen("GET")
        if request_id is None:
            return
        endpoint = Endpoint.routes.get(self.path, Missing)(adapter=self.adapter)
        status, body = endpoint.answer()
        self.transmit(status, body, request_id)

    def receive(self) -> object:
        """Reads and parses the JSON body after checking its headers.

        Returns:
            The parsed JSON request body.

        Raises:
            RejectedError: If the `Content-Type` is not JSON (415),
                `Content-Length` is missing (411) or not an integer (400),
                the body is incomplete (400) or is not valid JSON (400).
            OverflowError: If `Content-Length` is negative or above the
                limit.
        """
        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().lower() != (
            "application/json"
        ):
            raise RejectedError(415, "Content-Type must be application/json")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RejectedError(411, "Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError as error:
            raise RejectedError(
                400, "Content-Length must be an integer"
            ) from error
        if length < 0 or length > self.adapter.payload:
            raise OverflowError(
                f"request body exceeds {self.adapter.payload} bytes"
            )
        body = self.rfile.read(length)
        if len(body) != length:
            raise RejectedError(400, "request body is incomplete")
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise RejectedError(
                400, f"invalid JSON request: {error.msg}"
            ) from error

    def do_POST(self) -> None:
        """Decodes and scores a bounded prediction request.

        Only `POST /predict` is served; another path gets 404 and a
        refused gateway check gets its own status. Failures are
        answered with an error response (415, 411, 400, 413, 422,
        429, 504 or 500 as appropriate) and not propagated; while a
        timed-out call still runs the replica is not ready and answers 503.
        """
        request_id = self.screen("POST")
        if request_id is None:
            return
        if self.path != "/predict":
            self.transmit(404, {"error": "not found"}, request_id)
            return
        adapter = self.adapter
        status, refusal = adapter.gate()
        if refusal:
            self.transmit(status, dict(refusal), request_id)
            return
        try:
            payload = self.receive()
            with adapter.admission.admit():
                response = adapter.admission.run(
                    lambda: adapter.response(payload)
                )
            self.transmit(200, response, request_id)
        except RejectedError as rejected:
            # handled: error response sent to client
            self.transmit(
                rejected.status,
                {"error": str(rejected), "category": "request"},
                request_id,
            )
        except guard.OverloadedError as error:
            # handled: 429 response sent
            self.transmit(
                429,
                {"error": str(error), "category": error.category},
                request_id,
            )
        except guard.DeadlineError as error:
            # handled: 504 response sent
            self.transmit(
                504,
                {"error": str(error), "category": error.category},
                request_id,
            )
        except OverflowError as error:
            # handled: 413 response sent
            self.transmit(
                413,
                {"error": str(error), "category": "request"},
                request_id,
            )
        except (TypeError, ValueError) as error:
            # handled: 422 response sent
            self.transmit(
                422,
                {
                    "error": f"invalid modality samples: {error}",
                    "category": "samples",
                },
                request_id,
            )
        except Exception:  # noqa: BLE001 -- last boundary: answer with a 500
            # handled: 500 response sent
            self.transmit(
                500,
                {
                    "error": "internal modality serving failure",
                    "category": "internal",
                },
                request_id,
            )

    def log_message(
        self,
        format: str,  # noqa: A002 -- name fixed by BaseHTTPRequestHandler
        *args: Any,
    ) -> None:
        """Suppresses per-request reference-server logging.

        Args:
            format: Unused log format string.
            *args: Unused format arguments.
        """


__all__ = ["Decoder", "Scorer", "Service"]
