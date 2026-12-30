"""Live checks of a deployed service: health, schema, inference, security.

The checks take a ``fetch`` function so the same code runs against a real
HTTPS endpoint (`Transport`) and against recorded responses in tests. Each
check returns a `Check` that names the environment, the source commit
and the container digest it was run for, and the digest of the exchange it is
based on, so the promotion gate can refuse evidence that belongs to another
build.

What passing means: the recorded or live answers had the documented shape and
values. It does not mean the service is correct for every input, secure
against every attack, or that a recorded transcript came from a real cloud.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import hashlib
import http
import json
import logging
from typing import Any
from typing import ClassVar
import urllib.error
import urllib.parse
import urllib.request

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import serving
from scmle.deploy import parity

logger = logging.getLogger(__name__)

CHECK_NAMES = ("health", "schema", "inference", "security")
LOOPBACK = ("localhost", "127.0.0.1", "::1")
DENIED = (http.HTTPStatus.UNAUTHORIZED, http.HTTPStatus.FORBIDDEN)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Response:
    """One HTTP answer: status, headers (lower-case names) and body.

    Attributes:
        status: HTTP status code.
        headers: Response headers, with lower-case names.
        body: Raw response body.
    """

    status: int
    headers: Mapping[str, str]
    body: bytes

    def json(self) -> dict[str, Any]:
        """Parses the body as JSON.

        Returns:
            The body as a JSON object, or an empty dict if it is not one.
        """
        try:
            value = json.loads(self.body)
        except (ValueError, UnicodeError):
            # handled: documented: empty dict when body not JSON
            return {}
        return value if isinstance(value, dict) else {}


Fetch = Callable[[str, str, Mapping[str, str], bytes | None], Response]
"""``fetch(method, path, headers, body) -> Response``."""


DIGESTS = ("evidence", "container", "model")
"""The digests a check binds, under `digests`."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """The outcome of one check, bound to the build it ran against.

    Attributes:
        name: Check name (one of `CHECK_NAMES`).
        passed: Whether the check found no problem.
        problems: What the check found wrong; empty if it passed.
        digests: `evidence` (the HTTP exchanges the result rests on),
            `container` (the image checked) and `model` (the model checked).
        environment: Environment the check ran against.
        commit: Source commit of the build checked.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    name: str
    passed: bool
    problems: tuple[str, ...]
    digests: Mapping[str, str]
    environment: str
    commit: str

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record at the current version.

        Returns:
            A dict of all fields, with `problems` as a list, and the
            `schema_version`.
        """
        record = dataclasses.asdict(self)
        record["problems"] = list(self.problems)
        record["digests"] = dict(self.digests)
        record[records.KEY] = self.current
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Check":
        """Rebuilds a result from `encode`.

        Args:
            record: A record produced by `encode`.

        Returns:
            The result.

        Raises:
            ConfigError: If the record's fields are not exactly the result's.
            InputError: If the version is not the current one.
        """
        values = records.Version(cls.current, "check").load(record)
        del values[records.KEY]
        names = {f.name for f in dataclasses.fields(cls)}
        if set(values) != names or set(values["digests"]) != set(DIGESTS):
            raise errors.ConfigError("unexpected or missing check fields")
        values["problems"] = tuple(values["problems"])
        values["digests"] = dict(values["digests"])
        return cls(**values)

    @classmethod
    def finish(
        cls, name: str, target: "Target", wire: "Recorder", problems: list[str]
    ) -> "Check":
        """Builds the result of one check.

        Args:
            name: Check name.
            target: What the check was run for.
            wire: The recorder holding the check's exchanges.
            problems: What the check found wrong.

        Returns:
            A result that passes exactly when ``problems`` is empty.
        """
        return cls(
            name=name,
            passed=not problems,
            problems=tuple(problems),
            digests={
                "evidence": wire.digest(),
                "container": target.container_digest,
                "model": target.model_digest,
            },
            environment=target.environment,
            commit=target.source_commit,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """What the checks are run for.

    Attributes:
        environment: Environment name.
        source_commit: Source commit of the build.
        container_digest: Digest of the deployed image.
        model_digest: Digest of the deployed model.
        token: Bearer token of a caller allowed to use the service.
        base_url: Base URL of the service.
        read_only_token: Token of a caller that must not reach `/predict`; None
            skips that check.
    """

    environment: str
    source_commit: str
    container_digest: str
    model_digest: str
    token: str
    base_url: str = "https://localhost"
    read_only_token: str | None = None


class Recorder:
    """Wraps ``fetch`` and keeps a digest of every exchange.

    Attributes:
        fetch: The wrapped request function.
        exchanges: One record per request made so far.
    """

    def __init__(self, fetch: Fetch) -> None:
        """Starts with no exchanges.

        Args:
            fetch: The request function to wrap.
        """
        self.fetch = fetch
        self.exchanges: list[dict[str, Any]] = []

    def call(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
    ) -> Response:
        """Sends a request and remembers what came back (never the token).

        Args:
            method: HTTP method.
            path: Request path.
            headers: Request headers; none if None.
            body: Request body; none if None.

        Returns:
            The response.
        """
        response = self.fetch(method, path, dict(headers or {}), body)
        self.exchanges.append(
            {
                "method": method,
                "path": path,
                "status": response.status,
                "response_sha256": hashlib.sha256(response.body).hexdigest(),
            }
        )
        return response

    def digest(self) -> str:
        """Digests the exchanges so far.

        Returns:
            `sha256:` followed by the hex SHA-256 of the recorded method, path,
            status and response hash of every exchange.
        """
        payload = json.dumps(self.exchanges, sort_keys=True).encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Session:
    """The four live checks of one target through one request function.

    Attributes:
        fetch: The request function.
        target: What the checks are run for.
    """

    fetch: Fetch
    target: Target

    @staticmethod
    def bearer(token: str | None) -> dict[str, str]:
        """Builds the Authorization header for ``token``, or none.

        Args:
            token: The bearer token, or None.

        Returns:
            A one-entry header dict, or an empty dict if ``token`` is None.
        """
        return {} if token is None else {"Authorization": f"Bearer {token}"}

    @classmethod
    def prepare(cls, token: str | None) -> dict[str, str]:
        """Builds the headers of a JSON request.

        Args:
            token: The bearer token, or None for an anonymous request.

        Returns:
            A dict with the JSON content type and, if given, the
            Authorization header.
        """
        return {"Content-Type": "application/json", **cls.bearer(token)}

    def probe(self) -> Check:
        """Checks `/livez`, `/readyz` and `/health` and the model identity.

        Returns:
            The result; it fails if `/livez` or `/readyz` does not answer 200
            or the service is not ready, `/health` is not ok, or the reported
            artifact digest is not the target's model digest.
        """
        target = self.target
        wire = Recorder(self.fetch)
        problems: list[str] = []
        live = wire.call("GET", "/livez")
        if live.status != http.HTTPStatus.OK:
            problems.append(f"/livez answered {live.status}")
        ready = wire.call("GET", "/readyz")
        body = ready.json()
        if ready.status != http.HTTPStatus.OK or body.get("ready") is not True:
            problems.append(f"/readyz answered {ready.status} and is not ready")
        health = wire.call("GET", "/health", self.bearer(target.token))
        info = health.json()
        if health.status != http.HTTPStatus.OK or info.get("status") != "ok":
            problems.append(f"/health answered {health.status}")
        elif info.get("artifact_digest") != target.model_digest:
            problems.append(
                "the service runs a different model than the release"
            )
        return Check.finish("health", target, wire, problems)

    def inspect(self) -> Check:
        """Checks that `/schema` serves the contract, digest and model identity.

        Returns:
            The result; it fails if `/schema` does not answer 200, lacks a
            schema version, digest or request/response schema, or names a
            different model digest.
        """
        target = self.target
        wire = Recorder(self.fetch)
        problems: list[str] = []
        reply = wire.call("GET", "/schema", self.bearer(target.token))
        body = reply.json()
        if reply.status != http.HTTPStatus.OK:
            problems.append(f"/schema answered {reply.status}")
        else:
            problems.extend(
                f"/schema lacks {key}"
                for key in (
                    "schema_version",
                    "schema_digest",
                    "request_schema",
                    "response_schema",
                )
                if key not in body
            )
            if body.get("artifact_digest") != target.model_digest:
                problems.append("/schema names a different model digest")
        return Check.finish("schema", target, wire, problems)

    def infer(self, golden: parity.Goldens, expected: dict[str, Any]) -> Check:
        """Checks that the golden records score within the declared bound.

        Args:
            golden: The golden records and their cross-environment
                tolerances.
            expected: The reference predictions and probabilities to compare
                with.

        Returns:
            The result; it fails if `/predict` does not answer 200, the
            response lacks required keys, the scores differ beyond the bound,
            or the answering model is not the target's.
        """
        target = self.target
        wire = Recorder(self.fetch)
        problems: list[str] = []
        request = json.dumps({"records": golden.records}).encode()
        reply = wire.call(
            "POST", "/predict", self.prepare(target.token), request
        )
        body = reply.json()
        if reply.status != http.HTTPStatus.OK:
            problems.append(f"/predict answered {reply.status}")
            return Check.finish("inference", target, wire, problems)
        missing = [k for k in serving.RESPONSE_KEYS if k not in body]
        if missing:
            problems.append(f"response lacks {missing}")
        else:
            report = parity.Parity.compare(
                expected,
                body["predictions"],
                body["probabilities"],
                golden.environment,
            )
            problems.extend(report.mismatches)
        if body.get("artifact_digest") != target.model_digest:
            problems.append("the answering model is not the released model")
        return Check.finish("inference", target, wire, problems)

    def breach(self) -> Check:
        """Checks that anonymous and forged callers are refused, over TLS.

        Returns:
            The result; it fails if the service is reached over plain HTTP
            outside loopback, a request without a token or with a forged
            token is not answered 401 or 403 or leaks a traceback, a 401
            lacks a WWW-Authenticate header, or the read-only token (when
            given) is not answered 403 on `/predict`.
        """
        target = self.target
        wire = Recorder(self.fetch)
        problems: list[str] = []
        host = urllib.parse.urlparse(target.base_url)
        if host.scheme != "https" and host.hostname not in LOOPBACK:
            problems.append("the service is not reached over HTTPS")
        request = json.dumps({"records": []}).encode()
        for label, token in (
            ("no token", None),
            ("forged token", "forged.token.x"),
        ):
            reply = wire.call("POST", "/predict", self.prepare(token), request)
            if reply.status not in DENIED:
                problems.append(
                    f"/predict with {label} answered {reply.status}"
                )
            if b"Traceback" in reply.body:
                problems.append(f"the refusal with {label} leaks a traceback")
        anonymous = wire.call("GET", "/schema")
        if anonymous.status not in DENIED:
            problems.append(
                f"/schema without a token answered {anonymous.status}"
            )
        challenge = wire.call("POST", "/predict", self.prepare(None), request)
        if (
            challenge.status == http.HTTPStatus.UNAUTHORIZED
            and "www-authenticate" not in {k.lower() for k in challenge.headers}
        ):
            problems.append("a 401 carries no WWW-Authenticate header")
        if target.read_only_token is not None:
            scoped = wire.call(
                "POST",
                "/predict",
                self.prepare(target.read_only_token),
                request,
            )
            if scoped.status != http.HTTPStatus.FORBIDDEN:
                problems.append(
                    f"a read-only token reached /predict: {scoped.status}"
                )
        return Check.finish("security", target, wire, problems)

    def check(
        self, golden: parity.Goldens, expected: dict[str, Any]
    ) -> list[Check]:
        """Runs the four checks in order; a failing one does not stop the rest.

        Args:
            golden: The golden records and their cross-environment
                tolerances.
            expected: The reference predictions and probabilities for the
                inference check.

        Returns:
            The health, schema, inference and security results, in that
            order.
        """
        results = [
            self.probe(),
            self.inspect(),
            self.infer(golden, expected),
            self.breach(),
        ]
        logger.info(
            "ran the live checks: %d of %d passed",
            sum(item.passed for item in results),
            len(results),
        )
        return results


class Stopper(urllib.request.HTTPRedirectHandler):
    """Redirects are answers, not something to follow with a token."""

    def redirect_request(
        self, *arguments: Any, **keywords: Any
    ) -> None:  # handled: a no-op override, so urllib returns the redirect
        """Refuses to follow a redirect, so the caller gets the response.

        Args:
            *arguments: Ignored.
            **keywords: Ignored.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Transport:
    """A `Fetch` over HTTP(S) to one service; redirects are not followed.

    Attributes:
        root: Base URL of the service, without a trailing slash.
        timeout: Seconds to wait for each request.
        opener: The opener that refuses redirects.
    """

    root: str
    timeout: float
    opener: urllib.request.OpenerDirector

    @classmethod
    def open(cls, url: str, timeout: float = 30.0) -> "Transport":
        """Builds the transport for a service.

        Args:
            url: Absolute http(s) URL of the service.
            timeout: Seconds to wait for each request.

        Returns:
            The transport; HTTP error statuses are returned as responses,
            not raised.

        Raises:
            ConfigError: If the URL is not an absolute http(s) URL.
        """
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            logger.debug("refused a base URL that is not absolute http(s)")
            raise errors.ConfigError("base_url must be an absolute http(s) URL")
        return cls(
            root=url.rstrip("/"),
            timeout=timeout,
            opener=urllib.request.build_opener(Stopper),
        )

    def __call__(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | None,
    ) -> Response:
        """Sends one request to the service.

        Args:
            method: HTTP method.
            path: Request path, appended to the base URL.
            headers: Request headers.
            body: Request body, or None.

        Returns:
            The response, with lower-case header names. A non-2xx status is
            returned, not raised.
        """
        request = urllib.request.Request(  # noqa: S310 -- root was checked to be http(s) in open
            self.root + path, data=body, headers=dict(headers), method=method
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as reply:  # nosec B310
                return Response(
                    status=reply.status,
                    headers={k.lower(): v for k, v in reply.headers.items()},
                    body=reply.read(),
                )
        except urllib.error.HTTPError as error:
            # handled: HTTP error returned as Response with status
            return Response(
                status=error.code,
                headers={k.lower(): v for k, v in error.headers.items()},
                body=error.read(),
            )
