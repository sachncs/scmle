"""Talking to the demo's services: processes, HTTP, the store and the sink."""

from collections.abc import Mapping
from collections.abc import MutableMapping
import dataclasses
import http
import json
import logging
import os
import pathlib
import select
import socket
import statistics
import subprocess  # nosec B404 - runs the generated serve.py and ps
import sys
import time
from typing import Any
from typing import NoReturn
import urllib.error
import urllib.request

import pandas

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.deploy import mocks
from scmle.rehearsal.demo import fixture
from scmle.security import tokens
from scmle.serving import runtime

logger = logging.getLogger(__name__)

# The directory holding this `scmle` package: client.py sits in
# scmle/rehearsal/demo, three levels below it.
SOURCE = pathlib.Path(__file__).resolve().parents[3]
# Seconds `Child.stop` waits for a terminated service to exit, and again after
# killing it: one and a half times the 10 s grace `docker stop` gives a
# container. `Child.launch` sets the linger to 0 (`serving.runtime.LINGER`): no
# readiness router sends to a local process, so there is nothing to wait out,
# and the default linger (`serving.runtime.WINDOW`, 36 s) would outlast this
# wait and get the service killed. With no linger a stopped service only
# drains its requests in flight, and the demo stops idle services.
HALT_SECONDS = 15.0
# Seconds one `/readyz` poll may take. The answer is a snapshot read under a
# lock; launch to a 200 at `/readyz` of the golden service took at most
# 1.27 s in 10 runs at load average 64 to 72 on a shared 12-core machine
# (tests/unit/test_serving_unready.py), so 2 s bounds a poll with a margin
# of about half that worst case.
POLL_SECONDS = 2.0
# Seconds between `/readyz` polls: resolves the startup time to 0.2 s, a
# sixth of the 1.27 s measured above, at five requests a second.
INTERVAL_SECONDS = 0.2
# The `/readyz` phase of a service whose verify, load or warm-up failed
# (`inference.guard.Phase.FAILED`); it stays alive and never turns ready.
FAILED = "failed"
# Characters of stderr carried by `Child.unready`'s error: the tail that
# holds the traceback of a failed load, short enough to read in a transcript.
TAIL = 800
# Seconds `Child.drain` keeps reading a stopped service's stderr for an end of
# file that a descendant still holding the pipe would delay. Everything the dead
# service wrote already sits in the pipe and reads at once; the wait only
# lets a child that is itself exiting close its end. Five `/readyz` polls
# (5 x INTERVAL_SECONDS): a measured startup is 1.27 s, so a reader that
# stops after 1 s gives up only on a descendant that outlives its parent.
DRAIN_SECONDS = 5 * INTERVAL_SECONDS
# Bytes asked of the pipe per read: one 64 KiB pipe buffer (Linux and macOS
# default), so a full buffer drains in one call.
CHUNK = 65536


# Fraction of the sorted timings at each latency percentile `measure` reports.
PERCENTILES = {"p50_ms": 0.50, "p95_ms": 0.95, "p99_ms": 0.99}
# Signal kind of a metric named with each prefix; any other name is drift.
INDICATORS = {
    "latency": observability.Indicator.LATENCY,
    "memory": observability.Indicator.MEMORY,
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Child:
    """A service process the demo started, and how to stop and read it.

    Attributes:
        process: The running process; its stderr is piped when `launch`
            started it.
    """

    process: subprocess.Popen[bytes]

    @staticmethod
    def anchor(environ: Mapping[str, str]) -> dict[str, str]:
        """Copies an environment so a child imports this process's `scmle`.

        A child Python started from another directory (a service folder, say)
        otherwise resolves `scmle` through its own path: an installed copy or
        an inherited `PYTHONPATH` that may hold different code from the
        harness that drives it. Putting `SOURCE` first on `PYTHONPATH` makes
        the child run the same code.

        Args:
            environ: The environment to copy.

        Returns:
            A copy of `environ` whose `PYTHONPATH` starts with `SOURCE`.
        """
        inherited = environ.get("PYTHONPATH", "")
        paths = [str(SOURCE), *(p for p in inherited.split(os.pathsep) if p)]
        return {**environ, "PYTHONPATH": os.pathsep.join(paths)}

    @staticmethod
    def unused() -> int:
        """Finds a free local TCP port to launch a service on.

        Returns:
            A port on 127.0.0.1 that was free when probed.
        """
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    @classmethod
    def launch(
        cls, folder: pathlib.Path, port: int, environment: str = "production"
    ) -> "Child":
        """Starts a generated `serve.py` as the container would.

        `SCMLE_TRUSTED` is removed from the environment, the published demo
        key is allowed, the linger is 0 (see `HALT_SECONDS`), and the service
        imports this process's `scmle` (`anchor`).

        Args:
            folder: Service folder holding `serve.py`.
            port: Local port to listen on, on 127.0.0.1.
            environment: Value of `SCMLE_ENV` for the service.

        Returns:
            The running service; its stderr is piped and its stdout discarded.
        """
        env = {
            **cls.anchor(os.environ),
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "SCMLE_ENV": environment,
            "SCMLE_SIGNING_KEY": fixture.DEMO_SIGNING_KEY,
            "SCMLE_ALLOW_PUBLISHED_KEY": "1",
            runtime.LINGER: "0",
        }
        env.pop("SCMLE_TRUSTED", None)
        folder = folder.resolve()
        logger.info("launching a demo service on port %d", port)
        return cls(
            process=subprocess.Popen(  # noqa: S603 -- our own interpreter and script  # nosec B603
                [sys.executable, str(folder / "serve.py")],
                cwd=folder,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        )

    def stop(self) -> None:
        """Terminates the service, then kills it if it does not exit.

        The process is killed if it has not exited `HALT_SECONDS` after the
        terminate.
        """
        self.process.terminate()
        try:
            self.process.wait(timeout=HALT_SECONDS)
        except subprocess.TimeoutExpired:
            # handled: graceful stop timed out; process killed
            logger.warning(
                "service %d ignored terminate; killing", self.process.pid
            )
            self.process.kill()
            self.process.wait(timeout=HALT_SECONDS)

    def halt(self) -> None:
        """Stops the service (`stop`) and closes its stderr pipe."""
        self.stop()
        if self.process.stderr is not None:
            self.process.stderr.close()

    def drain(self) -> str:
        """Stops the service (`stop`) and reads the tail of its stderr.

        The process is stopped first, so the read reaches the end of the
        stream instead of waiting on a live service.

        Returns:
            The last `TAIL` characters of its stderr; empty if it has none.
        """
        self.stop()
        if self.process.stderr is None:
            return ""
        return self.collect().decode(errors="replace")[-TAIL:]

    def collect(self) -> bytes:
        """Reads the stderr pipe to its end, or for `DRAIN_SECONDS` at most.

        A plain `read` waits for every writer to close the pipe, and a
        service's descendant (a worker, a helper) may hold it open long after
        the service is gone. Each read here waits only for what remains of
        the deadline.

        Returns:
            The bytes read before the end of the pipe or the deadline; empty
            if stderr is not piped.
        """
        if self.process.stderr is None:
            return b""
        descriptor = self.process.stderr.fileno()
        chunks = []
        deadline = time.monotonic() + DRAIN_SECONDS
        while (remaining := deadline - time.monotonic()) > 0:
            if not select.select([descriptor], [], [], remaining)[0]:
                break
            chunk = os.read(descriptor, CHUNK)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    def unready(self, reason: str | None = None) -> NoReturn:
        """Stops a service that did not become ready and raises its error.

        Args:
            reason: The last `/readyz` reason, if the service reported one.

        Raises:
            ArtifactError: Always, carrying the reason and the tail of the
                service's stderr (`drain`).
        """
        tail = self.drain()
        logger.error("demo service %d never became ready", self.process.pid)
        raise errors.ArtifactError(f"not ready: {reason}; stderr tail: {tail}")

    def footprint(self) -> float | None:
        """Reads the resident memory of the service.

        Returns:
            The resident set size in MiB rounded to one decimal, or None if
            the platform did not report a number (read with `ps` on POSIX and
            `psutil` on Windows).
        """
        if sys.platform == "win32":
            import psutil  # noqa: PLC0415 -- Windows-only dependency  # pyright: ignore[reportMissingModuleSource]  # psutil is a Windows-only dependency and ships no stub source here

            try:
                return round(
                    psutil.Process(self.process.pid).memory_info().rss
                    / 1048576,
                    1,
                )
            except psutil.Error:
                # handled: documented None when platform reports no number
                return None
        result = subprocess.run(  # noqa: S603 -- fixed arguments  # nosec B603 B607
            ["ps", "-o", "rss=", "-p", str(self.process.pid)],  # noqa: S607 -- ps is looked up on PATH, as on every POSIX host
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            return round(int(result.stdout.strip()) / 1024, 1)
        except ValueError:
            # handled: documented None when platform reports no number
            return None


class Authenticator(urllib.request.BaseHandler):
    """Adds one bearer token to requests for the listed services only.

    Attributes:
        token: The bearer token.
        prefixes: URL prefixes the token may be sent to.
    """

    handler_order = 100

    def __init__(self, token: str, prefixes: tuple[str, ...]) -> None:
        """Remembers the token and the URL prefixes it may be sent to.

        Args:
            token: The bearer token.
            prefixes: URL prefixes the token may be sent to.
        """
        self.token = token
        self.prefixes = prefixes

    @classmethod
    def install(
        cls, environ: Mapping[str, str], prefixes: tuple[str, ...]
    ) -> bool:
        """Makes `urllib` authenticate to the compose services.

        The token is minted from the published demo key in
        `deploy/local/demo.env` and sent only to URLs that start with one of
        `prefixes`.

        Args:
            environ: Environment holding `SCMLE_AUTH_HS256_SECRET` and,
                optionally, `SCMLE_AUTH_ISSUER` and `SCMLE_AUTH_AUDIENCE`.
            prefixes: URL prefixes the token may be sent to.

        Returns:
            Whether a token was installed (the demo key was configured).
        """
        secret = environ.get("SCMLE_AUTH_HS256_SECRET")
        if not secret:
            logger.debug("no demo auth secret configured; no token installed")
            return False
        now = time.time()
        token = tokens.Symmetric(kid="env", secret=secret.encode()).sign(
            {
                "iss": environ.get("SCMLE_AUTH_ISSUER", ""),
                "aud": environ.get("SCMLE_AUTH_AUDIENCE", ""),
                "sub": "demo-test-runner",
                "iat": int(now),
                "exp": int(now) + 3600,
                "scope": "model:read model:predict",
            },
        )
        urllib.request.install_opener(
            urllib.request.build_opener(cls(token, prefixes))
        )
        return True

    def http_request(
        self, request: urllib.request.Request
    ) -> urllib.request.Request:
        """Attaches the token if the URL is one of the listed services.

        Args:
            request: The outgoing request.

        Returns:
            The same request, with an `Authorization` header (not carried over
            redirects) when its URL starts with one of the prefixes.
        """
        if request.full_url.startswith(self.prefixes):
            request.add_unredirected_header(
                "Authorization", f"Bearer {self.token}"
            )
        return request


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Endpoint:
    """One HTTP service of the demo: a model service, the store or the sink.

    Attributes:
        base: Base URL of the service; paths are appended to it.
    """

    base: str

    @staticmethod
    def serialize(frame: pandas.DataFrame) -> list[dict[str, Any]]:
        """Converts rows to JSON-ready dictionaries with string keys.

        Args:
            frame: The data frame to convert.

        Returns:
            One dict per row.
        """
        return [
            {str(key): value for key, value in row.items()}
            for row in frame.to_dict("records")
        ]

    def get(
        self, path: str = "", timeout: float = 10.0
    ) -> tuple[int, dict[str, Any]]:
        """GETs JSON; HTTP errors return their status and body.

        Args:
            path: Path appended to the base URL.
            timeout: Seconds to wait.

        Returns:
            The HTTP status and the parsed JSON body.
        """
        try:
            url = f"{self.base}{path}"
            with urllib.request.urlopen(url, timeout=timeout) as reply:  # noqa: S310 -- URLs are http://127.0.0.1 addresses built by the demo  # nosec B310
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            # handled: HTTP error status returned to caller
            return error.code, json.loads(error.read())

    def post(
        self, path: str, payload: dict[str, Any], timeout: float = 30.0
    ) -> tuple[int, dict[str, Any]]:
        """POSTs JSON; HTTP errors return their status and body.

        Args:
            path: Path appended to the base URL.
            payload: Object sent as the JSON body.
            timeout: Seconds to wait.

        Returns:
            The HTTP status and the parsed JSON body.
        """
        request = urllib.request.Request(  # noqa: S310 -- URLs are http://127.0.0.1 addresses built by the demo
            f"{self.base}{path}",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 -- URLs are http://127.0.0.1 addresses built by the demo  # nosec B310
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            # handled: HTTP error status returned to caller
            return error.code, json.loads(error.read())

    def settle(
        self,
        child: Child | None = None,
        timeout: float = fixture.READY_TIMEOUT_SECONDS,
        seen: MutableMapping[str, Any] | None = None,
    ) -> float | None:
        """Waits until `/readyz` answers 200, or reports that it failed.

        Args:
            child: The service process; if it exits, waiting stops.
            timeout: Seconds to wait.
            seen: If given, updated in place with the last `/readyz` body, so
                the caller can report why a service never became ready.

        Returns:
            Seconds until `/readyz` was 200, or None if it never was in time,
            the process exited, or `/readyz` reported the `failed` phase (a
            failed service stays alive and never turns ready).
        """
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            if child is not None and child.process.poll() is not None:
                logger.debug("service exited before it became ready")
                return None
            try:
                status, body = self.get("/readyz", timeout=POLL_SECONDS)
            except (OSError, json.JSONDecodeError):
                # handled: not-yet-ready poll retried; timeout returns None
                status, body = 0, {}
            if seen is not None and body:
                seen.clear()
                seen.update(body)
            if status == http.HTTPStatus.OK:
                return time.monotonic() - started
            if body.get("phase") == FAILED:
                logger.debug("service reported the failed phase")
                return None
            time.sleep(INTERVAL_SECONDS)
        logger.debug("service not ready within %.1f s", timeout)
        return None

    def measure(
        self, rows: list[dict[str, Any]], count: int = fixture.LATENCY_REQUESTS
    ) -> dict[str, float]:
        """Measures latency for sequential `/predict` requests of `rows`.

        Args:
            rows: Records sent in each request.
            count: Number of requests.

        Returns:
            The request count and the p50, p95, p99 and mean latency in
            milliseconds (percentiles by index into the sorted timings,
            rounded to two decimals).

        Raises:
            ScmleError: If a request is not answered 200.
        """
        timings = []
        for attempt in range(count):
            started = time.perf_counter()
            status = self.post("/predict", {"records": rows})[0]
            if status != http.HTTPStatus.OK:
                raise errors.ScmleError(
                    f"measurement request {attempt} failed: {status}"
                )
            timings.append((time.perf_counter() - started) * 1000)
        timings.sort()
        last = len(timings) - 1
        return {
            "requests": float(count),
            **{
                name: round(timings[min(last, int(share * len(timings)))], 2)
                for name, share in PERCENTILES.items()
            },
            "mean_ms": round(statistics.fmean(timings), 2),
        }

    def push(self, values: dict[str, tuple[float, str]], version: str) -> int:
        """Sends named values to this metrics sink.

        Args:
            values: Mapping from metric name to its value and unit. A name
                that starts with `latency` or `memory` is sent as that kind of
                signal; any other is sent as drift.
            version: Model version label attached to every sample.

        Returns:
            How many samples the sink accepted.
        """
        samples = [
            observability.Sample(
                name=name,
                kind=INDICATORS.get(
                    name.split("_")[0], observability.Indicator.DRIFT
                ),
                value=value,
                unit=unit,
                timestamp=fixture.Fixture.now(),
                labels={"model": fixture.MODEL, "model_version": version},
            )
            for name, (value, unit) in values.items()
        ]
        return mocks.Remote(base=self.base).transmit(samples)

    def sync(self, folder: pathlib.Path, prefix: str) -> dict[str, str]:
        """Uploads every file of `folder` to this object store.

        Args:
            folder: Folder whose files are uploaded recursively.
            prefix: Key prefix under which the files are stored.

        Returns:
            A mapping from each file's path relative to `folder` to the entity
            tag the store returned.
        """
        return {
            path.relative_to(folder).as_posix(): mocks.Remote(
                base=self.base
            ).deposit(
                f"{prefix}/{path.relative_to(folder).as_posix()}",
                path.read_bytes(),
            )
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        }

    def download(
        self, prefix: str, expected: dict[str, str], destination: pathlib.Path
    ) -> None:
        """Fetches a folder back, refusing any file whose digest differs.

        Args:
            prefix: Key prefix under which the files are stored.
            expected: Mapping from relative file path to the expected entity
                tag.
            destination: Folder to write the files to; created as needed.
        """
        for name, etag in expected.items():
            data = mocks.Remote(base=self.base).download(
                f"{prefix}/{name}", expected=etag
            )
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
