"""The process a generated service runs: verify, load, warm up, serve.

`serve.py` in a service folder calls `Host.run`. The HTTP server starts
first so `/livez` answers at once; `/readyz` turns true only after
`Verified.inspect`, the bundle load and the warm-up finished. A folder that
fails verification leaves the process alive and unready, with the reason at
`/readyz`, so the orchestrator keeps it out of rotation and an operator can
read why.

`Host.hold` is the serving loop `Host.run` and `scmle serve` share: SIGTERM
or SIGINT takes the service out of rotation, serves on for the linger
(`SCMLE_LINGER_SECONDS`), drains the requests in flight and stops, SIGHUP
reloads the bundle without downtime, and a background thread writes the
operations signals.
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import math
import os
import pathlib
import queue
import signal
import sys
import threading
import time
from typing import Any
import urllib.request

from scmle.artifacts import bundle
from scmle.contracts import errors
from scmle.deploy import contract
from scmle.deploy import verify
from scmle.inference import guard
from scmle.operations import signals
from scmle.runtime import logs
from scmle.runtime import tracing
from scmle.security import access
from scmle.serving import server
from scmle.serving.server import web

logger = logging.getLogger(__name__)
# Set (to any non-empty value) for JSON-lines logs, as `scmle --log-json`.
LOG_JSON = "SCMLE_LOG_JSON"
DEFAULT_HOST = "0.0.0.0"  # noqa: S104 -- a container service binds all interfaces  # nosec B104
# Seconds between two evaluations of the signals: the shortest window the
# operations signals evaluate (one minute), so each window is written once.
INTERVAL = 60.0
# The signals that stop the service (drained) and that reload its bundle.
STOPS = (signal.SIGTERM, signal.SIGINT)
RELOAD = getattr(signal, "SIGHUP", None)
# Seconds a stopping service stays out of rotation (`/readyz` 503) while it
# still serves, before it closes its socket.
LINGER = "SCMLE_LINGER_SECONDS"
# The linger when `SCMLE_LINGER_SECONDS` is unset: the longest the platform
# takes to stop routing to a replica that turned unready, `threshold`
# consecutive readiness probes that each wait a `period` and then time out
# (3 x (10 s + 2 s) = 36 s for the deployment spec's `Probes`). With 0 the
# socket closed at once while the router still sent traffic, and the
# connections the kernel had completed were reset (C7, `default` stop
# round: 6 resets; 0 in every round lingering by the same formula over the
# benchmark's shortened probe period, 7.5 s). A container runtime must give
# the service at least this long before SIGKILL.
PROBES = contract.Probes()
WINDOW = PROBES.threshold * (PROBES.period + PROBES.timeout)
# The default drain: the longest a request admitted before the stop can
# still take, `web.TIMEOUT` to read its body, the scoring timeout and
# `web.TIMEOUT` to write the answer (2 x 10 s + 30 s = 50 s,
# `web.Service.patience`).
DRAIN = web.Service.patience(web.TIMEOUT, server.SCORING_TIMEOUT_SECONDS, None)
# Whole seconds a container runtime must wait after SIGTERM before SIGKILL so
# a service with the default linger and drain stops cleanly: `WINDOW` plus
# `DRAIN` (36 s + 50 s = 86 s), rounded up because `docker run --stop-timeout`
# and Compose take whole seconds. `docker stop` waits 10 s unless told
# otherwise, which kills a lingering service while it still serves
# (docs/SERVICE_SLO.md, Shutdown).
GRACE = math.ceil(WINDOW + DRAIN)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cadence:
    """How often the serving signals are written, and where.

    Attributes:
        path: The signals file, or None for the service log.
        interval: Seconds between writes.
        window: Seconds of the signal window.
    """

    path: str | None
    interval: float
    window: float

    def encode(self) -> dict[str, Any]:
        """The cadence as a plain mapping.

        Returns:
            `path`, `interval` and `window`.
        """
        return {
            "path": self.path,
            "interval": self.interval,
            "window": self.window,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """The serving settings an environment carries.

    Attributes:
        environ: The environment (`HOST`, `PORT`, `SCMLE_*` settings).
    """

    environ: Mapping[str, str]

    def number(self, name: str, default: float) -> float:
        """Reads a numeric setting; a malformed value is a configuration error.

        Args:
            name: Setting name.
            default: Value used when the setting is absent or empty.

        Returns:
            The setting as a float, or `default`.

        Raises:
            ConfigError: If the setting is not a number.
        """
        raw = self.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            return float(raw)
        except ValueError as error:
            logger.debug("refusing a setting that is not a number")
            raise errors.ConfigError(f"{name} must be a number") from error

    def lingering(self) -> float:
        """Reads how long a stopping service keeps serving out of rotation.

        Returns:
            The seconds of `SCMLE_LINGER_SECONDS`; `WINDOW` (the probe
            window) when unset.

        Raises:
            ConfigError: If the setting is not a number or is negative.
        """
        found = self.number(LINGER, WINDOW)
        if found < 0:
            logger.debug("refusing a negative linger")
            raise errors.ConfigError(
                f"{LINGER}: the linger must not be negative"
            )
        if LINGER not in self.environ or self.environ[LINGER] == "":
            logger.info(
                "%s unset: lingering %.1f s, the readiness probe window",
                LINGER,
                found,
            )
        return found

    def service(self) -> dict[str, Any]:
        """Builds the `Service` keywords the environment asks for.

        The default host is every interface, so a service started without the
        `SCMLE_AUTH_*` settings is refused by `Service` unless `HOST` is a
        loopback address: no container exposes an unauthenticated backend.

        Returns:
            Keyword arguments for `Service`: host, port, request and
            concurrency limits, scoring timeout, null and unseen-value
            policies, the access gateway and the drain time
            (`SCMLE_DRAIN_SECONDS`; unset or 0 keeps the derived default).
        """
        environ = self.environ
        return {
            "host": environ.get("HOST", DEFAULT_HOST),
            "port": int(self.number("PORT", 8000)),
            "payload": int(
                self.number("SCMLE_MAX_REQUEST_BYTES", server.MAX_REQUEST_BYTES)
            ),
            "batch": int(
                self.number("SCMLE_MAX_RECORDS", server.MAX_REQUEST_RECORDS)
            ),
            "max_concurrent": int(
                self.number(
                    "SCMLE_MAX_CONCURRENT", server.MAX_CONCURRENT_REQUESTS
                )
            ),
            "scoring_timeout_seconds": self.number(
                "SCMLE_SCORING_TIMEOUT", server.SCORING_TIMEOUT_SECONDS
            ),
            "on_null": environ.get("SCMLE_ON_NULL", "impute"),
            "on_unseen": environ.get("SCMLE_ON_UNSEEN", "report"),
            "gateway": access.Gateway.assemble(environ),
            "drain": (self.number("SCMLE_DRAIN_SECONDS", 0.0) or None),
        }

    def cadence(self) -> Cadence:
        """Reads where and how often the evaluated signals are written.

        Returns:
            The cadence: `path` (`SCMLE_SIGNALS_FILE`; None to use the
            service log), `interval` in seconds (`SCMLE_SIGNALS_INTERVAL`,
            `INTERVAL` by default) and `window`, the seconds of traffic each
            evaluation covers (`SCMLE_SIGNALS_WINDOW`, the `Window` default
            otherwise).
        """
        return Cadence(
            path=self.environ.get("SCMLE_SIGNALS_FILE") or None,
            interval=self.number("SCMLE_SIGNALS_INTERVAL", INTERVAL),
            window=self.number("SCMLE_SIGNALS_WINDOW", signals.Window().window),
        )

    def healthcheck(self) -> int:
        """Checks readiness for a container health check.

        Returns:
            0 only when `/readyz` on the loopback address of `PORT` answers
            with success, otherwise 1.
        """
        port = int(self.number("PORT", 8000))
        try:
            with urllib.request.urlopen(  # nosec B310 - fixed loopback URL
                f"http://127.0.0.1:{port}/readyz", timeout=2
            ):
                return 0
        except OSError:
            # handled: healthcheck exits 1 (unhealthy)
            return 1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Emitter:
    """Writes the evaluated operations signals, to a file or the log.

    Attributes:
        monitor: The signal monitor to evaluate.
        path: File to append to, or None for the service log.
        interval: Seconds between two evaluations.
    """

    monitor: signals.Monitor
    path: pathlib.Path | str | None = None
    interval: float = INTERVAL

    def emit(self, now: float) -> int:
        """Evaluates the monitor and appends one JSON line.

        Args:
            now: Evaluation time, in seconds since the epoch.

        Returns:
            The number of signals evaluated.
        """
        found = [item.encode() for item in self.monitor.evaluate(now)]
        line = json.dumps({"at": now, "signals": found}, sort_keys=True)
        if self.path is None:
            logger.info("signals %s", line)
        else:
            with pathlib.Path(self.path).open(
                "a", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(line + "\n")
        return len(found)

    def pulse(self, stop: threading.Event) -> None:
        """Evaluates and writes the signals every `interval` seconds.

        Runs until `stop` is set. A failed evaluation is logged and the loop
        continues.

        Args:
            stop: Event that ends the loop when set.
        """
        while not stop.wait(self.interval):
            try:
                self.emit(time.time())
            except Exception:  # the loop must outlive one bad evaluation
                logger.warning("could not write the signals", exc_info=True)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folder:
    """The loader of a service folder: verify, then load the bundle.

    Attributes:
        folder: Service folder holding the `model` directory.
        environ: The environment (including the signing key).
    """

    folder: pathlib.Path
    environ: Mapping[str, str]

    def __call__(self, readiness: guard.Readiness) -> bundle.Bundle:
        """Verifies the folder, then loads the model.

        Args:
            readiness: The readiness tracker updated at each step.

        Returns:
            The loaded model bundle.
        """
        readiness.begin(guard.Phase.VERIFYING)
        verified = verify.Verified.inspect(self.folder, self.environ)
        readiness.complete(
            guard.Phase.VERIFYING,
            f"bundle {verified.digest}; "
            f"signed={verified.signed}; "
            f"provenance={verified.verified}",
        )
        readiness.begin(guard.Phase.LOADING)
        model = bundle.Bundle.load(
            self.folder / "model",
            trusted=verified.trusted,
            signing_key=self.environ.get(verify.SIGNING_KEY) or None,
        )
        readiness.complete(guard.Phase.LOADING)
        return model


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Directory:
    """The loader of a bundle directory, for `scmle serve`.

    `Bundle.load` checks the signature, so that is the verify step.

    Attributes:
        path: The bundle directory.
        trusted: Whether an unsigned bundle is vouched for.
    """

    path: pathlib.Path
    trusted: bool

    def __call__(self, readiness: guard.Readiness) -> bundle.Bundle:
        """Loads the bundle, checking its signature.

        Args:
            readiness: The readiness tracker updated at each step.

        Returns:
            The loaded model bundle.
        """
        readiness.begin(guard.Phase.VERIFYING)
        readiness.complete(
            guard.Phase.VERIFYING, "signature checked while loading"
        )
        readiness.begin(guard.Phase.LOADING)
        model = bundle.Bundle.load(self.path, trusted=self.trusted)
        readiness.complete(guard.Phase.LOADING, str(self.path))
        return model


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """Runs one server: serves, reloads on SIGHUP, drains on a stop signal.

    Attributes:
        adapter: The server to run; not yet started.
        emitter: Writes the signals of the monitor the server feeds.
        loader: The loader SIGHUP reloads from; the adapter's own if None.
        linger: Seconds the stopping service stays out of rotation while
            still serving (`withdraw`) before it closes its socket;
            `SCMLE_LINGER_SECONDS` (default `WINDOW`) when None.
    """

    adapter: server.Service
    emitter: Emitter
    loader: server.Loader | None = None
    linger: float | None = None

    def withdraw(self, inbox: queue.SimpleQueue[int], linger: float) -> None:
        """Takes the service out of rotation and serves on for `linger` s.

        `/readyz` answers 503 (`draining`) at once, so the platform stops
        routing here, while every request that still arrives is served. A
        second stop signal ends the wait early; a reload signal is ignored.

        Args:
            inbox: The signals received.
            linger: Seconds to keep serving.
        """
        self.adapter.draining = True
        deadline = time.monotonic() + linger
        while (left := deadline - time.monotonic()) > 0:
            try:
                got = inbox.get(timeout=left)
            except queue.Empty:
                # handled: the linger ran out with no further signal
                return
            if got != RELOAD:
                return

    def refresh(self) -> None:
        """Reloads the served bundle; a failure keeps the old one serving."""
        try:
            digest = self.adapter.reload(self.loader)
        except Exception:  # the old model keeps serving whatever went wrong
            logger.warning(
                "reload failed; the previous bundle keeps serving",
                exc_info=True,
            )
            return
        logger.info("serving %s", digest)

    def hold(self) -> None:
        """Serves until SIGTERM or SIGINT, reloading on SIGHUP, then drains.

        Must run on the main thread, which receives the signals. Starts the
        server and the thread that writes the signals; each SIGHUP reloads
        the bundle while the old one keeps serving (`Service.reload`).
        SIGTERM or SIGINT makes `/readyz` answer 503 and keeps serving for
        the linger (`withdraw`), then stops accepting connections, lets the
        requests in flight finish (`Service.stop`), writes the signals one
        last time and restores the previous signal handlers.

        Raises:
            ConfigError: If the signals interval is not positive or this is
                not the main thread.
        """
        interval = self.emitter.interval
        if interval <= 0:
            logger.debug("refusing a signals interval that is not positive")
            raise errors.ConfigError("the signals interval must be positive")
        if threading.current_thread() is not threading.main_thread():
            logger.debug("refusing to serve off the main thread")
            raise errors.ConfigError("serve from the main thread")
        wait = (
            Settings(environ=os.environ).lingering()
            if self.linger is None
            else self.linger
        )
        inbox: queue.SimpleQueue[int] = queue.SimpleQueue()
        wanted = [*STOPS, *([] if RELOAD is None else [RELOAD])]
        previous = {
            number: signal.signal(number, lambda *got: inbox.put(got[0]))
            for number in wanted
        }
        stop = threading.Event()
        writer = threading.Thread(
            target=self.emitter.pulse, args=(stop,), daemon=True
        )
        try:
            self.adapter.start()
            writer.start()
            logger.info("listening on %s", self.adapter.address)
            while inbox.get() == RELOAD:
                self.refresh()
            logger.info("stopping: draining the requests in flight")
            self.withdraw(inbox, wait)
        finally:
            stop.set()
            self.adapter.stop()
            if writer.is_alive():
                writer.join(timeout=interval)
            self.emitter.emit(time.time())
            for number, handler in previous.items():
                signal.signal(number, handler)

    @classmethod
    def run(cls, folder: pathlib.Path, environ: Mapping[str, str]) -> None:
        """Serves the folder until the process is told to stop.

        Serves through `hold`: SIGHUP verifies and loads the folder again and
        swaps the model in without downtime; SIGTERM or SIGINT drains and
        returns once the server is stopped. With `SCMLE_TRACING` set the
        requests are traced (see `scmle.runtime.tracing`).

        Args:
            folder: Service folder.
            environ: The environment (settings, signing key, access settings,
                `SCMLE_LOG_JSON` and `SCMLE_TRACING`).
        """
        logs.Handler.configure(
            logging.INFO, structured=bool(environ.get(LOG_JSON))
        )
        if environ.get(tracing.SWITCH):
            tracing.TRACING.enable(environ=environ)
        settings = Settings(environ=environ)
        chosen = settings.cadence()
        monitor = signals.Monitor(signals.Window(window=chosen.window))
        adapter = server.Service(
            loader=Folder(folder=folder, environ=environ),
            monitor=monitor,
            **settings.service(),
        )
        try:
            cls(
                adapter=adapter,
                emitter=Emitter(
                    monitor=monitor,
                    path=chosen.path,
                    interval=chosen.interval,
                ),
                linger=settings.lingering(),
            ).hold()
        finally:
            tracing.TRACING.disable()


if __name__ == "__main__":
    if sys.argv[1:] == ["healthcheck"]:
        sys.exit(Settings(environ=os.environ).healthcheck())
    sys.exit("usage: python -m scmle.serving.runtime healthcheck")
