"""Scenarios where the service must refuse: bad bundles, keys and schemas.

`Restart` replaces an instance under load, `Impersonation` starts it under a
wrong key, `Rotation` re-signs its bundle under a rotated key, `Tampering`
corrupts its bundle and `Reshape` sends it the wrong schema; each registers
itself under its fault id.
"""

import http
import json
import logging
import pathlib
import shutil
import threading
import time

from scmle.operations import classify
from scmle.operations import recovery
from scmle.operations import signals
from scmle.rehearsal import demo
from scmle.rehearsal.faults import harness
from scmle.security import audit

logger = logging.getLogger(__name__)

DRAIN_REQUESTS = 3
DRAIN_SECONDS = 10.0


class Client(threading.Thread):
    """Sends requests to whatever instance the router points at.

    Attributes:
        router: Maps ``current`` to the instance that receives requests.
        halt: Set to stop sending.
        sent: Requests sent so far.
        failed: Requests that did not answer 200.
        gap: The longest run of failures, in seconds.
    """

    def __init__(self, router: dict[str, harness.Instance]) -> None:
        """Starts idle; ``start`` begins sending.

        Args:
            router: Maps ``current`` to the instance that receives requests.
        """
        super().__init__(daemon=True)
        self.router = router
        self.halt = threading.Event()
        self.sent = 0
        self.failed = 0
        self.gap = 0.0

    def run(self) -> None:
        """Sends one request every 50 ms until stopped."""
        opened: float | None = None
        while not self.halt.is_set():
            status = self.router["current"].predict(1)[0]
            self.sent += 1
            now = time.monotonic()
            if status == http.HTTPStatus.OK:
                if opened is not None:
                    self.gap = max(self.gap, now - opened)
                    opened = None
            else:
                self.failed += 1
                opened = opened or now
            time.sleep(0.05)

    def drain(self) -> None:
        """Waits until the requests in flight at a switch have finished.

        An orchestrator drains the old instance before stopping it: a request
        already sent to it must finish, which is certain once two requests
        that began after the switch have been answered. The wait ends after
        `DRAIN_REQUESTS` more requests or after `DRAIN_SECONDS`.
        """
        drained = self.sent + DRAIN_REQUESTS
        deadline = time.monotonic() + DRAIN_SECONDS
        while self.sent < drained and time.monotonic() < deadline:
            time.sleep(0.05)


class Restart(harness.Scenario):
    """Replaces an instance under client load: a tampered copy, then a good one.

    The tampered replacement must stay alive but unready and never receive
    traffic. The good replacement takes over once its ``/readyz`` is 200; the
    old instance is then terminated and the failures a client saw are counted.
    """

    fault = "unhealthy_container_rolling_restart"
    prefix = "rolling"
    environment = "local subprocess"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Replaces the instance twice while a client keeps sending.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.

        Raises:
            ScmleError: If the first instance did not become ready.
        """
        service = harness.Folder.export(
            base / "service", harness.Golden().specify()
        )
        broken = service.corrupt(base / "broken")
        old = fleet.start(service)
        old.ensure("the first instance did not become ready")
        router = {"current": old}
        client = Client(router)
        try:
            client.start()
            time.sleep(0.5)
            bad = fleet.start(broken)
            verdict = bad.failing()
            admitted = verdict.readyz == http.HTTPStatus.OK
            bad.process.kill()
            started = time.monotonic()
            new = fleet.start(service)
            ready = new.boot()
            if ready is not None:
                router["current"] = new
                client.drain()
            old.process.terminate()
            old.process.wait(timeout=15)
            time.sleep(0.8)
            client.halt.set()
            client.join(timeout=10)
        finally:
            client.halt.set()
        window = time.monotonic() - started
        result.checks = {
            "the unready replacement stayed alive and unready": (
                verdict.unready()
            ),
            "the unready replacement was never given traffic": not admitted,
            "the ready replacement took over": ready is not None,
            "no request failed during the replacement": client.failed == 0,
        }
        result.measurements = [
            recovery.Measurement(
                component="service",
                rto=client.gap,
                lost=client.failed,
                method="a client sends one /predict every 50 ms to the "
                "instance the runner has declared current; RTO is the longest "
                "run of failures, RPO is failed requests; the runner stands "
                "in for the orchestrator: it switches only after /readyz is "
                "200",
            )
        ]
        result.detail = {
            "requests_sent": client.sent,
            "requests_failed": client.failed,
            "unready_replacement": verdict.encode(),
            "replacement_ready_seconds": None
            if ready is None
            else round(ready, 2),
            "window_seconds": round(window, 2),
        }


class Impersonation(harness.Scenario):
    """A wrong signing key leaves the service unready until corrected."""

    fault = "invalid_credentials"
    prefix = "credentials"
    environment = "local subprocess"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Starts the service under a wrong key, then under the right one.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.
        """
        service = harness.Folder.export(
            base / "service", harness.Golden().specify()
        )
        wrong = fleet.start(service, key=harness.WRONG_KEY)
        verdict = wrong.failing()
        detected = time.monotonic()
        wrong.process.kill()
        wrong.process.wait(timeout=15)
        right = fleet.start(service, key=demo.DEMO_SIGNING_KEY)
        seconds = right.boot()
        elapsed = time.monotonic() - detected
        served = (
            right.predict()[0] == http.HTTPStatus.OK
            if seconds is not None
            else False
        )
        result.checks = {
            "the wrong key leaves the service alive and unready": (
                verdict.unready()
            ),
            "the failure reason is reported without the key": harness.WRONG_KEY
            not in json.dumps(verdict.encode()),
            "the corrected key serves": served,
        }
        result.measurements = [
            recovery.Measurement(
                component="secrets",
                rto=elapsed if seconds is not None else None,
                lost=0,
                method="from the service reporting the credential failure to "
                "the first 200 from /predict under the corrected key (restart "
                "included). " + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {"with_wrong_key": verdict.encode()}


class Rotation(harness.Scenario):
    """A bundle re-signed under a rotated key is refused under the old key.

    The service is shown to run under the old key, the re-signed bundle to be
    unready under the old key and to serve under the rotated key, and the
    rotation to be recorded in an audit ledger.
    """

    fault = "secret_rotation_recovery"
    prefix = "rotation"
    environment = "local subprocess"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Rotates the signing key and records the rotation.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.
        """
        golden = harness.Golden()
        previous = harness.Folder.export(
            base / "old", golden.specify(), demo.DEMO_SIGNING_KEY
        )
        first = fleet.start(previous, key=demo.DEMO_SIGNING_KEY)
        before = first.boot()
        first.process.kill()
        first.process.wait(timeout=15)
        rotated = harness.Folder.export(
            base / "new", golden.specify(), harness.ROTATED_KEY
        )
        stale = fleet.start(rotated, key=demo.DEMO_SIGNING_KEY)
        verdict = stale.failing()
        detected = time.monotonic()
        stale.process.kill()
        stale.process.wait(timeout=15)
        fresh = fleet.start(rotated, key=harness.ROTATED_KEY)
        seconds = fresh.boot()
        elapsed = time.monotonic() - detected
        log = audit.Log.open(base / "audit.jsonl")
        log.admin("operator-1", "key_rotation", from_key="old", to_key="new")
        log.ledger.verify()
        result.checks = {
            "the service ran under the old key": before is not None,
            "the rotated bundle is refused under the old key": (
                verdict.readyz == http.HTTPStatus.SERVICE_UNAVAILABLE
                and verdict.predict == http.HTTPStatus.SERVICE_UNAVAILABLE
            ),
            "the rotated key serves": seconds is not None
            and fresh.predict()[0] == http.HTTPStatus.OK,
            "the rotation is in the audit ledger": bool(log.rows("admin")),
        }
        result.measurements = [
            recovery.Measurement(
                component="secrets",
                rto=elapsed if seconds is not None else None,
                lost=0,
                method="from the stale key being refused to the first 200 "
                "under the rotated key with the re-signed bundle. "
                + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {"stale_key_verdict": verdict.encode()}


class Tampering(harness.Scenario):
    """A tampered bundle never serves; a digest-checked copy restores it."""

    fault = "corrupted_bundle"
    prefix = "corrupt"
    environment = "local subprocess"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Serves a tampered bundle, then restores a pristine copy.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.
        """
        service = harness.Folder.export(
            base / "service", harness.Golden().specify()
        )
        expected = service.digest()
        pristine = base / "pristine"
        shutil.copytree(service.path, pristine)
        tampered = service.corrupt(base / "tampered")
        broken = fleet.start(tampered)
        verdict = broken.failing()
        detected = time.monotonic()
        broken.process.kill()
        broken.process.wait(timeout=15)
        differs = tampered.digest() != expected
        shutil.rmtree(tampered.path)
        shutil.copytree(pristine, tampered.path)
        restored = tampered.digest() == expected
        fixed = fleet.start(tampered)
        seconds = fixed.boot()
        elapsed = time.monotonic() - detected
        result.checks = {
            "the tampered bundle was alive but never ready": verdict.unready(),
            "the tampered bundle's digest differs": differs,
            "the restored copy has the recorded digest": restored,
            "the restored bundle serves": seconds is not None
            and fixed.predict()[0] == http.HTTPStatus.OK,
        }
        result.measurements = [
            recovery.Measurement(
                component="service",
                rto=elapsed if seconds is not None else None,
                lost=0,
                method="from the service reporting the tampered bundle to the "
                "first 200 after restoring a copy whose digest equals the "
                "recorded one. " + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {"tampered_verdict": verdict.encode()}


class Reshape(harness.Scenario):
    """Requests with a wrong schema digest, version or column are refused.

    A different expected digest and an unserved schema version are checked to
    be refused with 409, records missing a column with 422, and the refusals
    to classify as data quality. The service must stay ready, and a caller
    that reads ``/schema`` and sends the digest must get a 200.
    """

    fault = "incompatible_schema"
    prefix = "schema"
    environment = "local subprocess"

    def refuse(
        self, running: harness.Instance
    ) -> tuple[float, list[int], classify.Classification]:
        """Sends 40 requests missing a required column and classifies them.

        Args:
            running: The service instance.

        Returns:
            The `time.monotonic()` just before the first request, the status
            of each request and the classification of the signals they
            produced.
        """
        missing = [
            {k: v for k, v in r.items() if k != "age"}
            for r in harness.Golden().records(3)
        ]
        started = time.monotonic()
        watch = signals.Monitor(signals.Window(minimum=30))
        statuses = []
        for step in range(40):
            code = running.endpoint().post("/predict", {"records": missing})[0]
            statuses.append(code)
            watch.tally(100.0 + step, "/predict", code, 0.01)
        return (
            started,
            statuses,
            classify.Classification.classify(watch.evaluate(140.0)),
        )

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Sends wrong schemas, then recovers by reading ``/schema``.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.

        Raises:
            ScmleError: If the service did not become ready.
        """
        golden = harness.Golden()
        service = harness.Folder.export(base / "service", golden.specify())
        running = fleet.start(service)
        running.ensure()
        endpoint = running.endpoint()
        digest = endpoint.post(
            "/predict",
            {
                "records": golden.records(1),
                "expected_schema_digest": "sha256:" + "0" * 64,
            },
        )[0]
        version = endpoint.post(
            "/predict", {"records": golden.records(1), "schema_version": "9"}
        )[0]
        started, statuses, verdict = self.refuse(running)
        served = endpoint.get("/schema")[1]["schema_digest"]
        adapted = endpoint.post(
            "/predict",
            {"records": golden.records(1), "expected_schema_digest": served},
        )[0]
        elapsed = time.monotonic() - started
        ready = endpoint.get("/readyz")[0] == http.HTTPStatus.OK
        result.checks = {
            "a different expected schema digest is refused with 409": (
                digest == http.HTTPStatus.CONFLICT
            ),
            "an unserved schema version is refused with 409": version
            == http.HTTPStatus.CONFLICT,
            "a record missing a required column is refused with 422": set(
                statuses
            )
            == {422},
            "the refusals classify as data quality, not infrastructure": (
                verdict.verdict is classify.Verdict.DATA_QUALITY
            ),
            "the caller recovers after reading /schema": adapted
            == http.HTTPStatus.OK,
            "the service stayed ready": ready,
        }
        result.measurements = [
            recovery.Measurement(
                component="service",
                rto=elapsed,
                lost=0,
                method="from the first refused request to a 200 after the "
                "client read /schema and sent its digest; the service itself "
                "was never down. " + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {
            "classification": verdict.encode(),
            "statuses": {
                "expected_schema_digest": digest,
                "schema_version": version,
            },
        }
