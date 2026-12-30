"""Scenarios where a dependency goes away: the object store, a metrics sink.

`Disconnect` stops the object store and `Blackout` the metrics sink; each
registers itself under its fault id.
"""

import dataclasses
import http
import logging
import pathlib
import time

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.deploy import mocks
from scmle.deploy import provenance
from scmle.operations import recovery
from scmle.operations import spool
from scmle.rehearsal import demo
from scmle.rehearsal.faults import harness

logger = logging.getLogger(__name__)


class Disconnect(harness.Scenario):
    """The store goes away; the service keeps serving; access returns."""

    fault = "lost_object_store_access"
    prefix = "store"
    environment = "local emulator + subprocess"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Stops the store under a running service, then brings it back.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.

        Raises:
            ScmleError: If the service did not become ready.
        """
        service = harness.Folder.export(
            base / "service", harness.Golden().specify()
        )
        port = demo.Child.unused()
        store = mocks.Depot(base / "objects", port=port)
        fleet.serve(store)
        url = store.address
        endpoint = demo.Endpoint(base=url)
        etags = endpoint.sync(service.path, "models/m/v1")
        fetched = base / "fetched"
        endpoint.download("models/m/v1", etags, fetched)
        running = fleet.start(harness.Folder(path=fetched))
        running.ensure()
        store.stop()
        unreachable = False
        try:
            mocks.Remote(base=url, timeout=2.0).download("models/m/v1/serve.py")
        except OSError:
            # handled: recorded as the fetch-failed check
            unreachable = True
        served = running.predict()[0] == http.HTTPStatus.OK
        restored = time.monotonic()
        again = mocks.Depot(base / "objects", port=port)
        fleet.serve(again)
        intact = {
            name: again.root.joinpath("models", "m", "v1", name).exists()
            for name in etags
        }
        lost = sum(not found for found in intact.values())
        second = base / "refetched"
        endpoint.download("models/m/v1", etags, second)
        same = provenance.Digest.directory(
            second / "model"
        ) == provenance.Digest.directory(service.path / "model")
        replacement = fleet.start(harness.Folder(path=second))
        seconds = replacement.boot()
        elapsed = time.monotonic() - restored
        victim = again.root.joinpath("models", "m", "v1", "serve.py")
        victim.write_bytes(victim.read_bytes() + b"# altered")
        mismatch = False
        try:
            mocks.Remote(base=url).download(
                "models/m/v1/serve.py", expected=etags["serve.py"]
            )
        except errors.ArtifactError:
            # handled: recorded as the mismatch check
            mismatch = True
        result.checks = {
            "the fetch failed while the store was down": unreachable,
            "the running service kept serving": served,
            "the bundle fetched after recovery has the original digest": same,
            "an altered object is refused by its digest": mismatch,
        }
        result.measurements = [
            recovery.Measurement(
                component="object_store",
                rto=elapsed if seconds is not None else None,
                lost=lost,
                method="from the emulator being started again on the same "
                "port and root to a refetched, digest-verified bundle "
                "serving; RPO is uploaded objects missing from the root "
                "afterwards. " + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {"objects": len(etags)}


class Blackout(harness.Scenario):
    """The metrics sink is down; samples are spooled and drained later."""

    fault = "dependency_outage"
    prefix = "spool"
    environment = "local emulator"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Spools samples while the sink is down, then drains them into it.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.

        Raises:
            ScmleError: If the service did not become ready.
        """
        service = harness.Folder.export(
            base / "service", harness.Golden().specify()
        )
        running = fleet.start(service)
        running.ensure()
        port = demo.Child.unused()
        send = mocks.Remote(
            base=f"http://127.0.0.1:{port}", timeout=2.0
        ).transmit
        stamp = "2026-11-05T10:00:00+00:00"
        samples = [
            observability.Sample(
                name=f"probe_{n}",
                kind=observability.Indicator.THROUGHPUT,
                value=float(n),
                unit="count",
                timestamp=stamp,
            )
            for n in range(harness.SPOOLED_SAMPLES)
        ]
        first = spool.Spool(base / "spool.jsonl", send, size=20)
        first.add(samples)
        down = first.flush()
        serving = (
            running.predict()[0] == http.HTTPStatus.OK
            and running.endpoint().get("/readyz")[0] == http.HTTPStatus.OK
        )
        restarted = spool.Spool(base / "spool.jsonl", send, size=20)
        survived = restarted.pending()
        sink = mocks.Collector(base / "sink.jsonl", port=port)
        fleet.serve(sink)
        back = time.monotonic()
        done = restarted.flush()
        elapsed = time.monotonic() - back
        stored = {s["name"] for s in sink.samples()}
        lost = len({s.name for s in samples} - stored)
        result.checks = {
            "the failed flush kept every sample": down.sent == 0
            and down.remaining == harness.SPOOLED_SAMPLES
            and down.error is not None,
            "serving and readiness were unaffected": serving,
            "a restarted spool still held every sample": survived
            == harness.SPOOLED_SAMPLES,
            "the spool drained": done.remaining == 0 and done.error is None,
        }
        result.measurements = [
            recovery.Measurement(
                component="telemetry_spool",
                rto=elapsed,
                lost=lost,
                method="50 samples spooled while the sink was down, the spool "
                "object recreated (a restart), the sink started, then "
                "flushed; RTO is the flush time, RPO is sample names absent "
                "from the sink",
            )
        ]
        result.detail = {"flush_while_down": dataclasses.asdict(down)}
