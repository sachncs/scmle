"""Serving lifecycle: drain on stop, reload without downtime, signals."""

import functools
import json
import logging
import os
import pathlib
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pandas
import pytest

from scmle import cli
import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.deploy import contract
from scmle.deploy import parity
from scmle.inference import guard
from scmle.operations import signals
from scmle.serving import runtime
from scmle.serving import server
from scmle.serving.server import handler
from scmle.serving.server import web
from tests import support_ops

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "deploy" / "local" / "golden"
POSIX = pytest.mark.skipif(
    not hasattr(signal, "SIGHUP"), reason="SIGHUP is POSIX only"
)
# Seconds to wait for a spawned `scmle serve` to log its address. Spawn to
# the address line for the golden service, CLI import included: 10 runs on
# a 12-core arm64 Mac shared with other agents, at 1-minute load average 64
# to 72, took 1.59 s to 1.73 s (the maximum is used). It was not measured
# on an idle machine. The time is scaled once to the worst load average
# seen while these tests ran (150 / 64), and four times that keeps a slow
# start from failing while a service that never announces itself fails
# instead of hanging the test.
ANNOUNCE_SECONDS = 1.73
MEASURED_LOAD = 64.0
WORST_LOAD = 150.0
LISTEN_SECONDS = 4 * ANNOUNCE_SECONDS * WORST_LOAD / MEASURED_LOAD


class TestServeLifecycle:
    """The serve lifecycle tests."""

    @staticmethod
    def announced(process, seconds):
        """Reads a spawned server's stderr until it logs where it listens.

        The lines are read on a daemon thread, so a server that stays silent
        cannot block the test past `seconds`.

        Returns:
            The address the server logged, and the queue the rest of its stderr
            lines arrive on (None after the last).
        """
        lines = queue.SimpleQueue()

        def pump():
            for line in process.stderr:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        seen = []
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                line = lines.get(timeout=left)
            except queue.Empty:
                break
            if line is None:
                break
            seen.append(line)
            found = re.search(r"listening on (http://\S+)", line)
            if found:
                return found.group(1), lines
        pytest.fail(
            f"the server did not log its address in {seconds:.0f} s; "
            f"exit code {process.poll()}; stderr so far:\n{''.join(seen)[-2000:]}"
        )

    @pytest.fixture(scope="module")
    def golden(self):
        return parity.Goldens.load(GOLDEN)

    @pytest.fixture(scope="module")
    def folders(self, golden, tmp_path_factory):
        """Two saved bundles of the golden model: version 1 and version 2."""
        root = tmp_path_factory.mktemp("lifecycle")
        first = parity.Model(spec=golden.spec).handwrite().save(root / "one")
        second = (
            parity.Model(
                spec={
                    **golden.spec,
                    "model_version": "golden-2",
                    "intercept": 1.3,
                }
            )
            .handwrite()
            .save(root / "two")
        )
        return pathlib.Path(first), pathlib.Path(second)

    @pytest.fixture
    def bundle(self, folders):
        return scmle.artifacts.bundle.Bundle.load(folders[0], trusted=True)

    @staticmethod
    def call(url, payload=None, timeout=20):
        body = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            url, body, {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_the_drain_time_is_derived_from_the_request_bounds(self, bundle):
        adapter = server.Service(
            bundle, timeout=4.0, scoring_timeout_seconds=7.0
        )
        assert adapter.drain == 15.0
        assert server.Service(bundle, drain=2.5).drain == 2.5
        with pytest.raises(errors.InputError, match="drain time"):
            server.Service(bundle, drain=0)

    def test_stop_lets_a_request_in_flight_finish_then_refuses_connections(
        self, golden, bundle, monkeypatch
    ):
        adapter = server.Service(bundle)
        entered, release = threading.Event(), threading.Event()
        original = adapter.respond

        def slow(records):
            entered.set()
            release.wait(20)
            return original(records)

        monkeypatch.setattr(adapter, "respond", slow)
        adapter.start()
        url = adapter.address
        results = []
        worker = threading.Thread(
            target=lambda: results.append(
                self.call(f"{url}/predict", {"records": golden.records[:1]})
            )
        )
        worker.start()
        assert entered.wait(20)
        stopper = threading.Thread(target=adapter.stop)
        stopper.start()
        time.sleep(0.3)
        assert stopper.is_alive() and adapter.draining
        health = adapter.health()
        assert health["ready"] is False and health["reason"] == "draining"
        listener = adapter.httpd
        deadline = time.monotonic() + 10
        while listener.socket.fileno() != -1 and time.monotonic() < deadline:
            time.sleep(0.02)
        # Once the socket is closed a new connection is refused, never reset.
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(listener.server_address, timeout=2)
        release.set()
        worker.join(20)
        stopper.join(20)
        assert not stopper.is_alive()
        assert results[0][0] == 200 and len(results[0][1]["predictions"]) == 1

    def test_a_connection_waiting_in_the_backlog_is_answered_not_reset(
        self, bundle
    ):
        # C7: closing the listening socket reset every connection the kernel
        # had completed but the server had not yet accepted.
        adapter = server.Service(bundle)
        adapter.warm()
        listener = server.Listener(
            ("127.0.0.1", 0),
            functools.partial(handler.Responder, adapter=adapter),
        )
        try:
            waiting = [
                socket.create_connection(listener.server_address, timeout=10)
                for ignored in range(3)
            ]
            for connection in waiting:
                connection.sendall(b"GET /livez HTTP/1.0\r\n\r\n")
            assert listener.sweep() == 3
            assert listener.sweep() == 0
            listener.server_close()
            assert listener.drain(10)
            for connection in waiting:
                answer = connection.makefile("rb").read()
                assert answer.startswith(b"HTTP/1.0 200 ")
                connection.close()
        finally:
            listener.server_close()
            adapter.admission.close()

    def test_the_backlog_holds_a_burst_of_connections(self, bundle):
        # C7: with the standard backlog of 5, a burst of callers connecting at
        # once was refused or reset before the server could accept them.
        adapter = server.Service(bundle)
        listener = server.Listener(
            ("127.0.0.1", 0),
            functools.partial(handler.Responder, adapter=adapter),
        )
        burst = 4 * server.MAX_CONCURRENT_REQUESTS
        try:
            assert listener.request_queue_size == socket.SOMAXCONN
            waiting = [
                socket.create_connection(listener.server_address, timeout=10)
                for ignored in range(burst)
            ]
            for connection in waiting:
                connection.sendall(b"GET /livez HTTP/1.0\r\n\r\n")
            assert listener.sweep() == burst
            assert listener.drain(10)
            for connection in waiting:
                assert (
                    connection.makefile("rb")
                    .readline()
                    .startswith(b"HTTP/1.0 200 ")
                )
                connection.close()
        finally:
            listener.server_close()
            adapter.admission.close()

    def test_stop_gives_up_on_a_request_after_the_grace(
        self, golden, bundle, monkeypatch, caplog
    ):
        adapter = server.Service(bundle)
        entered, release = threading.Event(), threading.Event()

        def stuck(records):
            entered.set()
            release.wait(20)
            return {}

        monkeypatch.setattr(adapter, "respond", stuck)
        adapter.start()
        worker = threading.Thread(
            target=self.call,
            args=(
                f"{adapter.address}/predict",
                {"records": golden.records[:1]},
            ),
        )
        worker.start()
        try:
            assert entered.wait(20)
            started = time.monotonic()
            # Another test may leave `logging.disable` on (as `refusal.main`
            # with `--task` did); `at_level` re-enables WARNING for this logger.
            with caplog.at_level(logging.WARNING, logger=web.logger.name):
                adapter.stop(grace=0.3)
            assert 0.3 <= time.monotonic() - started < 5
            assert "1 request(s) still in flight after 0.3 s" in caplog.text
        finally:
            release.set()
            worker.join(20)

    def test_reload_swaps_the_bundle_while_requests_keep_succeeding(
        self, golden, bundle, folders
    ):
        adapter = server.Service(bundle)
        adapter.start()
        try:
            url = f"{adapter.address}/predict"
            before = self.call(url, {"records": golden.records[:1]})[1]
            assert before["model_version"] == "golden-1"
            statuses = []
            stop = threading.Event()

            def hammer():
                while not stop.is_set():
                    statuses.append(
                        self.call(url, {"records": golden.records[:1]})[0]
                    )

            threads = [threading.Thread(target=hammer) for number in range(3)]
            for thread in threads:
                thread.start()
            time.sleep(0.2)
            digest = adapter.reload(
                runtime.Directory(path=folders[1], trusted=True)
            )
            time.sleep(0.2)
            stop.set()
            for thread in threads:
                thread.join(20)
            after = self.call(url, {"records": golden.records[:1]})[1]
            assert after["model_version"] == "golden-2"
            assert (
                after["artifact_digest"] == digest != before["artifact_digest"]
            )
            assert after["probabilities"] != before["probabilities"]
            assert statuses and set(statuses) == {200}
            assert adapter.readiness.snapshot()["notes"]["loading"] == str(
                folders[1]
            )
        finally:
            adapter.stop()

    def test_a_failed_reload_keeps_the_old_bundle_serving(self, golden, bundle):
        adapter = server.Service(bundle)
        adapter.start()
        try:

            def broken(readiness):
                readiness.begin(guard.Phase.VERIFYING)
                raise errors.ArtifactError("signature mismatch")

            with pytest.raises(
                errors.ArtifactError, match="signature mismatch"
            ):
                adapter.reload(broken)
            status, body = self.call(
                f"{adapter.address}/predict", {"records": golden.records[:1]}
            )
            assert status == 200 and body["model_version"] == "golden-1"
            assert adapter.health()["ready"] is True
            with pytest.raises(errors.ConfigError, match="no loader"):
                adapter.reload()
        finally:
            adapter.stop()
        adapter.draining = True
        with pytest.raises(guard.UnreadyError, match="draining"):
            adapter.reload(
                runtime.Directory(path=pathlib.Path("unused"), trusted=True)
            )

    def test_reload_recovers_a_service_whose_first_load_failed(self, folders):
        def refuse(readiness):
            readiness.begin(guard.Phase.VERIFYING)
            raise errors.ArtifactError("not yet")

        adapter = server.Service(loader=refuse)
        adapter.start()
        try:
            adapter.loading.join(20)
            assert adapter.health()["ready"] is False
            adapter.reload(runtime.Directory(path=folders[0], trusted=True))
            status, body = self.call(f"{adapter.address}/readyz")
            assert status == 200 and body["model_version"] == "golden-1"
        finally:
            adapter.stop()

    @POSIX
    def test_hold_reloads_on_sighup_and_drains_on_sigterm(
        self, bundle, folders, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(runtime.LINGER, "0")
        monitor = signals.Monitor()
        adapter = server.Service(bundle, monitor=monitor)
        written = tmp_path / "signals.jsonl"
        before = signal.getsignal(signal.SIGTERM)
        reloaded = threading.Event()
        loader = runtime.Directory(path=folders[1], trusted=True)

        def tracked(readiness):
            model = loader(readiness)
            reloaded.set()
            return model

        def drive():
            deadline = time.monotonic() + 20
            while adapter.httpd is None and time.monotonic() < deadline:
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGHUP)
            assert reloaded.wait(20)
            time.sleep(0.1)
            os.kill(os.getpid(), signal.SIGTERM)

        driver = threading.Thread(target=drive)
        driver.start()
        runtime.Host(
            adapter=adapter,
            emitter=runtime.Emitter(
                monitor=monitor, path=written, interval=60.0
            ),
            loader=tracked,
        ).hold()
        driver.join(20)
        assert adapter.loaded.info.version == "golden-2"
        assert adapter.httpd is None and adapter.draining
        lines = written.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and "signals" in json.loads(lines[0])
        assert signal.getsignal(signal.SIGTERM) is before

    @POSIX
    def test_hold_keeps_serving_out_of_rotation_for_the_linger(
        self, golden, bundle
    ):
        # C7: SIGTERM closed the socket at once, while the platform still
        # routed callers here; each connection it then completed was reset.
        adapter = server.Service(bundle)
        seen = {}

        def drive():
            deadline = time.monotonic() + 20
            while adapter.httpd is None and time.monotonic() < deadline:
                time.sleep(0.02)
            url = adapter.address
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.3)
            seen["readyz"] = self.call(f"{url}/readyz")
            seen["predict"] = self.call(
                f"{url}/predict", {"records": golden.records[:1]}
            )
            seen["serving"] = adapter.httpd is not None

        driver = threading.Thread(target=drive)
        driver.start()
        started = time.monotonic()
        runtime.Host(
            adapter=adapter,
            emitter=runtime.Emitter(
                monitor=signals.Monitor(), path=None, interval=60.0
            ),
            linger=1.5,
        ).hold()
        elapsed = time.monotonic() - started
        driver.join(20)
        status, body = seen["readyz"]
        assert status == 503 and body["reason"] == "draining"
        assert seen["predict"][0] == 200
        assert seen["serving"] is True
        assert 1.5 <= elapsed < 10
        assert adapter.httpd is None

    @POSIX
    def test_a_second_stop_signal_ends_the_linger(self, bundle):
        adapter = server.Service(bundle)

        def drive():
            deadline = time.monotonic() + 20
            while adapter.httpd is None and time.monotonic() < deadline:
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.3)
            os.kill(os.getpid(), signal.SIGINT)

        driver = threading.Thread(target=drive)
        driver.start()
        started = time.monotonic()
        runtime.Host(
            adapter=adapter,
            emitter=runtime.Emitter(
                monitor=signals.Monitor(), path=None, interval=60.0
            ),
            linger=30.0,
        ).hold()
        driver.join(20)
        assert time.monotonic() - started < 10
        assert adapter.httpd is None

    def test_the_linger_comes_from_the_environment(self, monkeypatch):
        # C7: the default 0 reset 6 connections in the `default` stop round; it
        # is now the readiness probe window, 3 x (10 s + 2 s).
        monkeypatch.delenv(runtime.LINGER, raising=False)
        probes = contract.Probes()
        window = probes.threshold * (probes.period + probes.timeout)
        assert (
            runtime.Settings(environ=os.environ).lingering()
            == runtime.WINDOW
            == window
            == 36.0
        )
        monkeypatch.setenv(runtime.LINGER, "")
        assert runtime.Settings(environ=os.environ).lingering() == window
        monkeypatch.setenv(runtime.LINGER, "0")
        assert runtime.Settings(environ=os.environ).lingering() == 0.0
        monkeypatch.setenv(runtime.LINGER, "4.5")
        assert runtime.Settings(environ=os.environ).lingering() == 4.5
        monkeypatch.setenv(runtime.LINGER, "-1")
        with pytest.raises(errors.ConfigError, match="linger"):
            runtime.Settings(environ=os.environ).lingering()

    def test_hold_refuses_a_bad_interval_and_a_worker_thread(self, bundle):
        adapter = server.Service(bundle)
        monitor = signals.Monitor()
        with pytest.raises(errors.ConfigError, match="interval"):
            runtime.Host(
                adapter=adapter,
                emitter=runtime.Emitter(monitor=monitor, path=None, interval=0),
            ).hold()
        found = []

        def elsewhere():
            try:
                runtime.Host(
                    adapter=adapter,
                    emitter=runtime.Emitter(
                        monitor=monitor, path=None, interval=1.0
                    ),
                ).hold()
            except errors.ConfigError as error:
                found.append(str(error))

        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join(20)
        assert found == ["serve from the main thread"]

    def test_a_failed_refresh_is_logged_and_serving_continues(
        self, bundle, caplog
    ):
        adapter = server.Service(bundle)
        runtime.Host(
            adapter=adapter,
            emitter=runtime.Emitter(monitor=signals.Monitor()),
        ).refresh()
        assert "reload failed; the previous bundle keeps serving" in caplog.text
        assert adapter.loaded is bundle

    def test_the_drain_time_comes_from_the_environment(self):
        assert runtime.Settings(environ={}).service()["drain"] is None
        assert runtime.Settings(
            environ={"SCMLE_DRAIN_SECONDS": "12"}
        ).service()["drain"] == pytest.approx(12.0)

    @POSIX
    def test_the_serve_command_reloads_and_drains_as_a_process(
        self, golden, folders, tmp_path
    ):
        live = tmp_path / "live"
        live.symlink_to(folders[0], target_is_directory=True)
        written = tmp_path / "signals.jsonl"
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from scmle import cli; sys.exit(cli.Registry.main())",
                "serve",
                str(live),
                "--trusted",
                "--port",
                "0",
                "--signals-file",
                str(written),
                "--signals-interval",
                "0.5",
            ],
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT,
            env={**os.environ, runtime.LINGER: "0"},
        )
        try:
            address, lines = self.announced(process, LISTEN_SECONDS)
            status, body = self.call(
                f"{address}/predict", {"records": golden.records[:2]}
            )
            assert status == 200 and body["model_version"] == "golden-1"
            live.unlink()
            live.symlink_to(folders[1], target_is_directory=True)
            process.send_signal(signal.SIGHUP)
            deadline = time.monotonic() + 30
            version = None
            while time.monotonic() < deadline and version != "golden-2":
                version = self.call(
                    f"{address}/predict", {"records": golden.records[:1]}
                )[1]["model_version"]
                time.sleep(0.1)
            assert version == "golden-2"
            process.send_signal(signal.SIGTERM)
            assert process.wait(60) == cli.EXIT_OK
            rest = "".join(iter(functools.partial(lines.get, timeout=20), None))
            assert "stopping: draining the requests in flight" in rest
            assert written.read_text(encoding="utf-8").count("\n") >= 1
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(20)

    def test_the_monitor_keeps_the_newest_rows_up_to_its_capacity(self):
        monitor = signals.Monitor(signals.Window(minimum=5, capacity=50))
        for step in range(5):
            frame = pandas.DataFrame({"age": range(step * 20, step * 20 + 20)})
            assert monitor.sense(1000.0 + step, frame) == 20
        kept = [row["age"] for at, rows in monitor.features for row in rows]
        assert monitor.held == 50
        assert kept == list(range(50, 100))
        assert [at for at, rows in monitor.features] == [1002.0, 1003.0, 1004.0]
        monitor.prune(1003.5 + monitor.policy.window)
        assert monitor.held == 20
        assert [at for at, rows in monitor.features] == [1004.0]
        assert signals.CAPACITY == 9604
        assert signals.Window().capacity == signals.CAPACITY
        with pytest.raises(errors.InputError, match="capacity"):
            signals.Window(minimum=30, capacity=29)

    def test_the_monitor_follows_the_reference_of_the_bundle_served(
        self, golden, tmp_path
    ):
        first = parity.Model(spec=golden.spec).handwrite()
        first.reference = support_ops.SupportOps.profile(seed=1)
        second = parity.Model(
            spec={**golden.spec, "model_version": "golden-2"}
        ).handwrite()
        second.reference = support_ops.SupportOps.profile(seed=2)
        folder = pathlib.Path(second.save(tmp_path / "two"))
        monitor = signals.Monitor()
        adapter = server.Service(first, monitor=monitor)
        assert monitor.profile is first.reference
        adapter.reload(runtime.Directory(path=folder, trusted=True))
        assert adapter.loaded.info.version == "golden-2"
        assert monitor.profile.encode() == second.reference.encode()
        monitor.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=3, shift=25),
        )
        names = {item.name for item in monitor.evaluate(support_ops.START + 1)}
        assert "feature_psi_max" in names

    def test_a_lazily_loaded_bundle_gives_the_monitor_its_reference(
        self, golden, tmp_path
    ):
        model = parity.Model(spec=golden.spec).handwrite()
        model.reference = support_ops.SupportOps.profile()
        folder = pathlib.Path(model.save(tmp_path / "one"))
        monitor = signals.Monitor()
        adapter = server.Service(
            loader=runtime.Directory(path=folder, trusted=True), monitor=monitor
        )
        assert monitor.profile is None
        adapter.boot()
        assert adapter.health()["ready"] is True
        assert monitor.profile.encode() == model.reference.encode()

    def test_a_monitor_failing_on_a_new_bundle_is_logged(self, bundle, caplog):
        class Broken:
            def tally(self, *args):
                raise RuntimeError("monitor down")

            def sense(self, *args):
                raise RuntimeError("monitor down")

            def adopt(self, profile):
                raise RuntimeError("monitor down")

        adapter = server.Service(bundle, monitor=Broken())
        assert adapter.loaded is bundle
        assert "the signal monitor failed on a new bundle" in caplog.text

    def test_the_serve_command_takes_the_signals_window(self):
        parser = cli.Registry.build()
        args = parser.parse_args(["serve", "model", "--signals-window", "45"])
        assert args.signals_window == 45.0
        assert parser.parse_args(["serve", "model"]).signals_window == 300.0

    def test_a_request_accepted_while_draining_is_still_scored(
        self, golden, bundle
    ):
        adapter = server.Service(bundle)
        adapter.start()
        try:
            # Drain has begun but this connection was already accepted: it is
            # finished, while the probe takes the service out of rotation.
            adapter.draining = True
            status, body = self.call(
                f"{adapter.address}/predict", {"records": golden.records[:1]}
            )
            assert status == 200 and body["model_version"] == "golden-1"
            status, body = self.call(f"{adapter.address}/readyz")
            assert status == 503 and body["reason"] == "draining"
        finally:
            adapter.stop()
