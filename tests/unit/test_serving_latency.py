"""Concurrent requests cost about one model call each, not a collapse (C7).

C7 measured a 1-record request at p95 0.662 s against 0.1 s with four
clients, although one request alone took about 0.01 s. On the free-threaded
interpreter, model calls on one shared scikit-learn forest that run at once
contend on the shared trees and the global warnings lock that scikit-learn
takes once per tree; four concurrent 1-record calls each took about 0.3 s
instead of 0.004 s. The server now runs read-only model calls one at a time
through `turnstile.Turnstile`, which a hung call cannot keep shut.
"""

import json
import socket
import statistics
import threading
import time
import urllib.request

import pytest

from benchmarks import reliability
import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models import registry
from scmle.preparation import preprocessing
from scmle.serving import server
from scmle.serving.server import turnstile
from scmle.serving.server import workers

# The C7 harness: four clients (`benchmarks.evidence.service.CLIENTS`).
CLIENTS = server.MAX_CONCURRENT_REQUESTS // 2
REQUESTS = 12
# A fully serialized request waits for at most CLIENTS - 1 calls ahead of it,
# so its median is at most CLIENTS times one request alone. SLACK doubles
# that twice for scheduler noise on a loaded machine; the defect measured
# 60 times one request alone, far beyond CLIENTS * SLACK = 16.
SLACK = 4.0


class Recorder:
    """A monitor that remembers the thread each request finished on."""

    def __init__(self):
        self.threads = []

    def tally(self, at, route, status, seconds):
        self.threads.append(threading.current_thread())

    def sense(self, at, frame):
        return 0

    def adopt(self, profile):
        pass


# Idle sockets: more than the listen backlog, the cap the reused threads had.
IDLE = socket.SOMAXCONN + 8
# A health probe behind idle connections must answer well inside the 10 s
# request I/O timeout those connections may hold their threads for; 2 s is
# a fifth of it, and the probe takes about 0.01 s when nothing holds it.
PROBE_SECONDS = 2.0


class TestServingLatency:
    """The serving latency tests."""

    @pytest.fixture(scope="module")
    def forest(self, tmp_path_factory):
        """The C7 bundle: the product's random forest on 5000 rows."""
        frame = reliability.binary_data(rows=5000, seed=7)
        target = frame.pop("y")
        plan = data.Blueprint(numeric=("a", "b"), categorical=("c",))
        spec = registry.Catalog.stock().get("random_forest")
        fitted = preprocessing.Candidate(plan=plan).instantiate(
            spec, tasks.Task.BINARY, 0
        )
        fitted.fit(frame, target)
        model = scmle.artifacts.bundle.Bundle.create(
            fitted,
            plan,
            frame,
            "y",
            "binary_classification",
            "roc_auc",
            "forest",
        )
        folder = tmp_path_factory.mktemp("latency") / "forest"
        model.save(folder)
        records = [
            {str(key): value for key, value in row.items()}
            for row in reliability.binary_data(rows=1, seed=8)
            .drop(columns="y")
            .to_dict("records")
        ]
        loaded = scmle.artifacts.bundle.Bundle.load(folder, trusted=True)
        return loaded, records

    @staticmethod
    def post(url, body):
        request = urllib.request.Request(
            url, body, {"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status == 200
            response.read()
        return time.perf_counter() - started

    def test_concurrent_one_record_requests_do_not_collapse(self, forest):
        bundle, records = forest
        adapter = server.Service(bundle)
        adapter.start()
        url = f"{adapter.address}/predict"
        body = json.dumps({"records": records}).encode()
        try:
            alone = statistics.median(
                self.post(url, body) for ignored in range(10)
            )
            seconds = []

            def client():
                seconds.extend(
                    self.post(url, body) for ignored in range(REQUESTS)
                )

            threads = [
                threading.Thread(target=client) for ignored in range(CLIENTS)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(120)
        finally:
            adapter.stop()
        assert len(seconds) == CLIENTS * REQUESTS
        together = statistics.median(seconds)
        assert together <= CLIENTS * SLACK * alone, (together, alone)

    def test_a_hung_holder_cannot_keep_the_turnstile_shut(self):
        gate = turnstile.Turnstile(0.2)
        entered = threading.Event()
        release = threading.Event()

        def hung():
            with gate.hold():
                entered.set()
                release.wait(20)

        holder = threading.Thread(target=hung, daemon=True)
        holder.start()
        try:
            assert entered.wait(10)
            started = time.monotonic()
            with gate.hold():
                waited = time.monotonic() - started
            assert 0.2 <= waited < 5
            started = time.monotonic()
            with gate.hold():
                assert time.monotonic() - started < 0.1
        finally:
            release.set()
            holder.join(10)

    def test_waiters_on_an_abandoned_turnstile_still_take_turns(self):
        gate = turnstile.Turnstile(0.2)
        release = threading.Event()
        entered = threading.Event()
        inside = []
        most = []
        lock = threading.Lock()

        def hung():
            with gate.hold():
                entered.set()
                release.wait(20)

        def waiter():
            with gate.hold():
                with lock:
                    inside.append(1)
                    most.append(len(inside))
                time.sleep(0.05)
                with lock:
                    inside.pop()

        holder = threading.Thread(target=hung, daemon=True)
        holder.start()
        assert entered.wait(10)
        waiters = [threading.Thread(target=waiter) for ignored in range(3)]
        try:
            for thread in waiters:
                thread.start()
            for thread in waiters:
                thread.join(10)
        finally:
            release.set()
            holder.join(10)
        assert len(most) == 3 and max(most) == 1

    def test_a_turnstile_needs_a_positive_wait(self):
        with pytest.raises(errors.ConfigError):
            turnstile.Turnstile(0)

    def test_connections_are_answered_on_reused_threads(self, forest):
        # C7: each connection started a thread; on the free-threaded
        # interpreter what a monitor kept of a request pinned that ended
        # thread's heap pages, and the replica grew by about 25 KiB a request.
        bundle, ignored = forest
        recorder = Recorder()
        adapter = server.Service(bundle, monitor=recorder)
        adapter.start()
        try:
            for ignored in range(40):
                with urllib.request.urlopen(
                    f"{adapter.address}/livez", timeout=10
                ) as response:
                    assert response.status == 200
        finally:
            adapter.stop()
        assert len(recorder.threads) == 40
        assert len({id(thread) for thread in recorder.threads}) <= 2

    def test_idle_connections_cannot_starve_a_health_probe(self, forest):
        # Review of the reused threads: a hard cap of SOMAXCONN threads
        # let that many idle sockets, which never send a request, hold every
        # thread for the I/O timeout, and /livez waited 9.5 s behind them.
        bundle, ignored = forest
        adapter = server.Service(bundle)
        adapter.start()
        host, port = adapter.address.removeprefix("http://").rsplit(":", 1)
        idle = []
        try:
            idle.extend(
                socket.create_connection((host, int(port)), 10)
                for ignored in range(IDLE)
            )
            time.sleep(0.2)
            started = time.perf_counter()
            with urllib.request.urlopen(
                f"{adapter.address}/livez", timeout=30
            ) as response:
                assert response.status == 200
            waited = time.perf_counter() - started
        finally:
            for connection in idle:
                connection.close()
            adapter.stop()
        assert waited < PROBE_SECONDS, waited

    def test_a_crew_without_a_cap_starts_a_thread_whenever_all_are_busy(self):
        crew = workers.Crew(None, "connection")
        release = threading.Event()
        try:
            held = [crew.submit(release.wait, 10) for ignored in range(6)]
            quick = crew.submit(lambda: 7)
            assert quick.result(2) == 7
            assert len(crew.threads) == 7
        finally:
            release.set()
            crew.shutdown()
        assert all(future.result(1) for future in held)

    def test_idle_threads_beyond_need_retire(self):
        crew = workers.Crew(None, "connection", retire=0.2)
        release = threading.Event()
        try:
            held = [crew.submit(release.wait, 10) for ignored in range(4)]
            release.set()
            assert all(future.result(5) for future in held)
            deadline = time.monotonic() + 5
            while crew.threads and time.monotonic() < deadline:
                time.sleep(0.05)
            assert crew.threads == []
            assert crew.submit(lambda: 3).result(2) == 3
            assert len(crew.threads) == 1
        finally:
            crew.shutdown()
