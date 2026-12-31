"""The generated service feeds the operations signals from real requests."""

import json
import pathlib
import urllib.error
import urllib.request

import pytest

from scmle.deploy import parity
from scmle.operations import signals
from scmle.serving import runtime
from scmle.serving import server

ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestServiceSignals:
    """The service signals tests."""

    @pytest.fixture(scope="module")
    def reference(self):
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        return parity.Model(spec=golden.spec).handwrite(), golden

    @staticmethod
    def call(base, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            base + path, data, {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                return reply.status
        except urllib.error.HTTPError as error:
            return error.code

    @staticmethod
    def serialize(golden):
        return [dict(row) for row in golden.records[:3]]

    def test_every_finished_request_is_recorded_with_route_status_and_time(
        self,
        reference,
    ):
        bundle, golden = reference
        monitor = signals.Monitor()
        adapter = server.Service(bundle, monitor=monitor)
        adapter.start()
        try:
            base = adapter.address
            assert self.call(base, "/livez") == 200
            assert (
                self.call(base, "/predict", {"records": self.serialize(golden)})
                == 200
            )
            assert self.call(base, "/nope") == 404
            assert self.call(base, "/predict", {"records": "bad"}) == 400
        finally:
            adapter.stop()
        seen = [
            (route, status)
            for ignored, route, status, ignored in monitor.requests
        ]
        assert ("/livez", 200) in seen and ("/predict", 200) in seen
        assert ("/nope", 404) in seen and ("/predict", 400) in seen
        assert all(
            seconds >= 0
            for ignored, ignored, ignored, seconds in monitor.requests
        )

    def test_scored_features_are_sampled_into_the_monitor(self, reference):
        bundle, golden = reference
        monitor = signals.Monitor(signals.Window(sampling=1.0, seed=1))
        adapter = server.Service(bundle, monitor=monitor)
        adapter.start()
        try:
            base = adapter.address
            assert (
                self.call(base, "/predict", {"records": self.serialize(golden)})
                == 200
            )
        finally:
            adapter.stop()
        assert sum(len(frame) for ignored, frame in monitor.features) == 3

    def test_a_failing_monitor_never_breaks_serving(self, reference):
        bundle, golden = reference

        class Broken:
            def tally(self, *args):
                raise RuntimeError("monitor down")

            def sense(self, *args):
                raise RuntimeError("monitor down")

        adapter = server.Service(bundle, monitor=Broken())
        adapter.start()
        try:
            base = adapter.address
            assert (
                self.call(base, "/predict", {"records": self.serialize(golden)})
                == 200
            )
        finally:
            adapter.stop()

    def test_the_runtime_writes_evaluated_signals_as_json_lines(self, tmp_path):
        monitor = signals.Monitor()
        for second in range(50):
            monitor.tally(1000.0 + second, "/predict", 200, 0.01)
        target = tmp_path / "signals.jsonl"
        written = runtime.Emitter(monitor=monitor, path=target).emit(1060.0)
        line = json.loads(target.read_text().splitlines()[0])
        assert line["at"] == 1060.0 and line["signals"]
        assert written == len(line["signals"])
        names = {item["name"] for item in line["signals"]}
        assert names  # at least the service signals exist without a profile
        runtime.Emitter(monitor=monitor, path=target).emit(1061.0)
        assert len(target.read_text().splitlines()) == 2

    def test_the_settings_choose_the_signal_file_interval_and_window(self):
        chosen = runtime.Settings(
            environ={
                "SCMLE_SIGNALS_FILE": "/var/run/signals.jsonl",
                "SCMLE_SIGNALS_INTERVAL": "15",
                "SCMLE_SIGNALS_WINDOW": "120",
            }
        ).cadence()
        assert chosen.encode() == {
            "path": "/var/run/signals.jsonl",
            "interval": 15.0,
            "window": 120.0,
        }
        assert runtime.Settings(environ={}).cadence().encode() == {
            "path": None,
            "interval": 60.0,
            "window": 300.0,
        }
