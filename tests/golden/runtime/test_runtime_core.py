"""Golden tests: randomness, reproducibility, retry, config, state, scheduler."""

import dataclasses
import errno
import json
import urllib.error

from scmle.contracts import events
from scmle.runners import reproducibility
from scmle.runtime import config
from scmle.runtime import randomness
from scmle.runtime import retry
from scmle.runtime import scheduler
from scmle.runtime import state
from tests.golden import extras


class Square:
    """A picklable function of one argument."""

    def __call__(self, value: int) -> int:
        return value * value


class TestRandomness:
    """Keyed random streams."""

    def test_streams(self, golden):
        out = {}
        for seed, name, index in [(0, "check", 0), (7, " drift ", 2)]:
            key = f"{seed}/{name}/{index}"
            stream = randomness.Stream(seed=seed, component=name, index=index)
            out[key] = {
                "derive": stream.words(),
                "narrow": stream.narrow(),
                "seed": stream.path(),
                "draws": stream.spawn().random(4),
                "state": stream.sequence().generate_state(2),
                "vet": stream.component,
            }
        out["errors"] = [
            golden.attempt(randomness.Stream, seed=-1, component="a", index=0),
            golden.attempt(randomness.Stream, seed=0, component="  ", index=0),
            golden.attempt(
                randomness.Stream, seed=True, component="a", index=0
            ),
            golden.attempt(randomness.Stream, seed=0, component="a", index=-2),
        ]
        golden.check(out)


class TestReproducibility:
    """Tolerances and comparison across places."""

    def test_compare(self, golden):
        tolerances = reproducibility.Tolerances({"auc": 0.01}, default=0.5)
        out = {
            "lookup": [tolerances.lookup("auc"), tolerances.lookup("other")],
            "report": reproducibility.compare(
                {"auc": 0.9, "loss": 1.0, "gone": 2.0},
                {"auc": 0.905, "loss": 1.7, "new": 3.0},
                tolerances,
                place="cluster",
            ),
            "exact": reproducibility.compare(
                {"a": 1.0},
                {"a": 1.0},
                reproducibility.Tolerances({}),
                place="local",
            ),
            "invalid": [
                golden.attempt(reproducibility.Tolerances, {"a": -1.0}),
                golden.attempt(
                    reproducibility.Tolerances, {}, default=float("nan")
                ),
            ],
        }
        golden.check(out)


class TestRetry:
    """Retry policy and the retrying call."""

    def test_policy(self, golden):
        policy = retry.Retries(
            attempts=5,
            base_delay_seconds=0.25,
            factor=3.0,
            max_delay_seconds=2.0,
        )
        stored = policy.encode()
        out = {
            "default": retry.Retries().encode(),
            "delays": policy.delays(),
            "delay": [policy.delay(n) for n in range(1, 6)],
            "stored": stored,
            "read": retry.Retries.decode(stored),
            "readold": retry.Retries.decode(policy.anchor()),
            "anchor": policy.anchor(),
            "invalid": [
                golden.attempt(retry.Retries, attempts=0),
                golden.attempt(retry.Retries, factor=0.5),
                golden.attempt(retry.Retries, base_delay_seconds=-1.0),
                golden.attempt(retry.Retries, max_delay_seconds=float("inf")),
            ],
        }
        golden.check(out)

    def test_transient(self, golden):
        cases = {
            "transient": retry.TransientError("x"),
            "timeout": TimeoutError(),
            "connection": ConnectionResetError(),
            "http503": urllib.error.HTTPError("u", 503, "m", {}, None),
            "http404": urllib.error.HTTPError("u", 404, "m", {}, None),
            "urltimeout": urllib.error.URLError(TimeoutError()),
            "urlother": urllib.error.URLError("dns"),
            "eagain": OSError(errno.EAGAIN, "again"),
            "enoent": OSError(errno.ENOENT, "missing"),
            "eacces": OSError(errno.EACCES, "denied"),
            "value": ValueError("v"),
        }
        golden.check({k: retry.Transience.judge(v) for k, v in cases.items()})

    def test_call(self, golden):
        waits = []
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise TimeoutError("slow")
            return "done"

        policy = retry.Retries(attempts=4, base_delay_seconds=1.0)
        result = policy.call(flaky, sleep=waits.append)
        exhausted = []

        def always():
            raise retry.TransientError("again")

        failure = golden.attempt(
            retry.Retries(attempts=2).call,
            always,
            sleep=exhausted.append,
        )

        def fatal():
            raise KeyError("k")

        golden.check(
            {
                "result": result,
                "calls": len(calls),
                "waits": waits,
                "failure": failure,
                "exhaustedwaits": exhausted,
                "fatal": golden.attempt(policy.call, fatal, sleep=waits.append),
                "custom": golden.attempt(
                    retry.Retries(attempts=2).call,
                    fatal,
                    judge=lambda error: True,
                    sleep=lambda wait: None,
                ),
            }
        )


class TestConfig:
    """The optional JSON overlay of specification sections."""

    def test_overlay(self, golden, tmp_path):
        good = tmp_path / "good.json"
        good.write_text(json.dumps({"derivation": {}, "search": {}}))
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"nonsense": {}}))
        loaded = config.Overlay.read(good).sections
        golden.check(
            {
                "none": config.Overlay.read(None).sections,
                "keys": sorted(loaded),
                "types": {k: type(v).__name__ for k, v in loaded.items()},
                "values": loaded,
                "bad": golden.attempt(config.Overlay.read, bad),
                "sections": sorted(config.SECTIONS),
                "keywords": config.KEYWORDS,
            }
        )


class TestState:
    """Lifecycle machines."""

    def test_table(self, golden):
        golden.check(
            {
                "table": {k.value: v for k, v in state.TABLE.items()},
                "terminal": state.TERMINAL,
                "chain": state.Machine.chain(("a", "b", "c"), frozenset({"x"})),
            }
        )

    def test_tracker(self, golden):
        log = events.Log()
        tracker = state.Tracker("run1", log, config_hash="abc")
        tracker.transition(state.Progress.VALIDATING, "check", ("a.json",))
        wrong = golden.attempt(tracker.transition, state.Progress.TESTING)
        tracker.transition(state.Progress.FAILED, "boom")
        terminal = golden.attempt(tracker.transition, state.Progress.CREATED)
        machine = state.Machine({"a": frozenset({"b"})}, "a")
        machine.transition("b")
        golden.check(
            {
                "events": [
                    {
                        k: v
                        for k, v in dataclasses.asdict(e).items()
                        if k != "timestamp"
                    }
                    for e in log.events
                ],
                "state": tracker.state,
                "wrong": wrong,
                "terminal": terminal,
                "machine": machine.state,
                "machineend": golden.attempt(machine.transition, "a"),
            }
        )


class TestScheduler:
    """Executor selection and mapping."""

    def test_select(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        serial = scheduler.Executor.select(1)
        pool = scheduler.Executor.select(3)
        golden.check(
            {
                "serial": [
                    serial.name,
                    serial.workers,
                    serial.map(Square(), [1, 2, 3]),
                ],
                "pool": [pool.name, pool.workers, pool.map(Square(), [4])],
                "unknown": golden.attempt(
                    scheduler.Executor.select, 2, "spark"
                ),
                "small": golden.attempt(scheduler.Pool, 1),
                "ray": golden.attempt(scheduler.Executor.select, 2, "ray"),
            }
        )
