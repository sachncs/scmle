"""Preparation runs under the thread cap its cost models were fitted at."""

import numpy
import pandas
import threadpoolctl

from scmle.contracts import tasks
from scmle.data.readers import tabular
import scmle.data.validation.target
from scmle.pipeline import profiler


def wide(rows=400, columns=40, seed=0):
    rng = numpy.random.default_rng(seed)
    frame = pandas.DataFrame(
        rng.normal(size=(rows, columns)),
        columns=[f"x{index}" for index in range(columns)],
    )
    frame["y"] = (frame["x0"] + rng.normal(size=rows) > 0).astype(int)
    return frame


def config(cpu=None):
    return tasks.Config(
        data=tasks.Dataset(uri="m", target="y"),
        task="auto",
        resources=tasks.Resources(cpu=cpu),
    )


def run(frame, spec):
    resolved = scmle.data.validation.target.Resolver.choose(spec).resolve(
        frame["y"]
    )
    manifest = tabular.Snapshot(frame=frame).manifest("y")
    return profiler.Profiler(spec).profile(frame, manifest, resolved)


def openmp():
    return max(
        (
            entry["num_threads"]
            for entry in threadpoolctl.threadpool_info()
            if entry["user_api"] == "openmp"
        ),
        default=1,
    )


def test_cap_never_exceeds_the_configured_cpu_or_the_preparation_cap():
    assert profiler.Profiler.cap(None) == profiler.THREADS
    assert profiler.Profiler.cap(1) == 1
    assert profiler.Profiler.cap(64) == min(64, profiler.THREADS)


def test_profile_runs_under_the_preparation_cap(monkeypatch):
    seen = []
    original = profiler.Profiler.portray

    def spy(self, *args, **kwargs):
        seen.append(openmp())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(profiler.Profiler, "portray", spy)
    run(wide(), config())
    assert seen == [profiler.THREADS]


def strip(value):
    # Wall-clock seconds are measurements of the run, not prepared output.
    if isinstance(value, dict):
        return {
            key: strip(item)
            for key, item in value.items()
            if key not in ("seconds", "read_seconds")
        }
    if isinstance(value, list | tuple):
        return [strip(item) for item in value]
    return value


def test_the_cap_leaves_the_prepared_profile_unchanged(monkeypatch):
    frame = wide()
    capped = run(frame, config()).encode()
    monkeypatch.setattr(profiler, "THREADS", 8)
    free = run(frame, config(cpu=8)).encode()
    assert strip(capped) == strip(free)
