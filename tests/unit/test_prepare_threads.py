"""Preparation runs under the thread cap its cost models were fitted at."""

import numpy
import pandas
import threadpoolctl

from scmle.contracts import tasks
from scmle.data.readers import tabular
import scmle.data.validation.target
from scmle.pipeline import profiler


class TestPrepareThreads:
    """The prepare threads tests."""

    @staticmethod
    def wide(rows=400, columns=40, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            rng.normal(size=(rows, columns)),
            columns=[f"x{index}" for index in range(columns)],
        )
        frame["y"] = (frame["x0"] + rng.normal(size=rows) > 0).astype(int)
        return frame

    @staticmethod
    def config(cpu=None):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            task="auto",
            resources=tasks.Resources(cpu=cpu),
        )

    @staticmethod
    def run(frame, spec):
        resolved = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame["y"]
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(frame, manifest, resolved)

    @staticmethod
    def openmp():
        return max(
            (
                entry["num_threads"]
                for entry in threadpoolctl.threadpool_info()
                if entry["user_api"] == "openmp"
            ),
            default=1,
        )

    def test_cap_never_exceeds_the_configured_cpu_or_the_preparation_cap(self):
        assert profiler.Profiler.cap(None) == profiler.THREADS
        assert profiler.Profiler.cap(1) == 1
        assert profiler.Profiler.cap(64) == min(64, profiler.THREADS)

    def test_profile_runs_under_the_preparation_cap(self, monkeypatch):
        seen = []
        original = profiler.Profiler.portray

        def spy(self, *args, **kwargs):
            seen.append(TestPrepareThreads.openmp())
            return original(self, *args, **kwargs)

        monkeypatch.setattr(profiler.Profiler, "portray", spy)
        self.run(self.wide(), self.config())
        assert seen == [profiler.THREADS]

    @staticmethod
    def strip(value):
        # Wall-clock seconds are measurements of the run, not prepared output.
        if isinstance(value, dict):
            return {
                key: TestPrepareThreads.strip(item)
                for key, item in value.items()
                if key not in ("seconds", "read_seconds")
            }
        if isinstance(value, list | tuple):
            return [TestPrepareThreads.strip(item) for item in value]
        return value

    def test_the_cap_leaves_the_prepared_profile_unchanged(self, monkeypatch):
        frame = self.wide()
        capped = self.run(frame, self.config()).encode()
        monkeypatch.setattr(profiler, "THREADS", 8)
        free = self.run(frame, self.config(cpu=8)).encode()
        assert self.strip(capped) == self.strip(free)
