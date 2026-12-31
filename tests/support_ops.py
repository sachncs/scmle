"""Synthetic traffic, references and signal windows for operations tests."""

import numpy
import pandas

from scmle.data import reference
from scmle.operations import signals

START = 1_000_000.0


class SupportOps:
    """The support ops helpers."""

    @staticmethod
    def frame(rows=400, seed=0, shift=0.0, missing=0.0, unseen=0.0):
        """Features shaped like the golden model's: two numbers and a plan."""
        rng = numpy.random.default_rng(seed)
        age = rng.normal(40.0 + shift, 10.0, rows)
        balance = rng.lognormal(7.0, 0.5, rows) * (1.0 + shift / 40.0)
        plan = rng.choice(["basic", "pro"], rows)
        if unseen:
            plan = numpy.where(rng.random(rows) < unseen, "enterprise", plan)
        out = pandas.DataFrame({"age": age, "balance": balance, "plan": plan})
        if missing:
            hole = rng.random(rows) < missing
            out.loc[hole, "age"] = numpy.nan
        return out

    @staticmethod
    def profile(rows=2000, seed=99):
        base = SupportOps.frame(rows, seed)
        score = (base["age"] - 40.0) / 10.0
        return reference.Baseline(
            features={
                "age": reference.Deciles.fit(base["age"]),
                "balance": reference.Deciles.fit(base["balance"]),
                "plan": reference.Frequencies.fit(base["plan"]),
            },
            output=reference.Deciles.fit(score),
            name="score",
            metrics={},
        )

    @staticmethod
    def monitor(window=300.0, minimum=30, **thresholds):
        return signals.Monitor(
            signals.Window(window=window, minimum=minimum),
            signals.Thresholds(**thresholds),
            SupportOps.profile(),
        )

    @staticmethod
    def healthy_traffic(watch, count=200, at=START, status=200, seconds=0.05):
        for step in range(count):
            watch.tally(at + step * 0.1, "/predict", status, seconds)

    @staticmethod
    def named(rows, name):
        return next(row for row in rows if row.name == name)
