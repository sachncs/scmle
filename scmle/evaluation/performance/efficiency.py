"""Serving cost: latency quantiles, throughput, memory, size and energy (M3).

`Latency` times single-row predictions and reports the 50th, 95th and
99th percentiles with exact distribution-free bounds (order statistics
chosen by the binomial), the batch throughput, the peak memory of a batch
prediction, and an energy figure that is a declared estimate (measured
seconds times a declared power), never a measurement. `Footprint` holds
the serialized size to the declared limit. Both gate only on a declared
`resources.Constraints` limit; without one they report the measurement
as unassessable. The numbers belong to the machine that measured them,
which `detail` names.
"""

import logging
import time
import tracemalloc
from typing import ClassVar

import numpy
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation import resources
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Latency(probe.Probe):
    """M3: single-row latency quantiles against a declared limit.

    `timed` single-row predictions are timed after one untimed warm-up,
    cycling through the evaluation rows; the deadline is checked before
    each. Each reported percentile carries the exact interval of a
    quantile: with n sorted timings, the order statistics whose ranks are
    the binomial(n, q) quantiles at the two tails (no upper bound when the
    upper rank passes n). The deciding statistic is the 95th percentile
    times `Constraints.headroom`, held to `Constraints.latency` as a
    ceiling named `latency`, as the existing serving constraint is. Beside
    it: throughput of one batch prediction over the evaluation rows, its
    peak traced memory, and the energy estimate. Catalogue id M3,
    references [1] [36] of ml_testing.md.

    Attributes:
        timed: Single-row predictions timed, 200. Derivation: an exact
            upper bound at level 0.95 needs 0.99^n <= 0.025 for the 99th
            percentile (n >= 367) and 0.95^n <= 0.025 for the 95th
            (n >= 72); 200 bounds the 95th on both sides (its upper rank
            is near 197) and gives the 99th its lower bound, at a cost of
            200 single predictions.
        watts: Declared power of one busy core, 15.0 W, for the energy
            estimate only. Derivation: an assumption, not a measurement:
            a desktop or server processor's package power under load
            divided over its cores is of this order; the figure is labelled
            an estimate and never gated (M4 measures energy).
    """

    name = "latency"
    ids = ("M3",)
    axis = verdict.Axis.REPRODUCIBILITY
    cost = verdict.Cost.CHEAP
    citations = ("[1]", "[36]")
    timed: ClassVar[int] = 200
    watts: ClassVar[float] = 15.0
    fixed = 0.05
    passes = 2.0
    shares: ClassVar[tuple[float, ...]] = (0.50, 0.95, 0.99)

    def __init__(
        self, constraints: resources.Constraints | None = None
    ) -> None:
        """Holds the declared serving constraints.

        Args:
            constraints: The declared limits; None when none is declared.
        """
        self.constraints = constraints or resources.Constraints()

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Times predictions and holds the 95th percentile to the limit.

        Args:
            inputs: The fitted candidate and evaluation rows.

        Returns:
            Fail when the scaled 95th percentile is shown above the limit,
            pass when not; unassessable (with the measurement) when no
            latency limit is declared; truncated when the deadline cut the
            timing.
        """
        estimator, features = inputs.estimator, inputs.features
        estimator.predict(features.iloc[[0]])  # warm-up, not timed
        timings: list[float] = []
        for done in range(self.timed):
            if inputs.expired():
                partial = self.quantile(timings, 0.95).estimate
                return self.truncate(
                    done=done,
                    planned=self.timed,
                    statistic=partial,
                    threshold=self.threshold(),
                    detail={"unit": "ms"},
                )
            row = features.iloc[[done % len(features)]]
            began = time.perf_counter()
            estimator.predict(row)
            timings.append((time.perf_counter() - began) * 1000.0)
        detail = {**self.batch(inputs), **self.quantiles(timings)}
        headroom = self.constraints.headroom
        middle = self.quantile(timings, 0.95)
        scaled = probe.Interval(
            estimate=None
            if middle.estimate is None
            else middle.estimate * headroom,
            low=None if middle.low is None else middle.low * headroom,
            high=None if middle.high is None else middle.high * headroom,
        )
        threshold = self.threshold()
        if threshold is None:
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=scaled.estimate,
                low=scaled.low,
                high=scaled.high,
                reason="no latency limit declared: measured, not tested",
                detail=detail,
            )
        return self.decide(scaled, threshold, detail)

    def threshold(self) -> verdict.Ceiling | None:
        """The declared latency limit as a ceiling.

        Returns:
            The ceiling named `latency`, None without a limit.
        """
        limit = self.constraints.latency
        return (
            None
            if limit is None
            else verdict.Ceiling(name="latency", value=limit)
        )

    def quantiles(self, timings: list[float]) -> dict[str, float | str | None]:
        """Each reported percentile with its exact bounds.

        Args:
            timings: Single-row latencies in milliseconds.

        Returns:
            `p50`, `p95`, `p99` and their `low` and `high` bounds, keyed
            like `p95low`, plus the count timed and the unit.
        """
        found: dict[str, float | str | None] = {
            "timed": float(len(timings)),
            "unit": "ms",
        }
        for share in self.shares:
            key = f"p{round(share * 100)}"
            interval = self.quantile(timings, share)
            found[key] = interval.estimate
            found[f"{key}low"] = interval.low
            found[f"{key}high"] = interval.high
        return found

    @staticmethod
    def quantile(timings: list[float], share: float) -> probe.Interval:
        """A quantile with its exact distribution-free interval.

        Args:
            timings: The measurements.
            share: The quantile's level, in (0, 1).

        Returns:
            The sample quantile and the order statistics at the binomial
            ranks of the two tails at `probe.LEVEL`; a bound is None when
            its rank falls outside the sample; all None without timings.
        """
        count = len(timings)
        if count == 0:
            return probe.Interval(estimate=None)
        ordered = numpy.sort(timings)
        tail = (1.0 - probe.LEVEL) / 2.0
        lower = int(stats.binom.ppf(tail, count, share))
        upper = int(stats.binom.ppf(1.0 - tail, count, share)) + 1
        return probe.Interval(
            estimate=float(numpy.quantile(ordered, share)),
            low=float(ordered[lower - 1]) if lower >= 1 else None,
            high=float(ordered[upper - 1]) if upper <= count else None,
        )

    def batch(self, inputs: diagnostics.Input) -> dict[str, float | str | None]:
        """Throughput, peak memory and energy of one batch prediction.

        Args:
            inputs: The fitted candidate and evaluation rows.

        Returns:
            `throughput` (rows per second), `memory` (peak traced
            megabytes), `energy` (estimated millijoules per row, from
            `watts`), `basis` saying it is an estimate, and `machine`.
        """
        features = inputs.features
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        began = time.perf_counter()
        inputs.estimator.predict(features)
        seconds = time.perf_counter() - began
        peak = tracemalloc.get_traced_memory()[1]
        if not tracing:
            tracemalloc.stop()
        rows = len(features)
        return {
            "throughput": rows / seconds if seconds > 0 else None,
            "memory": peak / resources.BYTES_PER_MB,
            "energy": 1000.0 * self.watts * seconds / rows,
            "basis": f"estimate: declared {self.watts:g} W x measured "
            "seconds, not a measurement",
            "machine": resources.Usage.measure(
                inputs.estimator, features, rows=1
            ).machine,
        }


class Footprint(probe.Probe):
    """M3: the serialized model size against a declared limit.

    The joblib-serialized size (`resources.Usage.measure`) is an exact
    reading (low = high), held to `Constraints.size` as a ceiling named
    `size`; without a declared limit it is reported as unassessable.
    Catalogue id M3, references [1] [36] of ml_testing.md.
    """

    name = "footprint"
    ids = ("M3",)
    axis = verdict.Axis.REPRODUCIBILITY
    cost = verdict.Cost.CHEAP
    citations = ("[1]", "[36]")
    fixed = 0.02

    def __init__(
        self, constraints: resources.Constraints | None = None
    ) -> None:
        """Holds the declared serving constraints.

        Args:
            constraints: The declared limits; None when none is declared.
        """
        self.constraints = constraints or resources.Constraints()

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Serializes the model and holds its size to the limit.

        Args:
            inputs: The fitted candidate and evaluation rows.

        Returns:
            Fail when the size exceeds the limit, pass otherwise;
            unassessable (with the size) when no limit is declared.
        """
        usage = resources.Usage.measure(
            inputs.estimator, inputs.features, rows=1
        )
        detail = {"unit": "MB", "machine": usage.machine}
        limit = self.constraints.size
        if limit is None:
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=usage.size,
                low=usage.size,
                high=usage.size,
                reason="no size limit declared: measured, not tested",
                detail=detail,
            )
        return self.decide(
            probe.Interval(
                estimate=usage.size, low=usage.size, high=usage.size
            ),
            verdict.Ceiling(name="size", value=limit),
            detail,
        )
