"""Inference resource measurement and constraint checking.

Latency and size are measured on the machine running the workflow; the
numbers are only meaningful for that hardware, which is recorded alongside.
"""

import dataclasses
import io
import logging
import platform
import time
from typing import Any
from typing import ClassVar

import joblib
import numpy
import pandas

logger = logging.getLogger(__name__)

BYTES_PER_MB = 1024 * 1024
LATENCY_ROWS = 30


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Usage:
    """Measured serving cost of a fitted candidate.

    Attributes:
        size: Joblib-serialized size in megabytes (1024 * 1024 bytes).
        latency: 95th percentile single-row prediction latency.
        timed: Number of single-row predictions timed.
        machine: Architecture, operating system and Python version the
            numbers belong to.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    size: float
    latency: float
    timed: int
    machine: str

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A mapping of every field of the measurement.
        """
        return dataclasses.asdict(self)

    @classmethod
    def measure(
        cls,
        estimator: Any,
        features: pandas.DataFrame,
        rows: int = LATENCY_ROWS,
    ) -> "Usage":
        """Measures serialized size and single-row prediction latency.

        Args:
            estimator: Fitted candidate.
            features: Rows to time predictions on; only the first `rows`
                are used.
            rows: Maximum number of single-row predictions to time, after
                one untimed warm-up prediction.

        Returns:
            The measured usage.
        """
        buffer = io.BytesIO()
        joblib.dump(estimator, buffer)
        sample = features.head(rows)
        estimator.predict(sample.head(1))  # Warm-up, excluded from timing.
        timings = []
        for position in range(len(sample)):
            started = time.perf_counter()
            estimator.predict(sample.iloc[[position]])
            timings.append((time.perf_counter() - started) * 1000.0)
        usage = cls(
            size=buffer.getbuffer().nbytes / BYTES_PER_MB,
            latency=float(numpy.percentile(timings, 95)),
            timed=len(timings),
            machine=f"{platform.machine()} {platform.system()} "
            f"python {platform.python_version()}",
        )
        logger.debug("serving cost measured over %d predictions", usage.timed)
        return usage


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Constraints:
    """Serving constraints a candidate must satisfy.

    Attributes:
        size: Largest allowed serialized size, in megabytes.
        latency: Largest allowed p95 single-row latency, in milliseconds.
        headroom: Multiplier on the measured latency, for serving hardware
            slower than this machine.
    """

    size: float | None = None
    latency: float | None = None
    headroom: float = 1.0

    @property
    def active(self) -> bool:
        """Whether any limit is set."""
        return self.size is not None or self.latency is not None

    def violations(self, usage: Usage) -> list[str]:
        """Lists the limits a measurement breaks.

        Args:
            usage: The measured model size and latency.

        Returns:
            One message per broken limit; empty when none is broken. Latency
            is compared after multiplying by `headroom`.
        """
        broken = []
        if self.size is not None and usage.size > self.size:
            broken.append(f"model size {usage.size:.2f} MB > {self.size} MB")
        scaled = usage.latency * self.headroom
        if self.latency is not None and scaled > self.latency:
            broken.append(
                f"p95 latency {scaled:.1f} ms (measured "
                f"{usage.latency:.1f} ms x safety factor "
                f"{self.headroom:g}) > "
                f"{self.latency} ms"
            )
        return broken
