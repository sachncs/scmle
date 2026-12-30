"""Request, latency, error, resource and availability metrics.

A small registry with counters, gauges and histograms and a text exposition in
the Prometheus format (version 0.0.4). `Instrumentation` records what a
serving process sees: requests by route and status, a latency histogram,
resident memory and CPU time. Availability is defined here and nowhere else:
a request is *unavailable* when the service answered 5xx or 429 (it could
not take the work); a 4xx caused by the caller counts as available.

The registry keeps cumulative values, as Prometheus expects. Windowed rates
for alerting are computed from events by `scmle.operations.signals`.
"""

from collections.abc import Mapping
import http
import importlib
import logging
import math
import re
import sys
import threading
import time
from typing import Any

from scmle.contracts import errors
from scmle.runtime import logs

logger = logging.getLogger(__name__)

DEFAULT_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)
NAME_PATTERN = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
LABEL_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
UNAVAILABLE_STATUSES = frozenset({429})


class Labels(tuple[tuple[str, str], ...]):
    """The label pairs of one series, sorted by name."""

    __slots__ = ()

    @classmethod
    def freeze(cls, labels: Mapping[str, str] | None) -> "Labels":
        """Validates label names and returns them as sorted pairs.

        Args:
            labels: Label names and values, or None.

        Returns:
            The label pairs sorted by name; empty for None.

        Raises:
            TypeError: If a label value is not text.
            ValueError: If a label name is invalid or starts with two
                underscores.
        """
        items = tuple(sorted((labels or {}).items()))
        for key, value in items:
            if not LABEL_PATTERN.match(key) or key.startswith("__"):
                raise errors.InputError(f"invalid label name {key!r}")
            if not isinstance(value, str):
                raise errors.KindError("label values must be text")
        return cls(items)

    @staticmethod
    def escape(value: str) -> str:
        """Escapes a label value for the text exposition.

        Args:
            value: The label value.

        Returns:
            The value with backslash, newline and double quote escaped.
        """
        return (
            value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        )

    def render(self, extra: tuple[tuple[str, str], ...] = ()) -> str:
        """Formats ``{a="b",...}`` (empty text for no labels).

        Args:
            extra: Further pairs appended after the labels.

        Returns:
            The label set in exposition syntax, or an empty string if there
            are no pairs.
        """
        pairs = [*self, *extra]
        if not pairs:
            return ""
        body = ",".join(f'{key}="{self.escape(value)}"' for key, value in pairs)
        return "{" + body + "}"


class Sample(float):
    """A sample value as the exposition format spells it."""

    __slots__ = ()

    def spell(self) -> str:
        """Formats the value the way the exposition format spells it.

        Returns:
            ``+Inf``, ``-Inf`` or ``NaN`` for non-finite values, an integer
            without decimals for whole numbers, otherwise the float's repr.
        """
        if math.isinf(self):
            return "+Inf" if self > 0 else "-Inf"
        if math.isnan(self):
            return "NaN"
        return repr(float(self)) if self != int(self) else str(int(self))


class Histogram:
    """Cumulative bucket counts, a sum and a count for one label set."""

    def __init__(self, buckets: tuple[float, ...]) -> None:
        """Creates empty buckets (upper bounds, ascending).

        Args:
            buckets: The upper bounds of the buckets, ascending.
        """
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.total = 0
        self.sum = 0.0

    def observe(self, value: float) -> None:
        """Adds one observation.

        Args:
            value: The observed value; it counts in every bucket whose upper
                bound is at least the value.
        """
        self.total += 1
        self.sum += value
        for position, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[position] += 1

    def quantile(self, share: float) -> float | None:
        """Estimates a quantile by linear interpolation inside a bucket.

        The first bucket is taken to start at 0. This is the estimate
        Prometheus makes from bucket counts, so it is only as fine as the
        buckets are.

        Args:
            share: The quantile as a share in [0, 1].

        Returns:
            The estimate, or None when nothing was observed. When the
            quantile falls among observations above the highest bucket bound,
            that bound.
        """
        if self.total == 0:
            return None
        rank = share * self.total
        lower = 0.0
        previous = 0
        for bound, count in zip(self.buckets, self.counts, strict=True):
            if count >= rank:
                width = count - previous
                if width == 0:
                    return bound
                return lower + (bound - lower) * (rank - previous) / width
            lower, previous = bound, count
        return self.buckets[-1]

    def lines(self, name: str, labels: Labels) -> list[str]:
        """Renders the sample lines of this series.

        Args:
            name: Metric name.
            labels: The series' label pairs.

        Returns:
            One bucket line per bound, the ``+Inf`` bucket line, then the
            sum and count lines.
        """
        found: list[str] = []
        for bound, count in zip(self.buckets, self.counts, strict=True):
            suffix = labels.render((("le", Sample(bound).spell()),))
            found.append(f"{name}_bucket{suffix} {count}")
        inf = labels.render((("le", "+Inf"),))
        found.append(f"{name}_bucket{inf} {self.total}")
        found.append(f"{name}_sum{labels.render()} {Sample(self.sum).spell()}")
        found.append(f"{name}_count{labels.render()} {self.total}")
        return found


class Registry:
    """Named counters, gauges and histograms with a text exposition."""

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_BUCKETS) -> None:
        """Creates an empty registry.

        Args:
            buckets: Histogram upper bounds, strictly ascending.

        Raises:
            ValueError: If the buckets are empty, not ascending or contain
                duplicates.
        """
        if not buckets or list(buckets) != sorted(set(buckets)):
            raise errors.InputError("buckets must be non-empty and ascending")
        self.buckets = buckets
        self.lock = threading.Lock()
        self.help: dict[str, str] = {}
        self.kinds: dict[str, str] = {}
        self.values: dict[str, dict[Labels, float]] = {}
        self.histograms: dict[str, dict[Labels, Histogram]] = {}

    def declare(self, name: str, kind: str, text: str) -> None:
        """Declares a metric once; a second declaration must agree.

        Args:
            name: Metric name.
            kind: ``counter``, ``gauge`` or ``histogram``.
            text: Help text. The first declaration's text is kept, even if
                it was empty.

        Raises:
            ValueError: If the name is invalid or the metric was declared as a
                different kind.
        """
        if not NAME_PATTERN.match(name):
            raise errors.InputError(f"invalid metric name {name!r}")
        known = self.kinds.get(name)
        if known is not None and known != kind:
            raise errors.InputError(f"{name} is already a {known}")
        self.kinds[name] = kind
        self.help.setdefault(name, text)

    def increment(
        self,
        name: str,
        labels: Mapping[str, str] | None = None,
        amount: float = 1.0,
        text: str = "",
    ) -> None:
        """Adds to a counter.

        Args:
            name: Metric name.
            labels: Label names and values.
            amount: How much to add.
            text: Help text, used only if the metric has none yet.

        Raises:
            ValueError: If ``amount`` is negative, the metric name or a label
                name is invalid, or the name was declared as another kind.
            TypeError: If a label value is not text.
        """
        if amount < 0:
            raise errors.InputError("a counter only goes up")
        with self.lock:
            self.declare(name, "counter", text)
            series = self.values.setdefault(name, {})
            key = Labels.freeze(labels)
            series[key] = series.get(key, 0.0) + amount

    def set(
        self,
        name: str,
        value: float,
        labels: Mapping[str, str] | None = None,
        text: str = "",
    ) -> None:
        """Sets a gauge.

        Args:
            name: Metric name.
            value: The new value.
            labels: Label names and values.
            text: Help text, used only if the metric has none yet.

        Raises:
            ValueError: If the value is not finite, the metric name or a
                label name is invalid, or the name was declared as another
                kind.
            TypeError: If a label value is not text.
        """
        if not math.isfinite(value):
            raise errors.InputError("a gauge value must be finite")
        with self.lock:
            self.declare(name, "gauge", text)
            self.values.setdefault(name, {})[Labels.freeze(labels)] = value

    def observe(
        self,
        name: str,
        value: float,
        labels: Mapping[str, str] | None = None,
        text: str = "",
    ) -> None:
        """Adds an observation to a histogram.

        Args:
            name: Metric name.
            value: The observation.
            labels: Label names and values.
            text: Help text, used only if the metric has none yet.

        Raises:
            ValueError: If the value is not finite or is negative, the
                metric name or a label name is invalid, or the name was
                declared as another kind.
            TypeError: If a label value is not text.
        """
        if not math.isfinite(value) or value < 0:
            raise errors.InputError(
                "an observation must be finite and not negative"
            )
        with self.lock:
            self.declare(name, "histogram", text)
            series = self.histograms.setdefault(name, {})
            key = Labels.freeze(labels)
            if key not in series:
                series[key] = Histogram(self.buckets)
            series[key].observe(value)

    def value(
        self, name: str, labels: Mapping[str, str] | None = None
    ) -> float | None:
        """Current value of one counter or gauge series (None if absent).

        Args:
            name: Metric name.
            labels: Label names and values of the series.

        Returns:
            The value, or None if there is no such series.
        """
        with self.lock:
            return self.values.get(name, {}).get(Labels.freeze(labels))

    def total(self, name: str, **match: str) -> float:
        """Sum of the series of a counter whose labels contain ``match``.

        Args:
            name: Metric name.
            **match: Label values the series must have.

        Returns:
            The summed value; 0 if no series matches.
        """
        with self.lock:
            return sum(
                value
                for labels, value in self.values.get(name, {}).items()
                if all(dict(labels).get(k) == v for k, v in match.items())
            )

    def histogram(
        self, name: str, labels: Mapping[str, str] | None = None
    ) -> Histogram | None:
        """One histogram series (None if absent).

        Args:
            name: Metric name.
            labels: Label names and values of the series.

        Returns:
            The histogram, or None if there is no such series.
        """
        with self.lock:
            return self.histograms.get(name, {}).get(Labels.freeze(labels))

    def series(self, name: str) -> dict[Labels, float]:
        """A copy of every series of a counter or gauge.

        Args:
            name: Metric name.

        Returns:
            A mapping from label pairs to value; empty if the metric has no
            series.
        """
        with self.lock:
            return dict(self.values.get(name, {}))

    def merge(self, name: str) -> Histogram | None:
        """All series of a histogram added together (None if empty).

        Args:
            name: Metric name.

        Returns:
            A histogram whose counts, total and sum add those of every series,
            or None if the metric has no series.
        """
        with self.lock:
            found = list(self.histograms.get(name, {}).values())
            if not found:
                return None
            merged = Histogram(self.buckets)
            for item in found:
                merged.counts = [
                    a + b
                    for a, b in zip(merged.counts, item.counts, strict=True)
                ]
                merged.total += item.total
                merged.sum += item.sum
            return merged

    def render(self) -> str:
        """Renders every declared metric in the Prometheus text format.

        Metrics are ordered by name and series by label pairs. A name holds
        series of one kind only, so its counter or gauge lines and its
        histogram lines never mix.

        Returns:
            For each metric an optional ``# HELP`` line (only when its help
            text is not empty), a ``# TYPE`` line and the sample lines of
            its series, joined by newlines and ending in a newline.
        """
        lines: list[str] = []
        with self.lock:
            for name in sorted(self.kinds):
                kind = self.kinds[name]
                text = self.help.get(name, "")
                if text:
                    lines.append(f"# HELP {name} {text}")
                lines.append(f"# TYPE {name} {kind}")
                lines.extend(
                    f"{name}{labels.render()} {Sample(value).spell()}"
                    for labels, value in sorted(
                        self.values.get(name, {}).items()
                    )
                )
                lines.extend(self.tabulate(name))
        return "\n".join(lines) + "\n"

    def tabulate(self, name: str) -> list[str]:
        """Renders the sample lines of one histogram metric.

        The caller must hold the registry lock.

        Args:
            name: Metric name.

        Returns:
            For each series, ordered by label pairs, one bucket line per
            bound, the ``+Inf`` bucket line, then the sum and count lines;
            empty for a counter or gauge.
        """
        lines: list[str] = []
        for labels, hist in sorted(self.histograms.get(name, {}).items()):
            lines.extend(hist.lines(name, labels))
        return lines


class Process:
    """Memory and CPU time of this process, read through `resource`."""

    def __init__(self, module: Any) -> None:
        """Binds the reader to the `resource` module.

        Args:
            module: The `resource` module, or None where it is missing.
        """
        self.module = module
        self.warned = False

    @classmethod
    def open(cls) -> "Process":
        """A reader of the `resource` module, if the platform has one.

        Returns:
            The reader; without the module (Windows) it reads 0 for peak
            memory and the process time for CPU.
        """
        try:
            module = importlib.import_module("resource")
        except ImportError:  # Windows has no `resource` module.
            # handled: optional module absent on Windows; None checked
            module = None
        return cls(module)

    def forgo(self) -> None:
        """Reports, once per reader, that the `resource` module is missing.

        Without it (Windows) peak memory reads 0 and CPU time is the
        process time (ERR-22); the reduction is logged and warned once, not
        per request.
        """
        if self.warned:
            return
        self.warned = True
        logs.Degraded.warn(
            logger,
            "the resource module is missing; peak memory reads 0 and CPU time "
            "is the process time",
        )

    def residency(self) -> int:
        """Peak resident memory of this process in bytes (0 if unknown).

        ``ru_maxrss`` is a peak, not the current size; it is bytes on macOS
        and kibibytes elsewhere.

        Returns:
            The peak resident memory in bytes; 0 if it cannot be read.
        """
        if self.module is None:
            self.forgo()
            return 0
        peak = self.module.getrusage(self.module.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)

    def cpu(self) -> float:
        """User plus system CPU time of this process, in seconds.

        Returns:
            The user plus system CPU seconds, or the process time where that
            is not available.
        """
        if self.module is None:
            self.forgo()
            return time.process_time()
        usage = self.module.getrusage(self.module.RUSAGE_SELF)
        return float(usage.ru_utime + usage.ru_stime)


PROCESS = Process.open()


class Instrumentation:
    """What a serving process records, attributed to a model version."""

    REQUESTS = "scmle_http_requests_total"
    DURATION = "scmle_http_request_duration_seconds"
    MEMORY = "scmle_process_resident_memory_peak_bytes"
    CPU = "scmle_process_cpu_seconds"

    def __init__(
        self,
        registry: Registry,
        model_version: str,
        artifact_digest: str,
    ) -> None:
        """Binds a registry to the model the process serves.

        Args:
            registry: Where series are kept.
            model_version: Version label attached to every series.
            artifact_digest: Digest of the served artifact; recorded, with
                the model version, as labels of the ``scmle_model_info``
                gauge so a scrape shows which bundle answered.
        """
        self.registry = registry
        self.version = model_version
        self.digest = artifact_digest
        registry.set(
            "scmle_model_info",
            1.0,
            {
                "model_version": model_version,
                "artifact_digest": artifact_digest,
            },
            "The model and artifact this process serves.",
        )

    def tally(self, route: str, status: int, seconds: float) -> None:
        """Counts a request and observes its latency.

        The request counter is labelled by route, status and model version;
        the latency histogram by route and model version only.

        Args:
            route: The route served.
            status: The HTTP status.
            seconds: Duration of the request in seconds.

        Raises:
            ValueError: If ``seconds`` is negative or not finite. The request
                has been counted by then; only its latency is not recorded.
        """
        labels = {
            "route": route,
            "status": str(status),
            "model_version": self.version,
        }
        self.registry.increment(
            self.REQUESTS, labels, 1.0, "HTTP requests by route and status."
        )
        self.registry.observe(
            self.DURATION,
            seconds,
            {"route": route, "model_version": self.version},
            "Request duration in seconds.",
        )

    def poll(self) -> None:
        """Samples memory and CPU of this process into gauges."""
        labels = {"model_version": self.version}
        self.registry.set(
            self.MEMORY,
            float(PROCESS.residency()),
            labels,
            "Peak resident memory in bytes.",
        )
        self.registry.set(
            self.CPU, PROCESS.cpu(), labels, "Process CPU time in seconds."
        )

    def summary(self) -> dict[str, float | None]:
        """Cumulative request count, error rates, availability, latency.

        Rates are None until a request is seen. ``server_error_rate`` is the
        share of 5xx, ``client_error_rate`` the share of 4xx other than 429,
        and ``availability`` the share that was not 5xx or 429.

        Returns:
            The request count, server and client error rates, availability and
            the 50th, 95th and 99th percentile latency in seconds; rates and
            latencies are None until a request is seen.
        """
        total = 0.0
        server = 0.0
        client = 0.0
        unavailable = 0.0
        for labels, count in self.registry.series(self.REQUESTS).items():
            status = int(dict(labels)["status"])
            total += count
            if status >= http.HTTPStatus.INTERNAL_SERVER_ERROR:
                server += count
            elif (
                status >= http.HTTPStatus.BAD_REQUEST
                and status not in UNAVAILABLE_STATUSES
            ):
                client += count
            if (
                status >= http.HTTPStatus.INTERNAL_SERVER_ERROR
                or status in UNAVAILABLE_STATUSES
            ):
                unavailable += count
        hist = self.registry.merge(self.DURATION)
        return {
            "requests": total,
            "server_error_rate": server / total if total else None,
            "client_error_rate": client / total if total else None,
            "availability": 1.0 - unavailable / total if total else None,
            "latency_p50_seconds": hist.quantile(0.5) if hist else None,
            "latency_p95_seconds": hist.quantile(0.95) if hist else None,
            "latency_p99_seconds": hist.quantile(0.99) if hist else None,
        }
