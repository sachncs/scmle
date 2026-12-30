"""Windowed monitors: service health, feature quality, drift, delayed labels.

`Monitor` turns raw events into `Signal` rows over a sliding window:

* infrastructure: server error rate, availability and p95 latency from
  request events (every request is counted; none is sampled);
* data quality: missing-rate increase, unseen categories, the share of
  requests rejected as invalid, and the noise-adjusted PSI of each feature
  against the training reference (`scmle.data.reference`), from feature
  rows (sampled at ``sample_rate``, at most ``capacity`` of them);
* model performance: the mean loss of cases whose outcome has arrived
  (delayed labels) against ``reference_loss`` plus a tolerance, using the same
  names as `scmle.governance.loop.terms.Preregistration`.

A window with too few samples is ``insufficient_data``: it is reported and
never treated as healthy. Nothing here decides what to do; the classifier
(`scmle.operations.classify`) and the loop do.
"""

from collections import deque
from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import enum
import http
import logging
import threading
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import observability
import scmle.data.reference
from scmle.monitoring import monitor

logger = logging.getLogger(__name__)

INVALID_STATUSES = frozenset({400, 409, 413, 415, 422})
# Most feature rows a window keeps. A share (a missing rate, a PSI bin)
# estimated from n rows has a 95% interval half-width of at most
# 1.96 * sqrt(0.25 / n); a half-width of 0.01 needs n = 9604 rows. More
# rows sharpen the feature signals little while memory grows with them.
CAPACITY = 9604


class Category(enum.StrEnum):
    """Where a fault lives."""

    INFRASTRUCTURE = "infrastructure"
    DATA_QUALITY = "data_quality"
    MODEL_PERFORMANCE = "model_performance"


class Status(enum.StrEnum):
    """State of one signal in its window."""

    OK = "ok"
    BREACHED = "breached"
    INSUFFICIENT_DATA = "insufficient_data"


class Direction:
    """Which side of its limit a value breaches on.

    One subclass per stored word registers itself under `word`; a word with
    no subclass gets this base, which never breaches.

    Attributes:
        word: The direction as a signal stores it.
        directions: Every direction class by its word.
    """

    word: ClassVar[str] = ""
    directions: ClassVar[dict[str, type["Direction"]]] = {}

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers the subclass under its word.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        Direction.directions[cls.word] = cls

    @classmethod
    def of(cls, word: str) -> "Direction":
        """The direction a word names.

        Args:
            word: ``max``, ``min`` or anything else.

        Returns:
            An instance of the subclass registered for the word, or of this
            base when none is.
        """
        return cls.directions.get(word, Direction)()

    def breached(self, value: float, threshold: float) -> bool:  # noqa: ARG002 -- Direction.breached interface
        """Whether the value is on the wrong side of the limit.

        Args:
            value: The measured value.
            threshold: The limit.

        Returns:
            False: an unknown direction never breaches.
        """
        return False


class Ceiling(Direction):
    """Larger is worse: the value must not exceed the limit."""

    word = "max"

    def breached(self, value: float, threshold: float) -> bool:
        """Whether the value is above the limit.

        Args:
            value: The measured value.
            threshold: The limit.

        Returns:
            True if the value exceeds the limit.
        """
        return value > threshold


class Floor(Direction):
    """Smaller is worse: the value must not fall below the limit."""

    word = "min"

    def breached(self, value: float, threshold: float) -> bool:
        """Whether the value is below the limit.

        Args:
            value: The measured value.
            threshold: The limit.

        Returns:
            True if the value falls below the limit.
        """
        return value < threshold


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Signal:
    """One measurement over a window and how it compares with its limit.

    Attributes:
        name: Metric name.
        category: Where a breach would point.
        status: ok, breached or insufficient_data.
        value: Observed value (None when it could not be computed or
            there were too few samples to judge).
        threshold: The limit it was compared with.
        direction: ``max`` if larger is worse, ``min`` if smaller is worse.
        samples: Observations behind the value.
        detail: Extra facts, such as the worst features.
    """

    name: str
    category: Category
    status: Status
    value: float | None
    threshold: float
    direction: str
    samples: int
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def breached(self) -> bool:
        """Whether the signal crossed its limit."""
        return self.status is Status.BREACHED

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The signal's fields as a dict, with enums as their values.
        """
        return {
            "name": self.name,
            "category": self.category.value,
            "status": self.status.value,
            "value": self.value,
            "threshold": self.threshold,
            "direction": self.direction,
            "samples": self.samples,
            "detail": dict(self.detail),
        }

    @classmethod
    def judge(
        cls,
        name: str,
        category: Category,
        value: float | None,
        threshold: float,
        direction: str,
        samples: int,
        minimum: int,
        **detail: Any,
    ) -> "Signal":
        """Compares a value with its limit, or reports too little data.

        A ``max`` signal breaches when the value is above the limit and a
        ``min`` signal when it is below it; a value equal to the limit is ok.

        Args:
            name: Signal name.
            category: Category the signal belongs to.
            value: The measured value, or None if it could not be computed.
            threshold: The limit.
            direction: ``max`` if the value must not exceed the limit,
                ``min`` if it must not fall below it.
            samples: Number of samples behind the value.
            minimum: Fewest samples for a judgement.
            **detail: Extra facts kept on the signal.

        Returns:
            The signal: insufficient data if the value is None or the samples
            are fewer than the minimum (its value is dropped to None when the
            samples are too few), otherwise breached or ok against the limit.
            A direction other than ``max`` or ``min`` is always ok.
        """
        if value is None or samples < minimum:
            status = Status.INSUFFICIENT_DATA
            value = None if samples < minimum else value
        elif Direction.of(direction).breached(value, threshold):
            status = Status.BREACHED
        else:
            status = Status.OK
        return cls(
            name=name,
            category=category,
            status=status,
            value=value,
            threshold=threshold,
            direction=direction,
            samples=samples,
            detail=detail,
        )

    def sample(
        self, timestamp: str, labels: dict[str, str] | None = None
    ) -> observability.Sample:
        """Converts the signal to a `Sample` row.

        Args:
            timestamp: Timestamp of the sample.
            labels: Labels added to the sample.

        Returns:
            The sample, with the unit ``s`` for names containing ``seconds``
            and ``ratio`` otherwise.

        Raises:
            KeyError: If the signal's name has no metric kind.
            ValueError: If the signal has no value.
        """
        if self.value is None:
            raise errors.InputError(f"{self.name} has no value to sample")
        return observability.Sample(
            name=self.name,
            kind=KIND_OF[self.name],
            value=float(self.value),
            unit="ratio" if "seconds" not in self.name else "s",
            timestamp=timestamp,
            labels=dict(labels or {}),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Window:
    """The window every monitor looks at.

    Attributes:
        window: Length of the sliding window.
        minimum: Fewest observations a signal needs to be judged.
        sampling: Share of feature rows kept, in (0, 1].
        seed: Seed of the row sampler (deterministic).
        capacity: Most feature rows kept; past it the oldest go first, so
            memory stays bounded however busy the service is.
    """

    window: float = 300.0
    minimum: int = 30
    sampling: float = 1.0
    seed: int = 0
    capacity: int = CAPACITY

    def __post_init__(self) -> None:
        """Validates ranges.

        Raises:
            ValueError: If the window length or minimum sample count is not
                positive, the sample rate is outside (0, 1], or the
                capacity is below the minimum sample count.
        """
        if self.window <= 0 or self.minimum < 1:
            raise errors.InputError(
                "window_seconds and min_samples must be positive"
            )
        if not 0.0 < self.sampling <= 1.0:
            raise errors.InputError("sample_rate must be in (0, 1]")
        if self.capacity < self.minimum:
            raise errors.InputError("capacity must be at least min_samples")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholds:
    """Limits per signal. The defaults are starting points, not findings.

    Attributes:
        errors: Largest tolerated share of 5xx.
        availability: Smallest tolerated share of requests that were not
            5xx or 429.
        latency: Largest tolerated p95 latency.
        invalid: Largest tolerated share of rejected inputs.
        missingness: Largest rise of a feature's missing share over
            its reference.
        drift: Thresholds shared with `scmle.monitoring.monitor`; the
            ``high`` limit applies to the largest feature PSI and the
            ``unseen`` limit to the largest unseen-category
            rate.
        loss: Mean loss at training time.
        tolerance: Largest tolerated rise of the windowed mean loss
            over ``loss``; the loss limit is their sum.
    """

    errors: float = 0.05
    availability: float = 0.99
    latency: float = 1.0
    invalid: float = 0.05
    missingness: float = 0.05
    drift: monitor.Thresholds = dataclasses.field(
        default_factory=monitor.Thresholds
    )
    loss: float = 0.1
    tolerance: float = 0.05


KIND_OF = {
    "server_error_rate": observability.Indicator.ERROR,
    "availability": observability.Indicator.ERROR,
    "latency_p95_seconds": observability.Indicator.LATENCY,
    "invalid_request_rate": observability.Indicator.DATA_QUALITY,
    "feature_missing_increase": observability.Indicator.DATA_QUALITY,
    "unseen_category_rate": observability.Indicator.DATA_QUALITY,
    "feature_psi_max": observability.Indicator.DRIFT,
    "windowed_loss": observability.Indicator.ERROR,
}


class Judge:
    """Judges a window's events against the thresholds.

    The evaluating half of `Monitor`; a mixin that reads its window policy,
    thresholds and training reference.
    """

    policy: Window
    thresholds: Thresholds
    profile: scmle.data.reference.Baseline | None

    def measure(
        self, profile: scmle.data.reference.Baseline, rows: pandas.DataFrame
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Measures each reference feature of the sampled rows.

        Args:
            profile: The training reference.
            rows: The sampled feature rows.

        Returns:
            Per feature, the increase in missing share over the reference (a
            feature absent from the rows counts as entirely missing), the
            noise-adjusted PSI and the unseen-category rate; absent features
            have only the first.
        """
        missing: dict[str, float] = {}
        drift: dict[str, float] = {}
        unseen: dict[str, float] = {}
        for name, reference in profile.features.items():
            if name not in rows.columns:
                missing[name] = 1.0 - reference.missing
                continue
            column = rows[name]
            missing[name] = float(column.isna().mean()) - reference.missing
            drift[name] = reference.adjust(column)
            unseen[name] = reference.rate(column)
        return missing, drift, unseen

    def quality(
        self,
        profile: scmle.data.reference.Baseline,
        frames: list[pandas.DataFrame],
    ) -> list[Signal]:
        """Judges feature quality and drift against the training reference.

        Args:
            profile: The training reference.
            frames: The sampled feature rows in the window.

        Returns:
            The signals for the largest missing-share increase, the largest
            unseen-category rate and the largest noise-adjusted PSI; without
            values until the sampled rows number at least the policy's
            minimum.
        """
        limits = self.thresholds
        minimum = self.policy.minimum
        rows = pandas.concat(frames, ignore_index=True) if frames else None
        count = 0 if rows is None else len(rows)
        missing: dict[str, float] = {}
        drift: dict[str, float] = {}
        unseen: dict[str, float] = {}
        if rows is not None and count >= minimum:
            missing, drift, unseen = self.measure(profile, rows)
        ranked = sorted(drift, key=lambda key: drift[key], reverse=True)[:3]
        return [
            Signal.judge(
                "feature_missing_increase",
                Category.DATA_QUALITY,
                max(missing.values()) if missing else None,
                limits.missingness,
                "max",
                count,
                minimum,
                features=sorted(
                    key
                    for key, value in missing.items()
                    if value > limits.missingness
                ),
            ),
            Signal.judge(
                "unseen_category_rate",
                Category.DATA_QUALITY,
                max(unseen.values()) if unseen else None,
                limits.drift.unseen,
                "max",
                count,
                minimum,
                features=sorted(
                    key
                    for key, value in unseen.items()
                    if value > limits.drift.unseen
                ),
            ),
            Signal.judge(
                "feature_psi_max",
                Category.DATA_QUALITY,
                max(drift.values()) if drift else None,
                limits.drift.high,
                "max",
                count,
                minimum,
                worst=[(key, round(drift[key], 4)) for key in ranked],
            ),
        ]

    def assess(
        self, requests: list[tuple[float, str, int, float]]
    ) -> list[Signal]:
        """Judges server error rate, availability and p95 latency.

        Args:
            requests: The requests in the window, as (time, route, status,
                seconds).

        Returns:
            The server error rate (share of 5xx), availability (share not 5xx
            or 429) and 95th percentile latency signals, in that order. All
            have no value when there are no requests.
        """
        size = len(requests)
        limits = self.thresholds
        minimum = self.policy.minimum
        statuses = numpy.array([r[2] for r in requests], dtype=int)
        seconds = numpy.array([r[3] for r in requests], dtype=float)
        server = (
            float(numpy.mean(statuses >= http.HTTPStatus.INTERNAL_SERVER_ERROR))
            if size
            else None
        )
        unavailable = (
            float(
                numpy.mean(
                    (statuses >= http.HTTPStatus.INTERNAL_SERVER_ERROR)
                    | (statuses == http.HTTPStatus.TOO_MANY_REQUESTS)
                )
            )
            if size
            else None
        )
        p95 = float(numpy.percentile(seconds, 95)) if size else None
        return [
            Signal.judge(
                "server_error_rate",
                Category.INFRASTRUCTURE,
                server,
                limits.errors,
                "max",
                size,
                minimum,
            ),
            Signal.judge(
                "availability",
                Category.INFRASTRUCTURE,
                None if unavailable is None else 1.0 - unavailable,
                limits.availability,
                "min",
                size,
                minimum,
            ),
            Signal.judge(
                "latency_p95_seconds",
                Category.INFRASTRUCTURE,
                p95,
                limits.latency,
                "max",
                size,
                minimum,
            ),
        ]

    def gauge(
        self,
        frames: list[pandas.DataFrame],
        requests: list[tuple[float, str, int, float]],
    ) -> list[Signal]:
        """Judges rejected inputs, feature quality and drift.

        Args:
            frames: The sampled feature rows in the window.
            requests: The requests in the window, as (time, route, status,
                seconds).

        Returns:
            The invalid-request-rate signal (share of requests with status
            400, 409, 413, 415 or 422) and, when a reference profile exists,
            the signals for the largest increase in missing share over the
            reference (a feature absent from the rows counts as entirely
            missing), the largest unseen-category rate and the largest
            noise-adjusted PSI. The feature signals have no value until the
            sampled rows number at least the minimum.
        """
        limits = self.thresholds
        minimum = self.policy.minimum
        size = len(requests)
        invalid = (
            float(numpy.mean([r[2] in INVALID_STATUSES for r in requests]))
            if size
            else None
        )
        found = [
            Signal.judge(
                "invalid_request_rate",
                Category.DATA_QUALITY,
                invalid,
                limits.invalid,
                "max",
                size,
                minimum,
            )
        ]
        profile = self.profile  # read once: `adopt` may replace it
        if profile is None:
            return found
        return found + self.quality(profile, frames)

    def degradation(self, outcomes: list[numpy.ndarray]) -> list[Signal]:
        """Judges the mean loss of cases whose outcome arrived.

        Args:
            outcomes: The loss arrays recorded in the window.

        Returns:
            The windowed-loss signal, limited by the reference loss plus the
            tolerance.
        """
        limits = self.thresholds
        values = numpy.concatenate(outcomes) if outcomes else numpy.array([])
        mean = float(values.mean()) if values.size else None
        return [
            Signal.judge(
                "windowed_loss",
                Category.MODEL_PERFORMANCE,
                mean,
                limits.loss + limits.tolerance,
                "max",
                int(values.size),
                self.policy.minimum,
                reference_loss=limits.loss,
            )
        ]


class Monitor(Judge):
    """Collects events and evaluates every signal over a sliding window."""

    def __init__(
        self,
        policy: Window = Window(),  # noqa: B008
        thresholds: Thresholds = Thresholds(),  # noqa: B008
        profile: scmle.data.reference.Baseline | None = None,
    ) -> None:
        """Creates a monitor.

        Args:
            policy: Window, sample size and sampling rate.
            thresholds: Limits.
            profile: Training reference for drift and feature quality; without
                it the feature-missing, unseen-category and drift signals are
                not produced (the infrastructure, invalid-request and
                performance signals still are).
        """
        self.policy = policy
        self.thresholds = thresholds
        self.profile = profile
        self.requests: deque[tuple[float, str, int, float]] = deque()
        # Kept as records: a frame per request costs ten times the memory.
        self.features: deque[tuple[float, list[dict[Hashable, Any]]]] = deque()
        self.outcomes: deque[tuple[float, numpy.ndarray]] = deque()
        # Feature rows in `features`, kept at most `policy.capacity`.
        self.held = 0
        self.sampler = numpy.random.default_rng(policy.seed)
        self.lock = threading.Lock()

    def tally(self, at: float, route: str, status: int, seconds: float) -> None:
        """Records one finished request (epoch seconds ``at``).

        Args:
            at: Time of the request, in epoch seconds.
            route: The route served.
            status: The HTTP status.
            seconds: Duration of the request in seconds.
        """
        with self.lock:
            self.requests.append((at, route, status, seconds))

    def adopt(self, profile: scmle.data.reference.Baseline | None) -> None:
        """Judges the feature signals against another training reference.

        The serving adapter calls this whenever it starts serving a bundle,
        so drift is measured against the reference of the model that
        scores. The rows already kept stay: they are the traffic.

        Args:
            profile: The reference; None stops the feature signals.
        """
        with self.lock:
            self.profile = profile

    def sense(self, at: float, frame: pandas.DataFrame) -> int:
        """Keeps a sample of the rows of a scored batch; returns the count.

        Past the policy's capacity the oldest kept rows are dropped.

        Args:
            at: Time of the batch, in epoch seconds.
            frame: The scored rows; each is kept independently with
                probability equal to the policy's sample rate.

        Returns:
            The number of rows kept.
        """
        if frame.empty:
            return 0
        keep = self.sampler.random(len(frame)) < self.policy.sampling
        kept = frame.loc[keep].to_dict("records")
        if kept:
            with self.lock:
                self.features.append((at, kept))
                self.held += len(kept)
                self.trim()
        return len(kept)

    def trim(self) -> None:
        """Drops the oldest feature rows past the capacity; holds the lock."""
        while self.held > self.policy.capacity:
            at, oldest = self.features[0]
            excess = self.held - self.policy.capacity
            if len(oldest) <= excess:
                self.features.popleft()
                self.held -= len(oldest)
            else:
                self.features[0] = (at, oldest[excess:])
                self.held -= excess

    def observe(
        self, at: float, losses: Sequence[float] | numpy.ndarray
    ) -> None:
        """Records losses in [0, 1] of cases whose outcome has arrived.

        An empty sequence records nothing.

        Args:
            at: Time the outcomes arrived, in epoch seconds.
            losses: The loss of each case.

        Raises:
            ValueError: If a loss is outside [0, 1] or not finite.
        """
        values = numpy.asarray(list(losses), dtype=float)
        if values.size == 0:
            return
        if (
            not numpy.all(numpy.isfinite(values))
            or values.min() < 0
            or values.max() > 1
        ):
            raise errors.InputError("losses must be finite and within [0, 1]")
        with self.lock:
            self.outcomes.append((at, values))

    def prune(self, now: float) -> None:
        """Drops recorded events older than the window.

        Events before ``now - window_seconds`` are dropped from the front of
        each queue; the scan stops at the first event inside the window, so
        events are assumed to be recorded in time order. Does not take the
        lock.

        Args:
            now: The current time, in epoch seconds.
        """
        start = now - self.policy.window
        for queue in (self.requests, self.outcomes):
            while queue and queue[0][0] < start:
                queue.popleft()
        while self.features and self.features[0][0] < start:
            self.held -= len(self.features.popleft()[1])

    def evaluate(self, now: float) -> tuple[Signal, ...]:
        """Evaluates every signal over the window ending at ``now``.

        Prunes events older than the window first. Events stamped after
        ``now`` are kept but not counted.

        Args:
            now: The current time, in epoch seconds.

        Returns:
            The signals in order: server error rate, availability and p95
            latency; the invalid-request rate; the feature-missing,
            unseen-category and drift signals when a reference profile was
            given; the windowed loss.
        """
        with self.lock:
            self.prune(now)
            requests = [r for r in self.requests if r[0] <= now]
            kept = [
                row for at, rows in self.features if at <= now for row in rows
            ]
            outcomes = [o for at, o in self.outcomes if at <= now]
        found = self.assess(requests)
        found += self.gauge([pandas.DataFrame(kept)] if kept else [], requests)
        found += self.degradation(outcomes)
        return tuple(found)

    @staticmethod
    def misses(
        predictions: Sequence[Any], labels: Sequence[Any]
    ) -> numpy.ndarray:
        """Loss 1 where a prediction differs from its label, else 0.

        The losses `observe` takes for a classifier.

        Args:
            predictions: The predictions.
            labels: The observed labels, one per prediction.

        Returns:
            An array of 0.0 and 1.0.

        Raises:
            ValueError: If the lengths differ.
        """
        if len(predictions) != len(labels):
            raise errors.InputError("predictions and labels must align")
        return numpy.array(
            [
                0.0 if p == y else 1.0
                for p, y in zip(predictions, labels, strict=True)
            ]
        )
