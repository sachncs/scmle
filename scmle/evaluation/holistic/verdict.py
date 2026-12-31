"""The verdict every holistic test returns, and the closed sets it reads.

A holistic test (a `probe.Probe` subclass) ends in one `Verdict`: a status
from the closed set `Status`, the deciding statistic with its interval, the
named threshold it was held to (`Ceiling`, `Floor` or `Lead`), the multiplicity
family and correction it belongs to, its cost class and its citations. The
coverage matrix and the release gates read verdicts back with
`Verdict.decode`; `Verdict.encode` is the JSON mapping written to
`diagnostics/<name>.json`.

The statuses follow the reporting order of plan/research/ml_testing.md
section 0: failures, then truncated, skipped and unassessable cells, then
declared opt-outs, then passes (`Status.rank`). A frame is never narrowed to
pass, so a test that could not decide says why in `Verdict.reason`.
"""

import abc
from collections.abc import Mapping
import dataclasses
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self
from typing import TypeVar

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

# Any of the closed sets below, for `Verdict.pick`.
Member = TypeVar("Member", bound=enum.StrEnum)
# The keys a stored verdict cannot do without.
REQUIRED = ("status", "ids", "axis", "cost")


class Status(enum.StrEnum):
    """The closed set of outcomes a holistic test can report.

    `PASS` and `FAIL` are decisions. `TRUNCATED` means the deadline cut the
    work: the partial statistic is reported, never silently dropped.
    `SKIPPED` means the test reached no reading: it did not start (its
    budget share was too small, its group was not declared) or it raised.
    `UNASSESSABLE` means the data cannot decide it (a group too small for
    the power rule, a task the method does not define, a missing
    dependency). `OPTOUT` means the user declared the test out of scope.
    """

    PASS = "pass"  # noqa: S105 -- a status, not a password
    FAIL = "fail"
    UNASSESSABLE = "unassessable"
    SKIPPED = "skipped"
    TRUNCATED = "truncated"
    OPTOUT = "optout"

    @property
    def rank(self) -> int:
        """Position in the reporting order, failures first.

        Returns:
            0 for `FAIL`, then `TRUNCATED`, `SKIPPED`, `UNASSESSABLE`,
            `OPTOUT` and 5 for `PASS`.
        """
        return ORDER.index(self)

    @property
    def available(self) -> bool:
        """Whether the verdict carries a measured statistic.

        Release gates read `available` False as a diagnostic that did not
        run; a truncated test did measure, on fewer units.

        Returns:
            True for `PASS`, `FAIL` and `TRUNCATED`.
        """
        return self in (Status.PASS, Status.FAIL, Status.TRUNCATED)


ORDER = (
    Status.FAIL,
    Status.TRUNCATED,
    Status.SKIPPED,
    Status.UNASSESSABLE,
    Status.OPTOUT,
    Status.PASS,
)


class Axis(enum.StrEnum):
    """The evaluation axes of the holistic matrix (ml_testing.md section 2)."""

    CORRECTNESS = "correctness"
    BEHAVIOUR = "behaviour"
    FAIRNESS = "fairness"
    EVASION = "evasion"
    POISONING = "poisoning"
    EXTRACTION = "extraction"
    PRIVACY = "privacy"
    EXPLAINABILITY = "explainability"
    SHIFT = "shift"
    CALIBRATION = "calibration"
    DATA = "data"
    SLICES = "slices"
    REPRODUCIBILITY = "reproducibility"
    REPORTING = "reporting"


class Cost(enum.StrEnum):
    """The cost classes of ml_testing.md (conventions at the top).

    `CHEAP` runs on every project inside the shared diagnostic budget (one
    extra fit or less, a few thousand predictions); `MID` needs a handful of
    refits or about 10^4 queries and may come back skipped or truncated;
    `OPTIN` needs many refits, an attack loop or reference pools and runs
    only when declared.
    """

    CHEAP = "cheap"
    MID = "mid"
    OPTIN = "optin"


class Correction(enum.StrEnum):
    """The multiplicity correction applied across a verdict's family.

    `NONE` for a test that stands alone, `HOLM` for a family where any
    false alarm matters (gates), `BH` where discovery is the goal (slices,
    per-feature drift), per ml_testing.md section 0.
    """

    NONE = "none"
    HOLM = "holm"
    BH = "bh"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Threshold(abc.ABC):
    """A named pass bar and the side of it that fails.

    Every subclass names its `kind` and registers under it, so a stored
    threshold decodes to the subclass that wrote it.

    Attributes:
        name: The configurable variable's name (a single word).
        value: Its value.
        kind: The stored name of the subclass.
        kinds: Every subclass, by `kind`.
    """

    kind: ClassVar[str]
    kinds: ClassVar[dict[str, type["Threshold"]]] = {}

    name: str
    value: float

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its `kind`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Threshold.kinds[cls.kind] = cls

    @abc.abstractmethod
    def breached(self, low: float, high: float) -> bool:
        """Whether an interval lies wholly on the failing side of the bar.

        Args:
            low: Lower interval bound (the statistic itself for an exact
                check).
            high: Upper interval bound.

        Returns:
            True when the interval excludes the passing side.
        """

    def encode(self) -> records.Layout:
        """The JSON mapping of the threshold.

        Returns:
            `kind`, `name` and `value`.
        """
        return {"kind": self.kind, "name": self.name, "value": self.value}

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> "Threshold":
        """Reads a threshold written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            An instance of the subclass named by `kind`.

        Raises:
            InputError: When the kind is not a registered subclass.
        """
        kind = str(layout.get("kind"))
        if kind not in Threshold.kinds:
            logger.debug("refused: threshold kind %s", kind)
            raise errors.InputError(
                f"unknown threshold kind {kind!r}; "
                f"known: {sorted(Threshold.kinds)}"
            )
        return Threshold.kinds[kind](
            name=str(layout["name"]), value=float(layout["value"])
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ceiling(Threshold):
    """A bar the statistic must not exceed (a gap, a leak, an error).

    It is breached when the interval's lower bound is above the bar, so the
    harm is shown with the interval's confidence, not by the point estimate.
    """

    kind = "ceiling"

    def breached(self, low: float, high: float) -> bool:  # noqa: ARG002 -- Threshold.breached
        """Whether the lower bound is above the bar.

        Args:
            low: Lower interval bound.
            high: Upper interval bound (unused).

        Returns:
            True when `low > value`.
        """
        return low > self.value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Floor(Threshold):
    """A bar the statistic must reach (a ratio, a coverage, an accuracy).

    It is breached when the interval's upper bound is below the bar.
    """

    kind = "floor"

    def breached(self, low: float, high: float) -> bool:  # noqa: ARG002 -- Threshold.breached
        """Whether the upper bound is below the bar.

        Args:
            low: Lower interval bound (unused).
            high: Upper interval bound.

        Returns:
            True when `high < value`.
        """
        return high < self.value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lead(Threshold):
    """A bar the whole interval must clear: an advantage shown, not assumed.

    It is breached when the interval's lower bound is at or below the bar,
    so "no improvement" fails unless the data show the improvement with the
    interval's confidence (the A2 rule of ml_testing.md section 2.1).
    """

    kind = "lead"

    def breached(self, low: float, high: float) -> bool:  # noqa: ARG002 -- Threshold.breached
        """Whether the lower bound fails to clear the bar.

        Args:
            low: Lower interval bound.
            high: Upper interval bound (unused).

        Returns:
            True when `low <= value`.
        """
        return low <= self.value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """What one holistic test concluded, and on what evidence.

    Attributes:
        status: The outcome.
        ids: Catalogue ids of the test (ml_testing.md section 2).
        axis: The axis of the holistic matrix.
        cost: The cost class.
        statistic: The deciding statistic, None when nothing was measured.
        low: Lower bound of its interval, None without one.
        high: Upper bound of its interval, None without one.
        threshold: The named bar it was held to, None without one.
        family: The multiplicity family it is corrected within ("" alone).
        correction: The correction used across that family.
        citations: Reference numbers in ml_testing.md, as "[n]".
        reason: Why it is not a plain pass or fail ("" otherwise).
        detail: Test-specific numbers beside the deciding statistic, never
            row values, category levels or secrets.
    """

    status: Status
    ids: tuple[str, ...]
    axis: Axis
    cost: Cost
    statistic: float | None = None
    low: float | None = None
    high: float | None = None
    threshold: Threshold | None = None
    family: str = ""
    correction: Correction = Correction.NONE
    citations: tuple[str, ...] = ()
    reason: str = ""
    detail: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def encode(self) -> records.Layout:
        """The JSON mapping of the verdict, in the shape the Suite writes.

        Returns:
            Every field (enums as their values, the threshold as its own
            mapping or None) plus `available`, derived from the status, the
            key release gates read for a diagnostic that did not run.
        """
        return {
            "status": self.status.value,
            "available": self.status.available,
            "ids": list(self.ids),
            "axis": self.axis.value,
            "cost": self.cost.value,
            "statistic": self.statistic,
            "low": self.low,
            "high": self.high,
            "threshold": None
            if self.threshold is None
            else self.threshold.encode(),
            "family": self.family,
            "correction": self.correction.value,
            "citations": list(self.citations),
            "reason": self.reason,
            "detail": dict(self.detail),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a verdict written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The verdict.

        Raises:
            InputError: When the status, axis, cost, correction or
                threshold kind is not one of the closed sets, or a required
                key is missing.
        """
        missing = [key for key in REQUIRED if key not in layout]
        if missing:
            logger.debug("refused: verdict layout without %s", missing)
            raise errors.InputError(f"not a verdict layout: no {missing}")
        stored = layout.get("threshold")
        return cls(
            status=cls.pick(Status, layout["status"]),
            ids=tuple(str(name) for name in layout["ids"]),
            axis=cls.pick(Axis, layout["axis"]),
            cost=cls.pick(Cost, layout["cost"]),
            statistic=cls.number(layout.get("statistic")),
            low=cls.number(layout.get("low")),
            high=cls.number(layout.get("high")),
            threshold=None if stored is None else Threshold.decode(stored),
            family=str(layout.get("family", "")),
            correction=cls.pick(Correction, layout.get("correction", "none")),
            citations=tuple(str(name) for name in layout.get("citations", ())),
            reason=str(layout.get("reason", "")),
            detail=dict(layout.get("detail", {})),
        )

    @staticmethod
    def pick(kind: type[Member], value: Any) -> Member:
        """Reads a stored member of one of the closed sets.

        Args:
            kind: The closed set (`Status`, `Axis`, `Cost`, `Correction`).
            value: The stored value.

        Returns:
            The member whose value it is.

        Raises:
            InputError: When no member has that value.
        """
        for member in kind:
            if member.value == value:
                return member
        logger.debug("refused: %s value %s", kind.__name__, value)
        raise errors.InputError(
            f"unknown {kind.__name__.lower()} {value!r}; "
            f"known: {[member.value for member in kind]}"
        )

    @staticmethod
    def number(value: Any) -> float | None:
        """Reads an optional stored number.

        Args:
            value: A stored number or None.

        Returns:
            The number as a float, or None.
        """
        return None if value is None else float(value)
