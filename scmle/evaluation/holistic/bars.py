"""The rules a release gate holds verdicts to, and the gate base classes.

A release gate (`gates`) reads the coverage matrix and holds catalogue ids'
verdicts to rules. A `Bar` is one such rule on one id: `Bound` holds the
verdict's interval to a named threshold, `Sided` does so on the side
the probe chose, `Echo` reads a decision the probe
made itself (a null computed inside the probe, an existing refusal),
`Joint` joins a stated p-value to its bar, `Operating` holds a TPR to a
multiple of its achieved FPR, `Leak` holds a membership AUC and its TPR
together, and `Count` fails on a counted defect stated in the verdict's
detail. `Margin` is the threshold an
improvement must clear. `Gate` is the base of every gate and registers
each by name; `Bars` is a gate made of bars; `Ruling` is what a gate
decides. Nothing here runs a probe.
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import records
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Margin(verdict.Threshold):
    """A bar the statistic's lower bound must clear (an improvement).

    It is breached when the interval's lower bound is at or below the bar,
    so an improvement counts only when the interval excludes the margin
    (ml_testing.md section 3.2, baseline gate).
    """

    kind = "margin"

    def breached(self, low: float, high: float) -> bool:  # noqa: ARG002 -- Threshold.breached
        """Whether the lower bound is at or below the bar.

        Args:
            low: Lower interval bound.
            high: Upper interval bound (unused).

        Returns:
            True when `low <= value`.
        """
        return low <= self.value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bar(abc.ABC):
    """One rule a gate holds one catalogue id's verdicts to.

    Attributes:
        code: The catalogue id whose verdicts it reads.
    """

    code: str

    @abc.abstractmethod
    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether a measured verdict breaks the rule.

        Args:
            found: A measured verdict (pass, fail or truncated) of `code`.

        Returns:
            True or False, or None when the verdict lacks what the rule
            reads.
        """

    def limits(  # handled: a decision made in the probe holds no threshold
        self,
    ) -> tuple[verdict.Threshold, ...]:
        """The thresholds the rule holds the verdict to.

        Returns:
            The thresholds, empty for a rule decided inside the probe.
        """
        return ()

    @staticmethod
    def number(value: object) -> float | None:
        """Reads a finite number stated in a verdict's detail.

        Args:
            value: The stored value.

        Returns:
            The number, or None when it is not a finite number.
        """
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        number = float(value)
        return number if math.isfinite(number) else None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bound(Bar):
    """Holds a verdict's interval to a named threshold.

    The interval bounds are the verdict's `low` and `high`; for a decided
    verdict with only a statistic (an exact check) both bounds are the
    statistic. A truncated verdict without both bounds is unread: its
    statistic is a point estimate the deadline left without an interval
    (`probe.Probe.decide`, fewer than `probe.FEWEST` resamples), and harm
    is shown only with the interval's confidence, as `Echo` also reads a
    truncated verdict as unread.

    Attributes:
        threshold: The named bar.
    """

    threshold: verdict.Threshold

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the interval lies wholly on the failing side.

        Args:
            found: A measured verdict.

        Returns:
            The threshold's decision; None without a statistic, or for a
            truncated verdict without both bounds.
        """
        partial = found.low is None or found.high is None
        if found.status is verdict.Status.TRUNCATED and partial:
            return None
        low = found.statistic if found.low is None else found.low
        high = found.statistic if found.high is None else found.high
        if low is None or high is None:
            return None
        return self.threshold.breached(low, high)

    def limits(self) -> tuple[verdict.Threshold, ...]:
        """The threshold.

        Returns:
            A one-element tuple.
        """
        return (self.threshold,)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sided(Bar):
    """Holds a verdict's interval to a value on the side the probe chose.

    For a statistic whose direction depends on the run (a metric that is
    maximised is held to a `verdict.Floor`, one that is minimised to a
    `verdict.Ceiling`), the probe states which in its own threshold; the
    gate applies its own configured value on that side, so a loss is never
    held to a floor.

    Attributes:
        name: The configured variable's name.
        value: Its value.
    """

    name: str
    value: float

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the interval lies wholly on the failing side.

        Args:
            found: A measured verdict.

        Returns:
            The decision of the verdict's threshold kind at `value`, None
            when the verdict states no threshold or no statistic.
        """
        if found.threshold is None:
            return None
        bar = type(found.threshold)(name=self.name, value=self.value)
        return Bound(code=self.code, threshold=bar).breached(found)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Echo(Bar):
    """Reads the decision the probe made (a null computed in the probe)."""

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the probe failed.

        A truncated verdict made no decision, so it reads as unread rather
        than as a pass.

        Args:
            found: A measured verdict.

        Returns:
            True for a failed verdict, None for a truncated one, else
            False.
        """
        if found.status is verdict.Status.TRUNCATED:
            return None
        return found.status is verdict.Status.FAIL


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Joint(Bound):
    """Holds the interval to its bar and a stated p-value to `alpha`.

    Both must hold to fail (ml_testing.md section 3.2, calibration gate:
    significance alone is not practical harm, nor is a wide interval).

    Attributes:
        alpha: The p-value must be below this.
        key: The `detail` key the p-value is stated under.
    """

    alpha: float
    key: str

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether both the bar and the p-value rule are broken.

        Args:
            found: A measured verdict.

        Returns:
            True when both hold, None when the p-value or the interval is
            missing.
        """
        pvalue = Bar.number(found.detail.get(self.key))
        bounded = Bound.breached(self, found)
        if pvalue is None or bounded is None:
            return None
        return bounded and pvalue < self.alpha


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Count(Bar):
    """Fails on any occurrence of a counted defect stated in `detail`.

    Attributes:
        key: The `detail` key the count is stated under.
        threshold: The bar on the count (exact: zero tolerated).
    """

    key: str
    threshold: verdict.Threshold

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the count is above the bar.

        Args:
            found: A measured verdict.

        Returns:
            The decision, None when the count is not stated.
        """
        count = Bar.number(found.detail.get(self.key))
        if count is None:
            return None
        return self.threshold.breached(count, count)

    def limits(self) -> tuple[verdict.Threshold, ...]:
        """The threshold.

        Returns:
            A one-element tuple.
        """
        return (self.threshold,)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Operating(Bar):
    """Holds a TPR's lower bound to a multiple of the achieved FPR.

    The membership probes threshold at the smallest achievable false-
    positive rate of at least `fpr` (ties can push it above), state it in
    `detail[key]["achieved"]`, and hold the TPR to `multiple` times it,
    capped at 1. The gate applies the same rule with its own configured
    values, so the probe and the gate disagree only when the user sets a
    different multiple.

    Attributes:
        multiple: The bar is this multiple of the achieved FPR.
        fpr: The nominal FPR, used when no achieved rate is stated.
        key: The `detail` key the operating point is stated under.
    """

    multiple: float
    fpr: float
    key: str = "tpr"

    def bar(self, found: verdict.Verdict) -> float:
        """The TPR ceiling for one verdict.

        Args:
            found: A measured verdict.

        Returns:
            `multiple` times the achieved FPR (the nominal one when none is
            stated), capped at 1.
        """
        stated = found.detail.get(self.key)
        achieved = (
            Bar.number(stated.get("achieved"))
            if isinstance(stated, Mapping)
            else None
        )
        return min(
            1.0, self.multiple * (self.fpr if achieved is None else achieved)
        )

    def stated(self, found: verdict.Verdict) -> tuple[float, float] | None:
        """The TPR interval stated in `detail[key]`.

        Args:
            found: A measured verdict.

        Returns:
            Its lower and upper bound, None when the operating point is
            not stated with both (too few non-members resolve `fpr`).
        """
        stated = found.detail.get(self.key)
        if not isinstance(stated, Mapping):
            return None
        low = Bar.number(stated.get("low"))
        high = Bar.number(stated.get("high"))
        return None if low is None or high is None else (low, high)

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the TPR's lower bound is above the bar.

        Args:
            found: A measured verdict: its TPR interval is the one stated
                in `detail[key]`, else its own statistic's.

        Returns:
            The decision, None without a statistic.
        """
        bar = verdict.Ceiling(name="tpr", value=self.bar(found))
        interval = self.stated(found)
        if interval is not None:
            return bar.breached(*interval)
        return Bound(code=self.code, threshold=bar).breached(found)

    def limits(self) -> tuple[verdict.Threshold, ...]:
        """The multiple, as the configured variable.

        Returns:
            A one-element tuple.
        """
        return (verdict.Ceiling(name="ratio", value=self.multiple),)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Leak(Bar):
    """Holds a membership verdict's AUC to a ceiling and its TPR to a point.

    G1 fails on either rule (`membership.Attack.conclude`), and when it
    fails on the TPR it states the TPR, not the AUC, in its statistic and
    interval under a threshold named `point.key`. So the AUC is read from
    the verdict's interval only when the verdict does not state its TPR
    there, and the TPR from the operating point stated in the detail
    (`Operating.stated`). An operating point too few non-members resolve
    leaves the AUC rule alone, as it does in the probe.

    Attributes:
        ceiling: The bar on the attack AUC.
        point: The bar on the TPR at the operating point.
    """

    ceiling: verdict.Threshold
    point: Operating

    def breached(self, found: verdict.Verdict) -> bool | None:
        """Whether the AUC or the TPR breaks its bar.

        Args:
            found: A measured membership verdict.

        Returns:
            True when either bar is broken; else the AUC's decision, None
            when the verdict states no AUC interval to read.
        """
        if self.point.stated(found) is not None and self.point.breached(found):
            return True
        named = found.threshold is not None and (
            found.threshold.name == self.point.key
        )
        if named:
            return None
        return Bound(code=self.code, threshold=self.ceiling).breached(found)

    def limits(self) -> tuple[verdict.Threshold, ...]:
        """The AUC bar and the TPR multiple.

        Returns:
            A two-element tuple.
        """
        return (self.ceiling, *self.point.limits())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ruling:
    """What one gate decided, and on what.

    Attributes:
        gate: The gate's name.
        status: Pass, fail, unassessable or optout.
        measured: What the gate found before any opt-out.
        ids: Catalogue ids it read.
        thresholds: The named bars it applied.
        reason: Why it is not a plain pass.
        blocking: Whether the ruling blocks release.
    """

    gate: str
    status: verdict.Status
    measured: verdict.Status
    ids: tuple[str, ...]
    thresholds: tuple[verdict.Threshold, ...] = ()
    reason: str = ""
    blocking: bool = False

    def encode(self) -> records.Layout:
        """The JSON mapping of the ruling.

        Returns:
            Every field, the thresholds as their own mappings.
        """
        return {
            "gate": self.gate,
            "status": self.status.value,
            "measured": self.measured.value,
            "ids": list(self.ids),
            "thresholds": [bar.encode() for bar in self.thresholds],
            "reason": self.reason,
            "blocking": self.blocking,
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a ruling written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The ruling.
        """
        return cls(
            gate=str(layout["gate"]),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            measured=verdict.Verdict.pick(verdict.Status, layout["measured"]),
            ids=tuple(str(code) for code in layout.get("ids", ())),
            thresholds=tuple(
                verdict.Threshold.decode(bar)
                for bar in layout.get("thresholds", ())
            ),
            reason=str(layout.get("reason", "")),
            blocking=bool(layout.get("blocking", False)),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gate(abc.ABC):
    """One release gate of the default set.

    A subclass that declares `name` registers in `registry`. Thresholds
    are dataclass fields, each a named variable with its derivation in the
    subclass docstring.

    Attributes:
        name: The gate's name (a single word).
        ids: Catalogue ids the gate reads.
        registry: Every gate class, by name.
    """

    name: ClassVar[str]
    ids: ClassVar[tuple[str, ...]]
    registry: ClassVar[dict[str, type["Gate"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Gate.registry[cls.name] = cls

    def exemption(self) -> str:  # handled: a gate applies unless overridden
        """Why the gate does not apply to this release ("" when it does).

        Returns:
            The reason, empty for a gate that always applies.
        """
        return ""

    @abc.abstractmethod
    def examine(self, table: matrix.Matrix) -> Ruling:
        """Rules on the verdicts the matrix holds.

        Args:
            table: The coverage matrix of the run.

        Returns:
            The ruling, before any opt-out.
        """

    def rule(
        self,
        status: verdict.Status,
        *,
        reason: str = "",
        thresholds: Sequence[verdict.Threshold] = (),
        blocking: bool | None = None,
    ) -> Ruling:
        """Builds this gate's ruling.

        Args:
            status: The outcome.
            reason: Why it is not a plain pass.
            thresholds: The named bars applied.
            blocking: Whether it blocks release (a failure blocks when
                None).

        Returns:
            The ruling.
        """
        blocks = status is verdict.Status.FAIL if blocking is None else blocking
        return Ruling(
            gate=self.name,
            status=status,
            measured=status,
            ids=self.ids,
            thresholds=tuple(thresholds),
            reason=reason,
            blocking=blocks,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bars(Gate):
    """A gate made of bars on catalogue ids' verdicts.

    Attributes:
        strict: Whether a gate with nothing measured to read blocks
            release.
    """

    strict: bool = False

    @abc.abstractmethod
    def checks(self) -> tuple[Bar, ...]:
        """The rules of the gate, built from its threshold fields.

        Returns:
            One bar per rule.
        """

    def examine(self, table: matrix.Matrix) -> Ruling:
        """Holds every measured verdict of each bar's id to the bar.

        Args:
            table: The coverage matrix of the run.

        Returns:
            Fail naming each breached id; else unassessable naming the
            ids with nothing measured (blocking only when `strict`); else
            pass.
        """
        rules = self.checks()
        breached: list[str] = []
        unread: list[str] = []
        for bar in rules:
            measured = [
                cell.found
                for cell in table.find(bar.code)
                if cell.found is not None and cell.found.status.available
            ]
            decisions = [bar.breached(found) for found in measured]
            if any(decisions):
                breached.append(bar.code)
            elif not decisions or None in decisions:
                unread.append(bar.code)
        # A variable two bars apply (the TPR multiple of G1 and G6) is
        # listed once.
        limits = list(
            dict.fromkeys(limit for bar in rules for limit in bar.limits())
        )
        if breached:
            return self.rule(
                verdict.Status.FAIL,
                reason=f"breached: {', '.join(sorted(set(breached)))}",
                thresholds=limits,
            )
        if unread:
            return self.rule(
                verdict.Status.UNASSESSABLE,
                reason=f"nothing measured to read: "
                f"{', '.join(sorted(set(unread)))}",
                thresholds=limits,
                blocking=self.strict,
            )
        return self.rule(verdict.Status.PASS, thresholds=limits)
