"""The promote, hold and rollback rule.

For a challenger against the champion, with `Delta` the challenger's
advantage on the primary metric (in the metric's favourable direction):

    promote   when, at one and the same observation, the e-process of
              `H0_primary: Delta <= delta_min` and the e-process of
              `H0_guard_g: harm_g >= margin_g` for every guardrail `g` are at
              least `1 / level`, the sample-ratio check has not rejected
              and the experiment's level was assigned from the decision
              budget.
    hold      otherwise, until `n_max` units, then `hold_final`.
    hold_invalid  when the sample-ratio check rejects: no claim is made.

Error guarantee (intersection-union). The promotion event is contained in the
event that the e-process of any one component ever reaches `1 / level`. If
the challenger is not worth `delta_min`, or is harmful on some guardrail,
that component's null is true, and by Ville's inequality its e-process
reaches `1 / level` with probability at most `level`, for every stopping rule
including a look after every unit. No correction across components is
needed. Across experiments the levels follow the discount-only rule of
`budget.Decision`, so the family-wise probability of a false promotion is at
most `alpha_promote` by the union bound.

After a promotion the `Watchdog` tests `H0_rb: Delta_new_vs_old >=
-tau` on fresh randomized traffic and rolls back when its e-process reaches
`1 / alpha_rollback`; `P(rollback | no worse than tau) <= alpha_rollback`
over the monitoring lifetime. The converse error is described by the
detection delay, which the certificates measure.

The pseudo-outcomes are centred by the running mean of earlier outcomes
(`design.Allocation.centers`), which leaves their mean unchanged and cuts the
variance the e-process has to overcome.

Assumptions, stated in every record: randomized assignment with the recorded
probability, no interference between units, and a stationary effect (under
drift the confidence sequence covers the running average of `Delta_t`). A
promotion is a recommendation: the independent signed approval of
`Maintainer` is unchanged and still required.
"""

import abc
from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray

import scmle.assurance.charter.decision
from scmle.contracts import errors
from scmle.contracts import records
from scmle.decision import anytime
from scmle.decision import design

logger = logging.getLogger(__name__)

HOLD = "hold"
PROMOTE = "promote"
HOLD_FINAL = "hold_final"
HOLD_INVALID = "hold_invalid"
ROLLBACK = "rollback"
ASSUMPTIONS = (
    "randomized assignment with the recorded probability",
    "no interference between units",
    "stationary effect over the window (else the running average)",
    "missing outcomes handled by a declared rule (none applied here)",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """The state of a rollout after the latest observations.

    Attributes:
        status: One of `hold`, `promote`, `hold_final`, `hold_invalid`.
        units: Units observed (at the decision, when one was taken).
        level: The experiment's level from the decision budget.
        evalues: Log e-value of the primary and of each guardrail at the end
            of the last batch.
        lower: Time-uniform lower confidence bound on the primary
            advantage at level `level`, in metric units.
        challenger: Units assigned to the challenger.
        tier: `confirmed` once the rule promoted with the sample-ratio check
            passing, otherwise `unverified`.
        assumptions: The conditions the guarantee needs.
    """

    status: str
    units: int
    level: float
    evalues: dict[str, float]
    lower: float
    challenger: int
    tier: str
    assumptions: tuple[str, ...] = ASSUMPTIONS

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "log_e": "evalues",
            "lower_bound": "lower",
            "challenger_units": "challenger",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            Every field of the decision as a mapping.
        """
        return self.spelling.write(dataclasses.asdict(self))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metric(abc.ABC):
    """One metric a rollout runs an e-process on.

    Attributes:
        plan: The rollout plan giving the assignment probability, the
            primary metric range and the smallest worthwhile improvement.
    """

    plan: scmle.assurance.charter.decision.Experiment

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """The metric's name in the decision record."""

    @property
    @abc.abstractmethod
    def span(self) -> tuple[float, float]:
        """The smallest and largest value of the metric."""

    @abc.abstractmethod
    def feed(self) -> anytime.Stream:
        """The centred pseudo-outcome stream and null of the metric.

        Returns:
            The stream on which the e-process for the metric is run, with its
            null in rescaled units.
        """

    @abc.abstractmethod
    def orient(self, values: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """Turns pseudo-outcomes so that the tested direction is larger.

        Args:
            values: Pseudo-outcomes of the metric.

        Returns:
            The values, negated where the metric is lower-is-worse.
        """

    @abc.abstractmethod
    def pick(
        self, primary: ArrayLike, guardrails: Mapping[str, ArrayLike]
    ) -> ArrayLike:
        """The raw values of this metric in a batch.

        Args:
            primary: Raw primary metric value per unit.
            guardrails: Raw value per unit for each guardrail, by name.

        Returns:
            The values of this metric.
        """

    def centre(
        self,
        arm: NDArray[numpy.float64],
        outcome: ArrayLike,
        carry: tuple[float, int] = (0.0, 0),
    ) -> tuple[NDArray[numpy.float64], tuple[float, int]]:
        """Centred pseudo-outcomes of the metric and the updated centre state.

        The centre of each unit is the shrunken mean of the outcomes seen
        before it, so the values stay a valid stream however the batches are
        cut.

        Args:
            arm: 1 for the challenger, 0 for the champion, per unit.
            outcome: Raw metric value per unit, aligned with `arm`.
            carry: The `(sum, count)` of rescaled outcomes seen in earlier
                batches.

        Returns:
            The pseudo-outcomes (negated for a lower-is-worse guardrail), and
            the updated `(sum, count)` that includes this batch.
        """
        low, high = self.span
        y = (numpy.asarray(outcome, dtype=float) - low) / (high - low)
        allocation = design.Allocation(probability=self.plan.assignment)
        z = allocation.transform(arm, y, allocation.centers(y, carry=carry))
        return self.orient(z), (carry[0] + float(y.sum()), carry[1] + len(y))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Primary(Metric):
    """The primary metric: is the challenger worth `delta_min`?"""

    @property
    def name(self) -> str:
        """The primary metric's name."""
        return self.plan.primary

    @property
    def span(self) -> tuple[float, float]:
        """The primary metric's range."""
        return self.plan.low, self.plan.high

    def feed(self) -> anytime.Stream:
        """The stream testing `Delta <= delta_min`.

        Returns:
            An upper stream with null `delta_min` in rescaled units.
        """
        return anytime.Upper.deviations(
            self.plan.assignment,
            self.plan.delta / (self.plan.high - self.plan.low),
        )

    def orient(self, values: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """Keeps the pseudo-outcomes.

        Args:
            values: Pseudo-outcomes of the primary metric.

        Returns:
            `values`.
        """
        return values

    def pick(
        self, primary: ArrayLike, guardrails: Mapping[str, ArrayLike]
    ) -> ArrayLike:
        """The primary values of a batch.

        Args:
            primary: Raw primary metric value per unit.
            guardrails: Unused; the guardrails' values.

        Returns:
            `primary`.
        """
        del guardrails
        return primary


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Guard(Metric):
    """A guardrail: does the challenger's harm reach its margin?

    A higher-is-worse guardrail tests whether the harm reaches its margin (a
    lower stream); a lower-is-worse one negates its values and does the same.

    Attributes:
        guard: The guardrail.
    """

    guard: scmle.assurance.charter.decision.Guardrail

    @property
    def name(self) -> str:
        """The guardrail's name."""
        return self.guard.name

    @property
    def span(self) -> tuple[float, float]:
        """The guardrail's range."""
        return self.guard.low, self.guard.high

    def feed(self) -> anytime.Stream:
        """The stream testing `harm >= margin`.

        Returns:
            A lower stream with null `margin` in rescaled units.
        """
        margin = self.guard.margin / (self.guard.high - self.guard.low)
        return anytime.Lower.deviations(self.plan.assignment, margin)

    def orient(self, values: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """Negates the pseudo-outcomes of a lower-is-worse guardrail.

        Args:
            values: Pseudo-outcomes of the guardrail.

        Returns:
            `-values` for a lower-is-worse guardrail, else `values`.
        """
        if self.guard.direction == scmle.assurance.charter.decision.LOWER:
            return -values
        return values

    def pick(
        self, primary: ArrayLike, guardrails: Mapping[str, ArrayLike]
    ) -> ArrayLike:
        """The guardrail's values of a batch.

        Args:
            primary: Unused; the primary values.
            guardrails: Raw value per unit for each guardrail, by name.

        Returns:
            The values supplied under the guardrail's name.
        """
        del primary
        return guardrails[self.guard.name]


class Rollout:
    """One experiment: a challenger against the champion.

    The level is supplied by the caller, assigned from the `budget.Decision`
    before any traffic; nothing in this class draws on the budget.

    Attributes:
        plan: The rollout plan.
        experiment: Identity of the experiment.
        level: The level assigned to this experiment.
        status: One of `hold`, `promote`, `hold_final`, `hold_invalid`.
        units: Units observed so far.
        assigned: Units assigned to the challenger so far.
        stopped: The unit at which the status stopped being `hold`, or 0
            while the experiment is still running.
    """

    def __init__(
        self,
        plan: scmle.assurance.charter.decision.Experiment,
        experiment: str,
        level: float,
    ) -> None:
        """Starts an experiment at the level the budget assigned.

        Args:
            plan: The rollout plan.
            experiment: Identity of the experiment.
            level: The level the decision budget assigned, strictly between
                0 and 1.

        Raises:
            ValueError: If `level` is not strictly between 0 and 1.
        """
        if not 0.0 < level < 1.0:
            raise errors.InputError("level must be strictly between 0 and 1")
        self.plan = plan
        self.experiment = experiment
        self.level = level
        self.target = -math.log(level)
        self.primary = Primary(plan=plan)
        self.metrics: list[Metric] = [
            self.primary,
            *(Guard(plan=plan, guard=g) for g in plan.guardrails),
        ]
        self.processes = {
            m.name: anytime.Martingale(stream=m.feed()) for m in self.metrics
        }
        self.carry: dict[str, tuple[float, int]] = {
            m.name: (0.0, 0) for m in self.metrics
        }
        self.zscores: list[NDArray[numpy.float64]] = []
        self.units = 0
        self.assigned = 0
        self.status = HOLD
        self.stopped = 0

    def observe(
        self,
        arm: ArrayLike,
        primary: ArrayLike,
        guardrails: Mapping[str, ArrayLike] | None = None,
    ) -> Decision:
        """Adds a batch of units in order and returns the decision so far.

        Every unit is a look: the promotion and the sample-ratio check are
        evaluated at each observation in the batch, so batch size does not
        change the error guarantee. After a decision, later units are
        ignored.

        Args:
            arm: 1 for the challenger, 0 for the champion, per unit.
            primary: Raw primary metric value per unit, aligned with `arm`.
            guardrails: Raw value per unit for each guardrail, keyed by
                guardrail name.

        Returns:
            The decision after this batch. Units beyond `n_max` are dropped.

        Raises:
            ValueError: If a guardrail of the rollout plan has no values in
                `guardrails`. Invalid arms or outcomes are rejected with a
                `ValueError` by `design.Allocation.transform`.
        """
        if self.status != HOLD:
            return self.decision()
        a = numpy.asarray(arm, dtype=float)
        room = self.plan.limit - self.units
        a = a[:room]
        supplied = dict(guardrails or {})
        missing = [
            g.name for g in self.plan.guardrails if g.name not in supplied
        ]
        if missing:
            raise errors.InputError(f"missing guardrail outcomes: {missing}")
        paths = []
        for metric in self.metrics:
            raw = metric.pick(primary, supplied)
            values, self.carry[metric.name] = metric.centre(
                a,
                numpy.asarray(raw, dtype=float)[:room],
                self.carry[metric.name],
            )
            self.processes[metric.name].update(values)
            paths.append(self.processes[metric.name].path)
            if metric is self.primary:
                self.zscores.append(values)
        counts = self.assigned + numpy.cumsum(a)
        totals = self.units + numpy.arange(1, len(a) + 1)
        invalid = design.Allocation(probability=self.plan.assignment).weigh(
            counts, totals
        ) >= -math.log(self.plan.srm)
        crossed = (numpy.vstack(paths) >= self.target).all(axis=0)
        bad = int(numpy.argmax(invalid)) if invalid.any() else None
        win = int(numpy.argmax(crossed)) if crossed.any() else None
        if bad is not None and (win is None or bad <= win):
            self.status, self.stopped = HOLD_INVALID, self.units + bad + 1
        elif win is not None:
            self.status, self.stopped = PROMOTE, self.units + win + 1
        self.units += len(a)
        self.assigned += int(a.sum())
        if self.status == HOLD and self.units >= self.plan.limit:
            self.status, self.stopped = HOLD_FINAL, self.units
        if self.status != HOLD:
            logger.info(
                "experiment %s stopped: %s at unit %d",
                self.experiment,
                self.status,
                self.stopped,
            )
        return self.decision()

    def decision(self) -> Decision:
        """The decision record for the current state.

        Returns:
            The status, units, level, log e-values and lower confidence
            bound on the primary advantage (in metric units; the negative
            metric range when there are no units). After a promotion or an
            invalid hold, the bound uses only the units up to the decision.
        """
        scale = self.plan.high - self.plan.low
        stream = self.primary.feed()
        z = numpy.concatenate(self.zscores) if self.zscores else numpy.zeros(0)
        if self.stopped and self.status in (PROMOTE, HOLD_INVALID):
            z = z[: self.stopped]
        bound = stream.bound(z, self.level) * scale if z.size else -scale
        return Decision(
            status=self.status,
            units=self.stopped or self.units,
            level=self.level,
            evalues={n: p.growth for n, p in self.processes.items()},
            lower=bound,
            challenger=self.assigned,
            tier="confirmed" if self.status == PROMOTE else "unverified",
        )


class Watchdog:
    """Monitors a promoted champion on fresh randomized traffic.

    The previous champion is held out at probability `1 - probability`. The
    monitor rolls back at the first observation where the e-process of
    `H_0: Delta_new_vs_old >= -tolerance` reaches `1 / alpha`.

    Attributes:
        status: `hold` or `rollback`.
        units: Units observed so far.
        stopped: The unit at which the monitor rolled back, or 0.
    """

    def __init__(
        self,
        tolerance: float,
        alpha: float,
        probability: float = 0.5,
        low: float = 0.0,
        high: float = 1.0,
    ) -> None:
        """Starts a monitor for one promoted champion.

        Args:
            tolerance: Largest drop of the new champion against the old one
                that is accepted, in metric units.
            alpha: Level of the monitor (the charter's `alpha_rollback`):
                the e-process triggers a rollback once it reaches
                `1 / alpha`, and a champion no worse than `tolerance` is
                rolled back with probability at most this value.
            probability: Probability that a unit is served the new champion.
            low: Smallest value of the metric.
            high: Largest value of the metric.
        """
        scale = high - low
        self.low, self.high = low, high
        self.allocation = design.Allocation(probability=probability)
        self.target = -math.log(alpha)
        self.stream = anytime.Lower.deviations(probability, -tolerance / scale)
        self.carry = (0.0, 0)
        self.process = anytime.Martingale(stream=self.stream)
        self.alpha = alpha
        self.units = 0
        self.status = HOLD
        self.stopped = 0

    def observe(self, arm: ArrayLike, outcome: ArrayLike) -> str:
        """Adds a batch (arm 1 is the new champion); returns the status.

        Args:
            arm: 1 for the new champion, 0 for the previous one, per unit.
            outcome: Raw metric value per unit, aligned with `arm`.

        Returns:
            `hold`, or `rollback` once the e-process has reached
            `1 / alpha`; a rolled-back monitor ignores further
            batches.
        """
        if self.status != HOLD:
            return self.status
        y = (numpy.asarray(outcome, dtype=float) - self.low) / (
            self.high - self.low
        )
        z = self.allocation.transform(
            numpy.asarray(arm, dtype=float),
            y,
            self.allocation.centers(y, carry=self.carry),
        )
        self.carry = (self.carry[0] + float(y.sum()), self.carry[1] + len(y))
        self.process.update(z)
        hit = self.process.path >= self.target
        if hit.any():
            self.status = ROLLBACK
            self.stopped = self.units + int(numpy.argmax(hit)) + 1
            logger.info("rollback at unit %d", self.stopped)
        self.units += len(z)
        return self.status


class Journal:
    """Hash-chained rows of the rollout decisions.

    The pipeline writes it as `rollout_decisions.jsonl`. Each row carries the
    SHA-256 of the previous row, so a replay reproduces the chain bit for bit
    and `verify` fails if a row is edited, reordered or removed from before
    the last row. Rows dropped from the end of the chain are not detected.

    Attributes:
        rows: The records in order, each with `seq`, `kind`, `body`,
            `previous` and `hash`.
    """

    def __init__(self) -> None:
        """Starts an empty chain."""
        self.rows: list[dict[str, Any]] = []

    @staticmethod
    def digest(record: Mapping[str, Any]) -> str:
        """SHA-256 of a row without its own hash.

        Args:
            record: A row; its `hash` entry, if any, is left out.

        Returns:
            The hexadecimal digest of the canonical JSON of the rest of the
            row.
        """
        body = {k: v for k, v in record.items() if k != "hash"}
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def append(self, kind: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """Adds a row linked to the previous one.

        Args:
            kind: Label of the record.
            body: The record's content; must be JSON-serialisable.

        Returns:
            The new row, including its sequence number, the previous hash
            and its own hash.
        """
        previous = self.rows[-1]["hash"] if self.rows else "0" * 64
        record = {
            "seq": len(self.rows),
            "kind": kind,
            "body": dict(body),
            "previous": previous,
        }
        record["hash"] = self.digest(record)
        self.rows.append(record)
        return record

    def verify(self) -> bool:
        """Whether every row links to the one before and hashes correctly.

        Returns:
            True if sequence numbers, links and hashes are all consistent
            (also for an empty chain), otherwise False.
        """
        previous = "0" * 64
        for index, row in enumerate(self.rows):
            if row["seq"] != index or row["previous"] != previous:
                return False
            if row["hash"] != self.digest(row):
                return False
            previous = row["hash"]
        return True

    def write(self, path: str | Path) -> None:
        """Writes the rows as JSON lines.

        Args:
            path: File to write, replacing any existing content.
        """
        text = "".join(
            json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
            for r in self.rows
        )
        Path(path).write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Reads rows back without verifying the chain; see `verify`.

        Args:
            path: A file of JSON lines written by `write`.

        Returns:
            A log holding the rows as read, without checking them.
        """
        log = cls()
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            log.rows.append(json.loads(line))
        return log
