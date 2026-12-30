"""Which scheduled runs are due, including after the scheduler was away.

Slots are ``start + n * interval``. The scheduler keeps the newest slot
it has dealt with in the store and, on each `tick`, finds the slots that came
due since. What it does with slots that were missed (it was not running, or
a run was still in flight) is the schedule's declared `backfill` policy:

``run_all``
    Run every due slot in order, up to ``burst``; the older ones
    beyond that are recorded as missed.
``latest_only``
    Run the newest due slot; record the older ones as missed.
``skip``
    Run only a slot that is no older than the grace period; record every
    other due slot as missed and run nothing for it.

Each slot's run id comes from the slot time, so running a slot twice (a
scheduler that lost its state, two schedulers) is the same run: the executor
returns the finished record instead of repeating the work. On its very first
tick the scheduler does not backfill history: only the newest slot counts.
A slot whose run could not start because another run holds the workflow is
`deferred` and stays due for the next tick.
"""

import abc
import dataclasses
import json
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.storage import objectstore
from scmle.workflow import definition
import scmle.workflow.executor

logger = logging.getLogger(__name__)

# The `skip` policy still runs a slot this late, as a fraction of the
# interval: a tick that wakes within a tenth of an interval of its slot is
# on time, anything later is a missed slot.
GRACE_FRACTION = 0.1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tick:
    """What one tick did.

    Attributes:
        ran: Slots that were run, with their run states.
        missed: Slots recorded as missed.
        deferred: Slots that could not start and stay due.
    """

    ran: tuple[tuple[float, str], ...]
    missed: tuple[float, ...]
    deferred: tuple[float, ...]

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready form.

        Returns:
            A dict with `ran` (slot and state pairs), `missed` and `deferred`.
        """
        return {
            "ran": [[slot, state] for slot, state in self.ran],
            "missed": list(self.missed),
            "deferred": list(self.deferred),
        }


class Catchup(abc.ABC):
    """A backfill policy: which due slots a tick runs.

    Each subclass handles one `definition.Backfill` token and registers
    itself under it.

    Attributes:
        schedule: The schedule whose slots are chosen.
    """

    kinds: ClassVar[dict[definition.Backfill, type["Catchup"]]] = {}

    def __init_subclass__(cls, *, token: definition.Backfill) -> None:
        """Registers a policy under its token.

        Args:
            token: The `backfill` value the policy handles.
        """
        super().__init_subclass__()
        Catchup.kinds[token] = cls

    def __init__(self, schedule: definition.Schedule) -> None:
        """Initializes the policy.

        Args:
            schedule: The schedule whose slots are chosen.
        """
        self.schedule = schedule

    @classmethod
    def of(cls, schedule: definition.Schedule) -> "Catchup":
        """Builds the policy a schedule declares.

        Args:
            schedule: The schedule.

        Returns:
            The policy registered under the schedule's `backfill`.
        """
        return cls.kinds[schedule.backfill](schedule)

    @abc.abstractmethod
    def choose(self, slots: list[float], now: float) -> list[float]:
        """Picks the slots to run.

        Args:
            slots: The due slots, oldest first.
            now: Current time in epoch seconds.

        Returns:
            The slots to run, oldest first; the rest are missed.
        """


class Burst(Catchup, token=definition.Backfill.RUN_ALL):
    """Runs every due slot in order, up to the schedule's `burst`."""

    def choose(self, slots: list[float], now: float) -> list[float]:  # noqa: ARG002 -- Catchup.choose
        """Picks the oldest due slots, up to `burst` of them.

        Args:
            slots: The due slots, oldest first.
            now: Unused: every due slot counts.

        Returns:
            The first `burst` slots.
        """
        return slots[: self.schedule.burst]


class Latest(Catchup, token=definition.Backfill.LATEST_ONLY):
    """Runs the newest due slot."""

    def choose(self, slots: list[float], now: float) -> list[float]:  # noqa: ARG002 -- Catchup.choose
        """Picks the newest due slot.

        Args:
            slots: The due slots, oldest first.
            now: Unused: the newest slot runs however late.

        Returns:
            The newest slot, or nothing when none is due.
        """
        return slots[-1:]


class Grace(Catchup, token=definition.Backfill.SKIP):
    """Runs the newest due slot only while it is within the grace period."""

    def choose(self, slots: list[float], now: float) -> list[float]:
        """Picks the newest due slot if it is no older than the grace period.

        Args:
            slots: The due slots, oldest first.
            now: Current time in epoch seconds.

        Returns:
            The newest slot when ``now`` is within `GRACE_FRACTION` of an
            interval of it, otherwise nothing.
        """
        grace = self.schedule.interval * GRACE_FRACTION
        return [slot for slot in slots[-1:] if now - slot <= grace]


class Scheduler:
    """Drives a scheduled workflow through an executor.

    Attributes:
        workflow: The workflow.
        schedule: The workflow's schedule.
        store: Where the scheduler keeps its position.
        key: Object key of the scheduler's state.
        catchup: The schedule's backfill policy.
    """

    def __init__(
        self,
        workflow: definition.Workflow,
        store: objectstore.Depot,
    ) -> None:
        """Initializes the scheduler.

        Args:
            workflow: A workflow with a schedule.
            store: Where the scheduler keeps its position.

        Raises:
            ConfigError: If the workflow has no schedule.
        """
        if workflow.schedule is None:
            raise errors.ConfigError("the workflow has no schedule")
        self.workflow = workflow
        self.schedule: definition.Schedule = workflow.schedule
        self.store = store
        self.key = f"workflows/{workflow.name}/schedule/state.json"
        self.catchup = Catchup.of(workflow.schedule)

    def load(self) -> float | None:
        """Reads the newest slot already dealt with.

        Returns:
            The slot time in epoch seconds, or None if none has been dealt with.
        """
        try:
            data = self.store.get(self.key)[0]
        except objectstore.AbsentError:
            # handled: documented None when nothing dealt with
            return None
        value = json.loads(data)["last_slot"]
        return None if value is None else float(value)

    def save(self, slot: float, report: dict[str, Any]) -> None:
        """Records progress.

        Args:
            slot: The newest slot dealt with.
            report: What was done, stored with the slot.
        """
        body = json.dumps({"last_slot": slot, "last": report}, sort_keys=True)
        self.store.put(self.key, body.encode())

    def due(self, now: float) -> list[float]:
        """Lists the slots that have come due since the last one dealt with.

        Args:
            now: Current time in epoch seconds.

        Returns:
            Slot times in order; only the newest slot on the very first call;
            empty before the schedule's start.
        """
        schedule = self.schedule
        if now < schedule.start:
            return []
        newest = schedule.start + schedule.interval * int(
            (now - schedule.start) // schedule.interval
        )
        last = self.load()
        if last is None:
            return [newest]
        count = round((newest - last) / schedule.interval)
        return [last + schedule.interval * n for n in range(1, count + 1)]

    def tick(self, executor: scmle.workflow.executor.Executor) -> Tick:
        """Runs what is due under the catch-up policy.

        A slot that cannot start because a run is in flight or the workflow is
        at its run limit is deferred, and later slots are not tried. Progress is
        saved up to the last slot that was settled.

        Args:
            executor: Runs the slots (its clock is the scheduler's `now`).

        Returns:
            The slots that ran, were missed and were deferred.
        """
        now = executor.clock()
        slots = self.due(now)
        chosen = self.catchup.choose(slots, now)
        missed = [s for s in slots if s not in chosen]
        ran: list[tuple[float, str]] = []
        deferred: list[float] = []
        for slot in chosen:
            try:
                record = executor.start(f"slot-{int(slot)}", "scheduler")
            except (
                scmle.workflow.executor.BusyError,
                scmle.workflow.executor.CapacityError,
            ):
                # handled: slot recorded as deferred
                logger.info("slot %d deferred: the workflow is busy", slot)
                deferred.append(slot)
                break
            ran.append((slot, record["state"]))
        progressed = [pair[0] for pair in ran]
        if slots and not deferred:
            self.save(slots[-1], {"ran": progressed, "missed": missed})
        elif progressed or missed:
            settled = [s for s in slots if s < deferred[0]]
            if settled:
                self.save(settled[-1], {"ran": progressed, "missed": missed})
        logger.info(
            "schedule %s: %d slots ran, %d missed, %d deferred",
            self.workflow.name,
            len(ran),
            len(missed),
            len(deferred),
        )
        return Tick(
            ran=tuple(ran), missed=tuple(missed), deferred=tuple(deferred)
        )
