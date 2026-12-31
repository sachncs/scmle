"""The holistic coverage matrix (catalogue id N1).

Every registered `probe.Probe` is one cell per catalogue id: its axis, its
id, the verdict it recorded and whether the task requires it. A probe that
left no verdict is never dropped: its cell reads `skipped` with the reason
"missing", or `unassessable` when its method does not cover the task. A
declared opt-out is recorded beside the cell, never in place of a measured
outcome. Cells are ordered failures first, then truncated, skipped,
unassessable, opted out and passed (plan/research/ml_testing.md section 0,
reporting order), so a frame is never narrowed to pass.

N1 refuses a promotion claim while any required cell is neither a pass nor
opted out (ml_testing.md section 2.14, reference [36]). `Matrix.outcome`
states that refusal as an exact verdict the release gates read.

The matrix reads verdicts only; it never runs a probe.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Statuses that count as met for a promotion claim (N1): a pass, or a
# declared opt-out.
MET = frozenset({verdict.Status.PASS, verdict.Status.OPTOUT})
# The reason a registered probe that recorded nothing is listed with.
MISSING = "missing: no verdict was recorded"
# Axes in declaration order, for sorting cells within a status.
AXES = tuple(verdict.Axis)


class Tally:
    """Base of the reporting checks that decide by an exact defect count.

    N1 (refused required cells), N2 (card mismatches), N3 and N4 (missing
    record fields) are deterministic checks: ml_testing.md section 0 sets
    their pass bar as exact, so any defect fails. A subclass names its
    catalogue ids, its citations and the threshold variable its count is
    held to.

    Attributes:
        ids: Catalogue ids of the check.
        citations: Reference numbers in ml_testing.md, as "[n]".
        bound: Name of the threshold variable the defect count is held to.
        allowed: Defects tolerated. Derivation: deterministic checks are
            exact (ml_testing.md section 0): every planted case is
            detected and no clean case is flagged, so none is allowed.
    """

    __slots__ = ()

    ids: ClassVar[tuple[str, ...]]
    citations: ClassVar[tuple[str, ...]]
    bound: ClassVar[str]
    allowed: ClassVar[float] = 0.0

    def conclude(
        self,
        defects: Sequence[str],
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict:
        """States an exact defect count as a reporting verdict.

        Args:
            defects: One label per defect (codes, section or field names;
                never row values or category levels).
            detail: Further numbers for the verdict.

        Returns:
            Fail when the count exceeds `allowed`, pass otherwise, with the
            count as statistic and both bounds.
        """
        count = float(len(defects))
        bar = verdict.Ceiling(name=self.bound, value=self.allowed)
        status = (
            verdict.Status.FAIL
            if bar.breached(count, count)
            else verdict.Status.PASS
        )
        logger.info("reporting check %s: %s (%d)", self.ids, status, count)
        return verdict.Verdict(
            status=status,
            ids=self.ids,
            axis=verdict.Axis.REPORTING,
            cost=verdict.Cost.CHEAP,
            statistic=count,
            low=count,
            high=count,
            threshold=bar,
            citations=self.citations,
            detail={**(detail or {}), "defects": list(defects)},
        )

    def unassessable(self, reason: str) -> verdict.Verdict:
        """States that the check had nothing to read.

        Args:
            reason: The named reason.

        Returns:
            An unassessable reporting verdict.
        """
        logger.debug("reporting check %s unassessable: %s", self.ids, reason)
        return verdict.Verdict(
            status=verdict.Status.UNASSESSABLE,
            ids=self.ids,
            axis=verdict.Axis.REPORTING,
            cost=verdict.Cost.CHEAP,
            citations=self.citations,
            reason=reason,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Requirement:
    """The cells a task requires, by catalogue id, with their axes.

    Attributes:
        task: The task the list is for.
        needs: Required catalogue ids and the axis of each.
    """

    task: tasks.Task
    needs: Mapping[str, verdict.Axis]

    @classmethod
    def default(
        cls,
        task: tasks.Task,
        registry: Mapping[str, Sequence[type[probe.Probe]]] | None = None,
    ) -> Self:
        """The default required cells: every cheap probe covering the task.

        The default holistic suite of ml_testing.md section 3.1 is the set
        of cheap tests (no attack loop, at most one extra fit); mid and
        opt-in tests may come back truncated or skipped by design and are
        not required.

        Args:
            task: The task.
            registry: Registered probes by id (`probe.Probe.registry` when
                None).

        Returns:
            The requirement.
        """
        found = probe.Probe.registry if registry is None else registry
        needs = {
            code: member.axis
            for code, members in found.items()
            for member in members
            if member.cost is verdict.Cost.CHEAP and task in member.tasks
        }
        return cls(task=task, needs=needs)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cell:
    """One cell of the matrix: a test's id on its axis, with its status.

    Attributes:
        code: The catalogue id.
        axis: The axis.
        name: The probe's diagnostics file stem.
        status: The recorded status, or the one derived for a missing
            verdict (`skipped`, `unassessable`, or `optout` when declared).
        reason: Why the cell is not a plain pass or fail.
        required: Whether the task requires the cell.
        optout: The declared opt-out reason ("" when none).
        found: The verdict the cell reads, None when none was recorded.
    """

    code: str
    axis: verdict.Axis
    name: str
    status: verdict.Status
    reason: str = ""
    required: bool = False
    optout: str = ""
    found: verdict.Verdict | None = None

    @property
    def order(self) -> tuple[int, int, str, str]:
        """Sorting key: status rank (failures first), axis, id, name.

        Returns:
            The key.
        """
        return (self.status.rank, AXES.index(self.axis), self.code, self.name)

    @property
    def refused(self) -> bool:
        """Whether the cell refuses a promotion claim (N1).

        Returns:
            True for a required cell that is neither met nor opted out.
        """
        return self.required and not self.optout and self.status not in MET

    @property
    def claimed(self) -> bool:
        """Whether a claim about the cell's axis rests on it.

        Returns:
            True for a required cell, and for one whose verdict carries a
            measured statistic (`verdict.Status.available`).
        """
        return self.required or (
            self.found is not None and self.found.status.available
        )

    @classmethod
    def place(
        cls,
        *,
        code: str,
        axis: verdict.Axis,
        name: str,
        found: verdict.Verdict | None,
        covered: bool,
        task: tasks.Task,
    ) -> Self:
        """Builds one cell from a recorded verdict, or from its absence.

        Args:
            code: The catalogue id.
            axis: The axis.
            name: The probe name ("" when no probe is registered).
            found: The recorded verdict, or None.
            covered: Whether the probe's method covers the task.
            task: The task.

        Returns:
            The cell, before requirement and opt-outs are applied.
        """
        if found is not None:
            return cls(
                code=code,
                axis=axis,
                name=name,
                status=found.status,
                reason=found.reason,
                found=found,
            )
        if not covered:
            return cls(
                code=code,
                axis=axis,
                name=name,
                status=verdict.Status.UNASSESSABLE,
                reason=f"no method is defined for the {task.value} task",
            )
        return cls(
            code=code,
            axis=axis,
            name=name,
            status=verdict.Status.SKIPPED,
            reason=MISSING,
        )

    def settle(
        self,
        needs: Mapping[str, verdict.Axis],
        optout: str,
        *,
        covered: bool,
    ) -> "Cell":
        """Marks a cell required and records a declared opt-out.

        A measured outcome is kept under an opt-out (a failure stays
        visible); a cell with no verdict reads `optout`. An id several
        probes share (A2, L1, L2) is required of the probes whose method
        covers the task only: a probe for another task reads
        `unassessable` and does not refuse the claim.

        Args:
            needs: The required ids.
            optout: The declared reason ("" when none).
            covered: Whether the cell's probe covers the task.

        Returns:
            The settled cell.
        """
        status, reason = self.status, self.reason
        if optout and self.found is None:
            status, reason = verdict.Status.OPTOUT, f"declared: {optout}"
        return dataclasses.replace(
            self,
            status=status,
            reason=reason,
            required=covered and self.code in needs,
            optout=optout,
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the cell.

        Returns:
            Every field, the verdict as its own mapping or None.
        """
        return {
            "code": self.code,
            "axis": self.axis.value,
            "name": self.name,
            "status": self.status.value,
            "reason": self.reason,
            "required": self.required,
            "optout": self.optout,
            "found": None if self.found is None else self.found.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a cell written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The cell.

        Raises:
            InputError: When a closed-set value is unknown or a key is
                missing.
        """
        missing = [k for k in ("code", "axis", "status") if k not in layout]
        if missing:
            logger.debug("refused: cell layout without %s", missing)
            raise errors.InputError(f"not a matrix cell: no {missing}")
        stored = layout.get("found")
        return cls(
            code=str(layout["code"]),
            axis=verdict.Verdict.pick(verdict.Axis, layout["axis"]),
            name=str(layout.get("name", "")),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            reason=str(layout.get("reason", "")),
            required=bool(layout.get("required", False)),
            optout=str(layout.get("optout", "")),
            found=None if stored is None else verdict.Verdict.decode(stored),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Matrix(Tally):
    """Every test of the holistic suite by axis and id, failures first.

    Attributes:
        task: The task the matrix was built for.
        cells: The cells, in reporting order.
    """

    ids = ("N1",)
    citations = ("[36]",)
    bound = "refused"

    task: tasks.Task
    cells: tuple[Cell, ...]

    @classmethod
    def build(
        cls,
        verdicts: Mapping[str, verdict.Verdict],
        *,
        task: tasks.Task,
        requirement: Requirement | None = None,
        optouts: Mapping[str, str] | None = None,
        registry: Mapping[str, Sequence[type[probe.Probe]]] | None = None,
    ) -> Self:
        """Lays every registered probe and recorded verdict into cells.

        Args:
            verdicts: Recorded verdicts by probe name (diagnostics stem).
            task: The task.
            requirement: The required cells (`Requirement.default` when
                None).
            optouts: Declared opt-outs: catalogue id to the reason.
            registry: Registered probes by id (`probe.Probe.registry` when
                None).

        Returns:
            The matrix, cells in reporting order.
        """
        found = probe.Probe.registry if registry is None else registry
        need = requirement or Requirement.default(task, found)
        declared = dict(optouts or {})
        placed: list[tuple[Cell, bool]] = []
        named: set[str] = set()
        for code, members in found.items():
            for member in members:
                named.add(member.name)
                covered = task in member.tasks
                cell = Cell.place(
                    code=code,
                    axis=member.axis,
                    name=member.name,
                    found=verdicts.get(member.name),
                    covered=covered,
                    task=task,
                )
                placed.append((cell, covered))
        placed.extend(
            (cell, True) for cell in cls.unregistered(verdicts, named, task)
        )
        present = {pair[0].code for pair in placed}
        placed.extend(
            (
                Cell.place(
                    code=code,
                    axis=axis,
                    name="",
                    found=None,
                    covered=True,
                    task=task,
                ),
                True,
            )
            for code, axis in need.needs.items()
            if code not in present
        )
        cells = [
            cell.settle(
                need.needs, declared.get(cell.code, ""), covered=covered
            )
            for cell, covered in placed
        ]
        built = cls(
            task=task, cells=tuple(sorted(cells, key=lambda c: c.order))
        )
        logger.info(
            "coverage matrix for %s: %d cells, %s",
            task.value,
            len(built.cells),
            built.counts(),
        )
        return built

    @classmethod
    def unregistered(
        cls,
        verdicts: Mapping[str, verdict.Verdict],
        named: set[str],
        task: tasks.Task,
    ) -> list[Cell]:
        """Cells for recorded verdicts whose probe is not registered.

        Args:
            verdicts: Recorded verdicts by probe name.
            named: The names of the registered probes already laid out.
            task: The task.

        Returns:
            One cell per catalogue id of each verdict not in `named`.
        """
        return [
            Cell.place(
                code=code,
                axis=recorded.axis,
                name=name,
                found=recorded,
                covered=True,
                task=task,
            )
            for name, recorded in verdicts.items()
            if name not in named
            for code in recorded.ids
        ]

    def record(
        self, name: str, found: verdict.Verdict, *, required: bool = False
    ) -> Self:
        """The matrix with one more verdict laid in, one cell per id.

        For a verdict no registered probe records: the card
        reconciliation (N2), or a default catalogue id no probe is
        registered for. Cells of the same non-empty name are replaced.

        Args:
            name: The verdict's name ("" for an id without a probe).
            found: The verdict.
            required: Whether the task requires its cells.

        Returns:
            The new matrix, cells in reporting order.
        """
        kept = [cell for cell in self.cells if not name or cell.name != name]
        added = [
            Cell(
                code=code,
                axis=found.axis,
                name=name,
                status=found.status,
                reason=found.reason,
                required=required,
                found=found,
            )
            for code in found.ids
        ]
        cells = sorted([*kept, *added], key=lambda cell: cell.order)
        return dataclasses.replace(self, cells=tuple(cells))

    def counts(self) -> dict[str, int]:
        """The number of cells per status, in reporting order.

        Returns:
            Status value to count, statuses with no cell omitted.
        """
        found = {status.value: 0 for status in verdict.ORDER}
        for cell in self.cells:
            found[cell.status.value] += 1
        return {key: value for key, value in found.items() if value}

    def find(self, code: str) -> tuple[Cell, ...]:
        """The cells of one catalogue id.

        Args:
            code: The catalogue id.

        Returns:
            Its cells, in reporting order.
        """
        return tuple(cell for cell in self.cells if cell.code == code)

    def axis(self, axis: verdict.Axis) -> tuple[Cell, ...]:
        """The cells of one axis.

        Args:
            axis: The axis.

        Returns:
            Its cells, in reporting order.
        """
        return tuple(cell for cell in self.cells if cell.axis is axis)

    def refused(self) -> tuple[Cell, ...]:
        """The required cells that refuse a promotion claim (N1).

        Returns:
            Every required cell neither met nor opted out.
        """
        return tuple(cell for cell in self.cells if cell.refused)

    def supports(self, axis: verdict.Axis) -> bool:
        """Whether the matrix supports a claim about one axis.

        A claim reads the cells it rests on (`Cell.claimed`): the required
        ones and the measured ones. An opt-in probe not declared, a package
        test run in CI and a probe whose method does not cover the task
        read neither. Each read cell must have measured a pass: an opt-out
        exempts a cell from blocking release, not from the claim, so a
        waived failure or a required cell declared out never supports it,
        and an unassessable fairness cell blocks a fairness claim even
        where it does not block release (ml_testing.md section 3.2).

        Args:
            axis: The axis of the claim.

        Returns:
            True when the axis has a cell the claim rests on and each such
            cell passed.
        """
        cells = [cell for cell in self.axis(axis) if cell.claimed]
        return bool(cells) and all(
            cell.status is verdict.Status.PASS for cell in cells
        )

    def outcome(self) -> verdict.Verdict:
        """The N1 verdict: the promotion claim refused or not.

        Returns:
            Fail listing the refused required cells, pass when none is
            refused, unassessable for a matrix with no cell.
        """
        if not self.cells:
            return self.unassessable("no test is registered or recorded")
        return self.conclude(
            [f"{cell.code}:{cell.status.value}" for cell in self.refused()],
            {"task": self.task.value, "counts": self.counts()},
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the matrix.

        Returns:
            The task, the status counts and every cell.
        """
        return {
            "task": self.task.value,
            "counts": self.counts(),
            "cells": [cell.encode() for cell in self.cells],
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a matrix written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The matrix.

        Raises:
            InputError: When the task or a cell is not readable.
        """
        if "task" not in layout:
            logger.debug("refused: matrix layout without a task")
            raise errors.InputError("not a coverage matrix: no task")
        cells = [Cell.decode(cell) for cell in layout.get("cells", ())]
        return cls(
            task=verdict.Verdict.pick(tasks.Task, layout["task"]),
            cells=tuple(sorted(cells, key=lambda c: c.order)),
        )
