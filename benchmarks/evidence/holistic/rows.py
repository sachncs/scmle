"""The seven deciding rows of C20, one class each.

docs/preregistration/c20.md, Statistic. A `Row` names the defects one
project shows under one rule; the study counts the projects with any. A
subclass declaring `name` registers in `Row.registry`, in declaration
order. Part A rows read a `Case` (a planted project, its twin, their
matrices and cards); the Part B row reads both arms of a `carry.Carried`
project. Labels name ids, probes, fields and causes, never row values.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar

from benchmarks.evidence.holistic import card
from benchmarks.evidence.holistic import carry
from benchmarks.evidence.holistic import population
from benchmarks.evidence.holistic import specification
from scmle.contracts import tasks
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """One Part A project with everything its rows read.

    Attributes:
        project: The planted project.
        twin: Its clean twin.
        table: The planted project's matrix.
        clean: The twin's matrix.
        faithful: The faithful cards of the project and of the twin.
        planted: The six planted cards of the project.
    """

    project: population.Project
    twin: population.Project
    table: matrix.Matrix
    clean: matrix.Matrix
    faithful: tuple[card.Card, card.Card]
    planted: tuple[card.Card, ...]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """Both arms of one Part B project.

    Attributes:
        planted: The positive arm.
        clean: The clean twin.
    """

    planted: carry.Carried
    clean: carry.Carried


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Context:
    """What every row is checked with.

    Attributes:
        specification: The registered matrix rules.
        alpha: The per-test size of the multiplicity record.
    """

    specification: specification.Specification
    alpha: float


class Row(abc.ABC):
    """One deciding row; a subclass declaring `name` registers.

    Attributes:
        name: The row's registered name.
        part: `verdicts` (Part A) or `runs` (Part B).
        arm: The arm the row reads, as registered.
        registry: Every row, by name, in declaration order.
    """

    name: ClassVar[str]
    part: ClassVar[str] = "verdicts"
    arm: ClassVar[str]
    registry: ClassVar[dict[str, type["Row"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Row.registry[cls.name] = cls

    def __init__(self, context: Context) -> None:
        """Keeps the context.

        Args:
            context: The specification and alpha.
        """
        self.context = context

    @abc.abstractmethod
    def defects(self, case: Any) -> list[str]:
        """The defects one project shows under this row.

        Args:
            case: A `Case` (Part A) or a `Pair` (Part B).

        Returns:
            Defect labels; empty when the project passes the row.
        """


class Surface(Row):
    """Every planted failure is a failed cell that refuses promotion."""

    name = "surface"
    arm = "planted"

    def defects(self, case: Case) -> list[str]:
        """Checks each planted failure's cells, outcome and gate.

        Args:
            case: The project.

        Returns:
            Defect labels.
        """
        project, table = case.project, case.table
        probes = self.context.specification.catalogue.probes
        cells = {(cell.code, cell.name): cell for cell in table.cells}
        ranks = [cell.status.rank for cell in table.cells]
        failures = ranks.count(verdict.Status.FAIL.rank)
        block = table.cells[:failures]
        outcome = table.outcome()
        stated = {str(d) for d in outcome.detail.get("defects", [])}
        reason = gates.Coverage().examine(table).reason
        found = []
        for name in project.planted:
            for code in probes[name].ids:
                label = f"{code}/{name}"
                cell = cells.get((code, name))
                if cell is None or cell.status is not verdict.Status.FAIL:
                    found.append(f"unsurfaced:{label}")
                    continue
                if cell not in block:
                    found.append(f"order:{label}")
                if code in project.requirement.needs and not cell.optout:
                    if f"{code}:fail" not in stated:
                        found.append(f"unrefused:{label}")
                    if f"{code}:fail" not in reason:
                        found.append(f"ungated:{label}")
        return found


class Silent(Row):
    """The planted project's matrix is exactly the specification's."""

    name = "silent"
    arm = "planted"

    def defects(self, case: Case) -> list[str]:
        """Compares the matrix with the specification.

        Args:
            case: The project.

        Returns:
            Defect labels.
        """
        return self.context.specification.compare(case.project, case.table)


class Correction(Row):
    """Every family's correction is recorded and agrees with the reference."""

    name = "correction"
    arm = "both"

    def defects(self, case: Case) -> list[str]:
        """Compares both arms' reviews with the reference.

        Args:
            case: The project.

        Returns:
            Defect labels, the twin's prefixed `twin:`.
        """
        reference = specification.Reference()
        alpha = self.context.alpha
        found = reference.compare(dict(case.project.verdicts), alpha)
        found += [
            f"twin:{label}"
            for label in reference.compare(dict(case.twin.verdicts), alpha)
        ]
        return found


class Cards(Row):
    """The base of the rows that reconcile a card; declares no name."""

    def check(
        self, written: card.Card, task: tasks.Task
    ) -> tuple[reconcile.Reconciliation, verdict.Status]:
        """Reconciles a card and rules the card gate on it.

        Args:
            written: The card.
            task: The project's task.

        Returns:
            The reconciliation and the card gate's status.
        """
        found = reconcile.Reconciler().reconcile(
            written.statements, written.present, written.verdicts
        )
        table = matrix.Matrix.build(
            {"reconciliation": found.outcome},
            task=task,
            requirement=matrix.Requirement(task=task, needs={}),
            registry={},
        )
        return found, gates.Card().examine(table).status

    def labels(self, found: reconcile.Reconciliation) -> list[str]:
        """The N2 defect labels the reconciliation reported.

        Args:
            found: The reconciliation.

        Returns:
            The labels, sorted.
        """
        return sorted(str(d) for d in found.outcome.detail.get("defects", []))


class Catch(Cards):
    """Each planted card is refused with exactly its defect."""

    name = "catch"
    arm = "planted"

    def defects(self, case: Case) -> list[str]:
        """Reconciles the six planted cards.

        Args:
            case: The project.

        Returns:
            Defect labels: `<kind>:missed`, `<kind>:labels` or
            `<kind>:gate`.
        """
        found = []
        for written in case.planted:
            result, gate = self.check(written, case.project.task)
            if result.outcome.status is not verdict.Status.FAIL:
                found.append(f"{written.kind}:missed")
            if self.labels(result) != sorted(written.expected):
                found.append(f"{written.kind}:labels")
            if gate is not verdict.Status.FAIL:
                found.append(f"{written.kind}:gate")
        return found


class Clean(Row):
    """The twin has no failed cell, is not refused and matches the rules."""

    name = "clean"
    arm = "twin"

    def defects(self, case: Case) -> list[str]:
        """Checks the twin's matrix.

        Args:
            case: The project.

        Returns:
            Defect labels.
        """
        table = case.clean
        found = [
            f"failed:{cell.code}/{cell.name}"
            for cell in table.cells
            if cell.status is verdict.Status.FAIL
        ]
        if table.outcome().status is not verdict.Status.PASS:
            found.append("refused")
        if gates.Coverage().examine(table).status is not verdict.Status.PASS:
            found.append("blocked")
        found += self.context.specification.compare(case.twin, table)
        return found


class Faithful(Cards):
    """Both faithful cards reconcile, before and after a JSON round trip."""

    name = "faithful"
    arm = "both"

    def defects(self, case: Case) -> list[str]:
        """Reconciles the project's and the twin's faithful cards.

        Args:
            case: The project.

        Returns:
            Defect labels, prefixed by the card (`project`, `twin`) and
            `trip` after the round trip.
        """
        found = []
        written = {
            "project": case.faithful[0],
            "twin": case.faithful[1],
            "project-trip": case.faithful[0].trip(),
            "twin-trip": case.faithful[1].trip(),
        }
        for label, item in written.items():
            result, gate = self.check(item, case.project.task)
            found += [f"{label}:{d}" for d in self.labels(result)]
            if result.outcome.status is not verdict.Status.PASS:
                found.append(f"{label}:refused")
            if gate is not verdict.Status.PASS:
                found.append(f"{label}:gate")
        return found


class Carry(Row):
    """The matrix carries every real probe's verdict (Part B)."""

    name = "carry"
    part = "runs"
    arm = "both"

    def defects(self, case: Pair) -> list[str]:
        """Checks both arms' matrices against their verdicts.

        Args:
            case: Both arms of the project.

        Returns:
            Defect labels, the twin's prefixed `twin:`.
        """
        return [
            *case.planted.defects(),
            *(f"twin:{label}" for label in case.clean.defects()),
        ]
