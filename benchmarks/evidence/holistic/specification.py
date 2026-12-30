"""What the coverage matrix and the multiplicity record must hold (Part A).

docs/preregistration/c20.md, Statistic. `Specification` derives, from a
project alone, the cells the matrix must hold: one per registered (id,
class) pair, one per id of a verdict no probe is registered under, and
one per required id with neither; each with the status the registration
fixes (the recorded status; else `optout` when declared; else
`unassessable` outside the probe's tasks; else `skipped`), its required
flag and its opt-out. It then compares a built matrix against that and
names every difference.

`Reference` compares the product's review with adjustments written apart
from it, one `Adjustment` per correction: Holm by its definition (a nested
maximum, not a running one), Benjamini-Hochberg by
`scipy.stats.false_discovery_control`, and no correction as the identity.
"""

import abc
import dataclasses
import json
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats

from benchmarks.evidence.holistic import catalogue
from benchmarks.evidence.holistic import population
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Statuses a required cell refuses promotion with, unless opted out.
MET = frozenset({verdict.Status.PASS, verdict.Status.OPTOUT})
# Statuses of a required cell that block the coverage gate (section 3.2).
BLOCKING = frozenset({verdict.Status.FAIL, verdict.Status.SKIPPED})
# Largest difference allowed between an adjusted p-value and the reference.
TOLERANCE = 1e-12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Expected:
    """One cell the matrix must hold.

    Attributes:
        code: The catalogue id.
        name: The probe name ("" for a required id with no probe).
        status: The status it must read.
        required: Whether it is required.
        optout: The declared opt-out reason ("" when none).
        reason: The recorded reason it must keep, None when the cell has
            no recorded verdict (any non-empty reason is then accepted for
            a status that needs one).
    """

    code: str
    name: str
    status: verdict.Status
    required: bool
    optout: str
    reason: str | None

    @property
    def refused(self) -> bool:
        """Whether the cell refuses the promotion claim.

        Returns:
            True when required, not opted out and not met.
        """
        return self.required and not self.optout and self.status not in MET

    @property
    def blocking(self) -> bool:
        """Whether the cell blocks the coverage gate.

        Returns:
            True when required, not opted out and failed or skipped.
        """
        return self.required and not self.optout and self.status in BLOCKING


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Specification:
    """The registered rules of the coverage matrix.

    Attributes:
        catalogue: The registry snapshot.
    """

    catalogue: catalogue.Catalogue

    def expect(self, project: population.Project) -> list[Expected]:
        """The cells a project's matrix must hold.

        Args:
            project: The project.

        Returns:
            One expected cell per (id, name), unordered.
        """
        needs = project.requirement.needs
        found: list[Expected] = []
        named: set[str] = set()
        for code, members in self.catalogue.registry.items():
            for member in members:
                named.add(member.name)
                found.append(
                    self.cell(
                        project,
                        code,
                        member.name,
                        covered=project.task in member.tasks,
                    )
                )
        for name, recorded in project.verdicts.items():
            if name not in named:
                found.extend(
                    self.cell(project, code, name, covered=True)
                    for code in recorded.ids
                )
        present = {cell.code for cell in found}
        found.extend(
            self.cell(project, code, "", covered=True)
            for code in needs
            if code not in present
        )
        return found

    def cell(
        self,
        project: population.Project,
        code: str,
        name: str,
        *,
        covered: bool,
    ) -> Expected:
        """One expected cell.

        Args:
            project: The project.
            code: The catalogue id.
            name: The probe name.
            covered: Whether the probe's method covers the task.

        Returns:
            The cell.
        """
        recorded = project.verdicts.get(name) if name else None
        optout = project.optouts.get(code, "")
        reason: str | None = None
        if recorded is not None:
            status, reason = recorded.status, recorded.reason
        elif optout:
            status = verdict.Status.OPTOUT
        elif not covered:
            status = verdict.Status.UNASSESSABLE
        else:
            status = verdict.Status.SKIPPED
        return Expected(
            code=code,
            name=name,
            status=status,
            required=code in project.requirement.needs,
            optout=optout,
            reason=reason,
        )

    def compare(
        self, project: population.Project, table: matrix.Matrix
    ) -> list[str]:
        """Every difference between a built matrix and the specification.

        Args:
            project: The project.
            table: The matrix built from it.

        Returns:
            Defect labels (ids, names and causes only); empty when the
            matrix holds exactly what the registration fixes.
        """
        expected = {(c.code, c.name): c for c in self.expect(project)}
        cells = {(c.code, c.name): c for c in table.cells}
        defects = [f"absent:{k[0]}/{k[1]}" for k in expected if k not in cells]
        defects += [f"extra:{k[0]}/{k[1]}" for k in cells if k not in expected]
        if len(cells) != len(table.cells):
            defects.append("duplicate")
        for key, want in expected.items():
            cell = cells.get(key)
            if cell is not None:
                defects.extend(self.differ(want, cell))
        axes = list(verdict.Axis)
        keys = [
            (cell.status.rank, axes.index(cell.axis), cell.code, cell.name)
            for cell in table.cells
        ]
        if keys != sorted(keys):
            defects.append("order")
        defects.extend(self.refusal(list(expected.values()), table))
        trip = matrix.Matrix.decode(json.loads(json.dumps(table.encode())))
        if trip.encode() != table.encode():
            defects.append("roundtrip")
        if sum(table.counts().values()) != len(table.cells):
            defects.append("counts")
        return defects

    def differ(self, want: Expected, cell: matrix.Cell) -> list[str]:
        """The differences of one cell.

        Args:
            want: The expected cell.
            cell: The built cell.

        Returns:
            Defect labels.
        """
        label = f"{want.code}/{want.name}"
        found = []
        if cell.status is not want.status:
            found.append(f"status:{label}")
        if cell.required != want.required:
            found.append(f"required:{label}")
        if cell.optout != want.optout:
            found.append(f"optout:{label}")
        if want.reason is not None and cell.reason != want.reason:
            found.append(f"kept:{label}")
        decided = (verdict.Status.PASS, verdict.Status.FAIL)
        if cell.status not in decided and not cell.reason.strip():
            found.append(f"reason:{label}")
        return found

    def refusal(
        self, expected: list[Expected], table: matrix.Matrix
    ) -> list[str]:
        """Differences in the N1 outcome and the coverage gate.

        Args:
            expected: The expected cells.
            table: The built matrix.

        Returns:
            Defect labels.
        """
        found = []
        refused = sorted(
            f"{cell.code}:{cell.status.value}"
            for cell in expected
            if cell.refused
        )
        outcome = table.outcome()
        stated = sorted(str(d) for d in outcome.detail.get("defects", []))
        want = verdict.Status.FAIL if refused else verdict.Status.PASS
        if outcome.status is not want or stated != refused:
            found.append("outcome")
        blocked = any(cell.blocking for cell in expected)
        ruling = gates.Coverage().examine(table)
        gated = ruling.status is verdict.Status.FAIL
        if gated != blocked:
            found.append("gate")
        return found


class Adjustment(abc.ABC):
    """One reference adjustment; a subclass declaring `correction` registers.

    Attributes:
        correction: The correction it computes.
        registry: Every adjustment, by correction.
    """

    correction: ClassVar[verdict.Correction]
    registry: ClassVar[dict[verdict.Correction, type["Adjustment"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `correction`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "correction" in vars(cls):
            Adjustment.registry[cls.correction] = cls

    @abc.abstractmethod
    def adjust(self, pvalues: list[float]) -> list[float]:
        """Adjusts a family's p-values.

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            The adjusted p-values in the input order.
        """


class Unadjusted(Adjustment):
    """No correction: the identity."""

    correction = verdict.Correction.NONE

    def adjust(self, pvalues: list[float]) -> list[float]:
        """The p-values unchanged.

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            A copy.
        """
        return list(pvalues)


class Stepdown(Adjustment):
    """Holm by its definition (a nested maximum, not a running one)."""

    correction = verdict.Correction.HOLM

    def adjust(self, pvalues: list[float]) -> list[float]:
        """Holm-adjusted p-values.

        The adjusted value of the k-th smallest is the largest, over
        j <= k, of min(1, (m - j + 1) p_(j)).

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            The adjusted p-values in the input order.
        """
        count = len(pvalues)
        order = sorted(range(count), key=lambda i: (pvalues[i], i))
        adjusted = [0.0] * count
        for rank, position in enumerate(order):
            adjusted[position] = max(
                min(1.0, (count - j) * pvalues[order[j]])
                for j in range(rank + 1)
            )
        return adjusted


class Discovery(Adjustment):
    """Benjamini-Hochberg, by `scipy.stats.false_discovery_control`."""

    correction = verdict.Correction.BH

    def adjust(self, pvalues: list[float]) -> list[float]:
        """BH-adjusted p-values.

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            The adjusted p-values in the input order.
        """
        if not pvalues:
            return []
        found = stats.false_discovery_control(numpy.array(pvalues), method="bh")
        return [float(value) for value in found]


class Reference:
    """Compares the product's multiplicity review with the reference."""

    def compare(
        self, verdicts: dict[str, verdict.Verdict], alpha: float
    ) -> list[str]:
        """Every difference between the product's review and the reference.

        Args:
            verdicts: Recorded verdicts by probe name.
            alpha: The per-test size.

        Returns:
            Defect labels; a review that raises is one defect.
        """
        try:
            review = multiplicity.Multiplicity(alpha=alpha).review(verdicts)
        except Exception as caught:  # noqa: BLE001 -- handled: a review that raises records no correction, counted as a defect (c20.md, Exclusions)
            logger.info("multiplicity review raised %s", type(caught).__name__)
            return [f"raised:{type(caught).__name__}"]
        measured = [f for f in verdicts.values() if f.status.available]
        found = []
        if review.tests != len(measured) or review.expected != alpha * len(
            measured
        ):
            found.append("total")
        grouped: dict[str, list[tuple[str, verdict.Verdict]]] = {}
        for name, item in verdicts.items():
            if item.family:
                grouped.setdefault(item.family, []).append((name, item))
        families = {family.name: family for family in review.families}
        if sorted(families) != sorted(grouped):
            found.append("families")
        for name, members in grouped.items():
            family = families.get(name)
            if family is not None:
                found.extend(self.family(family, members, alpha))
        return found

    def family(
        self,
        family: multiplicity.Family,
        members: list[tuple[str, verdict.Verdict]],
        alpha: float,
    ) -> list[str]:
        """The differences of one corrected family.

        Args:
            family: The product's family.
            members: Its recorded verdicts with their names.
            alpha: The per-test size.

        Returns:
            Defect labels.
        """
        label = family.name
        found = []
        declared = {pair[1].correction for pair in members}
        if declared != {family.correction}:
            found.append(f"correction:{label}")
        if not family.guarantee.strip() or family.alpha != alpha:
            found.append(f"guarantee:{label}")
        measured = [(n, i) for n, i in members if i.status.available]
        excluded = sorted(n for n, i in members if not i.status.available)
        stated = [self.pvalue(pair[1]) for pair in measured]
        missing = sorted(
            pair[0]
            for pair, p in zip(measured, stated, strict=True)
            if p is None
        )
        if family.expected != alpha * len(measured):
            found.append(f"expected:{label}")
        if sorted(family.missing) != missing:
            found.append(f"missing:{label}")
        if sorted(family.excluded) != excluded:
            found.append(f"excluded:{label}")
        values = [1.0 if p is None else p for p in stated]
        adjusted = Adjustment.registry[family.correction]().adjust(values)
        entries = {entry.name: entry for entry in family.entries}
        for pair, p, value in zip(measured, stated, adjusted, strict=True):
            name = pair[0]
            entry = entries.get(name)
            if entry is None:
                found.append(f"entry:{label}/{name}")
            elif p is not None and (
                entry.adjusted is None
                or abs(entry.adjusted - value) > TOLERANCE
                or entry.survives != (value <= alpha)
            ):
                found.append(f"adjusted:{label}/{name}")
        return found

    def pvalue(self, found: verdict.Verdict) -> float | None:
        """The p-value a verdict states, when it is a probability.

        Args:
            found: The verdict.

        Returns:
            The p-value, or None.
        """
        value = found.detail.get("pvalue")
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        number = float(value)
        return number if math.isfinite(number) and 0 <= number <= 1 else None
