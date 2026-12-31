"""The measured part of a model card: its sections, coverage and rulings.

`Findings.fill` lays every verdict of an `assessment.Assessment` into the
card section of its axis (`HOMES`, `MOVED`), states each finite number the
verdict holds as a `reconcile.Statement`, and reconciles those statements
with the assessment (N2), so the card cannot state a number its verdict
does not hold. It keeps the coverage matrix after the reconciliation
(failures first), the release gates' rulings that read it, and the
declared gate and probe opt-outs with their reasons.

The fairness section states each fairness verdict's gap, its interval,
the value of the bar the probe was held to (the configured one, as the
verdict records it) and the numbers of its detail, per-group gaps
included; those gaps are computed by AIF360 (decision of 2026-12-31), and
a gap AIF360 does not cover names its gap in the probe.
The explanations section states the sanity checks (H1 additivity, H7
model randomization) with their status like every other verdict.
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

COVERAGE = "coverage"
"""The required section (`reconcile.SECTIONS`) the coverage matrix fills."""
MEASURED = tuple(name for name in reconcile.SECTIONS if name != COVERAGE)
"""The sections that state verdicts, in card order."""
# The card section of each axis. Derivation: the axis sections of
# plan/research/ml_testing.md section 2 against the card sections of
# plan/responsible_ml_plan.md section 3 and the `resources` and
# `provenance` rows of ml_testing.md section 3.1. Reproducibility (M1
# determinism, M2 seed spread) says whether the run can be repeated and
# joins provenance; reporting (N3, N4) describes the data and joins data;
# evasion, poisoning and extraction make up robustness.
HOMES: Mapping[verdict.Axis, str] = {
    verdict.Axis.CORRECTNESS: "performance",
    verdict.Axis.REPRODUCIBILITY: "provenance",
    verdict.Axis.BEHAVIOUR: "behaviour",
    verdict.Axis.CALIBRATION: "calibration",
    verdict.Axis.EVASION: "robustness",
    verdict.Axis.POISONING: "robustness",
    verdict.Axis.EXTRACTION: "robustness",
    verdict.Axis.SHIFT: "shift",
    verdict.Axis.SLICES: "slices",
    verdict.Axis.FAIRNESS: "fairness",
    verdict.Axis.PRIVACY: "privacy",
    verdict.Axis.EXPLAINABILITY: "explanations",
    verdict.Axis.DATA: "data",
    verdict.Axis.REPORTING: "data",
}
# Catalogue ids placed apart from their axis. Derivation: J8-J11 are the
# conformal coverage and selective-prediction tests of ml_testing.md
# section 2 (the uncertainty a prediction carries, not calibration), and
# I6 is the corruption-severity sweep the corruption gate reads
# (robustness, not shift). M3 (latency, footprint) and M4 (energy) are
# serving cost, the `resources` section of section 3.1, not provenance.
MOVED: Mapping[str, str] = {
    "J8": "uncertainty",
    "J9": "uncertainty",
    "J10": "uncertainty",
    "J11": "uncertainty",
    "I6": "robustness",
    "M3": "resources",
    "M4": "resources",
}
UNKNOWN = (
    "No holistic assessment was recorded, so the release status is "
    "unknown; treat the model as not approved for release."
)
"""The limitation of a card with no assessment behind it."""
BLOCKED = (
    "The default release gates block this release ({names}); it is not "
    "approved until each blocking gate passes or is opted out with a "
    "stated reason."
)
"""The limitation of a blocked release, naming the blocking gates."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Entry:
    """One verdict as a card section states it.

    Attributes:
        name: The probe name (the diagnostics file stem).
        ids: Its catalogue ids.
        axis: Its axis.
        status: Its status.
        reason: Why it is not a plain pass or fail.
        bar: The name of the threshold it was held to ("" when none).
        citations: Its literature references.
        statements: Every finite number the verdict holds, each linked to
            the verdict by its digest.
    """

    name: str
    ids: tuple[str, ...]
    axis: verdict.Axis
    status: verdict.Status
    reason: str = ""
    bar: str = ""
    citations: tuple[str, ...] = ()
    statements: tuple[reconcile.Statement, ...] = ()

    @classmethod
    def state(cls, section: str, name: str, found: verdict.Verdict) -> Self:
        """States one verdict: its status and every finite number it holds.

        The numbers are those of `reconcile.Source.fields`: the statistic,
        the interval ends, the value of the bar the probe used, and each
        number of `detail`, nested ones (a per-group gap) by their path. A
        non-finite number is not stated, since it never equals itself.

        Args:
            section: The card section stating it.
            name: The probe name.
            found: The verdict.

        Returns:
            The entry.
        """
        source = reconcile.Source(name=name, found=found)
        statements = tuple(
            reconcile.Statement.cite(
                section=section,
                key=f"{name}.{field}",
                source=source,
                field=field,
            )
            for field in source.fields()
            if cls.finite(source.read(field))
        )
        return cls(
            name=name,
            ids=tuple(found.ids),
            axis=found.axis,
            status=found.status,
            reason=found.reason,
            bar="" if found.threshold is None else found.threshold.name,
            citations=tuple(found.citations),
            statements=statements,
        )

    @staticmethod
    def finite(value: float | None) -> bool:
        """Whether a read number can be stated.

        Args:
            value: The number `reconcile.Source.read` gave, or None.

        Returns:
            True for a finite number.
        """
        return value is not None and math.isfinite(value)

    def encode(self) -> records.Layout:
        """The JSON mapping of the entry.

        Returns:
            Every field, the statements as their own mappings.
        """
        return {
            "name": self.name,
            "ids": list(self.ids),
            "axis": self.axis.value,
            "status": self.status.value,
            "reason": self.reason,
            "bar": self.bar,
            "citations": list(self.citations),
            "statements": [item.encode() for item in self.statements],
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads an entry written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The entry.

        Raises:
            InputError: When a closed-set value is unknown or a statement
                is not readable.
        """
        return cls(
            name=str(layout["name"]),
            ids=tuple(str(code) for code in layout["ids"]),
            axis=verdict.Verdict.pick(verdict.Axis, layout["axis"]),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            reason=str(layout["reason"]),
            bar=str(layout["bar"]),
            citations=tuple(str(item) for item in layout["citations"]),
            statements=tuple(
                reconcile.Statement.decode(item)
                for item in layout["statements"]
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One cell of the coverage matrix as the card states it.

    The cell's verdict is not repeated: its numbers are stated, linked,
    in the section of its axis.

    Attributes:
        code: The catalogue id.
        axis: The axis.
        name: The probe name ("" when no probe is registered).
        status: The cell's status.
        reason: Why it is not a plain pass or fail.
        required: Whether the task requires the cell.
        optout: The declared opt-out reason ("" when none).
    """

    code: str
    axis: verdict.Axis
    name: str
    status: verdict.Status
    reason: str = ""
    required: bool = False
    optout: str = ""

    @classmethod
    def cover(cls, cell: matrix.Cell) -> Self:
        """The row of one matrix cell.

        Args:
            cell: The cell.

        Returns:
            The row.
        """
        return cls(
            code=cell.code,
            axis=cell.axis,
            name=cell.name,
            status=cell.status,
            reason=cell.reason,
            required=cell.required,
            optout=cell.optout,
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the row.

        Returns:
            Every field.
        """
        return {
            "code": self.code,
            "axis": self.axis.value,
            "name": self.name,
            "status": self.status.value,
            "reason": self.reason,
            "required": self.required,
            "optout": self.optout,
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a row written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The row.
        """
        return cls(
            code=str(layout["code"]),
            axis=verdict.Verdict.pick(verdict.Axis, layout["axis"]),
            name=str(layout["name"]),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            reason=str(layout["reason"]),
            required=bool(layout["required"]),
            optout=str(layout["optout"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Judgement:
    """One release gate's ruling as the card states it.

    The gate's thresholds are not repeated; they are gate variables, kept
    with the assessment.

    Attributes:
        gate: The gate's name.
        status: Its status after any opt-out.
        measured: What it found before any opt-out.
        blocking: Whether it blocks release.
        reason: Why it is not a plain pass.
    """

    gate: str
    status: verdict.Status
    measured: verdict.Status
    blocking: bool
    reason: str = ""

    @classmethod
    def judge(cls, ruling: bars.Ruling) -> Self:
        """The card's statement of one ruling.

        Args:
            ruling: The gate's ruling.

        Returns:
            The judgement.
        """
        return cls(
            gate=ruling.gate,
            status=ruling.status,
            measured=ruling.measured,
            blocking=ruling.blocking,
            reason=ruling.reason,
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the judgement.

        Returns:
            Every field.
        """
        return {
            "gate": self.gate,
            "status": self.status.value,
            "measured": self.measured.value,
            "blocking": self.blocking,
            "reason": self.reason,
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a judgement written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The judgement.
        """
        return cls(
            gate=str(layout["gate"]),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            measured=verdict.Verdict.pick(verdict.Status, layout["measured"]),
            blocking=bool(layout["blocking"]),
            reason=str(layout["reason"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Findings:
    """What a card states about the holistic assessment.

    Attributes:
        sections: Each measured section's entries, failures first, in
            `MEASURED` order.
        coverage: The coverage matrix, failures first.
        rulings: The release gates' rulings, failures first.
        blocked: Whether the gates block release; None when no assessment
            was recorded.
        waivers: Declared gate opt-outs: gate name to the reason.
        optouts: Declared probe opt-outs: catalogue id to the reason.
        reconciliation: The card reconciliation (N2); None when no
            assessment was recorded.
    """

    sections: Mapping[str, tuple[Entry, ...]]
    coverage: tuple[Row, ...] = ()
    rulings: tuple[Judgement, ...] = ()
    blocked: bool | None = None
    waivers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    optouts: Mapping[str, str] = dataclasses.field(default_factory=dict)
    reconciliation: reconcile.Reconciliation | None = None

    def __post_init__(self) -> None:
        """Checks the card holds exactly the measured sections, in order.

        Raises:
            InputError: When a section is missing, unknown or out of order.
        """
        if tuple(self.sections) != MEASURED:
            logger.debug("refused: card sections %s", list(self.sections))
            raise errors.InputError(
                f"a model card holds the sections {list(MEASURED)}, "
                f"not {list(self.sections)}"
            )

    @classmethod
    def empty(cls) -> Self:
        """The findings of a run that recorded no holistic assessment.

        Returns:
            Every section with no entry, and no ruling or reconciliation.
        """
        return cls(sections=dict.fromkeys(MEASURED, ()))

    @classmethod
    def fill(cls, assessed: assessment.Assessment) -> Self:
        """States every verdict of an assessment and reconciles the card.

        Args:
            assessed: The run's holistic assessment.

        Returns:
            The findings, with the coverage matrix and rulings of the
            assessment once the card's reconciliation (N2) is in it.
        """
        stated = cls(sections=cls.gather(assessed.verdicts))
        reconciled = stated.audit(assessed)
        return dataclasses.replace(
            stated,
            coverage=tuple(Row.cover(cell) for cell in reconciled.table.cells),
            rulings=tuple(
                Judgement.judge(ruling)
                for ruling in reconciled.decision.rulings
            ),
            blocked=reconciled.decision.blocked,
            waivers=dict(reconciled.waivers),
            optouts=dict(reconciled.optouts),
            reconciliation=reconciled.reconciliation,
        )

    @classmethod
    def gather(
        cls, verdicts: Mapping[str, verdict.Verdict]
    ) -> dict[str, tuple[Entry, ...]]:
        """Lays each verdict into its section, failures first.

        Args:
            verdicts: The verdicts by probe name.

        Returns:
            Each measured section's entries, in `MEASURED` order.
        """
        placed: dict[str, list[Entry]] = {name: [] for name in MEASURED}
        for name, found in verdicts.items():
            section = cls.home(found)
            placed[section].append(Entry.state(section, name, found))
        return {
            section: tuple(
                sorted(entries, key=lambda item: (item.status.rank, item.name))
            )
            for section, entries in placed.items()
        }

    @staticmethod
    def home(found: verdict.Verdict) -> str:
        """The card section a verdict belongs to.

        Args:
            found: The verdict.

        Returns:
            The section of its first moved id (`MOVED`), else its axis's
            (`HOMES`).
        """
        moved = [MOVED[code] for code in found.ids if code in MOVED]
        return moved[0] if moved else HOMES[found.axis]

    def statements(self) -> tuple[reconcile.Statement, ...]:
        """Every number the card states.

        Returns:
            The statements of every entry, section by section.
        """
        return tuple(
            statement
            for entries in self.sections.values()
            for entry in entries
            for statement in entry.statements
        )

    def present(self) -> tuple[str, ...]:
        """The sections the card holds.

        Returns:
            The measured sections and the coverage matrix.
        """
        return (*self.sections, COVERAGE)

    def audit(self, assessed: assessment.Assessment) -> assessment.Assessment:
        """The assessment with this card's numbers reconciled (N2).

        Args:
            assessed: The assessment the card was filled from.

        Returns:
            The assessment whose matrix holds the N2 verdict and whose
            rulings read it (the card gate).
        """
        return assessed.reconcile(self.statements(), self.present())

    def caveat(self) -> tuple[str, ...]:
        """The release limitation the rulings call for.

        Returns:
            A statement that the release status is unknown when no
            assessment was recorded, one naming the blocking gates when
            the gates block release, and nothing when they do not.
        """
        if self.blocked is None:
            return (UNKNOWN,)
        if not self.blocked:
            return ()
        names = ", ".join(
            sorted(ruling.gate for ruling in self.rulings if ruling.blocking)
        )
        return (BLOCKED.format(names=names),)

    def encode(self) -> records.Layout:
        """The JSON mapping of the findings, as card keys.

        Returns:
            `sections`, `coverage`, `gates` (`blocked` and the rulings),
            `waivers`, `optouts` and `reconciliation`.
        """
        return {
            "sections": {
                name: [entry.encode() for entry in entries]
                for name, entries in self.sections.items()
            },
            "coverage": [row.encode() for row in self.coverage],
            "gates": {
                "blocked": self.blocked,
                "rulings": [ruling.encode() for ruling in self.rulings],
            },
            "waivers": dict(self.waivers),
            "optouts": dict(self.optouts),
            "reconciliation": None
            if self.reconciliation is None
            else self.reconciliation.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads findings written by `encode`.

        Args:
            layout: The stored card mapping.

        Returns:
            The findings.

        Raises:
            InputError: When the sections are not the measured ones or a
                closed-set value is unknown.
        """
        gates = layout["gates"]
        stored = layout["reconciliation"]
        blocked = gates["blocked"]
        return cls(
            sections={
                str(name): tuple(Entry.decode(item) for item in entries)
                for name, entries in layout["sections"].items()
            },
            coverage=tuple(Row.decode(item) for item in layout["coverage"]),
            rulings=tuple(Judgement.decode(item) for item in gates["rulings"]),
            blocked=None if blocked is None else bool(blocked),
            waivers={str(k): str(v) for k, v in layout["waivers"].items()},
            optouts={str(k): str(v) for k, v in layout["optouts"].items()},
            reconciliation=None
            if stored is None
            else reconcile.Reconciliation.decode(stored),
        )
