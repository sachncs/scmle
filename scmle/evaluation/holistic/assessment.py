"""The holistic assessment: the one entry point the pipeline calls.

`Lineup` picks the probes to run from `probe.Probe.registry`: the default
suite of plan/research/ml_testing.md section 3.1 with decision L6's
additions (the D17 random-noise excess, a budgeted black-box evasion on at
most `evasion.CAP` rows, and the G1 and G6 membership attacks), plus the
opt-in groups of section 3.3 the user declares under
`assurance.extended`, each with its own budget in seconds.

`Assessment.conduct` runs the lineup against one `diagnostics.Input`
within a time allowance and records one verdict for every registered
probe, so none is ever left out: a probe that ran says what it found; one
whose task or inputs do not fit reads `unassessable` with the reason; one
the allowance did not reach reads `skipped` with a `budget:` reason; one
that raised reads `skipped` with an `error:` reason naming the type; one
the deadline cut reads `truncated`; one whose group was not opted into, or
that is a package test run in CI, reads `skipped` with that reason; and a
declared opt-out reads `optout` with its reason. The verdicts are laid
into the coverage matrix (N1), corrected per family (multiplicity) and
ruled on by the default release gates, whose variables come in as one
mapping so this layer never imports the contracts. `Assessment.reconcile`
adds the card reconciliation (N2) once a card exists.
"""

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import importlib
import logging
import pkgutil
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The packages whose modules define the probes of the default suite and
# the opt-in groups; importing them fills `probe.Probe.registry`.
PACKAGES = (
    "scmle.evaluation.adversarial",
    "scmle.evaluation.behaviour",
    "scmle.evaluation.calibration",
    "scmle.evaluation.fairness",
    "scmle.evaluation.performance",
    "scmle.evaluation.privacy",
    "scmle.evaluation.quality",
    "scmle.evaluation.stress",
    "scmle.evaluation.slicing",
    "scmle.explainability",
)
# Catalogue ids of the default suite. Derivation: ml_testing.md section
# 3.1, row by row (A1-A3/H17; B1-B3; J1, J2, J4, J6-J11; I1, I2, I6, I8,
# I11 and D17; L1, L2, A8; the fairness ids by task; G1, G6, G12, G19-G22;
# H0, H1, H7, H15, H19-H21, H23, H26; K1, K2, K5-K8; M1, M3), plus decision
# L6: the budgeted black-box evasion (D1 DecisionTreeAttack, and D3 with D8
# through `Excess`, which also holds D17) on at most `evasion.CAP` rows.
DEFAULTS = frozenset(
    {
        *("A1", "A2", "A3", "A8", "B1", "B2", "B3"),
        *("C1", "C2", "C3", "C4", "C5", "C10", "C14", "C15", "C18"),
        *("C19", "C27", "C28", "C29", "C30", "D1", "D17"),
        *("G1", "G6", "G12", "G19", "G20", "G21", "G22"),
        *("H0", "H1", "H7", "H15", "H17", "H19", "H20", "H21", "H23"),
        *("H26", "I1", "I2", "I6", "I8", "I11"),
        *("J1", "J2", "J4", "J6", "J7", "J8", "J9", "J10", "J11"),
        *("K1", "K2", "K5", "K6", "K7", "K8", "L1", "L2", "M1", "M3"),
    }
)
# Catalogue ids validated by scmle's own test suite in CI rather than per
# project. Derivation: the "package test suite" paragraph of section 3.1.
PACKAGE = frozenset(
    {"A5", "A6", "A7", "C0", "CM1", "CM12", "H2", "H3", "H9", "H29"}
)
# The axis of a catalogue id with no registered probe, by its letter.
# Derivation: the axis sections of ml_testing.md section 2.
LETTERS = {
    "A": verdict.Axis.CORRECTNESS,
    "B": verdict.Axis.BEHAVIOUR,
    "C": verdict.Axis.FAIRNESS,
    "D": verdict.Axis.EVASION,
    "E": verdict.Axis.POISONING,
    "F": verdict.Axis.EXTRACTION,
    "G": verdict.Axis.PRIVACY,
    "H": verdict.Axis.EXPLAINABILITY,
    "I": verdict.Axis.SHIFT,
    "J": verdict.Axis.CALIBRATION,
    "K": verdict.Axis.DATA,
    "L": verdict.Axis.SLICES,
    "M": verdict.Axis.REPRODUCIBILITY,
    "N": verdict.Axis.REPORTING,
}
# The name the card reconciliation (N2) is recorded under in the matrix.
RECONCILIATION = "reconciliation"
# The order probes run in within a phase: cheap first, so a tight
# allowance cuts the costly ones, which may come back skipped by design.
COSTS = (verdict.Cost.CHEAP, verdict.Cost.MID, verdict.Cost.OPTIN)


class Group(enum.StrEnum):
    """The opt-in groups of section 3.3, as `assurance.extended` names them.

    Each holds the catalogue ids of its row of section 3.3 (`ids`). Ids a
    registered probe holds that no row of section 3 names are placed in
    the nearest group, said beside each.
    """

    EVASION = "evasion"
    POISONING = "poisoning"
    PRIVACY = "privacy"
    FAIRNESS = "fairness"
    EXPLANATIONS = "explanations"
    SHIFT = "shift"
    LABELS = "labels"
    COMPARISON = "comparison"

    @property
    def ids(self) -> frozenset[str]:
        """The catalogue ids of the group.

        Returns:
            The ids of the group's row of section 3.3.
        """
        return MEMBERS[self]


MEMBERS: Mapping[Group, frozenset[str]] = {
    # D0-D16, D18, D19 (the art extra).
    Group.EVASION: frozenset(
        {f"D{number}" for number in range(17)} | {"D18", "D19"}
    ),
    # E1-E5 and F1-F2; E6 and E7 "may run at admission", so here too.
    Group.POISONING: frozenset(
        {f"E{number}" for number in range(1, 8)} | {"F1", "F2"}
    ),
    # G2-G5, G7-G11, G13-G18 over the shared reference pool.
    Group.PRIVACY: frozenset(
        {f"G{number}" for number in (2, 3, 4, 5, 7, 8, 9, 10, 11)}
        | {f"G{number}" for number in range(13, 19)}
    ),
    # C6-C9, C11-C13, C16, C17, C20-C26 and the mitigations CM2-CM13;
    # CM3, CM6 and CM7 are refused by their probes with the reason.
    Group.FAIRNESS: frozenset(
        {f"C{number}" for number in (6, 7, 8, 9, 11, 12, 13, 16, 17)}
        | {f"C{number}" for number in range(20, 27)}
        | {f"CM{number}" for number in range(2, 14)}
    ),
    # H4-H6, H8, H10-H14, H16, H18, H22, H24, H25, H27, H28.
    Group.EXPLANATIONS: frozenset(
        {f"H{number}" for number in (4, 5, 6, 8, 10, 11, 12, 13, 14)}
        | {f"H{number}" for number in (16, 18, 22, 24, 25, 27, 28)}
    ),
    # I3, I4, I5, I7, I12, J5; I10 (prior-shift estimate) and J3 (kernel
    # calibration) are named by no row of section 3 and join this one.
    Group.SHIFT: frozenset({"I3", "I4", "I5", "I7", "I10", "I12", "J3", "J5"}),
    # K3, K4, L3.
    Group.LABELS: frozenset({"K3", "K4", "L3"}),
    # A4, M2, M5 (timings deferred to the baseline-last phase).
    Group.COMPARISON: frozenset({"A4", "M2", "M5"}),
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Slot:
    """One registered probe and where the lineup places it.

    Attributes:
        kind: The probe class.
        group: Its opt-in group, None for the default suite.
        reason: Why it does not run ("" when it does).
    """

    kind: type[probe.Probe]
    group: Group | None = None
    reason: str = ""

    @property
    def name(self) -> str:
        """The probe's diagnostics file stem.

        Returns:
            The name.
        """
        return self.kind.name

    @property
    def order(self) -> tuple[int, int, str]:
        """Running order: defaults, then groups; cheap first; by name.

        Returns:
            The sorting key.
        """
        phase = 0 if self.group is None else 1 + list(Group).index(self.group)
        return (phase, COSTS.index(self.kind.cost), self.name)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lineup:
    """The probes an assessment runs, picked from the probe registry.

    Attributes:
        budgets: Seconds granted to each opt-in group declared.
        registry: Probes by catalogue id (`probe.Probe.registry`, after
            `load`, when None).
        sections: Config section name to its fields, which each probe
            reads through `diagnostics.Diagnostic.configure` (the fairness
            probes read `fairness`).
    """

    budgets: Mapping[Group, float] = dataclasses.field(default_factory=dict)
    registry: Mapping[str, Sequence[type[probe.Probe]]] | None = None
    sections: Mapping[str, Mapping[str, Any]] = dataclasses.field(
        default_factory=dict
    )

    @classmethod
    def choose(
        cls,
        extended: Mapping[str, float | None] | None = None,
        registry: Mapping[str, Sequence[type[probe.Probe]]] | None = None,
        sections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Self:
        """The default suite and the opt-in groups declared with budgets.

        Args:
            extended: Group name to its budget in seconds; a None budget
                leaves the group off (`assurance.extended`).
            registry: Probes by catalogue id; the loaded registry when
                None.
            sections: Config section name to its fields, for the probes.

        Returns:
            The lineup.

        Raises:
            InputError: When a group name is unknown or a budget is not
                positive.
        """
        declared = {k: v for k, v in (extended or {}).items() if v is not None}
        known = {group.value: group for group in Group}
        unknown = sorted(set(declared) - set(known))
        if unknown:
            logger.debug("refused: unknown opt-in groups %s", unknown)
            raise errors.InputError(
                f"unknown opt-in groups {unknown}; known: {sorted(known)}"
            )
        spent = sorted(name for name, budget in declared.items() if budget <= 0)
        if spent:
            logger.debug("refused: opt-in groups without a budget %s", spent)
            raise errors.InputError(
                f"opt-in groups need a positive budget in seconds: {spent}"
            )
        budgets = {known[name]: float(v) for name, v in declared.items()}
        return cls(
            budgets=budgets, registry=registry, sections=dict(sections or {})
        )

    @staticmethod
    def load() -> None:
        """Imports every module of `PACKAGES`, registering their probes."""
        for name in PACKAGES:
            package = importlib.import_module(name)
            for found in pkgutil.iter_modules(getattr(package, "__path__", ())):
                importlib.import_module(f"{name}.{found.name}")
        logger.debug("loaded the probe packages %s", PACKAGES)

    def probes(self) -> Mapping[str, Sequence[type[probe.Probe]]]:
        """The registry the lineup reads.

        Returns:
            Probes by catalogue id.
        """
        return probe.Probe.registry if self.registry is None else self.registry

    def slots(self) -> tuple[Slot, ...]:
        """Every registered probe once, placed, in running order.

        Returns:
            One slot per probe class: in the default suite when any of its
            ids is a default; else in the opt-in group of its ids (with a
            reason when the group was not declared); else a package test
            or an id no row of section 3 names, with that reason.

        Raises:
            ConfigError: When two probe classes share a name, so their
                diagnostics files would overwrite each other.
        """
        kinds = {kind for members in self.probes().values() for kind in members}
        named: dict[str, type[probe.Probe]] = {}
        for kind in sorted(kinds, key=lambda k: k.name):
            if named.setdefault(kind.name, kind) is not kind:
                logger.debug("refused: two probes named %s", kind.name)
                raise errors.ConfigError(
                    f"probes {named[kind.name].__qualname__} and "
                    f"{kind.__qualname__} share the name {kind.name!r}"
                )
        return tuple(
            sorted((self.place(k) for k in kinds), key=lambda s: s.order)
        )

    def place(self, kind: type[probe.Probe]) -> Slot:
        """Places one probe class.

        Args:
            kind: The probe class.

        Returns:
            Its slot.
        """
        codes = set(kind.ids)
        if codes & DEFAULTS:
            return Slot(kind=kind)
        for group in Group:
            if codes & group.ids:
                reason = (
                    ""
                    if group in self.budgets
                    else f"opt-in: assurance.extended.{group.value} is not "
                    "declared"
                )
                return Slot(kind=kind, group=group, reason=reason)
        if codes & PACKAGE:
            return Slot(
                kind=kind,
                reason="package test (ml_testing.md section 3.1): run in "
                "CI, not per project",
            )
        return Slot(
            kind=kind,
            reason="named by no row of ml_testing.md section 3: not run "
            "per project",
        )

    def requirement(self, task: tasks.Task) -> matrix.Requirement:
        """The cells the task requires: the cheap defaults covering it.

        Mid-cost defaults (the budgeted evasion, H20, H23, K8, M1) may
        come back truncated or skipped by design and are not required,
        as `matrix.Requirement.default` reasons.

        Args:
            task: The task.

        Returns:
            The requirement.
        """
        needs = {
            code: slot.kind.axis
            for slot in self.slots()
            if slot.group is None
            and slot.kind.cost is verdict.Cost.CHEAP
            and task in slot.kind.tasks
            for code in slot.kind.ids
            if code in DEFAULTS
        }
        return matrix.Requirement(task=task, needs=needs)

    def absent(self) -> tuple[verdict.Verdict, ...]:
        """A verdict for each default id no registered probe holds.

        Returns:
            One unassessable verdict per such id, on the id's axis, sorted
            by id, so the matrix lists the id rather than leaving it out.
        """
        return tuple(
            verdict.Verdict(
                status=verdict.Status.UNASSESSABLE,
                ids=(code,),
                axis=LETTERS.get(code[:1], verdict.Axis.REPORTING),
                cost=verdict.Cost.CHEAP,
                reason="no probe is registered for this catalogue id",
            )
            for code in sorted(DEFAULTS - set(self.probes()))
        )


class Session:
    """Runs a lineup's slots against one input, phase by phase.

    Attributes:
        inputs: The fitted candidate and evaluation data.
        optouts: Declared probe opt-outs: catalogue id to the reason.
        sections: Config section name to its fields, for the probes.
        verdicts: What each probe recorded, by name, in running order.
    """

    def __init__(
        self,
        inputs: diagnostics.Input,
        optouts: Mapping[str, str],
        sections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Starts an empty session.

        Args:
            inputs: The fitted candidate and evaluation data.
            optouts: Declared probe opt-outs: catalogue id to the reason.
            sections: Config section name to its fields, for the probes.
        """
        self.inputs = inputs
        self.optouts = dict(optouts)
        self.sections = dict(sections or {})
        self.verdicts: dict[str, verdict.Verdict] = {}

    def phase(
        self, label: str, slots: Sequence[Slot], allowance: float
    ) -> None:
        """Runs the slots of one phase sharing one allowance.

        Args:
            label: The phase ("default" or the group name).
            slots: Its slots, in running order.
            allowance: Its seconds.
        """
        deadline = diagnostics.Input.clock() + allowance
        logger.info(
            "holistic phase %s: %d probes in %.1f s",
            label,
            len(slots),
            allowance,
        )
        for slot in slots:
            self.verdicts[slot.name] = self.run(
                slot, label, allowance, deadline
            )

    def run(
        self, slot: Slot, label: str, allowance: float, deadline: float
    ) -> verdict.Verdict:
        """Runs one probe, or states why it did not run.

        Args:
            slot: The probe.
            label: The phase it runs in.
            allowance: The phase's seconds.
            deadline: When the phase's allowance ends.

        Returns:
            Its verdict.
        """
        test = slot.kind.configure(self.sections)
        declared = [self.optouts[c] for c in test.ids if c in self.optouts]
        if declared:
            return test.issue(
                verdict.Status.OPTOUT, reason=f"declared: {declared[0]}"
            )
        if slot.reason:
            return test.issue(verdict.Status.SKIPPED, reason=slot.reason)
        if diagnostics.Input.clock() >= deadline:
            return test.issue(
                verdict.Status.SKIPPED,
                reason=f"budget: the {label} allowance of {allowance:.1f} s "
                "was spent before it started",
            )
        if test.axis is verdict.Axis.FAIRNESS and not self.inputs.sensitive:
            return test.refuse("sensitive not declared")
        bounded = dataclasses.replace(self.inputs, deadline=deadline)
        try:
            return verdict.Verdict.decode(test.compute(bounded))
        except Exception as error:  # noqa: BLE001 -- any probe failure
            logger.warning(
                "probe %s failed with %s", slot.name, type(error).__name__
            )
            # A probe that raised reached no reading; the data did not
            # refuse it. It reads skipped, so a required one blocks release
            # through the coverage gate as a required test left out does.
            return test.issue(
                verdict.Status.SKIPPED,
                reason=f"error: {type(error).__name__}",
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """What the holistic suite found on one run, and the release rulings.

    Attributes:
        verdicts: One verdict per registered probe, by probe name (the
            diagnostics file stem; one probe may hold several ids).
        table: The coverage matrix (N1), with the default ids no probe
            holds and the card reconciliation (N2) laid in.
        review: The multiplicity corrections per family.
        decision: The default release gates' rulings.
        reconciliation: The card reconciliation, None before a card.
        variables: The gate variables and release facts the rulings used.
        waivers: Declared gate opt-outs: gate name to the reason.
        optouts: Declared probe opt-outs: catalogue id to the reason.
        elapsed: Seconds the assessment took.
    """

    verdicts: Mapping[str, verdict.Verdict]
    table: matrix.Matrix
    review: multiplicity.Review
    decision: gates.Decision
    reconciliation: reconcile.Reconciliation | None = None
    variables: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    waivers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    optouts: Mapping[str, str] = dataclasses.field(default_factory=dict)
    elapsed: float = 0.0

    @classmethod
    def conduct(
        cls,
        inputs: diagnostics.Input,
        *,
        allowance: float,
        lineup: Lineup | None = None,
        variables: Mapping[str, Any] | None = None,
        waivers: Mapping[str, str] | None = None,
        optouts: Mapping[str, str] | None = None,
    ) -> Self:
        """Runs the lineup within the allowance and rules on the result.

        The default suite shares `allowance`; each opt-in group then
        spends its own budget. Within a phase, cheap probes run first and
        each may run until the phase's deadline, cutting itself short
        (`truncated`) when it reaches it.

        Args:
            inputs: The fitted candidate and evaluation data.
            allowance: Seconds for the default suite.
            lineup: The probes to run (`Lineup.choose()` when None).
            variables: Gate variables and release facts, by gate field
                name (`gates.Gates.configure`); `alpha` also sets the
                multiplicity size.
            waivers: Declared gate opt-outs: gate name to the reason; the
                gate is still examined and its ids' cells carry the
                opt-out.
            optouts: Declared probe opt-outs: catalogue id to the reason;
                those probes do not run and read `optout`.

        Returns:
            The assessment.

        Raises:
            InputError: When the allowance is not positive, or a gate
                variable or waiver names nothing known.
        """
        if not allowance > 0:
            logger.debug("refused: holistic allowance %s", allowance)
            raise errors.InputError("the holistic allowance must be positive")
        chosen = lineup or Lineup.choose()
        if chosen.registry is None:
            Lineup.load()
        start = diagnostics.Input.clock()
        # Refuse a bad gate variable or waiver before spending the allowance.
        gates.Gates.configure(variables, waivers)
        session = Session(inputs, optouts or {}, chosen.sections)
        slots = chosen.slots()
        session.phase(
            "default", [s for s in slots if s.group is None], allowance
        )
        for group in Group:
            # A group not declared runs nothing: its slots carry the reason.
            members = [s for s in slots if s.group is group]
            session.phase(group.value, members, chosen.budgets.get(group, 0.0))
        table = matrix.Matrix.build(
            session.verdicts,
            task=inputs.task,
            requirement=chosen.requirement(inputs.task),
            optouts={
                **gates.Gates.waived(waivers or {}),
                **dict(optouts or {}),
            },
            registry=chosen.probes(),
        )
        for placeholder in chosen.absent():
            table = table.record("", placeholder)
        built = cls.settle(
            verdicts=session.verdicts,
            table=table,
            reconciliation=None,
            variables=dict(variables or {}),
            waivers=dict(waivers or {}),
            optouts=dict(optouts or {}),
            elapsed=diagnostics.Input.clock() - start,
        )
        built.report()
        return built

    @classmethod
    def settle(
        cls,
        *,
        verdicts: Mapping[str, verdict.Verdict],
        table: matrix.Matrix,
        reconciliation: reconcile.Reconciliation | None,
        variables: Mapping[str, Any],
        waivers: Mapping[str, str],
        optouts: Mapping[str, str],
        elapsed: float,
    ) -> Self:
        """Corrects the families and rules on the matrix.

        Args:
            verdicts: The probe verdicts by name.
            table: The coverage matrix.
            reconciliation: The card reconciliation, if any.
            variables: Gate variables and release facts.
            waivers: Declared gate opt-outs.
            optouts: Declared probe opt-outs.
            elapsed: Seconds spent.

        Returns:
            The assessment.
        """
        alpha = float(variables.get("alpha", multiplicity.Multiplicity().alpha))
        review = multiplicity.Multiplicity(alpha=alpha).review(verdicts)
        decision = gates.Gates.configure(variables, waivers).rule(table)
        return cls(
            verdicts=dict(verdicts),
            table=table,
            review=review,
            decision=decision,
            reconciliation=reconciliation,
            variables=dict(variables),
            waivers=dict(waivers),
            optouts=dict(optouts),
            elapsed=elapsed,
        )

    def reconcile(
        self,
        statements: Sequence[reconcile.Statement],
        sections: Collection[str],
    ) -> Self:
        """The assessment with the card's numbers reconciled (N2).

        Args:
            statements: The numbers the card states, each linked to the
                verdict it came from.
            sections: The sections the card holds.

        Returns:
            A new assessment whose matrix holds the N2 verdict and whose
            rulings read it (the card gate).
        """
        found = reconcile.Reconciler().reconcile(
            statements, sections, self.verdicts
        )
        table = self.table.record(RECONCILIATION, found.outcome)
        logger.info("card reconciliation: %s", found.outcome.status.value)
        return self.settle(
            verdicts=self.verdicts,
            table=table,
            reconciliation=found,
            variables=self.variables,
            waivers=self.waivers,
            optouts=self.optouts,
            elapsed=self.elapsed,
        )

    def report(self) -> None:
        """Logs one INFO line per axis and one for the release decision."""
        for axis in verdict.Axis:
            cells = self.table.axis(axis)
            if not cells:
                continue
            counts: dict[str, int] = {}
            for cell in cells:
                counts[cell.status.value] = counts.get(cell.status.value, 0) + 1
            logger.info("holistic axis %s: %s", axis.value, counts)
        logger.info(
            "holistic assessment: %d verdicts in %.1f s, release blocked=%s",
            len(self.verdicts),
            self.elapsed,
            self.decision.blocked,
        )

    def layouts(self) -> dict[str, records.Layout]:
        """One layout per probe, for `diagnostics/<name>.json`.

        Returns:
            Probe name to its encoded verdict (`verdict.Verdict.encode`).
        """
        return {name: found.encode() for name, found in self.verdicts.items()}

    def encode(self) -> records.Layout:
        """The JSON mapping of the whole assessment.

        Returns:
            Every field, each record as its own mapping.
        """
        return {
            "verdicts": self.layouts(),
            "table": self.table.encode(),
            "review": self.review.encode(),
            "decision": self.decision.encode(),
            "reconciliation": None
            if self.reconciliation is None
            else self.reconciliation.encode(),
            "variables": dict(self.variables),
            "waivers": dict(self.waivers),
            "optouts": dict(self.optouts),
            "elapsed": self.elapsed,
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads an assessment written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The assessment.

        Raises:
            InputError: When a required key is missing or a record is not
                readable.
        """
        missing = [
            key
            for key in ("verdicts", "table", "review", "decision")
            if key not in layout
        ]
        if missing:
            logger.debug("refused: assessment layout without %s", missing)
            raise errors.InputError(f"not an assessment layout: no {missing}")
        stored = layout.get("reconciliation")
        return cls(
            verdicts={
                str(name): verdict.Verdict.decode(found)
                for name, found in layout["verdicts"].items()
            },
            table=matrix.Matrix.decode(layout["table"]),
            review=multiplicity.Review.decode(layout["review"]),
            decision=gates.Decision.decode(layout["decision"]),
            reconciliation=None
            if stored is None
            else reconcile.Reconciliation.decode(stored),
            variables=dict(layout.get("variables", {})),
            waivers={
                str(k): str(v) for k, v in layout.get("waivers", {}).items()
            },
            optouts={
                str(k): str(v) for k, v in layout.get("optouts", {}).items()
            },
            elapsed=float(layout.get("elapsed", 0.0)),
        )
