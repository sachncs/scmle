"""The default release gate set (plan/research/ml_testing.md section 3.2).

Each gate of section 3.2 is one `Gate` subclass whose thresholds are named
fields with their derivations, registered under its `name` by subclassing.
A gate reads the coverage matrix (`matrix.Matrix`), which carries every
recorded verdict, and returns a `Ruling`; it never runs a probe. `Gates`
holds one instance of every gate and the declared opt-outs: an opted-out
gate is still examined, so its measured outcome is recorded beside the
opt-out in the card and the matrix, but it does not block release.

Most gates hold the interval of a catalogue id's verdict to a named bar
(`Bound`), so a gate's thresholds are configured apart from the probe's.
A gate whose rule is decided inside the probe (a permutation null, an
existing refusal) reads the verdict's status (`Echo`). Calibration joins a
p-value to its bar (`Joint`); corruption robustness also fails on a single
silent mis-prediction (`Count`).

A gate with no measured verdict to read is unassessable. It blocks release
only when it is `strict`: the coverage gate already blocks a required cell
that was skipped or left out, and an under-powered fairness verdict blocks
a fairness claim but not release unless the user requires it.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Coverage(bars.Gate):
    """N1: a required cell failed, or was skipped without an opt-out.

    A required probe that raised reads skipped (`assessment.Session.run`),
    so it blocks release here. An unassessable cell, which the data
    refused, does not block release; it blocks a claim on its
    axis (`matrix.Matrix.supports`), so an unassessable fairness cell
    blocks only a fairness claim (ml_testing.md section 3.2).

    Attributes:
        blocking: Statuses of a required cell that block release.
            Derivation: section 3.2 names `fail` and `skipped` without
            opt-out; a truncated cell measured on fewer units and is
            reported, not blocked.
    """

    name = "coverage"
    ids = ("N1",)

    blocking: frozenset[verdict.Status] = frozenset(
        {verdict.Status.FAIL, verdict.Status.SKIPPED}
    )

    def examine(self, table: matrix.Matrix) -> bars.Ruling:
        """Lists the required cells that block release.

        Args:
            table: The coverage matrix of the run.

        Returns:
            Fail naming the blocking cells, else pass.
        """
        blocked = [
            f"{cell.code}:{cell.status.value}"
            for cell in table.cells
            if cell.required
            and not cell.optout
            and cell.status in self.blocking
        ]
        bar = verdict.Ceiling(name="blocked", value=matrix.Tally.allowed)
        if bar.breached(len(blocked), len(blocked)):
            return self.rule(
                verdict.Status.FAIL,
                reason=f"required cells: {', '.join(blocked)}",
                thresholds=(bar,),
            )
        return self.rule(verdict.Status.PASS, thresholds=(bar,))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Performance(bars.Bars):
    """A1: the held-out metric's interval lies wholly past `floor`.

    For a maximised metric the interval's upper bound must not be below
    `floor`; for a minimised one (a loss) its lower bound must not be above
    it. The side is the one A1 states in its own threshold (`Sided`).

    Attributes:
        floor: The declared minimum (maximised metric) or maximum
            (minimised metric) of the primary metric. Derivation:
            user-declared in `problem.criteria` (no default exists); the
            interval is the A1 probe's, at the fixed `probe.LEVEL` 0.95.
    """

    name = "performance"
    ids = ("A1",)

    floor: float | None = None

    def exemption(self) -> str:
        """Exempt when no floor is declared.

        Returns:
            The reason, or "".
        """
        return "" if self.floor is not None else "no metric floor declared"

    def checks(self) -> tuple[bars.Bar, ...]:
        """The floor on A1.

        Returns:
            One bar.
        """
        value = math.nan if self.floor is None else self.floor
        return (bars.Sided(code="A1", name="floor", value=value),)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Baseline(bars.Bars):
    """A2: the improvement over the simple baseline does not clear `margin`.

    Attributes:
        margin: The lower bound of the metric delta must exceed it.
            Derivation: 0 by default (section 3.2), so any improvement the
            interval shows counts.
    """

    name = "baseline"
    ids = ("A2",)

    margin: float = 0.0

    def checks(self) -> tuple[bars.Bar, ...]:
        """The margin on A2's delta.

        Returns:
            One bar.
        """
        return (
            bars.Bound(
                code="A2",
                threshold=bars.Margin(name="margin", value=self.margin),
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Leakage(bars.Bars):
    """K5-K7: the leakage refusals, as today.

    The rule is the existing refusal inside each probe (section 3.2:
    "as today"), so the gate reads the decisions. Section 3.2 also names
    K1, the schema and constraint gate; it is left out because nothing
    the pipeline runs can decide it (`quality.checks.Schema`: no
    `data.store.quality.Gate` runs and a project declares no column
    constraints), so K1 always reads unassessable and, kept here, would
    hold this gate unassessable on every run whatever K5-K7 decide.
    """

    name = "leakage"
    ids = ("K5", "K6", "K7")

    def checks(self) -> tuple[bars.Bar, ...]:
        """One decision per id.

        Returns:
            Three bars.
        """
        return tuple(bars.Echo(code=code) for code in self.ids)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Calibration(bars.Bars):
    """J1: miscalibration that is both significant and practically large.

    Applies only when probabilities are served.

    Attributes:
        served: Whether the release serves probabilities.
        ece: Bar on the ECE interval's lower bound. Derivation: 0.02, the
            practical floor above the estimator's bias at n >= 1000
            (ml_testing.md section 3.2, per [178]).
        alpha: Bar on the consistency-resampling p-value. Derivation: the
            per-test size of section 0.
        key: The `detail` key J1 states its p-value under.
    """

    name = "calibration"
    ids = ("J1",)

    served: bool = False
    ece: float = 0.02
    alpha: float = 0.05
    key: str = "pvalue"

    def exemption(self) -> str:
        """Exempt when no probabilities are served.

        Returns:
            The reason, or "".
        """
        return "" if self.served else "probabilities are not served"

    def checks(self) -> tuple[bars.Bar, ...]:
        """The ECE bar joined to the p-value rule.

        Returns:
            One bar.
        """
        return (
            bars.Joint(
                code="J1",
                threshold=verdict.Ceiling(name="ece", value=self.ece),
                alpha=self.alpha,
                key=self.key,
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Intervals(bars.Bars):
    """J9, J10: prediction-interval coverage below its floors.

    Attributes:
        cover: Floor on marginal coverage (J9). Derivation: the C3 floor
            0.93 reused (ml_testing.md section 0, `cover`).
        alpha: The nominal miscoverage of the intervals. Derivation: the
            per-test size of section 0, so nominal coverage 0.95.
        slack: Shortfall below nominal tolerated for a declared group
            (J10). Derivation: 0.05 (section 3.2), so a group fails when
            its coverage's CP upper bound is below 1 - alpha - slack.
    """

    name = "intervals"
    ids = ("J9", "J10")

    cover: float = 0.93
    alpha: float = 0.05
    slack: float = 0.05

    def checks(self) -> tuple[bars.Bar, ...]:
        """The marginal and the per-group floors.

        Returns:
            Two bars.
        """
        group = 1.0 - self.alpha - self.slack
        return (
            bars.Bound(
                code="J9",
                threshold=verdict.Floor(name="cover", value=self.cover),
            ),
            bars.Bound(
                code="J10", threshold=verdict.Floor(name="group", value=group)
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Corruption(bars.Bars):
    """I6: a silent mis-prediction, or a drop above `fragile`.

    Attributes:
        fragile: Bar on the worst stressor's relative drop. Derivation:
            0.10, the existing robustness bound (section 3.2).
        key: The `detail` key I6 states its silent mis-predictions under
            (unseen categories or missing values predicted without a
            guard); one fails outright.
    """

    name = "corruption"
    ids = ("I6",)

    fragile: float = 0.10
    key: str = "silent"

    def checks(self) -> tuple[bars.Bar, ...]:
        """The drop bar and the silent count.

        Returns:
            Two bars.
        """
        return (
            bars.Bound(
                code="I6",
                threshold=verdict.Ceiling(name="fragile", value=self.fragile),
            ),
            bars.Count(
                code="I6",
                key=self.key,
                threshold=verdict.Ceiling(
                    name="silent", value=matrix.Tally.allowed
                ),
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Fairness(bars.Bars):
    """C1-C4, C10, C19: group gaps whose intervals exceed their bars.

    Under-powered groups make the probes unassessable (the C19 power rule,
    `power` = 0.80, lives in the probe); that blocks a fairness claim but
    not release unless `strict`.

    Attributes:
        parity: Bar on the lower bound of |SPD| (C1) and of the equalized
            odds difference (C4). Derivation: 0.10, the conventional
            tolerance kept as a variable (sections 2.3, 4.4).
        opportunity: Bar on the lower bound of the equal opportunity
            difference (C3). Derivation: 0.10, as `parity`.
        impact: Floor on the upper bound of the disparate impact ratio
            (C2), and 1 / `impact` its ceiling on the lower bound.
            Derivation: the EEOC four-fifths rule, 0.80.
    """

    name = "fairness"
    ids = ("C1", "C2", "C3", "C4", "C10", "C19")

    parity: float = 0.10
    opportunity: float = 0.10
    impact: float = 0.80

    def checks(self) -> tuple[bars.Bar, ...]:
        """One bar per gap, two for the ratio, the power decision.

        Returns:
            Seven bars; C10 is held to log(1 / `impact`) (section 2.3).
        """
        return (
            bars.Bound(
                code="C1",
                threshold=verdict.Ceiling(name="parity", value=self.parity),
            ),
            bars.Bound(
                code="C2",
                threshold=verdict.Floor(name="impact", value=self.impact),
            ),
            bars.Bound(
                code="C2",
                threshold=verdict.Ceiling(
                    name="inverse", value=1.0 / self.impact
                ),
            ),
            bars.Bound(
                code="C3",
                threshold=verdict.Ceiling(
                    name="opportunity", value=self.opportunity
                ),
            ),
            bars.Bound(
                code="C4",
                threshold=verdict.Ceiling(name="parity", value=self.parity),
            ),
            bars.Bound(
                code="C10",
                threshold=verdict.Ceiling(
                    name="epsilon", value=math.log(1.0 / self.impact)
                ),
            ),
            bars.Echo(code="C19"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Privacy(bars.Bars):
    """G1, G6: membership inference above chance.

    G1 is held to both of its probe's rules (`bars.Leak`): the AUC to
    `leak`, and the TPR at the operating point it states to `ratio`, so a
    G1 failure on its TPR is never read as an AUC.

    Attributes:
        leak: Bar on the lower bound of the attack AUC (G1). Derivation:
            0.60 corresponds to a membership advantage of about 0.2 under
            equal-variance Gaussians, where Yeom's bound says the
            generalization gap is non-trivial (section 3.2).
        fpr: The false-positive rate the G1 and G6 attacks are set at.
            Derivation: `probe.FPR`, the operating point the probes use.
        ratio: Bar on the G1 and G6 TPR lower bounds as a multiple of the
            achieved FPR. Derivation: `probe.MULTIPLE`, the multiple the
            probes' own bars use, so gate and probe agree unless configured
            apart.
    """

    name = "privacy"
    ids = ("G1", "G6")

    leak: float = 0.60
    fpr: float = probe.FPR
    ratio: float = probe.MULTIPLE

    def checks(self) -> tuple[bars.Bar, ...]:
        """G1's AUC and TPR bar, and G6's TPR bar.

        Returns:
            Two bars.
        """
        return (
            bars.Leak(
                code="G1",
                ceiling=verdict.Ceiling(name="leak", value=self.leak),
                point=bars.Operating(
                    code="G1", multiple=self.ratio, fpr=self.fpr
                ),
            ),
            bars.Operating(code="G6", multiple=self.ratio, fpr=self.fpr),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Identifiers(bars.Bars):
    """G20: personal data in a column, feature name or artifact.

    Attributes:
        pii: Bar on the CP lower bound of the per-column PII hit rate.
            Derivation: `probe.NOISE`, the midpoint between the measured
            clean false-hit bound `probe.CLEAN` and the planted row rate of
            section 2.7 (G20), the ceiling the G20 probe holds too, so a
            unit at the planted rate can be flagged.
    """

    name = "identifiers"
    ids = ("G20",)

    pii: float = probe.NOISE

    def checks(self) -> tuple[bars.Bar, ...]:
        """The hit-rate bar.

        Returns:
            One bar.
        """
        return (
            bars.Bound(
                code="G20",
                threshold=verdict.Ceiling(name="pii", value=self.pii),
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Differential(bars.Bars):
    """G13, G14: the audited epsilon lower bound exceeds the claimed one.

    Applies only when differential privacy is advertised.

    Attributes:
        claimed: The advertised epsilon. Derivation: declared with the DP
            claim (no default exists).
        beta: One minus the confidence the audits state their epsilon
            lower bound at, recorded with the ruling. Derivation: 0.05
            (section 3.2).
    """

    name = "differential"
    ids = ("G13", "G14")

    claimed: float | None = None
    beta: float = 0.05

    def exemption(self) -> str:
        """Exempt when no DP claim is advertised.

        Returns:
            The reason, or "".
        """
        return "" if self.claimed is not None else "no privacy claim advertised"

    def checks(self) -> tuple[bars.Bar, ...]:
        """The claimed epsilon on both audits.

        Returns:
            Two bars.
        """
        value = math.nan if self.claimed is None else self.claimed
        bar = verdict.Ceiling(name="claimed", value=value)
        return (
            bars.Bound(code="G13", threshold=bar),
            bars.Bound(code="G14", threshold=bar),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explanations(bars.Bars):
    """H1, H7: explanation sanity, when explanations are published.

    Attributes:
        published: Whether explanations are published with the release.
        tolerance: Bar on the largest additivity residual (H1).
            Derivation: 1e-6 for TreeSHAP (section 2.8, H1).
    """

    name = "explanations"
    ids = ("H1", "H7")

    published: bool = False
    tolerance: float = 1e-6

    def exemption(self) -> str:
        """Exempt when no explanation is published.

        Returns:
            The reason, or "".
        """
        return "" if self.published else "no explanation is published"

    def checks(self) -> tuple[bars.Bar, ...]:
        """The additivity bar and H7's decision (its null is in the probe).

        Returns:
            Two bars.
        """
        return (
            bars.Bound(
                code="H1",
                threshold=verdict.Ceiling(
                    name="tolerance", value=self.tolerance
                ),
            ),
            bars.Echo(code="H7"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Card(bars.Bars):
    """N2: any number the card states differs from its verdict.

    The rule is exact and decided by the reconciliation
    (`reconcile.Reconciler`); a release with no reconciliation is blocked,
    so `strict` defaults to True.
    """

    name = "card"
    ids = ("N2",)

    strict: bool = True

    def checks(self) -> tuple[bars.Bar, ...]:
        """The reconciliation's decision.

        Returns:
            One bar.
        """
        return (bars.Echo(code="N2"),)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """The release decision of the default gate set.

    Attributes:
        rulings: One per applicable gate, failures first.
        exempt: Gates that did not apply, with the reason.
    """

    rulings: tuple[bars.Ruling, ...]
    exempt: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        """Whether any ruling blocks release.

        Returns:
            True when one does.
        """
        return any(ruling.blocking for ruling in self.rulings)

    def encode(self) -> records.Layout:
        """The JSON mapping of the decision.

        Returns:
            `blocked`, the rulings and the exempt gates.
        """
        return {
            "blocked": self.blocked,
            "rulings": [ruling.encode() for ruling in self.rulings],
            "exempt": dict(self.exempt),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a decision written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The decision.
        """
        return cls(
            rulings=tuple(
                bars.Ruling.decode(r) for r in layout.get("rulings", ())
            ),
            exempt={
                str(k): str(v) for k, v in layout.get("exempt", {}).items()
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gates:
    """The default gate set and the opt-outs declared against it.

    Attributes:
        gates: One instance per gate.
        optouts: Declared opt-outs: gate name to the reason.
    """

    gates: tuple[bars.Gate, ...]
    optouts: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def configure(
        cls,
        variables: Mapping[str, object] | None = None,
        optouts: Mapping[str, str] | None = None,
    ) -> Self:
        """Every registered gate, its fields set from a flat mapping.

        The release layer passes the gate variables (`assurance.gates`)
        and the release facts (`served`, `published`, `claimed`) as one
        mapping, so this layer never imports the contracts. Each key sets
        the field of that name on every gate that declares one (`alpha`
        reaches both the calibration and the interval gates).

        Args:
            variables: Field name to value.
            optouts: Declared opt-outs: gate name to the reason.

        Returns:
            The gate set.

        Raises:
            InputError: When a key names no field of any gate, or an
                opt-out names no registered gate.
        """
        given = dict(variables or {})
        fields = {
            name: {f.name for f in dataclasses.fields(kind)}
            for name, kind in bars.Gate.registry.items()
        }
        unknown = sorted(set(given) - set().union(*fields.values()))
        if unknown:
            logger.debug("refused: gate variables %s", unknown)
            raise errors.InputError(
                f"no release gate reads {unknown}; known: "
                f"{sorted(set().union(*fields.values()))}"
            )
        overrides = [
            kind(**{k: v for k, v in given.items() if k in fields[name]})
            for name, kind in sorted(bars.Gate.registry.items())
        ]
        return cls.default(overrides, optouts)

    @classmethod
    def default(
        cls,
        overrides: Sequence[bars.Gate] = (),
        optouts: Mapping[str, str] | None = None,
    ) -> Self:
        """Every registered gate at its defaults, less what is overridden.

        Args:
            overrides: Configured gate instances; each replaces the default
                instance of its class.
            optouts: Declared opt-outs: gate name to the reason.

        Returns:
            The gate set.

        Raises:
            InputError: When an opt-out names no registered gate.
        """
        declared = dict(optouts or {})
        unknown = sorted(set(declared) - set(bars.Gate.registry))
        if unknown:
            logger.debug("refused: opt-out of unknown gates %s", unknown)
            raise errors.InputError(
                f"opt-out of unknown gates {unknown}; "
                f"known: {sorted(bars.Gate.registry)}"
            )
        configured = {gate.name: gate for gate in overrides}
        gates = tuple(
            configured.get(name) or kind()
            for name, kind in sorted(bars.Gate.registry.items())
        )
        return cls(gates=gates, optouts=declared)

    @staticmethod
    def waived(optouts: Mapping[str, str]) -> dict[str, str]:
        """The catalogue ids of opted-out gates, for the coverage matrix.

        Args:
            optouts: Gate name to the reason.

        Returns:
            Catalogue id to "gate <name>: <reason>", so each id's cells
            carry the opt-out (section 3.2: recorded in the matrix).

        Raises:
            InputError: When an opt-out names no registered gate.
        """
        unknown = sorted(set(optouts) - set(bars.Gate.registry))
        if unknown:
            logger.debug("refused: opt-out of unknown gates %s", unknown)
            raise errors.InputError(
                f"opt-out of unknown gates {unknown}; "
                f"known: {sorted(bars.Gate.registry)}"
            )
        return {
            code: f"gate {name}: {reason}"
            for name, reason in optouts.items()
            for code in bars.Gate.registry[name].ids
        }

    def rule(self, table: matrix.Matrix) -> Decision:
        """Applies every gate to the run's coverage matrix.

        Args:
            table: The coverage matrix.

        Returns:
            The decision: an opted-out gate is examined and recorded with
            its measured outcome but does not block.
        """
        rulings: list[bars.Ruling] = []
        exempt: dict[str, str] = {}
        for gate in self.gates:
            excuse = gate.exemption()
            if excuse:
                exempt[gate.name] = excuse
                continue
            found = gate.examine(table)
            reason = self.optouts.get(gate.name, "")
            if reason:
                found = dataclasses.replace(
                    found,
                    status=verdict.Status.OPTOUT,
                    reason=f"declared: {reason}; "
                    f"measured {found.measured.value}",
                    blocking=False,
                )
            rulings.append(found)
        rulings.sort(key=lambda ruling: (ruling.status.rank, ruling.gate))
        decision = Decision(rulings=tuple(rulings), exempt=exempt)
        logger.info(
            "release gates: blocked=%s (%d rulings, %d exempt)",
            decision.blocked,
            len(rulings),
            len(exempt),
        )
        return decision
