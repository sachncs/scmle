"""The default release gate set applied to a run's holistic assessment.

The holistic suite (`scmle.evaluation.holistic.assessment.Assessment`)
records every probe's verdict in the coverage matrix. `Gating` holds that
matrix and the gates of plan/research/ml_testing.md section 3.2, configured
from the release's own variables (`assurance.gates`, the fairness bars and
the release facts) and opt-outs, so the release rules with the variables the
user declared, whatever the suite ran with. Each ruling becomes release
findings: a gate that fails gives one finding per breached cell, naming the
gate, its variables with their values and the observed interval; an
unassessable gate warns unless it is strict; an opted-out gate is recorded
with its reason and its measured outcome, and never blocks. `Assurance` is
the gate record kept with the release verdict, so the card and the matrix
show the opt-outs and the claims the matrix supports.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

from scmle.contracts import records
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import verdict
from scmle.evaluation.release.finding import Finding
from scmle.evaluation.release.finding import Kind

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assurance:
    """The default gate set's record in the release verdict.

    Attributes:
        decision: The gates' rulings and the gates that did not apply.
        optouts: Declared gate opt-outs: gate name to the reason.
        claims: Axis name to whether the matrix supports a claim about
            it; an unassessable fairness cell refuses the fairness claim
            even where it does not block release.
    """

    decision: gates.Decision
    optouts: Mapping[str, str] = dataclasses.field(default_factory=dict)
    claims: Mapping[str, bool] = dataclasses.field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        """Whether any ruling blocks release.

        Returns:
            The decision's `blocked`.
        """
        return self.decision.blocked

    def encode(self) -> records.Layout:
        """The JSON mapping of the record.

        Returns:
            The decision's mapping (`blocked`, `rulings`, `exempt`) with the
            opt-outs and the claims, both in sorted key order.
        """
        return {
            **self.decision.encode(),
            "optouts": {key: self.optouts[key] for key in sorted(self.optouts)},
            "claims": {key: self.claims[key] for key in sorted(self.claims)},
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gating:
    """The configured default gate set and the matrix it rules on.

    Attributes:
        table: The run's coverage matrix.
        rules: The gate set, configured, with the declared opt-outs.
    """

    table: matrix.Matrix
    rules: gates.Gates

    @classmethod
    def configure(
        cls,
        table: matrix.Matrix,
        *,
        variables: Mapping[str, Any],
        optouts: Mapping[str, str],
        required: bool,
    ) -> "Gating":
        """The gate set for one release.

        Args:
            table: The run's coverage matrix.
            variables: Gate variables and release facts by gate field name
                (`gates.Gates.configure`).
            optouts: Declared gate opt-outs: gate name to the reason.
            required: Whether the user requires a fairness verdict; then an
                unassessable fairness gate blocks release (its `strict`).

        Returns:
            The gating.

        Raises:
            InputError: When a variable names no field of any gate, or an
                opt-out names no gate.
        """
        configured = gates.Gates.configure(variables, optouts)
        # `required` alone decides the fairness gate's strictness.
        names = {field.name for field in dataclasses.fields(gates.Fairness)} - {
            "strict"
        }
        fairness = gates.Fairness(
            **{key: value for key, value in variables.items() if key in names},
            strict=required,
        )
        return cls(
            table=table,
            rules=gates.Gates.default([*configured.gates, fairness], optouts),
        )

    def decide(self) -> gates.Decision:
        """Rules every gate on the matrix.

        Returns:
            The decision.
        """
        return self.rules.rule(self.table)

    def assurance(self) -> Assurance:
        """The gate record for the release verdict.

        Returns:
            The decision, the opt-outs and the claims each axis with cells
            supports.
        """
        return Assurance(
            decision=self.decide(),
            optouts=dict(self.rules.optouts),
            claims={
                axis.value: self.table.supports(axis)
                for axis in verdict.Axis
                if self.table.axis(axis)
            },
        )

    def findings(self) -> list[Finding]:
        """The release findings of every ruling.

        Returns:
            For each ruling, one finding per breached cell when the gate
            measured a failure, otherwise one finding for the ruling.
        """
        lookup = {gate.name: gate for gate in self.rules.gates}
        found: list[Finding] = []
        for ruling in self.decide().rulings:
            failed = ruling.measured is verdict.Status.FAIL
            cells = self.breaches(lookup[ruling.gate]) if failed else ()
            found.extend(self.breach(ruling, cell) for cell in cells)
            if not cells:
                found.append(self.summarize(ruling))
        logger.info(
            "default release gates: %d findings from %d gates",
            len(found),
            len(lookup),
        )
        return found

    def breaches(self, gate: bars.Gate) -> tuple[matrix.Cell, ...]:
        """The cells one gate fails on, each examined alone.

        Args:
            gate: A configured gate.

        Returns:
            Every cell of the matrix whose own one-cell matrix the gate
            fails, in reporting order.
        """
        return tuple(
            cell
            for cell in self.table.cells
            if gate.examine(
                dataclasses.replace(self.table, cells=(cell,))
            ).status
            is verdict.Status.FAIL
        )

    @staticmethod
    def variables(ruling: bars.Ruling) -> str:
        """The ruling's variables with their values.

        Args:
            ruling: A gate's ruling.

        Returns:
            "name=value" for each named bar, once per name, comma separated;
            "none" for a rule decided inside the probe.
        """
        named = {bar.name: bar.value for bar in ruling.thresholds}
        return (
            ", ".join(f"{name}={value:g}" for name, value in named.items())
            or "none"
        )

    @staticmethod
    def interval(cell: matrix.Cell) -> tuple[float, float] | None:
        """The interval a cell's verdict observed.

        Args:
            cell: A matrix cell.

        Returns:
            Its verdict's (low, high), the statistic for either missing
            bound; None when the verdict states no number.
        """
        found = cell.found
        if found is None:
            return None
        low = found.statistic if found.low is None else found.low
        high = found.statistic if found.high is None else found.high
        if low is None or high is None:
            return None
        return (min(low, high), max(low, high))

    def breach(self, ruling: bars.Ruling, cell: matrix.Cell) -> Finding:
        """The finding for one cell a gate failed on.

        Args:
            ruling: The gate's ruling (its status is `optout`, and its
                reason the declared one, when the failure is declared out
                and does not block).
            cell: The breached cell.

        Returns:
            A failed finding naming the gate, the cell's id, the variables
            and the observed interval.
        """
        observed = self.interval(cell)
        shown = (
            f"[{observed[0]:g}, {observed[1]:g}]"
            if observed is not None
            else cell.status.value
        )
        declared = f"; {ruling.reason}" if ruling.reason else ""
        return Finding(
            kind=Kind.GATE,
            name=f"{ruling.gate}.{cell.code}",
            passed=False,
            blocking=ruling.blocking,
            reason=(
                f"gate '{ruling.gate}' failed on {cell.code}: observed "
                f"{shown} against {self.variables(ruling)}{declared}"
            ),
            observed=None if observed is not None else cell.status.value,
            expected=self.variables(ruling),
            interval=observed,
        )

    def summarize(self, ruling: bars.Ruling) -> Finding:
        """The finding for a ruling with no breached cell.

        A pass is a blocking gate that passed; an unassessable gate warns
        unless it is strict; an opted-out gate never blocks and passes
        only when it measured a pass.

        Args:
            ruling: A gate's ruling.

        Returns:
            The finding.
        """
        detail = f": {ruling.reason}" if ruling.reason else ""
        return Finding(
            kind=Kind.GATE,
            name=ruling.gate,
            passed=ruling.measured is verdict.Status.PASS,
            blocking=ruling.blocking or ruling.status is verdict.Status.PASS,
            reason=f"gate '{ruling.gate}' {ruling.status.value}{detail}",
            observed=ruling.measured.value,
            expected=self.variables(ruling),
        )
