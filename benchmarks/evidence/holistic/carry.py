"""Real probes on planted problems, laid into a matrix (Part B).

docs/preregistration/c20.md, Population, Part B. Each project draws
`C20_families` of the seven registered pairings, builds each family's
problem from its own seed (planted on the positive arm, the clean twin on
the negative arm, same seed), runs the probe's `compute` and lays the
verdicts into a matrix whose registry and requirement are the probes run.
A probe that raises records nothing. The `carry` row checks the matrix
against the verdicts; the refusal rows are reported, not deciding.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import ClassVar

import numpy

from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.contracts import tasks
from scmle.evaluation.adversarial import noise
from scmle.evaluation.behaviour import invariance
from scmle.evaluation.calibration import sweep
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.stress import drift
from scmle.explainability import sanity

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pairing:
    """One registered family, its effect and the probe run on it.

    Attributes:
        family: The family's registered name.
        effect: The stated effect, in the family's unit.
        probe: The probe class.
    """

    family: str
    effect: float
    probe: type[probe.Probe]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Carried:
    """One end-to-end project on one arm.

    Attributes:
        index: The project's index.
        planted: Whether this is the positive arm.
        pairings: The pairings drawn.
        verdicts: Recorded verdicts by probe name.
        errors: Probe names that raised, with the exception's type.
        table: The matrix of the verdicts.
    """

    index: int
    planted: bool
    pairings: tuple[Pairing, ...]
    verdicts: Mapping[str, verdict.Verdict]
    errors: Mapping[str, str]
    table: matrix.Matrix

    @property
    def refused(self) -> bool:
        """Whether N1 refuses the project.

        Returns:
            True when the matrix outcome fails.
        """
        return self.table.outcome().status is verdict.Status.FAIL

    def statuses(self) -> dict[str, str]:
        """Each pairing's outcome, for the stored record.

        Returns:
            Family name to the verdict's status, or `error`.
        """
        return {
            pairing.family: (
                "error"
                if pairing.probe.name in self.errors
                else self.verdicts[pairing.probe.name].status.value
            )
            for pairing in self.pairings
        }

    def defects(self) -> list[str]:
        """Where the matrix does not carry the verdicts (the `carry` row).

        Returns:
            Defect labels: a cell whose status or reason differs from its
            verdict, a probe that raised without a skipped cell and a
            reason, or an N1 outcome that is not "refused exactly when
            some cell is not a pass".
        """
        cells = {(cell.code, cell.name): cell for cell in self.table.cells}
        found = []
        for pairing in self.pairings:
            name = pairing.probe.name
            recorded = self.verdicts.get(name)
            for code in pairing.probe.ids:
                cell = cells.get((code, name))
                label = f"{code}/{name}"
                if cell is None:
                    found.append(f"absent:{label}")
                elif recorded is None:
                    if (
                        cell.status is not verdict.Status.SKIPPED
                        or not cell.reason.strip()
                    ):
                        found.append(f"error:{label}")
                elif (
                    cell.status is not recorded.status
                    or cell.reason != recorded.reason
                ):
                    found.append(f"status:{label}")
        refused = sorted(
            f"{cell.code}:{cell.status.value}"
            for cell in self.table.cells
            if cell.status is not verdict.Status.PASS
        )
        outcome = self.table.outcome()
        stated = sorted(str(d) for d in outcome.detail.get("defects", []))
        want = verdict.Status.FAIL if refused else verdict.Status.PASS
        if outcome.status is not want or stated != refused:
            found.append("outcome")
        return found

    def encode(self) -> dict[str, object]:
        """The project's record.

        Returns:
            Index, arm, outcomes per pairing, errors and the refusal.
        """
        return {
            "index": self.index,
            "planted": self.planted,
            "statuses": self.statuses(),
            "errors": dict(self.errors),
            "refused": self.refused,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Carrier:
    """Draws and runs the end-to-end projects of one stream.

    Attributes:
        stream: The named seed stream.
        count: Pairings per project (`C20_families`).
        pairings: The seven registered pairings (c20.md, Part B).
        task: The task of every planted family's problem (each draws a
            binary label).
    """

    task: ClassVar[tasks.Task] = tasks.Task.BINARY

    pairings: ClassVar[tuple[Pairing, ...]] = (
        Pairing(family="biased", effect=0.3, probe=audit.Parity),
        Pairing(family="shifted", effect=1.0, probe=drift.Features),
        Pairing(family="attackable", effect=0.3, probe=noise.Noise),
        Pairing(family="memorizing", effect=0.3, probe=membership.Loss),
        Pairing(family="shortcut", effect=0.95, probe=invariance.Invariance),
        Pairing(family="miscalibrated", effect=0.08, probe=sweep.Sweep),
        Pairing(family="unfaithful", effect=1.0, probe=sanity.Randomization),
    )

    stream: streams.Stream
    count: int

    def draw(self, index: int) -> tuple[Pairing, ...]:
        """The pairings of one project, without replacement.

        Args:
            index: The project's index.

        Returns:
            `count` pairings, in registered order.
        """
        rng = numpy.random.default_rng(self.stream.seed("carry", index))
        chosen = rng.choice(len(self.pairings), size=self.count, replace=False)
        return tuple(self.pairings[int(i)] for i in sorted(chosen))

    def pair(self, index: int) -> tuple[Carried, Carried]:
        """Both arms of one project.

        Args:
            index: The project's index.

        Returns:
            The positive arm and the clean twin.
        """
        chosen = self.draw(index)
        return self.run(index, chosen, planted=True), self.run(
            index, chosen, planted=False
        )

    def run(
        self, index: int, chosen: tuple[Pairing, ...], *, planted: bool
    ) -> Carried:
        """Runs one arm's probes and builds its matrix.

        Args:
            index: The project's index.
            chosen: The pairings.
            planted: Whether to plant the defects.

        Returns:
            The arm's project.
        """
        verdicts: dict[str, verdict.Verdict] = {}
        errors: dict[str, str] = {}
        for pairing in chosen:
            kind = families.Family.registry[pairing.family]
            family = kind(effect=pairing.effect, planted=planted)
            seed = self.stream.seed("carry", index, pairing.family)
            try:
                problem = family.build(seed)
                instance = family.probe(pairing.probe, problem)
                layout = instance.compute(problem.inputs())
                verdicts[pairing.probe.name] = verdict.Verdict.decode(layout)
            except Exception as caught:  # noqa: BLE001 -- handled: a probe that raises records nothing and must show as a skipped cell (c20.md, Exclusions)
                logger.warning(
                    "probe %s raised %s on %s project %d",
                    pairing.probe.__name__,
                    type(caught).__name__,
                    pairing.family,
                    index,
                )
                errors[pairing.probe.name] = type(caught).__name__
        registry = {
            code: [pairing.probe]
            for pairing in chosen
            for code in pairing.probe.ids
        }
        task = self.task
        needs = {
            code: pairing.probe.axis
            for pairing in chosen
            for code in pairing.probe.ids
        }
        table = matrix.Matrix.build(
            verdicts,
            task=task,
            requirement=matrix.Requirement(task=task, needs=needs),
            registry=registry,
        )
        return Carried(
            index=index,
            planted=planted,
            pairings=chosen,
            verdicts=verdicts,
            errors=errors,
            table=table,
        )
