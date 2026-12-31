"""Real probes on planted problems, run through the holistic suite (Part B).

docs/preregistration/c20.md, Population, Part B, and Amendment 1. Each
project draws `C20_families` of the seven registered pairings and builds
each family's problem from its own seed (planted on the positive arm, the
clean twin on the negative arm, same seed). Each probe runs through the
product's suite (`assessment.Assessment.conduct`, a lineup holding only
that probe); the verdicts are laid into a matrix whose registry and
requirement are the probes run, and the arm's assessment is written to a
run directory with the product's Card v3 and run report (`folder`). The
rows read the verdicts and the matrix back from that directory. An
exception that escapes the suite records nothing; the suite records a
probe's own exception as an unassessable verdict with reason
`error: <type>`. The `carry` row checks the matrix against the verdicts;
the refusal rows and what the card and report print are reported, not
deciding.
"""

from collections.abc import Mapping
import dataclasses
import logging
import pathlib
import tempfile
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from benchmarks.evidence.holistic import folder
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import problems
from benchmarks.evidence.planted import streams
from scmle.contracts import tasks
from scmle.evaluation.adversarial import noise
from scmle.evaluation.behaviour import invariance
from scmle.evaluation.calibration import sweep
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.stress import drift
from scmle.explainability import sanity

logger = logging.getLogger(__name__)

# Seconds the suite grants each pairing's probe. Derivation: the
# registered design ran every probe without a deadline; one hour is far
# above the slowest pairing at smoke size (H7, under a minute), so the
# deadline never binds and the suite runs the registered probes unchanged.
ALLOWANCE = 3600.0
# The reason prefix the suite gives a probe whose own code raised
# (`assessment.Session.run`).
ERROR = "error: "
# The config section that hands a planted explainer to `Blended`.
SECTION = "planted"


class Blended(sanity.Randomization):
    """H7 given the unfaithful family's planted explainer through the suite.

    The suite builds each probe from the config sections
    (`Diagnostic.configure`); this subclass, which declares no ids and so
    is not registered, reads the problem's explainer (`models.Blend`) from
    the `planted` section, as `families.Unfaithful.probe` hands it to H7
    outside the suite.
    """

    @classmethod
    def configure(cls, sections: Mapping[str, Mapping[str, Any]]) -> Self:
        """H7 at its defaults with the planted explainer.

        Args:
            sections: Config section name to its fields.

        Returns:
            The probe, its explainer the `planted` section's.
        """
        built = super().configure(sections)
        built.explainer = (sections.get(SECTION) or {}).get("explainer")
        return built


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
        printed: The card and report the arm's run directory holds.
    """

    index: int
    planted: bool
    pairings: tuple[Pairing, ...]
    verdicts: Mapping[str, verdict.Verdict]
    errors: Mapping[str, str]
    table: matrix.Matrix
    printed: folder.Printed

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

    def shown(self) -> list[str]:
        """Where the card or the report disagrees with the run's files.

        Returns:
            `folder.Printed.defects` labels (reported, not deciding).
        """
        return self.printed.defects(self.verdicts, self.table)

    def encode(self) -> dict[str, object]:
        """The project's record.

        Returns:
            Index, arm, outcomes per pairing, errors, the refusal and the
            card and report labels.
        """
        return {
            "index": self.index,
            "planted": self.planted,
            "statuses": self.statuses(),
            "errors": dict(self.errors),
            "refused": self.refused,
            "printed": self.shown(),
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
        Pairing(family="unfaithful", effect=1.0, probe=Blended),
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

    def conduct(
        self, pairing: Pairing, problem: problems.Problem
    ) -> verdict.Verdict:
        """Runs one pairing's probe through the holistic suite.

        Args:
            pairing: The pairing.
            problem: The family's problem.

        Returns:
            The verdict the suite recorded under the probe's name.
        """
        kind = pairing.probe
        lineup = assessment.Lineup(
            registry={code: [kind] for code in kind.ids},
            sections={SECTION: {"explainer": problem.explainer}},
        )
        found = assessment.Assessment.conduct(
            problem.inputs(), allowance=ALLOWANCE, lineup=lineup
        )
        return found.verdicts[kind.name]

    def run(
        self, index: int, chosen: tuple[Pairing, ...], *, planted: bool
    ) -> Carried:
        """Runs one arm's probes through the suite and stores the run.

        Args:
            index: The project's index.
            chosen: The pairings.
            planted: Whether to plant the defects.

        Returns:
            The arm's project, its verdicts, matrix, card and report read
            back from the arm's run directory.
        """
        verdicts: dict[str, verdict.Verdict] = {}
        errors: dict[str, str] = {}
        for pairing in chosen:
            kind = families.Family.registry[pairing.family]
            seed = self.stream.seed("carry", index, pairing.family)
            name = pairing.probe.name
            try:
                family = kind(effect=pairing.effect, planted=planted)
                found = self.conduct(pairing, family.build(seed))
            except Exception as caught:  # noqa: BLE001 -- handled: an exception that escapes the suite records nothing and must show as a skipped cell (c20.md, Exclusions)
                logger.warning(
                    "suite raised %s for %s on %s project %d",
                    type(caught).__name__,
                    pairing.probe.__name__,
                    pairing.family,
                    index,
                )
                errors[name] = type(caught).__name__
                continue
            verdicts[name] = found
            if found.reason.startswith(ERROR):
                errors[name] = found.reason.removeprefix(ERROR)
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
            registry={
                code: [pairing.probe]
                for pairing in chosen
                for code in pairing.probe.ids
            },
        )
        assessed = assessment.Assessment.settle(
            verdicts=verdicts,
            table=table,
            reconciliation=None,
            variables={},
            waivers={},
            optouts={},
            elapsed=0.0,
        )
        arm = "planted" if planted else "clean"
        with tempfile.TemporaryDirectory(prefix="c20-") as directory:
            run = folder.Folder(
                directory=pathlib.Path(directory),
                name=f"{self.stream.label}-{index}-{arm}",
            )
            run.write(assessed)
            names = tuple(pairing.probe.name for pairing in chosen)
            return Carried(
                index=index,
                planted=planted,
                pairings=chosen,
                verdicts=run.verdicts(names),
                errors=errors,
                table=run.table(),
                printed=folder.Printed(card=run.read(), page=run.render()),
            )
