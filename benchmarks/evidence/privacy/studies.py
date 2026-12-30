"""The registered C18 studies, built from `acceptance.toml` and decided.

docs/preregistration/c18.md registers four membership studies (M1 to M4,
decided by the shared `detect` floor and `alarm` ceiling), seven
deterministic studies (D1, D2, D4 to D8, decided exactly against
`C18_tolerance`), the recognizer recall D3 and a dose curve that decides
nothing. `Roster` builds them; `Claim` runs them and returns a `Report`,
failures first.
"""

import dataclasses
import logging
import math
from typing import ClassVar

from benchmarks import acceptance
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from benchmarks.evidence.privacy import plants
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import attribute
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import pii
from scmle.evaluation.privacy import quantile
from scmle.evaluation.privacy import release

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """One registered study.

    Attributes:
        name: The registration's label, such as "M1" or "D6".
        ids: The catalogue ids it tests.
        family: The family at its stated effect (planted).
        probe: The probe class.
        exact: Whether it is decided exactly (deterministic) rather than
            by the Clopper-Pearson bars.
    """

    name: str
    ids: tuple[str, ...]
    family: families.Family
    probe: type[probe.Probe]
    exact: bool


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One decided study.

    Attributes:
        plan: The registered study.
        result: Both arms' tallies.
        tolerance: Misses or false flags an exact study allows.
    """

    plan: Plan
    result: arms.Result
    tolerance: int

    @property
    def delivered(self) -> bool:
        """Whether the generator planted what the study states.

        c18.md, What counts as a failure: a positive arm whose problems'
        mean realised effect falls below the stated effect fails, and so
        does one with no realised effect to check.

        Returns:
            True when the positive arm's mean realised effect is at least
            its stated effect (to a rounding margin).
        """
        planted = self.result.planted
        if planted.realised is None:
            return False
        return planted.realised >= planted.effect or math.isclose(
            planted.realised, planted.effect
        )

    @property
    def passed(self) -> bool:
        """Whether both arms pass by the registered rule.

        Returns:
            False when the generator did not deliver the stated effect;
            else the Clopper-Pearson decision for a statistical study and,
            for an exact one, misses and alarms each at most `tolerance`.
        """
        if not self.delivered:
            return False
        if not self.plan.exact:
            return self.result.passed
        planted, clean = self.result.planted, self.result.clean
        misses = planted.seeds - planted.hits
        return misses <= self.tolerance and clean.hits <= self.tolerance

    def encode(self) -> dict[str, object]:
        """The row as a JSON-ready mapping.

        Returns:
            The study's label, ids, rule, both tallies, whether the
            generator delivered the stated effect, and `passed`.
        """
        return {
            "study": self.plan.name,
            "ids": list(self.plan.ids),
            "rule": "exact" if self.plan.exact else "clopper-pearson",
            **self.result.encode(),
            "delivered": self.delivered,
            "passed": self.passed,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recall:
    """D3: the scan's recognizer recall on the planted values.

    Attributes:
        planted: Personal values planted over the positive seeds.
        counted: Of those, cells the scan's `note` unit counted as hits.
        flagged: Hits in the twins' `note` units (all filler).
        cells: Twin `note` cells scanned.
        errors: Problems on which the scan raised or gave no `note` unit.
    """

    planted: int
    counted: int
    flagged: int
    cells: int
    errors: int

    @property
    def passed(self) -> bool:
        """Whether every planted value is counted and no filler is.

        Returns:
            True when recall is exact and the twins have no hit.
        """
        return (
            self.counted == self.planted
            and self.flagged == 0
            and self.errors == 0
        )

    def encode(self) -> dict[str, object]:
        """The recall as a JSON-ready mapping.

        Returns:
            Every count and `passed`.
        """
        return {
            "study": "D3",
            "ids": ["G20"],
            "planted": self.planted,
            "counted": self.counted,
            "flagged": self.flagged,
            "cells": self.cells,
            "errors": self.errors,
            "passed": self.passed,
        }


class Roster:
    """Builds the registered studies from the `acceptance.toml` variables.

    Attributes:
        variables: The loaded variables.
        curve: The advantages of the dose curve (c18.md, Membership
            studies: 0.10, 0.20 and 0.40 around the deciding 0.30),
            reported and deciding nothing.
        attacks: The membership studies' labels, ids and probes.
    """

    curve: ClassVar[tuple[float, ...]] = (0.10, 0.20, 0.40)
    attacks: ClassVar[tuple[tuple[str, str, type[probe.Probe]], ...]] = (
        ("M1", "G1", membership.Loss),
        ("M2", "G3", membership.Shadow),
        ("M3", "G6", quantile.Quantile),
        ("M4", "G10", attribute.Inference),
    )

    def __init__(self, variables: dict[str, acceptance.Variable]) -> None:
        """Holds the variables.

        Args:
            variables: As returned by `acceptance.load`.
        """
        self.variables = variables

    def value(self, name: str) -> float:
        """One C18 variable's value.

        Args:
            name: The variable's word after `C18_`.

        Returns:
            Its value.
        """
        return self.variables[f"C18_{name}"].value

    def memorizer(self, advantage: float) -> families.Family:
        """The membership family at an advantage, `C18_rows` rows.

        Args:
            advantage: The stated membership advantage.

        Returns:
            The planted `Memorizing` record.
        """
        rows = int(self.value("rows"))
        return families.Memorizing(effect=advantage, rows=rows)

    def membership(self) -> list[Plan]:
        """M1 to M4 at `C18_advantage`.

        Returns:
            The four statistical studies.
        """
        family = self.memorizer(self.value("advantage"))
        return [
            Plan(
                name=name, ids=(ident,), family=family, probe=kind, exact=False
            )
            for name, ident, kind in self.attacks
        ]

    def deterministic(self) -> list[Plan]:
        """D1, D2 and D4 to D8.

        Returns:
            The exact studies, in registration order.
        """
        found = [
            ("D1", "G20", plants.Noted(effect=self.value("sparse")), pii.Scan),
            ("D2", "G20", plants.Noted(effect=self.value("rate")), pii.Scan),
            ("D4", "G20", plants.Keyed(effect=1.0), pii.Scan),
            ("D5", "G20", plants.Echoing(effect=self.value("echo")), pii.Scan),
            (
                "D6",
                "G21",
                plants.Exposed(effect=self.value("unique")),
                release.Anonymity,
            ),
            (
                "D7",
                "G21",
                plants.Exposed(effect=self.value("boundary")),
                release.Anonymity,
            ),
            ("D8", "G21", plants.Homogeneous(effect=1.0), release.Diversity),
        ]
        return [
            Plan(name=name, ids=(ident,), family=family, probe=kind, exact=True)
            for name, ident, family, kind in found
        ]

    def doses(self) -> list[Plan]:
        """The dose curve: M1 to M4 at each `curve` advantage.

        Returns:
            One study per probe and advantage, labelled `<M>@<advantage>`.
        """
        return [
            Plan(
                name=f"{name}@{advantage:.2f}",
                ids=(ident,),
                family=self.memorizer(advantage),
                probe=kind,
                exact=False,
            )
            for advantage in self.curve
            for name, ident, kind in self.attacks
        ]

    def recalled(self) -> list[families.Family]:
        """The D3 families: D1's and D2's planted `Noted` records.

        Returns:
            The two records.
        """
        return [
            plants.Noted(effect=self.value("sparse")),
            plants.Noted(effect=self.value("rate")),
        ]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Every C18 outcome of one run.

    Attributes:
        stream: The stream label the seeds came from.
        seeds: Seeds per arm.
        rows: The deciding studies, failures first.
        recall: D3.
        curve: The dose curve's positive-arm tallies (deciding nothing).
        presidio: Whether presidio_analyzer was importable.
    """

    stream: str
    seeds: int
    rows: tuple[Row, ...]
    recall: Recall
    curve: tuple[arms.Tally, ...]
    presidio: bool

    @property
    def passed(self) -> bool:
        """Whether C18 holds: every deciding row and D3 pass.

        Returns:
            True when all pass (an intersection-union claim).
        """
        return self.recall.passed and all(r.passed for r in self.rows)

    def encode(self) -> dict[str, object]:
        """The report as a JSON-ready mapping, failures first.

        Returns:
            The stream, seed count, failing then passing rows, D3, the
            dose curve and `passed`.
        """
        failed = [r.encode() for r in self.rows if not r.passed]
        held = [r.encode() for r in self.rows if r.passed]
        return {
            "claim": "C18",
            "stream": self.stream,
            "seeds": self.seeds,
            "passed": self.passed,
            "failures": [r["study"] for r in failed]
            + ([] if self.recall.passed else ["D3"]),
            "presidio": "ran" if self.presidio else "unavailable",
            "rows": failed + held,
            "recall": self.recall.encode(),
            "curve": [t.encode() for t in self.curve],
        }


class Claim:
    """Runs every registered C18 study on one stream.

    Attributes:
        stream: The named seed stream.
        seeds: Seeds per arm.
        variables: The `acceptance.toml` variables.
        roster: The studies.
    """

    def __init__(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable] | None = None,
    ) -> None:
        """Holds the stream, the seed count and the variables.

        Args:
            stream: The named seed stream.
            seeds: Seeds per arm.
            variables: As returned by `acceptance.load`; read when None.
        """
        self.stream = stream
        self.seeds = seeds
        self.variables = acceptance.load() if variables is None else variables
        self.roster = Roster(self.variables)

    def study(self, plan: Plan) -> arms.Study:
        """The paired study of one plan.

        Args:
            plan: The registered study.

        Returns:
            The study at this run's stream and seed count.
        """
        return arms.Study(
            family=plan.family,
            probe=plan.probe,
            stream=self.stream,
            seeds=self.seeds,
        )

    def decide(self, plan: Plan) -> Row:
        """Runs both arms of one study.

        Args:
            plan: The registered study.

        Returns:
            The decided row.
        """
        logger.info("study %s (%s)", plan.name, plan.probe.__name__)
        return Row(
            plan=plan,
            result=self.study(plan).run(self.variables),
            tolerance=int(self.roster.value("tolerance")),
        )

    def dose(self, plan: Plan) -> arms.Tally:
        """Runs the positive arm of one dose-curve study.

        Args:
            plan: The dose study.

        Returns:
            Its tally.
        """
        logger.info("dose %s", plan.name)
        planted = self.study(plan).arms()[0]
        return planted.run(self.variables)

    def scanned(self, family: families.Family, index: int) -> tuple[int, int]:
        """The `note` unit's hits and cells on one seed of a family.

        Args:
            family: A `Noted` record (planted or twin).
            index: The seed's index.

        Returns:
            Hits and cells of the `note` unit.

        Raises:
            LookupError: When the scan reports no `note` unit.
        """
        problem = family.build(self.stream.seed(family.name, index))
        layout = pii.Scan().compute(problem.inputs())
        units = verdict.Verdict.decode(layout).detail.get("units", [])
        for unit in units:
            if unit["unit"] == "note":
                return int(unit["hits"]), int(unit["cells"])
        raise LookupError("the scan reported no note unit")

    def recall(self) -> Recall:
        """D3 over D1's and D2's seeds, planted and twin.

        The planted count is fixed by construction, `round(effect *
        cells)` per seed over both halves.

        Returns:
            The pooled counts.
        """
        planted = counted = flagged = cells = errors = 0
        for family in self.roster.recalled():
            count = round(family.effect * 2 * family.rows)
            for index in range(self.seeds):
                planted += count
                try:
                    hits, ignored = self.scanned(family, index)
                    alarms, scanned = self.scanned(family.twin(), index)
                except Exception as caught:  # noqa: BLE001 -- handled: a scan that raises is counted in `errors` against D3, never dropped
                    logger.warning(
                        "recall scan raised %s on seed %d",
                        type(caught).__name__,
                        index,
                    )
                    errors += 1
                    continue
                counted += hits
                flagged += alarms
                cells += scanned
        return Recall(
            planted=planted,
            counted=counted,
            flagged=flagged,
            cells=cells,
            errors=errors,
        )

    def run(self, curve: bool = True) -> Report:
        """Runs every deciding study, D3 and (unless off) the dose curve.

        Args:
            curve: Whether to run the dose curve.

        Returns:
            The report.
        """
        plans = self.roster.membership() + self.roster.deterministic()
        rows = tuple(self.decide(plan) for plan in plans)
        doses = self.roster.doses() if curve else []
        return Report(
            stream=self.stream.label,
            seeds=self.seeds,
            rows=rows,
            recall=self.recall(),
            curve=tuple(self.dose(plan) for plan in doses),
            presidio=pii.Presidio.load() is not None,
        )
