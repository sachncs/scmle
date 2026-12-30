"""Planted projects at the verdict level, each with its clean twin (Part A).

docs/preregistration/c20.md, Population, Part A. One seed draws a task and
one outcome per registered probe class covering it (a planted failure, an
omission, a budget skip, a truncation, an unassessable verdict or a pass),
the verdicts of probes that do not cover the task, the declared opt-outs,
an unregistered verdict and an unregistered required id. Every random
number is drawn once into a `Plan`, so the planted project and its clean
twin read the same draws and differ only in the outcomes the twin turns
into passes.
"""

from collections.abc import Mapping
import dataclasses
import enum
import logging
from typing import ClassVar

import numpy

from benchmarks.evidence.holistic import catalogue
from benchmarks.evidence.planted import streams
from scmle.contracts import tasks
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Outcome(enum.StrEnum):
    """What a covering probe recorded in a planted project."""

    PASS = "pass"
    FAIL = "fail"
    OMITTED = "omitted"
    SKIPPED = "skipped"
    TRUNCATED = "truncated"
    UNASSESSABLE = "unassessable"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Draw:
    """The random numbers one probe's verdict is built from.

    Attributes:
        outcome: The planted outcome (covering probes).
        recorded: Whether a non-covering probe records a verdict.
        low: Lower bound of a passed interval, below the bar.
        high: Lower bound of a failed interval, above the bar.
        width: Half-width of the interval.
        stated: Whether a family member states a p-value.
        small: The p-value of a failure.
        large: The p-value of any other measured verdict.
        done: Units finished before a truncation.
    """

    outcome: Outcome
    recorded: bool
    low: float
    high: float
    width: float
    stated: bool
    small: float
    large: float
    done: int


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """Every draw of one project.

    Attributes:
        index: The project's index in the stream.
        seed: Its seed.
        task: The task.
        draws: Probe name to its draw.
        optouts: Catalogue id to the declared reason.
        unlisted: The unregistered verdict's draw, None when not drawn.
        axis: The unregistered verdict's axis.
        extra: Whether the requirement holds the unregistered id.
    """

    index: int
    seed: int
    task: tasks.Task
    draws: Mapping[str, Draw]
    optouts: Mapping[str, str]
    unlisted: Draw | None
    axis: verdict.Axis
    extra: bool


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Project:
    """One project's recorded verdicts and what was planted in it.

    Attributes:
        index: The project's index in the stream.
        seed: Its seed.
        task: The task.
        clean: Whether this is the clean twin.
        verdicts: Recorded verdicts by probe name.
        optouts: Declared opt-outs by catalogue id.
        requirement: The required cells.
        planted: Probe names whose verdict is a planted failure.
        omitted: Covering probe names that recorded nothing.
    """

    index: int
    seed: int
    task: tasks.Task
    clean: bool
    verdicts: Mapping[str, verdict.Verdict]
    optouts: Mapping[str, str]
    requirement: matrix.Requirement
    planted: tuple[str, ...]
    omitted: tuple[str, ...]

    def realised(self) -> dict[str, object]:
        """What the project carries, for the stored record.

        Returns:
            Task, planted failures, omissions, opt-outs and the status
            count of the recorded verdicts.
        """
        statuses: dict[str, int] = {}
        for found in self.verdicts.values():
            statuses[found.status.value] = (
                statuses.get(found.status.value, 0) + 1
            )
        return {
            "task": self.task.value,
            "planted": list(self.planted),
            "omitted": list(self.omitted),
            "optouts": sorted(self.optouts),
            "required": len(self.requirement.needs),
            "statuses": dict(sorted(statuses.items())),
        }


class Recorder:
    """Builds the verdict a probe records for a planted outcome.

    Attributes:
        bar: The `Ceiling` every planted verdict is held to.
        units: Units planned for a truncated verdict.
    """

    bar: ClassVar[verdict.Ceiling] = verdict.Ceiling(name="bar", value=0.1)
    units: ClassVar[int] = 400

    def verdict(
        self, member: type[probe.Probe], outcome: Outcome, draw: Draw
    ) -> verdict.Verdict:
        """The verdict a registered probe records for an outcome.

        Args:
            member: The probe class.
            outcome: The outcome (never `OMITTED`).
            draw: The probe's draw.

        Returns:
            The verdict, with the class's declarations.
        """
        return self.state(
            outcome,
            draw,
            ids=member.ids,
            axis=member.axis,
            cost=member.cost,
            family=member.family,
            correction=member.correction,
            citations=member.citations,
        )

    def state(
        self,
        outcome: Outcome,
        draw: Draw,
        *,
        ids: tuple[str, ...],
        axis: verdict.Axis,
        cost: verdict.Cost,
        family: str,
        correction: verdict.Correction,
        citations: tuple[str, ...],
    ) -> verdict.Verdict:
        """Builds a verdict of one outcome from its draw.

        Args:
            outcome: The outcome (never `OMITTED`).
            draw: The draw.
            ids: Catalogue ids.
            axis: The axis.
            cost: The cost class.
            family: The multiplicity family.
            correction: Its correction.
            citations: Reference numbers.

        Returns:
            The verdict: a measured outcome holds an interval on the
            failing or passing side of `bar`, the others a reason.
        """
        status = verdict.Status(outcome.value)
        base = verdict.Verdict(
            status=status,
            ids=ids,
            axis=axis,
            cost=cost,
            family=family,
            correction=correction,
            citations=citations,
        )
        if not status.available:
            reason = (
                "budget: needs about 2.00 s, 0.10 s left"
                if status is verdict.Status.SKIPPED
                else "planted: a group is under the power rule"
            )
            return dataclasses.replace(base, reason=reason)
        low = draw.high if status is verdict.Status.FAIL else draw.low
        detail: dict[str, object] = {}
        if family and draw.stated:
            failed = status is verdict.Status.FAIL
            detail["pvalue"] = draw.small if failed else draw.large
        reason = ""
        if status is verdict.Status.TRUNCATED:
            reason = f"deadline reached after {draw.done} of {self.units} units"
            detail.update(done=draw.done, planned=self.units)
        return dataclasses.replace(
            base,
            statistic=low + draw.width,
            low=low,
            high=low + 2 * draw.width,
            threshold=self.bar,
            reason=reason,
            detail=detail,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Generator:
    """Draws planted projects and their twins from one stream.

    Attributes:
        catalogue: The registry snapshot.
        stream: The named seed stream.
        shares: Chance of each outcome of a covering probe (c20.md).
        recording: Chance a non-covering probe records an unassessable
            verdict.
        optout: Chance each catalogue id is declared opted out.
        unlisted: Chance of an unregistered verdict.
        extra: Chance of an unregistered required id.
        stating: Chance a family member states a p-value.
        name: The unregistered verdict's probe name.
        codes: The unregistered verdict's and required id's catalogue ids.
    """

    shares: ClassVar[tuple[tuple[Outcome, float], ...]] = (
        (Outcome.PASS, 0.64),
        (Outcome.FAIL, 0.10),
        (Outcome.OMITTED, 0.08),
        (Outcome.SKIPPED, 0.06),
        (Outcome.TRUNCATED, 0.06),
        (Outcome.UNASSESSABLE, 0.06),
    )
    recording: ClassVar[float] = 0.5
    optout: ClassVar[float] = 0.05
    unlisted: ClassVar[float] = 0.5
    extra: ClassVar[float] = 0.5
    stating: ClassVar[float] = 0.9
    name: ClassVar[str] = "unlisted"
    codes: ClassVar[tuple[str, str]] = ("X1", "X2")

    catalogue: catalogue.Catalogue
    stream: streams.Stream

    def plan(self, index: int) -> Plan:
        """Draws every random number of one project.

        Args:
            index: The project's index.

        Returns:
            The plan; at least one covering probe fails and one is
            omitted.
        """
        seed = self.stream.seed("project", index)
        rng = numpy.random.default_rng(seed)
        task = list(tasks.Task)[int(rng.integers(len(tasks.Task)))]
        draws = {name: self.draw(rng) for name in sorted(self.catalogue.probes)}
        covering = [
            name
            for name, member in self.catalogue.probes.items()
            if task in member.tasks
        ]
        draws = self.ensure(draws, sorted(covering), rng)
        optouts = {
            code: "planted opt-out: declared out of scope"
            for code in self.catalogue.registry
            if rng.random() < self.optout
        }
        unlisted = self.draw(rng) if rng.random() < self.unlisted else None
        axes = list(verdict.Axis)
        axis = axes[int(rng.integers(len(axes)))]
        return Plan(
            index=index,
            seed=seed,
            task=task,
            draws=draws,
            optouts=optouts,
            unlisted=unlisted,
            axis=axis,
            extra=bool(rng.random() < self.extra),
        )

    def draw(self, rng: numpy.random.Generator) -> Draw:
        """The draw of one probe.

        Args:
            rng: The project's generator.

        Returns:
            The draw.
        """
        outcomes = [pair[0] for pair in self.shares]
        chances = [pair[1] for pair in self.shares]
        return Draw(
            outcome=outcomes[int(rng.choice(len(outcomes), p=chances))],
            recorded=bool(rng.random() < self.recording),
            low=float(rng.uniform(0.0, Recorder.bar.value)),
            high=float(rng.uniform(Recorder.bar.value + 1e-3, 0.3)),
            width=float(rng.uniform(0.005, 0.05)),
            stated=bool(rng.random() < self.stating),
            small=float(rng.uniform(0.0, 0.05)),
            large=float(rng.uniform(0.0, 1.0)),
            done=int(rng.integers(1, Recorder.units)),
        )

    def ensure(
        self,
        draws: dict[str, Draw],
        covering: list[str],
        rng: numpy.random.Generator,
    ) -> dict[str, Draw]:
        """Turns drawn passes into a failure and an omission when missing.

        Args:
            draws: Probe name to its draw.
            covering: The covering probe names, sorted.
            rng: The project's generator.

        Returns:
            The draws, with at least one failure and one omission among
            the covering probes.
        """
        found = dict(draws)
        for outcome in (Outcome.FAIL, Outcome.OMITTED):
            if any(found[name].outcome is outcome for name in covering):
                continue
            passes = [
                name for name in covering if found[name].outcome is Outcome.PASS
            ]
            chosen = passes[int(rng.integers(len(passes)))]
            found[chosen] = dataclasses.replace(found[chosen], outcome=outcome)
        return found

    def pair(self, index: int) -> tuple[Project, Project]:
        """The planted project of one index and its clean twin.

        Args:
            index: The project's index.

        Returns:
            The planted project and the twin.
        """
        plan = self.plan(index)
        return self.build(plan, clean=False), self.build(plan, clean=True)

    def build(self, plan: Plan, *, clean: bool) -> Project:
        """Builds the project a plan describes.

        Args:
            plan: The draws.
            clean: Whether to build the clean twin.

        Returns:
            The project.
        """
        verdicts: dict[str, verdict.Verdict] = {}
        planted: list[str] = []
        omitted: list[str] = []
        for name, member in self.catalogue.probes.items():
            draw = plan.draws[name]
            if plan.task not in member.tasks:
                if draw.recorded:
                    verdicts[name] = Recorder().verdict(
                        member, Outcome.UNASSESSABLE, draw
                    )
                continue
            outcome = Outcome.PASS if clean else draw.outcome
            if outcome is Outcome.OMITTED:
                omitted.append(name)
                continue
            if outcome is Outcome.FAIL:
                planted.append(name)
            verdicts[name] = Recorder().verdict(member, outcome, draw)
        if plan.unlisted is not None:
            outcome = Outcome.PASS if clean else plan.unlisted.outcome
            if outcome is not Outcome.OMITTED:
                verdicts[self.name] = self.stray(plan, outcome)
        needs = dict(
            matrix.Requirement.default(plan.task, self.catalogue.registry).needs
        )
        if plan.extra and not clean:
            needs[self.codes[1]] = plan.axis
        return Project(
            index=plan.index,
            seed=plan.seed,
            task=plan.task,
            clean=clean,
            verdicts=verdicts,
            optouts=dict(plan.optouts),
            requirement=matrix.Requirement(task=plan.task, needs=needs),
            planted=tuple(planted),
            omitted=tuple(omitted),
        )

    def stray(self, plan: Plan, outcome: Outcome) -> verdict.Verdict:
        """The verdict recorded under a name no probe is registered under.

        Args:
            plan: The project's draws.
            outcome: The outcome (never `OMITTED`).

        Returns:
            The verdict, catalogue id `X1`.
        """
        draw = plan.unlisted
        if draw is None:
            raise ValueError("the plan draws no unregistered verdict")
        return Recorder().state(
            outcome,
            draw,
            ids=(self.codes[0],),
            axis=plan.axis,
            cost=verdict.Cost.CHEAP,
            family="",
            correction=verdict.Correction.NONE,
            citations=("[0]",),
        )
