"""Runs one probe over the seeds of a planted arm and decides it.

An `Arm` is one probe class run once on each of `seeds` problems of one
family, all planted or all clean twins, drawn from one named stream; it
returns a `Tally` with the count of every outcome and the one-sided
Clopper-Pearson decision of `benchmarks.acceptance`: the positive arm by
the `detect` floor on its detection rate, the negative arm by the `alarm`
ceiling on its false-alarm rate (plan/research/ml_testing.md section 0).
A `Study` pairs a positive arm with its clean twin on the same seeds.

Counting is conservative on both arms, so no outcome is dropped: on the
positive arm only a `fail` verdict is a detection, and on the negative arm
every outcome but `pass` is an alarm. An unassessable, skipped or
truncated verdict, or a probe that raises (`error`), therefore counts
against the detector on either arm, and every count is reported.
"""

import collections
import dataclasses
import logging

from benchmarks import acceptance
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The outcome of a probe that raised instead of returning a verdict.
ERROR = "error"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tally:
    """The outcomes of one arm and its decision.

    Attributes:
        probe: The probe class, `<module>.<name>`.
        family: The family's name.
        stream: The stream label the seeds came from.
        planted: Whether the arm is the positive arm.
        effect: The stated effect of the arm's problems.
        seeds: Problems run, the trials.
        counts: Problems per outcome (`verdict.Status` values and
            `error`), in order of first occurrence.
        hits: Detections on the positive arm, alarms on the negative.
        variable: The deciding `acceptance.toml` variable, `detect` or
            `alarm`.
        threshold: Its value.
        alpha: The one-sided error rate of the bound.
        bound: The Clopper-Pearson lower bound (positive arm) or upper
            bound (negative arm) of `hits / seeds`.
        passed: Whether the bound meets the threshold.
        realised: Mean realised effect over the problems that report one,
            None when none does.
        measured: Problems that reported a realised effect.
    """

    probe: str
    family: str
    stream: str
    planted: bool
    effect: float
    seeds: int
    counts: dict[str, int]
    hits: int
    variable: str
    threshold: float
    alpha: float
    bound: float
    passed: bool
    realised: float | None
    measured: int

    @property
    def rate(self) -> float | None:
        """The observed detection or false-alarm rate.

        Returns:
            `hits / seeds`, None with no seeds.
        """
        return self.hits / self.seeds if self.seeds else None

    def encode(self) -> dict[str, object]:
        """The tally as a JSON-ready mapping.

        Returns:
            Every field, and `rate`.
        """
        found: dict[str, object] = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
        }
        found["counts"] = dict(self.counts)
        found["rate"] = self.rate
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """One probe over `seeds` problems of one family arm.

    Attributes:
        family: The family record; its `planted` flag makes the arm
            positive or negative.
        probe: The probe class run on each problem.
        stream: The named stream the seeds come from.
        seeds: Problems to run.
        seconds: Time allowance per probe call (the input's deadline),
            None for no limit.
    """

    family: families.Family
    probe: type[probe.Probe]
    stream: streams.Stream
    seeds: int
    seconds: float | None = None

    def seed(self, index: int) -> int:
        """The seed of one problem; the same on both arms of a study.

        Args:
            index: The problem's index in the arm.

        Returns:
            The stream's seed for the family and index.
        """
        return self.stream.seed(self.family.name, index)

    def outcome(self, index: int) -> tuple[str, float | None]:
        """Builds one problem, runs the probe on it and reads the verdict.

        Args:
            index: The problem's index.

        Returns:
            The verdict's status (or `error`) and the realised effect.
        """
        deadline = None
        if self.seconds is not None:
            deadline = diagnostics.Input.clock() + self.seconds
        problem = None
        try:
            problem = self.family.build(self.seed(index))
            instance = self.family.probe(self.probe, problem)
            layout = instance.compute(problem.inputs(deadline=deadline))
            status = str(verdict.Verdict.decode(layout).status)
        except Exception as caught:  # noqa: BLE001 -- handled: a generator or probe that raises is counted as `error` against the detector, never dropped
            logger.warning(
                "probe %s raised %s on %s seed %d",
                self.probe.__name__,
                type(caught).__name__,
                self.family.name,
                index,
            )
            status = ERROR
        return status, None if problem is None else problem.realised

    def run(
        self, variables: dict[str, acceptance.Variable] | None = None
    ) -> Tally:
        """Runs every seed and decides the arm.

        Args:
            variables: As returned by `acceptance.load`; read from the
                file when None.

        Returns:
            The tally.
        """
        found = acceptance.load() if variables is None else variables
        alpha = found["alpha"].value
        counts: collections.Counter[str] = collections.Counter()
        effects: list[float] = []
        for index in range(self.seeds):
            status, realised = self.outcome(index)
            counts[status] += 1
            if realised is not None:
                effects.append(realised)
        if self.family.planted:
            name, hits = "detect", counts[str(verdict.Status.FAIL)]
            rule: acceptance.Floor | acceptance.Ceiling = acceptance.floor(
                name, found
            )
        else:
            name = "alarm"
            hits = self.seeds - counts[str(verdict.Status.PASS)]
            rule = acceptance.ceiling(name, found)
        tally = Tally(
            probe=f"{self.probe.__module__}.{self.probe.__qualname__}",
            family=self.family.name,
            stream=self.stream.label,
            planted=self.family.planted,
            effect=self.family.level,
            seeds=self.seeds,
            counts=dict(counts),
            hits=hits,
            variable=name,
            threshold=found[name].value,
            alpha=alpha,
            bound=rule.limit(hits, self.seeds, alpha),
            passed=rule.passes(hits, self.seeds, alpha),
            realised=sum(effects) / len(effects) if effects else None,
            measured=len(effects),
        )
        logger.info(
            "arm %s on %s (planted %s): %d of %d hits, bound %.3f",
            self.probe.__name__,
            self.family.name,
            self.family.planted,
            hits,
            self.seeds,
            tally.bound,
        )
        return tally


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Both arms of one study.

    Attributes:
        planted: The positive arm's tally.
        clean: The clean twin's tally.
    """

    planted: Tally
    clean: Tally

    @property
    def passed(self) -> bool:
        """Whether both arms pass.

        Returns:
            True when the detector detects and does not false-alarm.
        """
        return self.planted.passed and self.clean.passed

    def encode(self) -> dict[str, object]:
        """The result as a JSON-ready mapping.

        Returns:
            Both tallies and `passed`.
        """
        return {
            "planted": self.planted.encode(),
            "clean": self.clean.encode(),
            "passed": self.passed,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    """A positive arm and its clean twin, paired on the same seeds.

    Attributes:
        family: The family record at its stated effect (planted).
        probe: The probe class.
        stream: The named stream.
        seeds: Problems per arm; `acceptance.toml`'s `seeds` for a
            registered run (`Study.planned`).
        seconds: Time allowance per probe call, None for no limit.
    """

    family: families.Family
    probe: type[probe.Probe]
    stream: streams.Stream
    seeds: int
    seconds: float | None = None

    def arms(self) -> tuple[Arm, Arm]:
        """The positive arm and the clean twin.

        Returns:
            Arms on the planted family and on its `twin()`.
        """
        planted = dataclasses.replace(self.family, planted=True)
        return self.arm(planted), self.arm(planted.twin())

    def arm(self, member: families.Family) -> Arm:
        """One arm of the study.

        Args:
            member: The family record of the arm.

        Returns:
            The arm, with the study's probe, stream, seeds and allowance.
        """
        return Arm(
            family=member,
            probe=self.probe,
            stream=self.stream,
            seeds=self.seeds,
            seconds=self.seconds,
        )

    def run(
        self, variables: dict[str, acceptance.Variable] | None = None
    ) -> Result:
        """Runs both arms.

        Args:
            variables: As returned by `acceptance.load`; read when None.

        Returns:
            Both tallies.
        """
        found = acceptance.load() if variables is None else variables
        positive, negative = self.arms()
        return Result(planted=positive.run(found), clean=negative.run(found))

    @classmethod
    def planned(
        cls,
        family: families.Family,
        kind: type[probe.Probe],
        stream: streams.Stream,
        seconds: float | None = None,
    ) -> "Study":
        """A study at the registered `seeds` per arm.

        Args:
            family: The family at its stated effect.
            kind: The probe class.
            stream: The named stream.
            seconds: Time allowance per probe call.

        Returns:
            The study, `seeds` read from `acceptance.toml`.
        """
        count = int(acceptance.load()["seeds"].value)
        return cls(
            family=family,
            probe=kind,
            stream=stream,
            seeds=count,
            seconds=seconds,
        )
