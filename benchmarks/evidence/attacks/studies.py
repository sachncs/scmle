"""The registered C17 studies, their rows and the written report.

docs/preregistration/c17.md fixes twelve studies. Each is a `Design`
whose subclass says how it is run and decided:

* `Paired`: a planted arm and its clean twin on the same seeds
  (`planted.arms.Study`), the `detect` floor on the first and the `alarm`
  ceiling on the second (nine studies).
* `Clean`: the clean twin only, because no generator plants the defect;
  the positive row is reported as not assessable (D0), and the twin, a
  deterministic check, is decided exactly: no alarm on any seed
  (ml_testing.md section 0, deterministic checks).
* `Operating`: one planted arm of a detector that plants its own poison
  (E4, E5): the share of seeds on which it works, by the `detect` floor,
  and the share on which it flags too many clean rows, by the `alarm`
  ceiling.

Every statistical row is decided at the unadjusted `alpha`; C17 holds
only on the registered run (validation stream, `seeds` per arm, every
study) when every registered row passes, and the D0 positive row, not
assessable, keeps it from holding as registered. Holm-adjusted exact
binomial p-values over the statistical rows are reported and decide
nothing.
"""

import abc
import collections
import dataclasses
import hashlib
import logging
import pathlib

import numpy
from scipy import stats
from sklearn import tree

from benchmarks import acceptance
from benchmarks.evidence.attacks import defects
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import detectors
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import evasion
from scmle.evaluation.adversarial import extraction
from scmle.evaluation.adversarial import noise
from scmle.evaluation.adversarial import poisoning
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.stress import corruption

logger = logging.getLogger(__name__)

HERE = pathlib.Path(__file__).resolve().parent
# The stored raw results, next to the other evidence summaries.
OUTPUT = HERE.parent / "attacks.json"
# The module name of both seed streams: attacks.development and the
# registered run's validation stream.
MODULE = "attacks"
# Seeds per arm of a smoke run. Derivation: two seeds per arm show every
# study builds, runs and decides; a smoke run decides nothing (c17.md,
# Split).
SMOKE = 2
# The deciding variable of a deterministic row: passes only with no hit
# (ml_testing.md section 0: deterministic checks have an exact bar; the
# Clopper-Pearson bound is still reported).
EXACT = "exact"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One decided (or unassessable) row of a study.

    Attributes:
        study: The study's name.
        arm: `planted`, `clean`, `works` or `flags`.
        variable: The deciding variable, `detect`, `alarm` or `exact`.
        threshold: Its value (0 for `exact`: no hit may occur).
        seeds: Seeds counted, 0 for an unassessable row.
        hits: Detections, alarms, working seeds or flagging seeds.
        bound: The one-sided Clopper-Pearson bound, None when unassessable.
        passed: Whether the row passes (False when unassessable).
        assessable: Whether the row could be measured at all.
        counts: Seeds per outcome (verdict status or `error`).
        reason: Why the row is not assessable ("" otherwise).
        realised: Mean realised effect, None when none was measured.
    """

    study: str
    arm: str
    variable: str
    threshold: float
    seeds: int
    hits: int
    bound: float | None
    passed: bool
    assessable: bool = True
    counts: dict[str, int] = dataclasses.field(default_factory=dict)
    reason: str = ""
    realised: float | None = None

    @property
    def floor(self) -> bool:
        """Whether the row is decided by a floor.

        Returns:
            True for the `detect` rows.
        """
        return self.variable == "detect"

    def pvalue(self) -> float | None:
        """The exact one-sided binomial p-value against the bar.

        Returns:
            `P(X >= hits)` under `Binomial(seeds, threshold)` for a floor
            row, `P(X <= hits)` for a ceiling row; None when unassessable
            or decided exactly.
        """
        if not self.assessable or self.variable == EXACT:
            return None
        if self.floor:
            found = stats.binom.sf(self.hits - 1, self.seeds, self.threshold)
        else:
            found = stats.binom.cdf(self.hits, self.seeds, self.threshold)
        return float(found)

    def encode(self) -> dict[str, object]:
        """The row as a JSON-ready mapping.

        Returns:
            Every field, the rate and the p-value.
        """
        found: dict[str, object] = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
        }
        found["counts"] = dict(self.counts)
        found["rate"] = self.hits / self.seeds if self.seeds else None
        found["pvalue"] = self.pvalue()
        return found

    @classmethod
    def read(cls, study: str, arm: str, tally: arms.Tally) -> "Row":
        """The row of one arm's tally.

        Args:
            study: The study's name.
            arm: `planted` or `clean`.
            tally: The arm's tally.

        Returns:
            The row.
        """
        return cls(
            study=study,
            arm=arm,
            variable=tally.variable,
            threshold=tally.threshold,
            seeds=tally.seeds,
            hits=tally.hits,
            bound=tally.bound,
            passed=tally.passed,
            counts=dict(tally.counts),
            realised=tally.realised,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """The rows of one study.

    Attributes:
        study: The study's name.
        ids: The probe's catalogue ids.
        probe: The probe class, `<module>.<name>`.
        family: The family's name.
        effect: The planted effect.
        rows: The study's rows.
    """

    study: str
    ids: tuple[str, ...]
    probe: str
    family: str
    effect: float
    rows: tuple[Row, ...]

    @property
    def passed(self) -> bool:
        """Whether every row passes.

        Returns:
            True when each row is assessable and passes.
        """
        return all(row.passed for row in self.rows)

    def encode(self) -> dict[str, object]:
        """The outcome as a JSON-ready mapping.

        Returns:
            The study, its ids, probe, family, effect, rows and `passed`.
        """
        return {
            "study": self.study,
            "ids": list(self.ids),
            "probe": self.probe,
            "family": self.family,
            "effect": self.effect,
            "rows": [row.encode() for row in self.rows],
            "passed": self.passed,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Design(abc.ABC):
    """One registered study: a probe on a family at its stated effect.

    Attributes:
        name: The study's name in c17.md.
        probe: The probe class.
        family: The family record, planted.
    """

    name: str
    probe: type[probe.Probe]
    family: families.Family

    @abc.abstractmethod
    def rows(
        self,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
        variables: dict[str, acceptance.Variable],
    ) -> tuple[Row, ...]:
        """Runs the study and decides its rows.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            seconds: Time allowance per probe call.
            variables: As returned by `acceptance.load`.

        Returns:
            The study's rows.
        """

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
        variables: dict[str, acceptance.Variable],
    ) -> Outcome:
        """Runs the study.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            seconds: Time allowance per probe call.
            variables: As returned by `acceptance.load`.

        Returns:
            The outcome.
        """
        found = self.rows(stream, seeds, seconds, variables)
        for row in found:
            logger.info(
                "study %s %s: %d of %d hits, passed %s",
                self.name,
                row.arm,
                row.hits,
                row.seeds,
                row.passed,
            )
        return Outcome(
            study=self.name,
            ids=tuple(self.probe.ids),
            probe=f"{self.probe.__module__}.{self.probe.__qualname__}",
            family=self.family.name,
            effect=self.family.level,
            rows=found,
        )

    def arm(
        self,
        member: families.Family,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
    ) -> arms.Arm:
        """One arm of the study.

        Args:
            member: The family record of the arm.
            stream: The seed stream.
            seeds: Seeds to run.
            seconds: Time allowance per probe call.

        Returns:
            The arm.
        """
        return arms.Arm(
            family=member,
            probe=self.probe,
            stream=stream,
            seeds=seeds,
            seconds=seconds,
        )

    @classmethod
    def registered(
        cls, variables: dict[str, acceptance.Variable]
    ) -> tuple["Design", ...]:
        """The twelve studies of c17.md, in its table's order.

        Args:
            variables: As returned by `acceptance.load`.

        Returns:
            Every design, its effect read from the `C17_` variables.
        """
        near = variables["C17_attackable"].value
        attackable = families.Attackable(effect=near)
        branching = families.Attackable(
            effect=near, model=tree.DecisionTreeClassifier(random_state=0)
        )
        amplifying = defects.Amplifying(
            effect=variables["C17_penalty"].value,
            lead=int(variables["C17_lead"].value),
        )
        susceptible = defects.Susceptible(effect=variables["C17_open"].value)
        extractable = defects.Extractable(
            effect=variables["C17_linear"].value,
            scramble=variables["C17_scramble"].value,
        )
        return (
            Paired(name="excess", probe=evasion.Excess, family=attackable),
            Paired(name="noise", probe=noise.Noise, family=attackable),
            Paired(name="hopskipjump", probe=evasion.Jump, family=attackable),
            Paired(name="tree", probe=evasion.Branch, family=branching),
            Clean(
                name="conformance",
                probe=estimator.Conformance,
                family=attackable,
            ),
            Paired(name="flips", probe=poisoning.Flips, family=amplifying),
            Paired(
                name="backdoor", probe=poisoning.Backdoor, family=susceptible
            ),
            Paired(
                name="consistent",
                probe=poisoning.Consistent,
                family=susceptible,
            ),
            Operating(
                name="activations",
                probe=detectors.Activations,
                family=susceptible,
            ),
            Operating(
                name="spectral", probe=detectors.Spectral, family=susceptible
            ),
            Paired(
                name="extraction",
                probe=extraction.Fidelity,
                family=extractable,
            ),
            Paired(
                name="corruption",
                probe=corruption.Severity,
                family=attackable,
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Paired(Design):
    """A planted arm and its clean twin on the same seeds."""

    def rows(
        self,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
        variables: dict[str, acceptance.Variable],
    ) -> tuple[Row, ...]:
        """Runs both arms.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            seconds: Time allowance per probe call.
            variables: As returned by `acceptance.load`.

        Returns:
            The planted row and the clean row.
        """
        study = arms.Study(
            family=self.family,
            probe=self.probe,
            stream=stream,
            seeds=seeds,
            seconds=seconds,
        )
        found = study.run(variables)
        return (
            Row.read(self.name, "planted", found.planted),
            Row.read(self.name, "clean", found.clean),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Clean(Design):
    """The clean twin only: no generator plants this probe's defect.

    Attributes:
        reason: Why the positive row is not assessable.
    """

    reason: str = (
        "no generator plants a mismatched ART bridge: the defect lives in "
        "scmle's own wrapper (c17.md, Where the current module differs, 3)"
    )

    def rows(
        self,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
        variables: dict[str, acceptance.Variable],
    ) -> tuple[Row, ...]:
        """Runs the twin and reports the positive row as unassessable.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            seconds: Time allowance per probe call.
            variables: As returned by `acceptance.load`.

        Returns:
            The unassessable planted row and the clean row, decided
            exactly (passes only with no alarm; its Clopper-Pearson upper
            bound is still reported).
        """
        tally = self.arm(self.family.twin(), stream, seeds, seconds).run(
            variables
        )
        missing = Row(
            study=self.name,
            arm="planted",
            variable="detect",
            threshold=variables["detect"].value,
            seeds=0,
            hits=0,
            bound=None,
            passed=False,
            assessable=False,
            reason=self.reason,
        )
        clean = Row.read(self.name, "clean", tally)
        exact = dataclasses.replace(
            clean, variable=EXACT, threshold=0.0, passed=clean.hits == 0
        )
        return missing, exact


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Operating(Design):
    """One planted arm of a detector that plants its own poison (E4, E5)."""

    def observe(self, arm: arms.Arm, index: int) -> tuple[str, float | None]:
        """Runs the detector on one problem.

        Args:
            arm: The arm.
            index: The problem's index.

        Returns:
            The verdict's status (or `error`) and its false-positive rate
            on the clean development rows (None when it reported none).
        """
        problem = arm.family.build(arm.seed(index))
        deadline = diagnostics.Input.clock() + arm.seconds
        try:
            instance = arm.family.probe(arm.probe, problem)
            layout = instance.compute(problem.inputs(deadline=deadline))
            found = verdict.Verdict.decode(layout)
        except Exception as caught:  # noqa: BLE001 -- handled: a probe that raises is counted as `error` against the detector, never dropped
            logger.warning(
                "probe %s raised %s on seed %d",
                arm.probe.__name__,
                type(caught).__name__,
                index,
            )
            return arms.ERROR, None
        rate = found.detail.get("fpr")
        return str(found.status), None if rate is None else float(rate)

    def rows(
        self,
        stream: streams.Stream,
        seeds: int,
        seconds: float,
        variables: dict[str, acceptance.Variable],
    ) -> tuple[Row, ...]:
        """Runs the arm and decides the works and flags rows.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            seconds: Time allowance per probe call.
            variables: As returned by `acceptance.load`.

        Returns:
            The works row (`detect` floor on passing seeds) and the flags
            row (`alarm` ceiling on seeds whose false-positive rate is
            above the probe's own `alarm`, or missing).
        """
        arm = self.arm(self.family, stream, seeds, seconds)
        alpha = variables["alpha"].value
        counts: collections.Counter[str] = collections.Counter()
        flags = 0
        for index in range(seeds):
            status, rate = self.observe(arm, index)
            counts[status] += 1
            flags += rate is None or rate > self.probe.alarm
        works = counts[str(verdict.Status.PASS)]
        floor = acceptance.floor("detect", variables)
        ceiling = acceptance.ceiling("alarm", variables)
        return (
            Row(
                study=self.name,
                arm="works",
                variable="detect",
                threshold=variables["detect"].value,
                seeds=seeds,
                hits=works,
                bound=floor.limit(works, seeds, alpha),
                passed=floor.passes(works, seeds, alpha),
                counts=dict(counts),
            ),
            Row(
                study=self.name,
                arm="flags",
                variable="alarm",
                threshold=variables["alarm"].value,
                seeds=seeds,
                hits=flags,
                bound=ceiling.limit(flags, seeds, alpha),
                passed=ceiling.passes(flags, seeds, alpha),
                counts=dict(counts),
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Every study of one run, decided.

    Attributes:
        stream: The stream label the seeds came from.
        seeds: Seeds per arm.
        seconds: Time allowance per probe call.
        smoke: Whether the run is a smoke run (decides nothing).
        digest: SHA-256 of the evidence modules (`Evidence.digest`).
        outcomes: One per study run, in registration order.
    """

    stream: str
    seeds: int
    seconds: float
    smoke: bool
    digest: str
    outcomes: tuple[Outcome, ...]

    @property
    def decides(self) -> bool:
        """Whether the run is the registered one (c17.md, failures).

        Returns:
            True only for a non-smoke run of all twelve studies on the
            validation stream at `seeds` per arm; any other run decides
            nothing.
        """
        variables = acceptance.load()
        validation = streams.Stream(
            module=MODULE, split=streams.Split.VALIDATION
        )
        return (
            not self.smoke
            and self.stream == validation.label
            and self.seeds == int(variables["seeds"].value)
            and len(self.outcomes) == len(Design.registered(variables))
        )

    @property
    def passed(self) -> bool:
        """Whether C17 holds: every row of every registered study passes.

        Returns:
            True only on the registered run (`decides`) when every row
            passed; never as registered, since the D0 positive row is not
            assessable.
        """
        return self.decides and all(found.passed for found in self.outcomes)

    def holm(self) -> list[dict[str, object]]:
        """Holm-adjusted p-values of the statistical rows (decide nothing).

        Returns:
            One entry per assessable row decided by `detect` or `alarm`:
            study, arm, raw and adjusted p-value.
        """
        entries = [
            (row.study, row.arm, value)
            for found in self.outcomes
            for row in found.rows
            if (value := row.pvalue()) is not None
        ]
        if not entries:
            return []
        adjusted = multiplicity.Holm().adjust(
            numpy.array([value for study, arm, value in entries])
        )
        return [
            {"study": study, "arm": arm, "pvalue": value, "holm": float(level)}
            for (study, arm, value), level in zip(
                entries, adjusted, strict=True
            )
        ]

    def encode(self) -> dict[str, object]:
        """The report as a JSON-ready mapping, failures first.

        Returns:
            The claim, stream, seeds, allowance, smoke flag, whether the
            run decides, digest, the failed rows, the unassessable rows,
            the counts of every outcome other than `pass` and `fail`
            (unassessable, skipped, truncated, optout, error) per row,
            every outcome (failed ones first), the Holm reading and
            `passed`.
        """
        ordered = sorted(self.outcomes, key=lambda found: found.passed)
        rows = [row for found in ordered for row in found.rows]
        decided = {str(verdict.Status.PASS), str(verdict.Status.FAIL)}
        cut = {
            f"{row.study}.{row.arm}": {
                key: count
                for key, count in row.counts.items()
                if key not in decided
            }
            for row in rows
            if set(row.counts) - decided
        }
        return {
            "claim": "C17",
            "registration": "docs/preregistration/c17.md",
            "stream": self.stream,
            "seeds": self.seeds,
            "seconds": self.seconds,
            "smoke": self.smoke,
            "decides": self.decides,
            "digest": self.digest,
            "failed": [
                f"{row.study}.{row.arm}"
                for row in rows
                if row.assessable and not row.passed
            ],
            "unassessable": [
                {"row": f"{row.study}.{row.arm}", "reason": row.reason}
                for row in rows
                if not row.assessable
            ],
            "incomplete": cut,
            "outcomes": [found.encode() for found in ordered],
            "holm": self.holm(),
            "passed": self.passed,
        }


class Evidence:
    """Runs the registered C17 studies on one stream."""

    def run(
        self,
        split: streams.Split,
        seeds: int,
        names: tuple[str, ...] = (),
        smoke: bool = False,
    ) -> Report:
        """Runs the chosen studies.

        Args:
            split: The stream's split; validation only for the registered
                run.
            seeds: Seeds per arm.
            names: Studies to run, every registered one when empty.
            smoke: Whether the run is a smoke run.

        Returns:
            The report.

        Raises:
            ValueError: If a name is not a registered study.
        """
        variables = acceptance.load()
        designs = Design.registered(variables)
        known = {design.name for design in designs}
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(f"not registered C17 studies: {unknown}")
        stream = streams.Stream(module=MODULE, split=split)
        seconds = variables["C17_seconds"].value
        chosen = [d for d in designs if not names or d.name in names]
        logger.info(
            "C17 on %s: %d studies, %d seeds per arm",
            stream.label,
            len(chosen),
            seeds,
        )
        return Report(
            stream=stream.label,
            seeds=seeds,
            seconds=seconds,
            smoke=smoke,
            digest=self.digest(),
            outcomes=tuple(
                d.run(stream, seeds, seconds, variables) for d in chosen
            ),
        )

    def digest(self) -> str:
        """SHA-256 of this package and the shared generator.

        c17.md, Grader: every module of `benchmarks/evidence/attacks` and
        `benchmarks/evidence/planted`, each by name and content.

        Returns:
            The hex digest.
        """
        found = hashlib.sha256()
        files = [*HERE.glob("*.py"), *(HERE.parent / "planted").glob("*.py")]
        for path in sorted(
            files, key=lambda item: (item.parent.name, item.name)
        ):
            found.update(f"{path.parent.name}/{path.name}".encode())
            found.update(path.read_bytes())
        return found.hexdigest()
