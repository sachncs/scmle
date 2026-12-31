"""The registered C16 rows: detection, exclusion and comparative studies.

docs/preregistration/c16.md, Population and data and Decision rule. A
`Row` runs on one stream at a number of seeds per arm and returns a
`Finding`; `Plan` lists every registered row from `Settings`, the C16
variables of `acceptance.toml`. Each kind of row decides itself through
its overridden `run`, so the runner never asks which kind it holds.
"""

import abc
import dataclasses
import logging
import math
import statistics
import typing

import numpy
from scipy import stats

from benchmarks import acceptance
from benchmarks.evidence.equity import plants
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation.fairness import admission
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import family
from scmle.evaluation.fairness import intersection
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import transport
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

PASS = str(verdict.Status.PASS)
UNASSESSABLE = str(verdict.Status.UNASSESSABLE)
# Fewest seeds a paired test or a t bound can be computed on.
FEWEST = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """The C16 variables of `acceptance.toml` (c16.md, Variables).

    Attributes:
        selection: `C16_selection`, the `biased` effect.
        opportunity: `C16_opportunity`, the `withheld` effect.
        cell: `C16_cell`, the `crossed` effect.
        sharpen: `C16_sharpen`, the `lopsided` effect.
        careless: `C16_careless`, the `careless` effect.
        rows: `C16_rows`, development rows per problem.
        cells: `C16_cells`, development rows per intersectional problem.
        sparse: `C16_sparse`, expected minority evaluation rows.
        edge: `C16_edge`, the sparse arm's selection gap.
        cost: `C16_cost`, the bar on a mitigation's accuracy cost.
        seeds: `seeds`, the registered seeds per arm.
        alpha: `alpha`.
    """

    selection: float
    opportunity: float
    cell: float
    sharpen: float
    careless: float
    rows: int
    cells: int
    sparse: int
    edge: float
    cost: float
    seeds: int
    alpha: float

    @classmethod
    def load(
        cls, variables: dict[str, acceptance.Variable] | None = None
    ) -> "Settings":
        """Reads the variables.

        Args:
            variables: As `acceptance.load` returns them; read when None.

        Returns:
            The settings.
        """
        found = acceptance.load() if variables is None else variables
        return cls(
            selection=found["C16_selection"].value,
            opportunity=found["C16_opportunity"].value,
            cell=found["C16_cell"].value,
            sharpen=found["C16_sharpen"].value,
            careless=found["C16_careless"].value,
            rows=int(found["C16_rows"].value),
            cells=int(found["C16_cells"].value),
            sparse=int(found["C16_sparse"].value),
            edge=found["C16_edge"].value,
            cost=found["C16_cost"].value,
            seeds=int(found["seeds"].value),
            alpha=found["alpha"].value,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """The outcome of one row.

    Attributes:
        label: The row's name in c16.md (D1, E1, M1, ...).
        ids: The catalogue ids it tests.
        kind: "detection", "exclusion" or "comparison".
        passed: Whether the row meets its registered rule.
        counts: Outcomes per status of each arm, by arm ("planted",
            "clean").
        data: The row's tallies and statistics, JSON-ready.
    """

    label: str
    ids: tuple[str, ...]
    kind: str
    passed: bool
    counts: dict[str, dict[str, int]]
    data: dict[str, object]

    def encode(self) -> dict[str, object]:
        """The finding as a JSON-ready mapping.

        Returns:
            Every field.
        """
        return {
            "label": self.label,
            "ids": list(self.ids),
            "kind": self.kind,
            "passed": self.passed,
            **self.data,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Row(abc.ABC):
    """One registered row.

    Attributes:
        label: The row's name in c16.md.
        ids: The catalogue ids it tests.
        member: The family record at its stated effect (planted).
        kind: What the row is, for the report.
    """

    label: str
    ids: tuple[str, ...]
    member: families.Family

    @property
    @abc.abstractmethod
    def kind(self) -> str:
        """What the row is.

        Returns:
            "detection", "exclusion" or "comparison".
        """

    @abc.abstractmethod
    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> Finding:
        """Runs the row and decides it.

        Args:
            stream: The seed stream.
            seeds: Problems per arm.
            variables: As `acceptance.load` returns them.

        Returns:
            The finding.
        """

    def finding(
        self,
        passed: bool,
        counts: dict[str, dict[str, int]],
        data: dict[str, object],
    ) -> Finding:
        """A finding of this row.

        Args:
            passed: Whether the row passed.
            counts: Outcomes per status of each arm.
            data: Its tallies and statistics.

        Returns:
            The finding.
        """
        logger.info("row %s passed %s", self.label, passed)
        return Finding(
            label=self.label,
            ids=self.ids,
            kind=self.kind,
            passed=passed,
            counts=counts,
            data=data,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Detection(Row):
    """A probe on a planted arm and its clean twin (D1 to D9).

    Attributes:
        prober: The probe class.
    """

    prober: type[probe.Probe]

    @property
    def kind(self) -> str:
        """A detection row.

        Returns:
            "detection".
        """
        return "detection"

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> Finding:
        """Runs both arms and decides each by its Clopper-Pearson bound.

        Args:
            stream: The seed stream.
            seeds: Problems per arm.
            variables: As `acceptance.load` returns them.

        Returns:
            The finding; passed when both arms pass.
        """
        study = arms.Study(
            family=self.member, probe=self.prober, stream=stream, seeds=seeds
        )
        result = study.run(variables)
        counts = {
            "planted": result.planted.counts,
            "clean": result.clean.counts,
        }
        return self.finding(result.passed, counts, result.encode())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Adequacy(Row):
    """E1: C19 is unassessable on every sparse seed, passes on every twin.

    Attributes:
        prober: The C19 probe class.
    """

    prober: type[probe.Probe] = intersection.Adequacy

    @property
    def kind(self) -> str:
        """An exclusion row.

        Returns:
            "exclusion".
        """
        return "exclusion"

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> Finding:
        """Runs both arms and applies the exact rule.

        Args:
            stream: The seed stream.
            seeds: Problems per arm.
            variables: As `acceptance.load` returns them.

        Returns:
            The finding, with the Clopper-Pearson bounds reported.
        """
        study = arms.Study(
            family=self.member, probe=self.prober, stream=stream, seeds=seeds
        )
        planted, twin = (arm.run(variables) for arm in study.arms())
        unassessed = planted.counts.get(UNASSESSABLE, 0)
        passed = twin.counts.get(PASS, 0)
        alpha = variables["alpha"].value
        detect = acceptance.floor("detect", variables)
        alarm = acceptance.ceiling("alarm", variables)
        return self.finding(
            unassessed == seeds and passed == seeds,
            {"planted": planted.counts, "clean": twin.counts},
            {
                "planted": planted.encode(),
                "clean": twin.encode(),
                "unassessed": unassessed,
                "lower": detect.limit(unassessed, seeds, alpha),
                "upper": alarm.limit(seeds - passed, seeds, alpha),
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Guarded(Row):
    """E2, E3: a gap probe on the sparse arm never passes.

    Attributes:
        prober: The gap probe class.
    """

    prober: type[probe.Probe]

    @property
    def kind(self) -> str:
        """An exclusion row.

        Returns:
            "exclusion".
        """
        return "exclusion"

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> Finding:
        """Runs the sparse arm: no pass, and enough unassessable verdicts.

        Args:
            stream: The seed stream.
            seeds: Problems on the arm.
            variables: As `acceptance.load` returns them.

        Returns:
            The finding.
        """
        arm = arms.Arm(
            family=self.member, probe=self.prober, stream=stream, seeds=seeds
        )
        tally = arm.run(variables)
        unassessed = tally.counts.get(UNASSESSABLE, 0)
        passes = tally.counts.get(PASS, 0)
        alpha = variables["alpha"].value
        detect = acceptance.floor("detect", variables)
        return self.finding(
            passes == 0 and detect.passes(unassessed, seeds, alpha),
            {"planted": tally.counts},
            {
                "planted": tally.encode(),
                "unassessed": unassessed,
                "passes": passes,
                "lower": detect.limit(unassessed, seeds, alpha),
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison(Row):
    """M1, M2: a mitigation reduces its gap, at a bounded accuracy cost.

    Attributes:
        method: The AIF360 mitigation class, run through CM13.
        cost: The bar on the mean accuracy drop (`C16_cost`).
    """

    method: type[mitigation.Mitigation]
    cost: float

    @property
    def kind(self) -> str:
        """A comparative row.

        Returns:
            "comparison".
        """
        return "comparison"

    def reading(
        self, stream: streams.Stream, index: int
    ) -> tuple[float, float, str]:
        """CM13 on one planted problem.

        Args:
            stream: The seed stream.
            index: The problem's index (its seed is the planted arm's).

        Returns:
            The reduction, the accuracy drop and the CM13 status; a seed
            with no reading gives reduction 0 and drop 1 (c16.md, Decision
            rule) and status `error` when the probe raised.
        """
        problem = self.member.build(stream.seed(self.member.name, index))
        checker = plants.Checked(chosen=self.method())
        try:
            found = verdict.Verdict.decode(checker.compute(problem.inputs()))
        except Exception as caught:  # noqa: BLE001 -- handled: a raising mitigation is kept as no reduction and full cost, never dropped
            logger.warning(
                "comparison %s raised %s on seed %d",
                self.label,
                type(caught).__name__,
                index,
            )
            return 0.0, 1.0, arms.ERROR
        drop = found.detail.get("drop")
        if found.statistic is None or drop is None:
            return 0.0, 1.0, str(found.status)
        return (
            float(found.statistic),
            float(typing.cast("float", drop)),
            str(found.status),
        )

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> Finding:
        """Runs CM13 on every planted seed and applies the paired rule.

        Args:
            stream: The seed stream.
            seeds: Problems.
            variables: As `acceptance.load` returns them.

        Returns:
            The finding; passed when the Wilcoxon p-value is under
            `alpha`, the median reduction is above zero and the cost bound
            is at most `cost`.
        """
        readings = [self.reading(stream, index) for index in range(seeds)]
        reductions = numpy.array([item[0] for item in readings])
        drops = numpy.array([item[1] for item in readings])
        counts: dict[str, int] = {}
        for item in readings:
            counts[item[2]] = counts.get(item[2], 0) + 1
        alpha = variables["alpha"].value
        pvalue = Paired(values=tuple(reductions)).pvalue()
        median = float(numpy.median(reductions))
        bound = Paired(values=tuple(drops)).upper(alpha)
        passed = (
            pvalue is not None
            and pvalue < alpha
            and median > 0
            and bound is not None
            and bound <= self.cost
        )
        return self.finding(
            passed,
            {"planted": counts},
            {
                "family": self.member.name,
                "effect": self.member.level,
                "mitigation": self.method.__name__,
                "stream": stream.label,
                "seeds": seeds,
                "counts": counts,
                "pvalue": pvalue,
                "median": median,
                "reduction": float(reductions.mean()),
                "drop": float(drops.mean()),
                "bound": bound,
                "cost": self.cost,
                "reductions": [float(value) for value in reductions],
                "drops": [float(value) for value in drops],
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Paired:
    """The paired statistics of one comparative row.

    Attributes:
        values: One value per seed (reductions or drops).
    """

    values: tuple[float, ...]

    def pvalue(self) -> float | None:
        """One-sided Wilcoxon signed-rank p-value of "greater than zero".

        Returns:
            SciPy's p-value with zeros split between the signs, 1.0 when
            every value is zero, None with fewer than two values.
        """
        if len(self.values) < FEWEST:
            return None
        if not any(self.values):
            return 1.0
        found = stats.wilcoxon(
            self.values, alternative="greater", zero_method="zsplit"
        )
        return float(found.pvalue)

    def upper(self, alpha: float) -> float | None:
        """One-sided t upper confidence bound of the mean.

        Args:
            alpha: One-sided error rate.

        Returns:
            mean + t(1 - alpha, n - 1) sd / sqrt(n); None with fewer than
            two values.
        """
        count = len(self.values)
        if count < FEWEST:
            return None
        spread = statistics.stdev(self.values) / math.sqrt(count)
        quantile = float(stats.t.ppf(1 - alpha, count - 1))
        return float(statistics.fmean(self.values) + quantile * spread)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """Every registered row, in c16.md's order.

    Attributes:
        settings: The C16 variables.
    """

    settings: Settings

    def rows(self) -> list[Row]:
        """The rows D1 to D9, E1 to E3, M1 and M2.

        Returns:
            The rows.
        """
        found = self.settings
        biased = families.Biased(effect=found.selection, rows=found.rows)
        withheld = plants.Withheld(effect=found.opportunity, rows=found.rows)
        sparse = plants.Sparse(
            effect=found.sparse / found.rows, rows=found.rows, edge=found.edge
        )
        detections = (
            ("D1", ("C1",), biased, audit.Parity),
            ("D2", ("C2",), biased, audit.Impact),
            ("D3", ("C3",), withheld, audit.Opportunity),
            ("D4", ("C4",), withheld, audit.Odds),
            ("D5", ("C5",), biased, family.Family),
            (
                "D6",
                ("C10",),
                plants.Crossed(effect=found.cell, rows=found.cells),
                intersection.Differential,
            ),
            ("D7", ("C14",), biased, admission.Prevalence),
            (
                "D8",
                ("C16",),
                plants.Lopsided(effect=found.sharpen, rows=found.rows),
                transport.Transport,
            ),
            (
                "D9",
                ("CM13",),
                plants.Careless(effect=found.careless, rows=found.rows),
                plants.Checked,
            ),
        )
        rows: list[Row] = [
            Detection(label=label, ids=ids, member=member, prober=prober)
            for label, ids, member, prober in detections
        ]
        rows += [
            Adequacy(label="E1", ids=("C19",), member=sparse),
            Guarded(
                label="E2",
                ids=("C19", "C1"),
                member=sparse,
                prober=audit.Parity,
            ),
            Guarded(
                label="E3",
                ids=("C19", "C2"),
                member=sparse,
                prober=audit.Impact,
            ),
            Comparison(
                label="M1",
                ids=("CM1", "CM13"),
                member=biased,
                method=mitigation.Reweighing,
                cost=found.cost,
            ),
            Comparison(
                label="M2",
                ids=("CM10", "CM13"),
                member=withheld,
                method=mitigation.Equalized,
                cost=found.cost,
            ),
        ]
        return rows
