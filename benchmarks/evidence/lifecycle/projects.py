"""The null and signal projects of C15 (docs/preregistration/c15.md).

A null project is one table whose target is independent of its features; a
signal project is the same with a planted effect. Every arm sees the same
table, target, seeds and analyst code.

* `real`: the 15 C4 tables whose custody split is `validation`
  (`settings.TABLES`), each permuted by a seed from the stream, as
  `nulls.Permuted` does. The harness asserts the custody split of a table
  before it reads it, and refuses a file whose SHA-256 is not the pinned
  one (`quality.PINS`).
* `simulated`: the cells of `nulls.WORLDS x nulls.KINDS x nulls.ROWS`
  taken in order, the target from a generator of its own
  (`nulls.Simulated`). In every round the analyst also scores a fresh
  monitoring batch of `batch_rows` rows from the same world; in alternate
  projects of each cell (`drift_share`) one numeric feature of the batch
  is shifted by `drift_shift` of its standard deviation.
* `signal`: simulated tables of `signal_rows` rows, in the order of the
  cells `nulls.WORLDS x nulls.KINDS`, with the planted feature `x0` moved
  by `positive_effect` times the standardised target (a class code for
  classification), so the classes differ by Cohen's d of
  `positive_effect` on it. These decide condition 3 (c15.md, Amendment 3:
  the table size powers it).
* `secondary`: the same with `secondary_effect` at the null generator's
  table sizes (`nulls.ROWS`, the registration's signal population), from
  seeds of their own; their true-promotion rate is reported and decides
  nothing.

Exclusions are decided before any arm runs: a real table that fails its
SHA-256 check or cannot be read, and a draw with fewer than 2 classes or
fewer than `rows_min` labelled rows. An excluded draw is replaced by the
next seed of the same cell, so the counts stay as registered, and each
exclusion is listed with its reason.
"""

import dataclasses
import functools
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy
import pandas

from benchmarks.evidence import nulls
from benchmarks.evidence import quality
from benchmarks.evidence.lifecycle import settings
from scmle.contracts import errors

logger = logging.getLogger(__name__)

CUSTODY = Path(__file__).resolve().parents[1] / "custody.json"
REAL = "real"
SIMULATED = "simulated"
SIGNAL = "signal"
SECONDARY = "secondary"
# The populations with a planted effect: every promotion on them is true.
PLANTED = frozenset({SIGNAL, SECONDARY})
VALIDATION = "validation"
# The C4 set's name in the custody document.
CORPUS = "quality"
# A draw is replaced by at most this many later seeds of its cell before
# the cell is reported as exhausted; each replacement is listed.
ATTEMPTS = 20
# c15.md, Exclusions: a classification draw needs at least two classes.
CLASSES = 2


@dataclasses.dataclass(frozen=True)
class Project:
    """One project: a table, a target and the seeds every arm shares.

    Attributes:
        name: Unique name, stable across runs (the resume key).
        population: `real`, `simulated`, `signal` or `secondary`.
        source: The OpenML task id of a real table, or the world.
        kind: `binary`, `multiclass` or `regression`.
        seed: The project's seed from the stream.
        rows: Rows of a simulated table (0 for a real one).
        drifted: Whether its monitoring batches carry planted drift.
        effect: Planted standardised effect (0 for a null project).
        shift: Planted drift in standard deviations.
        batch: Rows of each monitoring batch (0 for a real table).
    """

    name: str
    population: str
    source: int | str
    kind: str
    seed: int
    rows: int = 0
    drifted: bool = False
    effect: float = 0.0
    shift: float = 0.0
    batch: int = 0

    @property
    def null(self) -> bool:
        """Whether the target is independent of the features."""
        return self.population not in PLANTED

    def task(self) -> nulls.Null:
        """The C3 task this project draws its table from.

        Returns:
            A `nulls.Permuted` for a real table, else a `nulls.Simulated`.
        """
        if self.population == REAL:
            return nulls.Permuted(
                self.name, REAL, int(self.source), self.kind, self.seed
            )
        return nulls.Simulated(
            self.name, SIMULATED, self.source, self.kind, self.seed, self.rows
        )

    def target(self) -> str:
        """The target column."""
        return self.task().target()

    def draw(self) -> pandas.DataFrame:
        """The table: permuted or simulated, with a planted effect if any.

        Returns:
            Features and target.
        """
        if self.population == REAL:
            Custody().require(int(self.source))
        frame = self.task().draw()
        if self.effect:
            frame = self.plant(frame)
        return frame

    def plant(self, frame: pandas.DataFrame) -> pandas.DataFrame:
        """Moves `x0` by the effect times the standardised target.

        Args:
            frame: The simulated table.

        Returns:
            A copy whose `x0` carries the planted effect.
        """
        target = frame[nulls.TARGET]
        if self.kind == "regression":
            values = target.to_numpy(dtype=float)
            code = (values - values.mean()) / values.std()
        else:
            labels = sorted(target.unique())
            code = target.map({v: i for i, v in enumerate(labels)}).to_numpy(
                dtype=float
            )
        planted = frame.copy()
        planted["x0"] = planted["x0"].to_numpy(dtype=float) + self.effect * code
        return planted

    def monitored(self) -> bool:
        """Whether the analyst scores a monitoring batch every round."""
        return self.population == SIMULATED and self.batch > 0

    def sample(self, index: int) -> pandas.DataFrame | None:
        """The monitoring batch of one round.

        Args:
            index: The round.

        Returns:
            `batch_rows` fresh rows of the world's features, one numeric
            column shifted by `drift_shift` of its standard deviation in
            the drifted stratum; None for a project without batches.
        """
        if not self.monitored():
            return None
        task = dataclasses.replace(self.task(), rows=self.batch)
        rng = numpy.random.default_rng([self.seed, 2, index])
        frame = task.features(rng)
        if self.drifted:
            column = self.moved()
            spread = float(numpy.nanstd(self.draw()[column].to_numpy(float)))
            frame[column] = frame[column].to_numpy(float) + self.shift * spread
        return frame

    def moved(self) -> str:
        """The numeric column a drifted batch shifts, chosen by the seed."""
        pick = numpy.random.default_rng([self.seed, 3]).integers(nulls.NUMERIC)
        return f"x{int(pick)}"


class Custody:
    """The custody split of the C4 tables, read from `custody.json`."""

    @staticmethod
    @functools.cache
    def splits() -> dict[str, str]:
        """Each C4 table's custody split.

        Returns:
            Task id (as text) to `development`, `validation` or
            `acceptance`.

        Raises:
            InputError: If the custody document has no C4 set.
        """
        document = json.loads(CUSTODY.read_text(encoding="utf-8"))
        for each in document["sets"]:
            if each.get("name") == CORPUS:
                return dict(each["items"])
        raise errors.InputError("custody.json has no C4 set")

    def require(self, table: int) -> None:
        """Refuses any table whose custody split is not `validation`.

        Args:
            table: OpenML task id.

        Raises:
            InputError: If the table is not in the validation split; the
                acceptance split stays sealed.
        """
        found = self.splits().get(str(table))
        if found != VALIDATION:
            raise errors.InputError(
                f"table {table} has custody split {found!r}, not "
                f"{VALIDATION!r}; C15 reads validation tables only"
            )


class Catalog:
    """Builds the projects of one run, in stream order, with exclusions.

    Attributes:
        config: The C15 settings.
        stream: The stream the seeds come from.
        exclusions: Every replaced draw, with its reason.
    """

    def __init__(self, config: settings.Settings, stream: str) -> None:
        """Binds the settings and the stream.

        Args:
            config: The C15 settings.
            stream: The seed stream (`settings.STREAM` for development).
        """
        self.config = config
        self.stream = stream
        self.exclusions: list[dict[str, Any]] = []

    def seed(self, population: str, index: int, attempt: int) -> int:
        """A 31-bit seed from SHA-256 of the stream, cell and attempt."""
        key = f"{self.stream}:{population}:{index}:{attempt}".encode()
        return int(hashlib.sha256(key).hexdigest(), 16) % 2**31

    def build(
        self, projects: int, signals: int, secondaries: int
    ) -> list[Project]:
        """Every project of the run: nulls interleaved, then the signals.

        Args:
            projects: Null projects.
            signals: Deciding signal projects (`positive_effect`).
            secondaries: Secondary signal projects (`secondary_effect`).

        Returns:
            The projects; real and simulated nulls alternate so that a
            partial run holds both populations; the deciding signal
            projects come before the secondary ones.
        """
        real = self.config.real(projects)
        reals = [self.real(i) for i in range(real)]
        simulated = [self.simulated(i) for i in range(projects - real)]
        ordered: list[Project] = []
        for index in range(max(len(reals), len(simulated))):
            ordered.extend(reals[index : index + 1])
            ordered.extend(simulated[index : index + 1])
        ordered.extend(self.planted(i, SIGNAL) for i in range(signals))
        ordered.extend(self.planted(i, SECONDARY) for i in range(secondaries))
        return ordered

    def cells(self) -> list[tuple[str, str, int]]:
        """The simulated cells, in the order they are taken."""
        return [
            (world, kind, rows)
            for world in nulls.WORLDS
            for kind in nulls.KINDS
            for rows in nulls.ROWS
        ]

    def real(self, index: int) -> Project:
        """The `index`-th real null project, replaced while excluded."""
        table = settings.TABLES[index % len(settings.TABLES)]
        for attempt in range(ATTEMPTS):
            project = Project(
                name=f"real-{index:03d}",
                population=REAL,
                source=table,
                kind=quality.kind(table),
                seed=self.seed(REAL, index, attempt),
            )
            if self.usable(project):
                return project
        raise errors.InputError(f"table {table}: every draw was excluded")

    def simulated(self, index: int) -> Project:
        """The `index`-th simulated null project."""
        cells = self.cells()
        world, kind, rows = cells[index % len(cells)]
        within = index // len(cells)
        drifted = int((within + 1) * self.config.drifting) > int(
            within * self.config.drifting
        )
        for attempt in range(ATTEMPTS):
            project = Project(
                name=f"simulated-{index:03d}",
                population=SIMULATED,
                source=world,
                kind=kind,
                seed=self.seed(SIMULATED, index, attempt),
                rows=rows,
                drifted=drifted,
                shift=self.config.shift,
                batch=self.config.batch,
            )
            if self.usable(project):
                return project
        raise errors.InputError(f"cell {world}/{kind}/{rows} is exhausted")

    def planted(self, index: int, population: str) -> Project:
        """The `index`-th project of a planted population.

        Args:
            index: Its position in the population.
            population: `signal` (`positive_effect`, tables of
                `signal_rows` rows in the cells of `pairs`) or `secondary`
                (`secondary_effect`, the null generator's cells).

        Returns:
            The project, replaced while excluded.
        """
        if population == SIGNAL:
            pairs = self.pairs()
            world, kind = pairs[index % len(pairs)]
            rows = self.config.length
        else:
            cells = self.cells()
            world, kind, rows = cells[index % len(cells)]
        effect = {SIGNAL: self.config.effect, SECONDARY: self.config.secondary}
        for attempt in range(ATTEMPTS):
            project = Project(
                name=f"{population}-{index:03d}",
                population=population,
                source=world,
                kind=kind,
                seed=self.seed(population, index, attempt),
                rows=rows,
                effect=effect[population],
            )
            if self.usable(project):
                return project
        raise errors.InputError(f"cell {world}/{kind}/{rows} is exhausted")

    def pairs(self) -> list[tuple[str, str]]:
        """The worlds and kinds of the deciding signal tables, in order."""
        return [(world, kind) for world in nulls.WORLDS for kind in nulls.KINDS]

    def usable(self, project: Project) -> bool:
        """Checks a draw against the registered exclusions.

        Args:
            project: The candidate draw.

        Returns:
            Whether it may run; a refused draw is listed in `exclusions`.
        """
        reason = self.reason(project)
        if reason is None:
            return True
        logger.warning(
            "excluded %s (seed %d): %s", project.name, project.seed, reason
        )
        self.exclusions.append(
            {
                "project": project.name,
                "population": project.population,
                "source": project.source,
                "seed": project.seed,
                "reason": reason,
            }
        )
        return False

    def reason(self, project: Project) -> str | None:
        """Why a draw is excluded, or None when it is usable."""
        if project.population == REAL:
            table = int(project.source)
            Custody().require(table)
            path = quality.DATA / f"{table}.pq"
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as failure:
                return f"unreadable table file ({failure})"
            pinned = quality.PINS.get(table)
            if pinned is None:
                return "no pinned SHA-256"
            if digest != pinned[0]:
                return (
                    f"SHA-256 {digest[:12]} is not the pinned {pinned[0][:12]}"
                )
        frame = project.draw()
        labelled = frame[project.target()].notna()
        if int(labelled.sum()) < self.config.rows:
            return (
                f"{int(labelled.sum())} labelled rows, under {self.config.rows}"
            )
        if project.kind != "regression":
            classes = frame.loc[labelled, project.target()].nunique()
            if classes < CLASSES:
                return f"{classes} classes"
        return None
