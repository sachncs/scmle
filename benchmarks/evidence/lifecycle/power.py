"""The simulated true-promotion chance of the full arm (c15.md, Sample size).

Condition 3 of C15 is powered at `signal_truth`, an assumed true-promotion
rate. This module estimates the rate the promotion rule can reach on the
signal generator under each confirmation design, so the registration can
show whether the assumption holds:

* a signal table as the generator draws it (`projects.Project.plant`):
  `FEATURES` independent standard normal features, the planted feature
  `x0` moved by `effect` times the standardised target (a class code for
  classification);
* the candidate a well-specified linear model (logistic or ridge) fitted
  on `TRAIN` of the rows, the share the product's development refit is
  fitted on (`X` = 1 - `holdout_share` of the rows, of which the run's
  final test takes 0.2 and its own confirmation set `holdout_share`:
  0.75 x 0.8 x 0.75 = 0.45);
* its promotion e-value (`evidence.Tests.mixture`) on a fold of `opened`
  times `C` (`C` = `holdout_share` of the rows), against the bar
  `folds / lifecycle_alpha` of alpha-spending with `gamma_j = 1 / folds`;
* up to `tests` promotion tests per project, each on a fresh fold with a
  freshly drawn table (the analyst's rounds are taken as equally good
  candidates on independent folds);
* `table`: the designs of Amendments 1 and 2 at the effects 0.5 and 1.0
  over the null generator's cells (300, 1000 and 3000 rows), as c15.md,
  Power of the confirmation design, first reported them;
* `search` (Amendment 3): at one effect (`positive_effect`, 0.5, by
  default), every confirmation design of `SEARCH` (C opened once at level
  `lifecycle_alpha`; 2, 3 and 5 folds at `lifecycle_alpha / folds`) at
  every signal-table size of `LADDER`, with the simulated true-promotion
  rate, its 95 percent half-width, the condition-3 pass chance at
  `signal_projects`, the fewest signal projects that power condition 3 at
  the simulated rate, and the CPU-hour bound of the whole C15 run.

The model is the one the generator is built for, so the rates are upper
estimates for this generator: the product's own search can only do worse
on it. Each cell's rate has a binomial standard error of at most
`sqrt(0.25 / replicates)` (0.025 at the default 400); a search row
averages `len(KINDS) x DEPTH` = 2400 projects, so its 95 percent
half-width is at most `1.96 sqrt(0.25 / 2400)` = 0.020.

    python -m benchmarks.evidence.lifecycle.power --replicates 400
    python -m benchmarks.evidence.lifecycle.power --search --workers 8
    python -m benchmarks.evidence.lifecycle.power --search --seed 2727
"""

import argparse
from concurrent import futures
import dataclasses
import logging
import math
import sys

import numpy
from scipy import stats
from sklearn import linear_model

from benchmarks import acceptance
from benchmarks.evidence.lifecycle import evidence
from benchmarks.evidence.lifecycle import settings

logger = logging.getLogger(__name__)

# The numeric features of a simulated world (`nulls.NUMERIC`).
FEATURES = 6
# The share of a table's rows the product's development refit is fitted
# on: 0.75 (`X`) x 0.8 (not the final test) x 0.75 (not the run's own
# confirmation set).
TRAIN = 0.45
# The table sizes and kinds of the signal cells (`nulls.ROWS`,
# `nulls.KINDS`), equally often in cell order.
ROWS = (300, 1000, 3000)
KINDS = ("binary", "multiclass", "regression")
# Classes of a multiclass simulated table.
LEVELS = 3
REPLICATES = 400
SEED = 1515
# The effects `table` reports (c15.md, Amendments 1 and 2): Cohen's medium
# effect and the effect Amendment 2 moved the deciding projects to.
EFFECTS = (0.5, 1.0)
# Amendment 3: the signal-table sizes searched, from the null generator's
# smallest (300) to 100 times it, finer where the designs start to reach
# signal_truth.
LADDER = (
    300,
    1000,
    1500,
    2000,
    2500,
    3000,
    4000,
    5000,
    7500,
    10000,
    15000,
    20000,
    30000,
)
# Replicates per kind in a search row: 3 x 800 = 2400 projects, so the
# row's 95 percent half-width is at most 1.96 sqrt(0.25 / 2400) = 0.020.
DEPTH = 800
# Two-sided 95 percent normal quantile of the half-widths.
NORMAL = 1.96
# The largest number of signal projects the search sizes (the stable m is
# checked up to it).
LIMIT = 3000
SECONDS = 3600


@dataclasses.dataclass(frozen=True)
class Design:
    """One confirmation design of the full arm.

    Attributes:
        name: How the report names it.
        opened: The share of `C` one promotion test reads.
        folds: The declared horizon `H` of the alpha-spending stream; each
            test's level is `lifecycle_alpha / H`.
        tests: Promotion tests a project can make.
    """

    name: str
    opened: float
    folds: int
    tests: int


# The designs `table` compares, in the order c15.md, Sample size, lists
# them: the registration's, Amendment 1's, Amendment 1's under the anchor
# refusals, two between, Amendment 2's and the most powerful.
DESIGNS = (
    Design("C opened once, level alpha / 10 (registration)", 1, 10, 1),
    Design("10 folds, level alpha / 10, 10 tests (Amendment 1)", 0.1, 10, 10),
    Design("10 folds, level alpha / 10, 1 test (anchor refusals)", 0.1, 10, 1),
    Design("5 folds, level alpha / 5, 5 tests", 0.2, 5, 5),
    Design("2 folds, level alpha / 2, 2 tests (registered)", 0.5, 2, 2),
    Design("C opened once, level alpha", 1, 1, 1),
)
# Amendment 3: the designs searched; each opens every row of `C` once
# across its tests and spends `lifecycle_alpha` evenly over them.
SEARCH = (
    Design("C opened once, level alpha", 1, 1, 1),
    Design("2 folds, level alpha / 2, 2 tests", 1 / 2, 2, 2),
    Design("3 folds, level alpha / 3, 3 tests", 1 / 3, 3, 3),
    Design("5 folds, level alpha / 5, 5 tests", 1 / 5, 5, 5),
)


class Power:
    """Simulates the promotion rule on the signal generator.

    Attributes:
        config: The C15 settings.
        seed: The simulation's seed; every search cell derives its own
            generator from it.
        rng: The simulation's generator.
        tests: The evidence tests the arms use.
        losses: The per-row losses.
        least: The passing counts of condition 3 per project count, once
            computed (`thresholds`).
    """

    def __init__(self, config: settings.Settings, seed: int = SEED) -> None:
        """Binds the settings and seeds the simulation."""
        self.config = config
        self.seed = seed
        self.rng = numpy.random.default_rng(seed)
        self.tests = evidence.Tests()
        self.losses = evidence.Losses()
        self.least: numpy.ndarray | None = None

    def draw(
        self, rows: int, kind: str, effect: float
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """A signal table: features and target, `x0` carrying the effect."""
        features = self.rng.standard_normal((rows, FEATURES))
        if kind == "regression":
            target = self.rng.standard_normal(rows)
            code = (target - target.mean()) / target.std()
        else:
            classes = 2 if kind == "binary" else LEVELS
            target = self.rng.integers(0, classes, rows).astype(float)
            code = target
        features[:, 0] += effect * code
        return features, target

    def gaps(
        self, rows: int, kind: str, effect: float, fold: int
    ) -> numpy.ndarray:
        """Per-row gaps, dummy minus candidate, on one fresh fold."""
        features, target = self.draw(rows + fold, kind, effect)
        fitted = int(TRAIN * rows)
        train, truth = target[:fitted], target[rows:]
        if kind == "regression":
            model = linear_model.Ridge().fit(features[:fitted], train)
            prediction = model.predict(features[rows:])
            dummy = numpy.full(len(truth), train.mean())
            lost = self.losses.rows("squared", truth, dummy)
            won = self.losses.rows("squared", truth, prediction)
            return numpy.asarray(lost - won, dtype=float)
        classes = 2 if kind == "binary" else LEVELS
        model = linear_model.LogisticRegression(max_iter=1000)
        model.fit(features[:fitted], train)
        prediction = numpy.zeros((len(truth), classes))
        prediction[:, model.classes_.astype(int)] = model.predict_proba(
            features[rows:]
        )
        prior = numpy.bincount(train.astype(int), minlength=classes)
        dummy = numpy.tile(prior / prior.sum(), (len(truth), 1))
        lost = self.losses.rows("logloss", truth, dummy)
        won = self.losses.rows("logloss", truth, prediction)
        return numpy.asarray(lost - won, dtype=float)

    def chance(
        self,
        design: Design,
        rows: int,
        kind: str,
        effect: float,
        replicates: int,
    ) -> float:
        """The share of projects of one cell with a promotion."""
        precision = self.tests.precision(design.folds, self.config.level)
        bar = design.folds / self.config.level
        fold = max(1, round(self.config.holdout * rows * design.opened))
        hits = sum(
            any(
                self.tests.mixture(
                    self.gaps(rows, kind, effect, fold), precision
                )
                >= bar
                for test in range(design.tests)
            )
            for replicate in range(replicates)
        )
        return hits / replicates

    def table(self, replicates: int) -> list[str]:
        """One line per effect and design: rate, pass chance and cells.

        Args:
            replicates: Simulated projects per cell.

        Returns:
            The lines c15.md, Sample size, reports.
        """
        floor = acceptance.Floor(self.config.signal)
        lines = []
        for effect in EFFECTS:
            for design in DESIGNS:
                cells = {
                    (rows, kind): self.chance(
                        design, rows, kind, effect, replicates
                    )
                    for rows in ROWS
                    for kind in KINDS
                }
                rate = sum(cells.values()) / len(cells)
                passing = floor.chance(
                    rate, self.config.signals, self.config.alpha
                )
                shown = " ".join(
                    f"{rows}/{kind[:3]} {value:.2f}"
                    for (rows, kind), value in cells.items()
                )
                lines.append(
                    f"{effect} | {design.name} | {rate:.3f} | "
                    f"{passing:.3f} | {shown}"
                )
                logger.info("%s", lines[-1])
        return lines

    def cell(self, task: tuple[int, int, int, float, int]) -> int:
        """Promoted projects of one search cell, on a generator of its own.

        Args:
            task: The design's position in `SEARCH`, the table rows, the
                kind's position in `KINDS`, the effect and the replicates.

        Returns:
            How many of the cell's projects had a promotion.
        """
        index, rows, kind, effect, replicates = task
        self.rng = numpy.random.default_rng(
            [self.seed, index, rows, kind, round(effect * 1000)]
        )
        share = self.chance(
            SEARCH[index], rows, KINDS[kind], effect, replicates
        )
        return round(share * replicates)

    def thresholds(self) -> numpy.ndarray:
        """The fewest promotions that pass condition 3, per project count.

        Returns:
            For m = 0 to `LIMIT`, the smallest k with
            `Floor(true_promotion_min).passes(k, m, alpha)` (m + 1 where
            none passes); found by bisection, since the lower bound grows
            with k.
        """
        if self.least is not None:
            return self.least
        floor = acceptance.Floor(self.config.signal)
        least = numpy.zeros(LIMIT + 1, dtype=int)
        for count in range(LIMIT + 1):
            low, high = 0, count + 1
            while low < high:
                middle = (low + high) // 2
                if floor.passes(middle, count, self.config.alpha):
                    high = middle
                else:
                    low = middle + 1
            least[count] = low
        self.least = least
        return least

    def stable(self, rate: float, target: float) -> int | None:
        """Fewest signal projects from which condition 3 stays powered.

        Args:
            rate: The true-promotion rate.
            target: The pass chance wanted (`power` over the joint null
                chance).

        Returns:
            The smallest m with `Floor(true_promotion_min).chance(rate, k,
            alpha) >= target` for every k from m to `LIMIT`, or None if
            `LIMIT` itself falls short.
        """
        if rate <= self.config.signal:
            return None
        least = self.thresholds()
        counts = numpy.arange(LIMIT + 1)
        chances = numpy.where(
            least <= counts, stats.binom.sf(least - 1, counts, rate), 0.0
        )
        short = numpy.flatnonzero(chances < target)
        if short.size and short[-1] == LIMIT:
            return None
        return int(short[-1]) + 1 if short.size else 0

    def cost(self, signals: int, budget: float) -> float:
        """CPU-hours of the whole C15 run at most, every round run.

        Args:
            signals: Deciding signal projects.
            budget: Seconds per arm and round (`run_budget`, or
                `wall_limit` for the bound no run can exceed).

        Returns:
            `(lifecycle_projects + signals + secondary_projects) x
            analyst_rounds x 6 arms x budget / 3600`, on one CPU thread.
        """
        projects = self.config.projects + signals + self.config.secondaries
        arms = len(settings.ARMS)
        return projects * self.config.rounds * arms * budget / SECONDS

    def search(
        self,
        effect: float,
        target: float,
        depth: int = DEPTH,
        workers: int = 1,
    ) -> list[str]:
        """One line per signal-table size and design (c15.md, Amendment 3).

        Args:
            effect: The planted standardised effect.
            target: The condition-3 pass chance wanted, `power` over the
                joint null chance.
            depth: Replicates per kind.
            workers: Processes the cells run on.

        Returns:
            Per row: rows, design, the true-promotion rate with its 95
            percent half-width, the pass chance at `signal_projects` at the
            rate and at its lower end, the fewest signal projects powered
            at the rate, the CPU-hour bound at `run_budget` and
            `wall_limit` for that many, and the rate per kind.
        """
        floor = acceptance.Floor(self.config.signal)
        tasks = [
            (index, rows, kind, effect, depth)
            for rows in LADDER
            for index in range(len(SEARCH))
            for kind in range(len(KINDS))
        ]
        with futures.ProcessPoolExecutor(max_workers=workers) as pool:
            hits = dict(zip(tasks, pool.map(self.cell, tasks), strict=True))
        lines = []
        for rows in LADDER:
            for index, design in enumerate(SEARCH):
                counts = [
                    hits[(index, rows, kind, effect, depth)]
                    for kind in range(len(KINDS))
                ]
                total = len(KINDS) * depth
                rate = sum(counts) / total
                width = NORMAL * math.sqrt(rate * (1 - rate) / total)
                lower = max(0.0, rate - width)
                chance = floor.chance(
                    rate, self.config.signals, self.config.alpha
                )
                bottom = floor.chance(
                    lower, self.config.signals, self.config.alpha
                )
                needed = self.stable(rate, target)
                shown = "-" if needed is None else str(needed)
                hours = (
                    "-"
                    if needed is None
                    else f"{self.cost(needed, self.config.budget):.0f}/"
                    f"{self.cost(needed, self.config.wall):.0f}"
                )
                kinds = " ".join(
                    f"{kind[:3]} {count / depth:.3f}"
                    for kind, count in zip(KINDS, counts, strict=True)
                )
                lines.append(
                    f"{effect} | {rows} | {design.name} | {rate:.3f} "
                    f"+- {width:.3f} | {chance:.3f} ({bottom:.3f}) | "
                    f"{shown} | {hours} | {kinds}"
                )
                logger.info("%s", lines[-1])
        return lines

    def main(self, arguments: list[str] | None = None) -> int:
        """Prints the table, or with `--search` the design search."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--replicates", type=int, default=REPLICATES)
        parser.add_argument("--search", action="store_true")
        parser.add_argument("--effect", type=float, default=None)
        parser.add_argument("--depth", type=int, default=DEPTH)
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--seed", type=int, default=None)
        parser.add_argument(
            "--joint",
            type=float,
            default=None,
            help="the joint null pass chance (default: at lifecycle_projects)",
        )
        options = parser.parse_args(arguments)
        if options.seed is not None:
            self.seed = options.seed
            self.rng = numpy.random.default_rng(options.seed)
        if not options.search:
            lines = self.table(options.replicates)
        else:
            effect = (
                self.config.effect if options.effect is None else options.effect
            )
            joint = self.joint() if options.joint is None else options.joint
            power = acceptance.load()["power"].value
            lines = self.search(
                effect, power / joint, options.depth, options.workers
            )
        for line in lines:
            sys.stdout.write(line + "\n")
        return 0

    def joint(self) -> float:
        """The exact chance that full scmle and both ablations pass.

        Returns:
            `Ceiling(false_promotion_max).chance(lifecycle_truth, n, alpha)
            x Floor(ablation_promotion_min).chance(ablation_truth, n,
            alpha)^2` at n = `lifecycle_projects` (0.850 registered).
        """
        variables = acceptance.load()
        n = self.config.projects
        ceiling = acceptance.Ceiling(self.config.ceiling).chance(
            variables["lifecycle_truth"].value, n, self.config.alpha
        )
        floor = acceptance.Floor(self.config.floor).chance(
            variables["ablation_truth"].value, n, self.config.alpha
        )
        return ceiling * floor**2


if __name__ == "__main__":
    sys.exit(Power(settings.Settings.load()).main())
