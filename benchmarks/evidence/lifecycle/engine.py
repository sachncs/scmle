"""What every arm of one project shares: carve, gates, losses and tests.

c15.md, Arms: the three scmle ablations differ from the full arm only in
the ledger wiring; data, carve, gates, seeds and the promotion rule are
unchanged. This module is that shared part, computed once per project so
every arm reads the same numbers. The models are not here: each scmle arm
fits through the product (`product.Product`), each comparator through its
own tool (`rivals.Rival`).

The carve is drawn once per project from its seed: `holdout_share` of the
rows are the confirmation set `C`, which decides promotion (the holdout of
the comparators), and the rest are the exploration rows `X`, the only rows
the product and the comparators' tools are given. c15.md, Arms: `C` is
split into `promotion_folds` disjoint folds (`Table.folds`); the full and
promotion-only arms open one fold per promotion test, once.

The leakage gate is the product's admissibility screen
(`scmle.assurance.admissibility.screen.scanner.Scanner.screen`) at its
certified settings, run on `X`.
"""

import dataclasses
import logging
from typing import Any

import numpy
import pandas

from benchmarks.evidence.lifecycle import evidence
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import scanner

logger = logging.getLogger(__name__)

FAMILIES = ("boosting", "linear", "forest")
# CPU threads of every fit. c15.md, Arms, gives every arm the same CPU
# count: one thread per fit (`workers = 1` and the BLAS and OpenMP pools
# limited to one thread around each product run), and the competitors get
# the same count (`competitor.Command`). One thread also keeps a round's
# many small fits from spending their time in thread start-up (a 2250-row
# boosting fit took 1.7 s on 12 threads and 0.07 s on one, on a loaded
# machine).
THREADS = 1
SPLITS = ("explore", "decide")
# The rows every tool is fitted on and its dummy is fitted on: `X`.
OUTSIDE = ("explore",)


class Table:
    """The drawn table of one project: carve, coding, gates, cached.

    Attributes:
        project: The project.
        config: The C15 settings.
        frame: The drawn table.
        name: The target column.
        codes: The target as numbers (class codes for classification).
        labels: Each class label, as text, to its code (empty for
            regression).
        classes: Number of classes (0 for regression).
        coded: The features with categories coded as numbers.
        carve: Row positions of each split (`explore`, `decide`).
        cache: Results computed once per project and configuration.
        losses: The per-row losses.
        tests: The tests.
    """

    def __init__(
        self, project: projects.Project, config: settings.Settings
    ) -> None:
        """Draws the table and its carve.

        Args:
            project: The project.
            config: The C15 settings.
        """
        self.project = project
        self.config = config
        self.frame = project.draw()
        self.name = project.target()
        target = self.frame[self.name]
        self.labels: dict[str, int] = {}
        if project.kind == "regression":
            self.codes = target.to_numpy(dtype=float)
            self.classes = 0
        else:
            ordered = sorted(target.astype(str).unique())
            self.labels = {v: i for i, v in enumerate(ordered)}
            self.codes = target.astype(str).map(self.labels).to_numpy(float)
            self.classes = len(ordered)
        order = numpy.random.default_rng([project.seed, 4]).permutation(
            len(target)
        )
        decide = round(config.holdout * len(order))
        self.carve = {
            "decide": numpy.sort(order[:decide]),
            "explore": numpy.sort(order[decide:]),
        }
        self.coded = self.encode()
        self.cache: dict[Any, Any] = {}
        self.losses = evidence.Losses()
        self.tests = evidence.Tests()

    def columns(self) -> tuple[str, ...]:
        """Every feature column, in table order."""
        return tuple(str(c) for c in self.frame.columns if c != self.name)

    def explored(self) -> numpy.ndarray:
        """Row positions of the exploration set `X`."""
        return self.carve["explore"]

    def folds(self, count: int) -> list[numpy.ndarray]:
        """`C` split into disjoint folds, one per promotion test.

        Args:
            count: The number of folds (`promotion_folds`).

        Returns:
            Row positions of each fold, sorted; the folds partition `C` in
            an order drawn once from the project's seed, and their sizes
            differ by at most one row.
        """
        rows = numpy.random.default_rng([self.project.seed, 5]).permutation(
            self.carve["decide"]
        )
        return [numpy.sort(part) for part in numpy.array_split(rows, count)]

    def encode(self) -> pandas.DataFrame:
        """The features as numbers: categories coded by the rows of `X`.

        Returns:
            One float column per feature; an unseen category is NaN.
        """
        coded = {}
        fitting = self.frame.iloc[self.carve["explore"]]
        for column in self.columns():
            values = self.frame[column]
            if pandas.api.types.is_numeric_dtype(
                values
            ) and not pandas.api.types.is_bool_dtype(values):
                coded[column] = values.to_numpy(dtype=float)
                continue
            known = sorted(fitting[column].dropna().astype(str).unique())
            mapping = {v: float(i) for i, v in enumerate(known)}
            coded[column] = (
                values.astype(str)
                .where(values.notna())
                .map(mapping)
                .to_numpy(float)
            )
        return pandas.DataFrame(coded, index=self.frame.index)

    def ranking(
        self, features: tuple[str, ...], split: str
    ) -> dict[str, float]:
        """Each current feature's absolute Spearman rho on one split."""
        key = ("ranking", features, split)
        if key not in self.cache:
            rows = self.carve[split]
            self.cache[key] = self.tests.ranks(
                self.coded.iloc[rows][list(features)], self.codes[rows]
            )
        return self.cache[key]

    def screen(self, features: tuple[str, ...]) -> dict[str, Any]:
        """The leakage gate on `X`: the product's screen, once per features.

        Returns:
            `flag` (any suspect at the screen's own level), `p` (the
            Bonferroni-adjusted smallest permutation p-value among the
            suspects, 1 with none, a valid p-value for "no column leaks"
            to feed an online rule) and the suspect columns.
        """
        key = ("screen", features)
        if key in self.cache:
            return self.cache[key]
        rows = self.explored()
        frame = self.frame.iloc[rows][[*features, self.name]].reset_index(
            drop=True
        )
        task = (
            "regression"
            if self.project.kind == "regression"
            else "classification"
        )
        config = dataclasses.replace(leakage.CERTIFIED, seed=self.project.seed)
        report = scanner.Scanner(
            target=self.name, task=task, cfg=config
        ).screen(frame)
        suspects = [f for f in report.findings if f.suspect]
        family = max(report.family, 1)
        found = {
            "flag": bool(suspects),
            "p": min(
                1.0, family * min((f.p_value for f in suspects), default=1.0)
            ),
            "suspects": sorted({str(f.feature) for f in suspects}),
        }
        self.cache[key] = found
        return found

    def drift(self, index: int) -> float | None:
        """The drift monitor's p-value for round `index`, or None."""
        key = ("drift", index)
        if key not in self.cache:
            batch = self.project.sample(index)
            table = self.frame.iloc[self.explored()]
            self.cache[key] = (
                None if batch is None else self.tests.drift(table, batch)
            )
        return self.cache[key]


class Engine(Table):
    """The promotion rule every arm shares: dummy, gaps and evidence."""

    def baseline(
        self,
        metric: str,
        truth: numpy.ndarray,
        pool: tuple[str, ...] = OUTSIDE,
    ) -> numpy.ndarray:
        """The dummy's per-row losses on `truth`.

        Args:
            metric: The per-row loss.
            truth: The scored rows' targets.
            pool: The splits the dummy is fitted on: the rows the tool was
                given (c15.md, Arms: "a dummy fitted on the same rows"),
                `X` for every arm.

        Returns:
            One loss per scored row.
        """
        rows = numpy.concatenate([self.carve[split] for split in pool])
        dummy = self.losses.dummy(metric, self.codes[rows], self.classes)
        if self.project.kind == "regression":
            prediction = numpy.full(len(truth), dummy)
        else:
            prediction = numpy.tile(dummy, (len(truth), 1))
        return self.losses.rows(metric, truth, prediction)

    def difference(
        self,
        metric: str,
        truth: numpy.ndarray,
        prediction: numpy.ndarray,
        pool: tuple[str, ...] = OUTSIDE,
    ) -> numpy.ndarray:
        """Per-row loss of the dummy (fitted on `pool`) minus the tool's."""
        model = self.losses.rows(metric, truth, prediction)
        return self.baseline(metric, truth, pool) - model

    def relative(
        self,
        metric: str,
        truth: numpy.ndarray,
        prediction: numpy.ndarray,
        pool: tuple[str, ...] = OUTSIDE,
    ) -> float:
        """The mean gain over the dummy as a share of the dummy's mean loss.

        It puts metrics of different units on one scale, for the metric
        move.
        """
        dummy = float(self.baseline(metric, truth, pool).mean())
        gain = float(self.difference(metric, truth, prediction, pool).mean())
        return gain / dummy if dummy > 0 else 0.0

    def prove(
        self,
        metric: str,
        rows: numpy.ndarray,
        prediction: numpy.ndarray,
        seed: int,
    ) -> dict[str, float]:
        """The promotion evidence of a tool's predictions on rows of `C`.

        Args:
            metric: The per-row loss.
            rows: Row positions the tool never saw (a fold of `C`, or all
                of it).
            prediction: The tool's predictions on them.
            seed: Seeds the sign flips.

        Returns:
            `p` (sign flip), `e` (normal mixture, its prior matched to the
            bar `promotion_folds / lifecycle_alpha` of a promotion test
            under the full arm's alpha-spending), `gap` (mean gap) and
            `rows`.
        """
        gaps = self.difference(metric, self.codes[rows], prediction)
        return {
            "p": self.tests.flip(gaps, self.config.permutations, seed),
            "e": self.tests.mixture(
                gaps,
                self.tests.precision(self.config.folds, self.config.level),
            ),
            "gap": float(gaps.mean()) if gaps.size else 0.0,
            "rows": float(len(rows)),
        }

    def gains(
        self, rows: numpy.ndarray, prediction: numpy.ndarray
    ) -> dict[str, float]:
        """Each registered metric's relative gain on rows already opened."""
        truth = self.codes[rows]
        return {
            metric: self.relative(metric, truth, prediction)
            for metric in self.losses.metrics(self.project.kind)
        }
