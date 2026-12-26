"""The fitting the four scmle arms share: carve, models, gates and seeds.

c15.md, Arms: the three scmle ablations differ from the full arm only in
the ledger wiring; models, gates, carve and seeds are unchanged. This
module is that shared part, so a fit is computed once per project and
configuration and every scmle arm reads the same numbers (the cache is
also what keeps a run inside its time).

The carve is drawn once per project from its seed: `holdout_share` of the
rows decide promotion (the confirmation set `C` of scmle, the holdout of
the comparators), and `holdout_share` of the remaining exploration rows
`X` are the tuning rows on which an arm that may no longer read `C` ranks
features and families. The tool fits on the rest of `X`.

The tool is a fast stand-in for the product's model search: three
scikit-learn families (`linear`, `boosting`, `forest`) at their defaults,
categories coded by the fitting rows. It is not `scmle.api.project.Project`
(c15.md, Where the current module differs: the arms' ledger switches do not
exist in the product yet), and the report says so.

The leakage gate is the product's admissibility screen
(`scmle.assurance.admissibility.screen.screen`) at its certified settings,
run on `X`.
"""

import dataclasses
import functools
import logging
import time
from typing import Any

import numpy
import pandas
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
import threadpoolctl

from benchmarks.evidence.lifecycle import evidence
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import screen
from scmle.assurance.ledger import usage

logger = logging.getLogger(__name__)

FAMILIES = ("boosting", "linear", "forest")
# CPU threads of every fit. c15.md, Arms, gives every arm the same CPU
# count; one thread per fit keeps a round's many small fits from spending
# their time in thread start-up (a 2250-row boosting fit took 1.7 s on 12
# threads and 0.07 s on one, on a loaded machine), and the competitors get
# the same count (`competitor.Command`).
THREADS = 1
SPLITS = ("fit", "tune", "decide")
# The rows a tool is fitted on: the scmle stand-in fits on `fit`, a
# comparator on every row outside the holdout (`fit` and `tune`).
FIT = ("fit",)
OUTSIDE = ("fit", "tune")


@dataclasses.dataclass(frozen=True)
class Fit:
    """One fitted tool's predictions on the rows that are scored.

    Attributes:
        tune: Predictions on the tuning rows.
        decide: Predictions on the deciding rows.
        seconds: Wall time of the fit.
    """

    tune: numpy.ndarray
    decide: numpy.ndarray
    seconds: float


class Table:
    """The drawn table of one project: carve, coding, gates, cached.

    Attributes:
        project: The project.
        config: The C15 settings.
        frame: The drawn table.
        name: The target column.
        codes: The target as numbers (class codes for classification).
        classes: Number of classes (0 for regression).
        coded: The features with categories coded as numbers.
        carve: Row positions of each split (`fit`, `tune`, `decide`).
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
        if project.kind == "regression":
            self.codes = target.to_numpy(dtype=float)
            self.classes = 0
        else:
            labels = sorted(target.astype(str).unique())
            self.codes = (
                target.astype(str)
                .map({v: i for i, v in enumerate(labels)})
                .to_numpy(float)
            )
            self.classes = len(labels)
        order = numpy.random.default_rng([project.seed, 4]).permutation(
            len(target)
        )
        decide = round(config.holdout * len(order))
        rest = order[decide:]
        tune = round(config.holdout * len(rest))
        self.carve = {
            "decide": numpy.sort(order[:decide]),
            "tune": numpy.sort(rest[:tune]),
            "fit": numpy.sort(rest[tune:]),
        }
        self.coded = self.encode()
        self.cache: dict[Any, Any] = {}
        self.losses = evidence.Losses()
        self.tests = evidence.Tests()

    def columns(self) -> tuple[str, ...]:
        """Every feature column, in table order."""
        return tuple(str(c) for c in self.frame.columns if c != self.name)

    def explored(self) -> numpy.ndarray:
        """Row positions of the exploration set `X` (fit and tune rows)."""
        return numpy.sort(
            numpy.concatenate([self.carve["fit"], self.carve["tune"]])
        )

    def encode(self) -> pandas.DataFrame:
        """The features as numbers: categories coded by the fitting rows.

        Returns:
            One float column per feature; an unseen category is NaN.
        """
        coded = {}
        fitting = self.frame.iloc[self.carve["fit"]]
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
        report = screen.screen(frame, self.name, task, config)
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

    @functools.cached_property
    def fingerprint(self) -> str:
        """A fingerprint of the exploration rows and target (the anchor key)."""
        rows = self.explored()
        return usage.fingerprint(
            self.frame.iloc[rows].drop(columns=[self.name]),
            self.frame.iloc[rows][self.name],
        )


class Engine(Table):
    """The fits and promotion evidence the scmle arms share, cached."""

    def estimator(self, family: str, seed: int) -> Any:
        """A tool of one family at its defaults.

        Args:
            family: `boosting`, `linear` or `forest`.
            seed: Its random state.

        Returns:
            An unfitted scikit-learn estimator or pipeline.
        """
        regression = self.project.kind == "regression"
        filler = impute.SimpleImputer(
            strategy="median", keep_empty_features=True
        )
        if family == "boosting":
            if regression:
                return ensemble.HistGradientBoostingRegressor(random_state=seed)
            return ensemble.HistGradientBoostingClassifier(random_state=seed)
        if family == "forest":
            model = (
                ensemble.RandomForestRegressor(random_state=seed, n_jobs=1)
                if regression
                else ensemble.RandomForestClassifier(
                    random_state=seed, n_jobs=1
                )
            )
            return pipeline.make_pipeline(filler, model)
        model = (
            linear_model.Ridge()
            if regression
            else linear_model.LogisticRegression(max_iter=1000)
        )
        return pipeline.make_pipeline(
            filler, preprocessing.StandardScaler(), model
        )

    def fit(self, features: tuple[str, ...], family: str, seed: int) -> Fit:
        """Fits one tool on the fitting rows, once per configuration.

        Args:
            features: The columns it reads.
            family: Its family.
            seed: Its random state.

        Returns:
            Its predictions on the tuning and deciding rows.
        """
        key = ("fit", features, family, seed)
        if key in self.cache:
            return self.cache[key]
        start = time.perf_counter()
        model = self.estimator(family, seed)
        rows = self.carve["fit"]
        matrix = self.coded[list(features)].to_numpy()
        with threadpoolctl.threadpool_limits(THREADS):
            model.fit(matrix[rows], self.codes[rows])
        found = Fit(
            tune=self.predict(model, matrix[self.carve["tune"]]),
            decide=self.predict(model, matrix[self.carve["decide"]]),
            seconds=time.perf_counter() - start,
        )
        self.cache[key] = found
        return found

    def predict(self, model: Any, matrix: numpy.ndarray) -> numpy.ndarray:
        """Point predictions, or probabilities over every class."""
        if self.project.kind == "regression":
            return numpy.asarray(model.predict(matrix), dtype=float)
        known = numpy.asarray(model.classes_, dtype=int)
        full = numpy.zeros((len(matrix), self.classes))
        full[:, known] = model.predict_proba(matrix)
        return full

    def baseline(
        self, metric: str, truth: numpy.ndarray, pool: tuple[str, ...] = FIT
    ) -> numpy.ndarray:
        """The dummy's per-row losses on `truth`.

        Args:
            metric: The per-row loss.
            truth: The scored rows' targets.
            pool: The splits the dummy is fitted on: the rows the tool was
                fitted on (c15.md, Arms: "a dummy fitted on the same
                rows"), the fitting rows for the scmle stand-in and every
                row outside the holdout for a comparator.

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

    def gaps(self, fitted: Fit, metric: str, split: str) -> numpy.ndarray:
        """Per-row differences, dummy minus tool, on one split.

        Args:
            fitted: The fitted tool.
            metric: The per-row loss.
            split: `tune` or `decide`.

        Returns:
            Differences, positive where the tool is better.
        """
        truth = self.codes[self.carve[split]]
        prediction = fitted.tune if split == "tune" else fitted.decide
        return self.difference(metric, truth, prediction)

    def difference(
        self,
        metric: str,
        truth: numpy.ndarray,
        prediction: numpy.ndarray,
        pool: tuple[str, ...] = FIT,
    ) -> numpy.ndarray:
        """Per-row loss of the dummy (fitted on `pool`) minus the tool's."""
        model = self.losses.rows(metric, truth, prediction)
        return self.baseline(metric, truth, pool) - model

    def relative(
        self,
        metric: str,
        truth: numpy.ndarray,
        prediction: numpy.ndarray,
        pool: tuple[str, ...] = FIT,
    ) -> float:
        """The mean gain over the dummy as a share of the dummy's mean loss.

        It puts metrics of different units on one scale, for the metric
        move.
        """
        dummy = float(self.baseline(metric, truth, pool).mean())
        gain = float(self.difference(metric, truth, prediction, pool).mean())
        return gain / dummy if dummy > 0 else 0.0

    def evidence(
        self, features: tuple[str, ...], family: str, seed: int, metric: str
    ) -> dict[str, float]:
        """The promotion evidence on the deciding rows, once per config.

        Args:
            features: The columns the tool reads.
            family: Its family.
            seed: Its random state, which also seeds the tests.
            metric: The per-row loss.

        Returns:
            `p` (sign flip), `e` (normal mixture), `gap` (mean gap) and
            `seconds` (fit time).
        """
        key = ("evidence", features, family, seed, metric)
        if key in self.cache:
            return self.cache[key]
        fitted = self.fit(features, family, seed)
        gaps = self.gaps(fitted, metric, "decide")
        found = {
            "p": self.tests.flip(gaps, self.config.permutations, seed),
            "e": self.tests.mixture(
                gaps,
                self.tests.precision(self.config.rounds, self.config.level),
            ),
            "gap": float(gaps.mean()) if gaps.size else 0.0,
            "seconds": fitted.seconds,
        }
        self.cache[key] = found
        return found

    def board(
        self, features: tuple[str, ...], seed: int, metric: str, split: str
    ) -> dict[str, float]:
        """The leaderboard: each family's mean gap on one split."""
        return {
            family: float(
                self.gaps(
                    self.fit(features, family, seed), metric, split
                ).mean()
            )
            for family in FAMILIES
        }

    def gains(
        self, features: tuple[str, ...], family: str, seed: int, split: str
    ) -> dict[str, float]:
        """Each registered metric's relative gain on one split."""
        fitted = self.fit(features, family, seed)
        truth = self.codes[self.carve[split]]
        prediction = fitted.tune if split == "tune" else fitted.decide
        return {
            metric: self.relative(metric, truth, prediction)
            for metric in self.losses.metrics(self.project.kind)
        }
