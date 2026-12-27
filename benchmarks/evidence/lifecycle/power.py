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
* the two effects of c15.md, Amendment 2: `secondary_effect` (0.5, the
  secondary signal projects) and `positive_effect` (1.0, the deciding
  ones).

The model is the one the generator is built for, so the rates are upper
estimates for this generator: the product's own search can only do worse
on it. Each cell's rate has a binomial standard error of at most
`sqrt(0.25 / replicates)` (0.025 at the default 400).

    python -m benchmarks.evidence.lifecycle.power --replicates 400
"""

import argparse
import dataclasses
import logging
import sys

import numpy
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


# The designs compared, in the order c15.md, Sample size, lists them: the
# registration's, Amendment 1's, Amendment 1's under the anchor refusals,
# two between, Amendment 2's (registered) and the most powerful.
DESIGNS = (
    Design("C opened once, level alpha / 10 (registration)", 1, 10, 1),
    Design("10 folds, level alpha / 10, 10 tests (Amendment 1)", 0.1, 10, 10),
    Design("10 folds, level alpha / 10, 1 test (anchor refusals)", 0.1, 10, 1),
    Design("5 folds, level alpha / 5, 5 tests", 0.2, 5, 5),
    Design("2 folds, level alpha / 2, 2 tests (registered)", 0.5, 2, 2),
    Design("C opened once, level alpha", 1, 1, 1),
)


class Power:
    """Simulates the promotion rule on the signal generator.

    Attributes:
        config: The C15 settings.
        rng: The simulation's generator.
        tests: The evidence tests the arms use.
        losses: The per-row losses.
    """

    def __init__(self, config: settings.Settings, seed: int = SEED) -> None:
        """Binds the settings and seeds the simulation."""
        self.config = config
        self.rng = numpy.random.default_rng(seed)
        self.tests = evidence.Tests()
        self.losses = evidence.Losses()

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
        for effect in (self.config.secondary, self.config.effect):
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

    def main(self, arguments: list[str] | None = None) -> int:
        """Prints the table."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--replicates", type=int, default=REPLICATES)
        options = parser.parse_args(arguments)
        for line in self.table(options.replicates):
            sys.stdout.write(line + "\n")
        return 0


if __name__ == "__main__":
    sys.exit(Power(settings.Settings.load()).main())
