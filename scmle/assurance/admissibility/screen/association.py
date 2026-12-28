"""Missingness and record-purity statistics and their lower bounds."""

import dataclasses
import logging
import math

import numpy
import pandas
from scipy import stats

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.fitting import Bootstrap
from scmle.assurance.admissibility.screen.settings import Statistic

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Missing:
    """Where one column's value is missing, against the outcome's classes.

    Attributes:
        flags: Boolean array of length n, True where the value is missing.
    """

    flags: numpy.ndarray

    def chisquare(
        self, labels: numpy.ndarray, totals: numpy.ndarray
    ) -> numpy.ndarray:
        """Computes the Pearson chi-square of the missing-by-class table.

        Both the missing and the present rows, and every class, must be
        non-empty; otherwise a zero expected count gives a non-finite value.

        Args:
            labels: Array of shape (B, n) of class codes, B versions of the
                outcome.
            totals: Number of rows of each class.

        Returns:
            A length-B array with the chi-square of each version.
        """
        n = labels.shape[1]
        absent = float(self.flags.sum())
        present = n - absent
        flags = self.flags.astype("float64")
        chi = numpy.zeros(labels.shape[0])
        for k, total in enumerate(totals):
            a = (labels == k) @ flags
            chi += (a - absent * total / n) ** 2 / (absent * total / n)
            chi += ((total - a) - present * total / n) ** 2 / (
                present * total / n
            )
        return chi

    def cramer(self, totals: numpy.ndarray) -> Statistic:
        """Builds the Cramer's V statistic of missingness against the outcome.

        Args:
            totals: Number of rows of each class.

        Returns:
            A function mapping an array of shape (B, n) of class-code
            versions to a length-B array of V values.
        """
        n = len(self.flags)

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            return numpy.sqrt(self.chisquare(labels, totals) / n)

        return compute

    def resample(
        self,
        classes: numpy.ndarray,
        count: int,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """One-sided lower confidence bound of Cramer's V by bootstrap.

        Rows are resampled, or whole groups when `groups` is given. Draws
        that lose the missing rows, the present rows or a whole class are
        skipped; with none left the bound is -inf.

        Args:
            classes: Class code per row.
            count: Number of classes.
            cfg: Settings (`bootstrap`, `confidence`).
            groups: Group label per row, or None.
            rng: Random generator.

        Returns:
            The `1 - confidence` quantile of the bootstrap values of V, or
            -inf.
        """
        resampled = Bootstrap(rows=len(self.flags), groups=groups)
        values = []
        for index in resampled.draws(cfg.bootstrap, rng):
            sample = self.flags[index]
            if sample.all() or not sample.any():
                continue
            labels = classes[index]
            totals = numpy.bincount(labels, minlength=count).astype("float64")
            if (totals == 0).any():
                continue
            chi = Missing(flags=sample).chisquare(labels[None, :], totals)[0]
            values.append(math.sqrt(chi / len(sample)))
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - cfg.confidence))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recorded:
    """Where one column's value is recorded, against the outcome's classes.

    Attributes:
        flags: Boolean array of length n, True where the value is recorded.
    """

    flags: numpy.ndarray

    @staticmethod
    def purge(
        share: numpy.ndarray, base: numpy.ndarray, classes: int
    ) -> numpy.ndarray:
        """Standardizes a class's share of the recorded rows to equal classes.

        A value recorded only for one outcome holds back every row of the
        others; a value recorded at random holds back none, and its
        commonest class keeps the table's base rate, which on an imbalanced
        table (98 percent negatives) is already above any absolute ceiling.
        The share the recorded values hold back of the other classes'
        expected rows, `(1 - share) / (1 - base)` left in, is carried to a
        table of `classes` equal classes (direct standardization):
        `1 - (1 - share) (1 - 1 / K) / (1 - base)`. On a table of equal
        classes it is the share itself, so the association ceiling keeps its
        meaning there; it is 1 when only that class is recorded, whatever
        the base rate.

        Args:
            share: The class's share of the recorded rows.
            base: Its share of all rows.
            classes: Classes of the outcome, `K`.

        Returns:
            The standardized share; 0 where the class is every row (no other
            class can be held back).
        """
        rest = 1.0 - base
        whole = numpy.isclose(rest, 0.0)
        safe = numpy.where(whole, 1.0, rest)
        spread = 1.0 - 1.0 / max(classes, 1)
        return numpy.where(whole, 0.0, 1.0 - (1.0 - share) * spread / safe)

    def assay(self) -> Statistic:
        """Builds the record-purity statistic.

        Returns:
            A function mapping an array of shape (B, n) of class-code
            versions to a length-B array holding, for each, the largest
            share of one class among the recorded rows, standardized to
            equal classes (`purge`).
        """
        flags = self.flags.astype("float64")
        count = float(flags.sum())

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            k = int(labels.max()) + 1
            shares = [
                Recorded.purge(
                    (labels == c) @ flags / count,
                    (labels == c).mean(axis=-1),
                    k,
                )
                for c in range(k)
            ]
            return numpy.max(shares, axis=0)  # type: ignore[no-any-return, unused-ignore]  # Any on older NumPy stubs

        return compute

    def dominance(
        self,
        classes: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
    ) -> float:
        """One-sided lower bound of the record purity (`assay`).

        The class is the one whose standardized share is largest; its share
        among recorded rows is bounded by Clopper-Pearson and standardized
        to equal classes (`purge`, increasing in the share, so the bound
        carries over). With groups the number of trials is the number of
        groups holding a recorded row (at most the rows), the conservative
        count when rows of one group move together.

        Args:
            classes: Class code per row.
            cfg: Settings (`confidence`).
            groups: Group label per row, or None.

        Returns:
            The corrected lower bound, or 0.0 when the rounded count of
            successes is zero or the class is every row.
        """
        recorded = self.flags
        labels = classes[recorded]
        counts = numpy.bincount(labels, minlength=int(classes.max()) + 1)
        base = numpy.bincount(classes) / len(classes)
        shares = counts / len(labels)
        chosen = int(numpy.argmax(Recorded.purge(shares, base, len(base))))
        trials = len(labels)
        if groups is not None:
            trials = min(trials, len(pandas.unique(groups[recorded])))
        wins = round(float(shares[chosen]) * trials)
        if wins == 0:
            return 0.0
        low = stats.beta.ppf(1.0 - cfg.confidence, wins, trials - wins + 1)
        return float(
            Recorded.purge(
                numpy.asarray(low), numpy.asarray(base[chosen]), len(base)
            )
        )
