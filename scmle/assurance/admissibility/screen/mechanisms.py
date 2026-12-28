"""The hypotheses of a scan, one subclass per mechanism, and the echo test.

A `Pending` hypothesis carries its observed statistic and permutation counts
while the shared permutations are drawn; each mechanism's subclass bounds its
effect its own way once the hypothesis is significant (`Pending.floor`), so
no step of the screen branches on the mechanism's name.
"""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.association import Missing
from scmle.assurance.admissibility.screen.association import Recorded
from scmle.assurance.admissibility.screen.fitting import Bootstrap
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.settings import DUPLICATION
from scmle.assurance.admissibility.screen.settings import ECHO
from scmle.assurance.admissibility.screen.settings import ENCODING
from scmle.assurance.admissibility.screen.settings import MISSING
from scmle.assurance.admissibility.screen.settings import NATURAL
from scmle.assurance.admissibility.screen.settings import PURITY
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True, kw_only=True)
class Pending:
    """One hypothesis while the shared permutations are drawn.

    Each mechanism is a subclass; one that bounds its effect its own way
    overrides `estimate`, whose base bounds the missing-value indicator.

    Attributes:
        mechanism: The mechanism the hypothesis tests (`MECHANISM_DEFECTS`).
        feature: Column name.
        observed: Observed statistic.
        statistic: Function of a batch of permuted labels, or None when the
            p-value is analytic.
        binned: Whether the statistic reads the binned outcome.
        p_value: Analytic p-value, when there is no statistic.
        exceed: Permutations with a statistic at least the observed one.
        drawn: Permutations drawn for it.
        active: Whether it still draws permutations.
        data: What the effect bound reads: the column's basis for a skill
            hypothesis, the column as the target (`Echo.forecast`) for an
            echo; None otherwise.
        columns: The columns a skill hypothesis reads: one, or the two of
            a pair; empty otherwise.
        bound: The lower confidence bound of an analytic hypothesis whose
            bound comes with its test (`records`); None otherwise.
        capped: Whether `observed` is only the tie bound of a skill
            (`Problem.reach`) at or below its ceiling, so nothing was fitted
            and the hypothesis cannot be a suspect.
        outside: Whether it is out of the family: a skill bounded at or
            below its ceiling under every pairing (`Orbit.peak`), kept
            only as part of the rest of its table (`Skill.rival`).
    """

    mechanism: ClassVar[str]

    feature: str
    observed: float
    statistic: Statistic | None
    binned: bool
    p_value: float | None = None
    exceed: int = 0
    drawn: int = 0
    active: bool = True
    data: numpy.ndarray | None = None
    columns: tuple[str, ...] = ()
    bound: float | None = None
    capped: bool = False
    outside: bool = False

    @staticmethod
    def caps(cfg: leakage.Config) -> dict[str, float]:
        """Looks up the pre-registered ceiling of each mechanism's effect size.

        Args:
            cfg: Settings holding the ceilings.

        Returns:
            A dict from mechanism to ceiling; missingness and record purity
            share the association ceiling, and the record mechanisms have
            the honest limit `NATURAL`.
        """
        # Echo is an association of the column with the target read without
        # any fit (agreement, or unfitted R^2), so it shares the association
        # ceiling: no new threshold.
        return {
            SKILL: cfg.skill,
            MISSING: cfg.ceiling,
            PURITY: cfg.ceiling,
            ECHO: cfg.ceiling,
            ENCODING: NATURAL,
            DUPLICATION: NATURAL,
        }

    @staticmethod
    def members(pending: Sequence["Pending"]) -> list["Pending"]:
        """The hypotheses of the family: all but those left out of it.

        Args:
            pending: The hypotheses formed.

        Returns:
            Those not `outside` the family, in order.
        """
        return [h for h in pending if not h.outside]

    @staticmethod
    def sift(pending: Sequence["Pending"], cfg: leakage.Config) -> int:
        """Stops, before any permutation, each hypothesis that cannot pass.

        A suspect needs a lower confidence bound above its mechanism's
        ceiling, and the bound (a low bootstrap quantile) lies below the
        observed statistic, so a hypothesis whose observed statistic is at
        or below the ceiling draws no permutations: it keeps no permutation
        count, and the step-up rule reads its p-value as 1. Raising p-values
        to 1 keeps every p-value valid (`p' >= p` is super-uniform under its
        null), so the Benjamini-Yekutieli control holds under arbitrary
        dependence, and the step-up rule can only reject fewer of the
        others. Permutations are then spent only where a suspect is
        possible, which keeps a wide table with no strong column inside the
        time budget instead of declining it.

        Args:
            pending: The hypotheses of the family; changed in place.
            cfg: Settings holding the ceilings.

        Returns:
            How many hypotheses with a permutation statistic stay active.
        """
        ceilings = Pending.caps(cfg)
        left = 0
        for h in pending:
            if h.statistic is None:
                continue
            h.active = h.observed > ceilings[h.mechanism]
            left += h.active
        return left

    @staticmethod
    def tested(
        pending: Sequence["Pending"], names: Sequence[Hashable]
    ) -> tuple[str, ...]:
        """Lists the candidate columns that have a hypothesis, in order.

        A pair's members have hypotheses of their own (a two-level column
        has a skill test), so pair names are left out.

        Args:
            pending: The hypotheses of the family.
            names: Candidate columns.

        Returns:
            The column names, each once.
        """
        listed = {str(n) for n in names}
        return tuple(
            dict.fromkeys(
                h.feature
                for h in Pending.members(pending)
                if h.feature in listed
            )
        )

    def floor(
        self,
        problem: Problem,
        frame: pandas.DataFrame,
        codes: numpy.ndarray,
        totals: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
    ) -> float:
        """Bounds the effect of this hypothesis, once significant, from below.

        Args:
            problem: The encoded outcome with its folds.
            frame: The chosen rows.
            codes: Class code of the binned outcome per row.
            totals: Rows per class.
            cfg: Settings.
            groups: Group label per row, or None.

        Returns:
            The lower confidence bound of the statistic the mechanism
            measures; a skill or echo hypothesis reads its `data`.
        """
        if self.bound is not None:
            return self.bound
        path = f"leakage.screen.{self.mechanism}.{self.feature}"
        rng = randomness.Stream(seed=cfg.seed, component=path, index=0).spawn()
        return self.estimate(problem, frame, codes, totals, cfg, groups, rng)

    def estimate(
        self,
        problem: Problem,
        frame: pandas.DataFrame,
        codes: numpy.ndarray,
        totals: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """Bounds the association of the missing-value indicator from below.

        Args:
            problem: The encoded outcome with its folds; unused here.
            frame: The chosen rows.
            codes: Class code of the binned outcome per row.
            totals: Rows per class.
            cfg: Settings.
            groups: Group label per row, or None.
            rng: The hypothesis's own random generator.

        Returns:
            The lower confidence bound of Cramer's V of the indicator.
        """
        del problem
        missing = frame[self.feature].isna().to_numpy()
        return Missing(flags=missing).resample(
            codes, len(totals), cfg, groups, rng
        )


@dataclasses.dataclass(slots=True, kw_only=True)
class Gap(Pending):
    """A missingness hypothesis: the missing-value indicator and the outcome."""

    mechanism = MISSING


@dataclasses.dataclass(slots=True, kw_only=True)
class Learned(Pending):
    """A skill hypothesis: a column (or pair) predicting the outcome."""

    mechanism = SKILL

    def estimate(
        self,
        problem: Problem,
        frame: pandas.DataFrame,
        codes: numpy.ndarray,
        totals: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """Bounds the skill of the design by bootstrap (`Bootstrap.temper`).

        Args:
            problem: The encoded outcome with its folds.
            frame: The chosen rows.
            codes: Class code of the binned outcome per row.
            totals: Rows per class.
            cfg: Settings.
            groups: Group label per row, or None.
            rng: The hypothesis's own random generator.

        Returns:
            The lower confidence bound of the skill; with no design, the
            missing-value bound of the base.
        """
        if self.data is None:
            return Pending.estimate(
                self, problem, frame, codes, totals, cfg, groups, rng
            )
        draws = Bootstrap(rows=len(problem.y), groups=groups)
        return draws.temper(problem, self.data, cfg, rng)


@dataclasses.dataclass(slots=True, kw_only=True)
class Echoed(Pending):
    """An echo hypothesis: a column read as the target, with no fit."""

    mechanism = ECHO

    def estimate(
        self,
        problem: Problem,
        frame: pandas.DataFrame,
        codes: numpy.ndarray,
        totals: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """Bounds the echo statistic by bootstrap (`Echo.hedge`).

        Args:
            problem: The encoded outcome with its folds.
            frame: The chosen rows.
            codes: Class code of the binned outcome per row.
            totals: Rows per class.
            cfg: Settings.
            groups: Group label per row, or None.
            rng: The hypothesis's own random generator.

        Returns:
            The lower confidence bound of the echo; with no column read as
            the target, the missing-value bound of the base.
        """
        if self.data is None:
            return Pending.estimate(
                self, problem, frame, codes, totals, cfg, groups, rng
            )
        return Echo(problem=problem).hedge(self.data, cfg, groups, rng)


@dataclasses.dataclass(slots=True, kw_only=True)
class Pure(Pending):
    """A record-purity hypothesis: the commonest class where a value is kept."""

    mechanism = PURITY

    def estimate(
        self,
        problem: Problem,
        frame: pandas.DataFrame,
        codes: numpy.ndarray,
        totals: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """Bounds the purity share exactly (`Recorded.dominance`).

        Args:
            problem: The encoded outcome; unused.
            frame: The chosen rows.
            codes: Class code of the binned outcome per row.
            totals: Rows per class; unused.
            cfg: Settings.
            groups: Group label per row, or None.
            rng: Random generator; unused, the bound is exact.

        Returns:
            The lower confidence bound of the purity share.
        """
        del problem, totals, rng
        recorded = frame[self.feature].notna().to_numpy()
        return Recorded(flags=recorded).dominance(codes, cfg, groups)


@dataclasses.dataclass(slots=True, kw_only=True)
class Duplicated(Pending):
    """The duplication hypothesis of a table's records, bounded analytically."""

    mechanism = DUPLICATION


@dataclasses.dataclass(slots=True, kw_only=True)
class Encoded(Pending):
    """A target-mean hypothesis of a column, bounded analytically."""

    mechanism = ENCODING


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Echo:
    """A column read as the target itself, with no fit.

    Attributes:
        problem: The encoded target.
    """

    problem: Problem

    def forecast(
        self,
        series: pandas.Series,
        outcome: pandas.Series,
        ceiling: float,
    ) -> numpy.ndarray | None:
        """Reads a column as the target itself, when it could echo it.

        A field recorded after the outcome often is the outcome, written again
        with errors: the label with some entries garbled, or the number plus
        noise. Read as a prediction without any fitting, it agrees with the
        target almost everywhere, which a legitimate predictor, however strong,
        does not: it is on its own scale. The column is returned only when it
        can reach `ceiling`, decided on its marginal and the target's alone, so
        the choice does not depend on how the two are paired and the
        permutation p-value stays exact.

        For classes, agreement is at most `sum_k min(x_k, y_k) / n`, `x_k` and
        `y_k` counting the rows where the column and the target hold class `k`,
        so that must exceed `ceiling`; a column spelling fewer than two classes
        agrees equally under every pairing and has no test. For a number, the
        unfitted
        R^2 is `1 - mean((y - x)^2) / var(y)`, and `mean((y - x)^2)` is at least
        both `(mean(y) - mean(x))^2` and `(sd(y) - sd(x))^2`; with
        `slack = sqrt(1 - ceiling)` the means and the standard deviations must
        each lie within `slack * sd(y)` of the target's.

        Args:
            series: The column.
            outcome: The target column.
            ceiling: The echo ceiling.

        Returns:
            For classes, the class code each value spells (-1 for no class);
            for a number with no missing values, the values; None when the
            column cannot echo the target above `ceiling`.
        """
        return self.problem.spell(series, outcome, ceiling)

    def reflect(self, data: numpy.ndarray) -> Statistic:
        """Builds the echo statistic of a column read as the target.

        Args:
            data: The column as the target, from `forecast`.

        Returns:
            A function mapping an array of shape (B, n) of target versions to
            a length-B array: the share of rows where the column spells the
            class, or `1 - sum((y - x)^2) / sum((y - mean(y))^2)` for a number.
        """
        problem = self.problem

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            return problem.echo(labels, data)

        return compute

    def hedge(
        self,
        data: numpy.ndarray,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> float:
        """One-sided lower confidence bound of the echo statistic by bootstrap.

        Rows are resampled, or whole groups when `groups` is given; a draw with
        a constant numeric target is skipped, and with none left the bound is
        -inf.

        Args:
            data: The column as the target, from `forecast`.
            cfg: Settings (`bootstrap`, `confidence`).
            groups: Group label per row, or None.
            rng: Random generator.

        Returns:
            The `1 - confidence` quantile of the bootstrap values, or -inf.
        """
        problem = self.problem
        resampled = Bootstrap(rows=len(problem.y), groups=groups)
        values = []
        for index in resampled.draws(cfg.bootstrap, rng):
            value = problem.agree(index, data)
            if value is not None:
                values.append(value)
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - cfg.confidence))
