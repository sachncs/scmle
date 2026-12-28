"""The hypotheses the screen tests, and the bound of each significant one.

Every column raises skill, echo, missingness and record-purity hypotheses
as its values allow; together they form one Benjamini-Yekutieli family.
"""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging
import math

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.association import Missing
from scmle.assurance.admissibility.screen.association import Recorded
from scmle.assurance.admissibility.screen.fitting import Bootstrap
from scmle.assurance.admissibility.screen.fitting import Column
from scmle.assurance.admissibility.screen.fitting import Problem
from scmle.assurance.admissibility.screen.pairing import Orbit
from scmle.assurance.admissibility.screen.pairing import Pair
from scmle.assurance.admissibility.screen.settings import DUPLICATION
from scmle.assurance.admissibility.screen.settings import ECHO
from scmle.assurance.admissibility.screen.settings import ENCODING
from scmle.assurance.admissibility.screen.settings import MIN_CLASSES
from scmle.assurance.admissibility.screen.settings import MISSING
from scmle.assurance.admissibility.screen.settings import NATURAL
from scmle.assurance.admissibility.screen.settings import PURITY
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.assurance.admissibility.screen.spelling import Spelling
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True, kw_only=True)
class Pending:
    """One hypothesis while the shared permutations are drawn.

    Attributes:
        feature: Column name.
        mechanism: `skill`, `missingness` or `record_purity`.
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

    feature: str
    mechanism: str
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
        if self.mechanism == SKILL and self.data is not None:
            draws = Bootstrap(rows=len(problem.y), groups=groups)
            return draws.temper(problem, self.data, cfg, rng)
        if self.mechanism == ECHO and self.data is not None:
            return Echo(problem=problem).hedge(self.data, cfg, groups, rng)
        if self.mechanism == PURITY:
            recorded = frame[self.feature].notna().to_numpy()
            return Recorded(flags=recorded).dominance(codes, cfg, groups)
        missing = frame[self.feature].isna().to_numpy()
        return Missing(flags=missing).resample(
            codes, len(totals), cfg, groups, rng
        )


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
        problem = self.problem
        if problem.task == "classification":
            labels = pandas.factorize(outcome, sort=True)[1]
            codes = Spelling.classes(labels).recode(series)
            spelled = numpy.bincount(codes[codes >= 0], minlength=len(labels))
            held = numpy.bincount(problem.y, minlength=len(labels))
            reach = float(numpy.minimum(spelled, held).sum()) / len(codes)
            if numpy.count_nonzero(spelled) < MIN_CLASSES or reach <= ceiling:
                return None
            return codes
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if not numeric or series.isna().any():
            return None
        values = series.to_numpy(dtype="float64")
        spread = float(problem.y.std())
        slack = math.sqrt(1.0 - ceiling) * spread
        if abs(float(values.mean() - problem.y.mean())) > slack:
            return None
        if abs(float(values.std()) - spread) > slack:
            return None
        return values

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
            if problem.task == "classification":
                share: numpy.ndarray = (labels == data[None, :]).mean(axis=1)
                return share
            squares = ((labels - data[None, :]) ** 2).sum(axis=1)
            efficiency: numpy.ndarray = 1.0 - squares / problem.total
            return efficiency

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
            y = problem.y[index]
            if problem.task == "classification":
                values.append(float((y == data[index]).mean()))
                continue
            total = float(((y - y.mean()) ** 2).sum())
            if total > 0.0:
                values.append(
                    1.0 - float(((y - data[index]) ** 2).sum()) / total
                )
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - cfg.confidence))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Skill:
    """The skill hypotheses of single columns and pairs on one outcome.

    Attributes:
        problem: The encoded target with its folds.
    """

    problem: Problem

    def gauge(
        self,
        name: str,
        phi: numpy.ndarray,
        columns: tuple[str, ...] = (),
        most: float = math.inf,
        ceiling: float = -math.inf,
    ) -> list[Pending]:
        """Builds the skill hypothesis of one design, when it can carry any.

        A design whose skill is bounded at or below its ceiling (`most`, from
        `Problem.reach`) cannot be a suspect: `Pending.sift` would stop it
        before any permutation. It keeps its bound in place of its statistic
        (`capped`; `report.Trial.conclude` publishes it as `Finding.cap`, never
        as the observed statistic) and is not fitted, so it still counts in the
        family, as it did when fitted, and every decision is the one the fitted
        statistic gives.

        Args:
            name: Column or pair name.
            phi: The design.
            columns: The columns the design reads; `(name,)` when empty.
            most: An upper bound of its skill; infinity for none.
            ceiling: The skill ceiling; minus infinity to fit every design.

        Returns:
            The hypothesis with its observed skill (or its bound when capped),
            or nothing for a design of one column.
        """
        if phi.shape[1] <= 1:
            return []
        problem = self.problem
        statistic = problem.quantify(phi)
        capped = most <= ceiling
        observed = most if capped else float(statistic(problem.y[None, :])[0])
        return [
            Pending(
                feature=name,
                mechanism=SKILL,
                observed=observed,
                statistic=statistic,
                binned=False,
                data=phi,
                columns=columns or (name,),
                capped=capped,
            )
        ]

    def rate(
        self,
        name: str,
        series: pandas.Series,
        ceiling: float,
        columns: tuple[str, ...] = (),
        orbit: Orbit | None = None,
    ) -> list[Pending]:
        """Builds the skill hypothesis of one column, capped by its tie bound.

        A skill bounded at or below the ceiling under every pairing with the
        outcome (`Orbit.peak`) is left out of the family, chosen so before
        the pairing is seen; it keeps its design for the rest of its table.

        Args:
            name: Column or pair name.
            series: The column (a pair spelled as one).
            ceiling: The skill ceiling.
            columns: The columns it reads; `(name,)` when empty.
            orbit: What every pairing keeps (`Orbit.survey`); None forms
                every hypothesis in the family.

        Returns:
            What `gauge` returns for its basis and its bound (`Problem.reach`),
            or the design out of the family (`Pending.outside`).
        """
        problem = self.problem
        phi = Column(series=series).basis()
        top = math.inf if orbit is None else orbit.peak(series, problem)
        if top <= ceiling and phi.shape[1] > 1:
            aside = Pending(
                feature=name,
                mechanism=SKILL,
                observed=top,
                statistic=None,
                binned=False,
                p_value=1.0,
                active=False,
                data=phi,
                columns=columns or (name,),
                capped=True,
                outside=True,
            )
            return [aside]
        most = problem.reach(series)
        return self.gauge(name, phi, columns, most, ceiling)

    def rival(
        self,
        h: Pending,
        pending: Sequence[Pending],
        apart: Sequence[Hashable] = (),
    ) -> list[numpy.ndarray] | None:
        """Predictions of the other columns, which a skill suspect must outrun.

        A column above the skill ceiling is a suspect only when it also outruns
        the rest of its table (`report.Trial.conclude` bounds the paired
        difference, `Bootstrap.margin`). The rest is the better, by observed
        skill, of a cross-fitted linear stack of the other columns'
        single-column smoothers (each column's out-of-fold prediction from its
        skill design, one per class, with the same folds) and the best other
        column alone: a model of the rest can always pick one of its members,
        and on a small table the stack's weights cost more than they gain (iris:
        the stack of the three other columns scores about 0.975, petal length
        alone about 0.99). Stacking keeps one weight per column, so a wide table
        is not judged by a fit with more terms than rows. A legitimate
        measurement of the case has company: real tables whose single columns
        pass the ceiling (breast cancer radius, perimeter and area, mushroom
        odor, cell size and shape uniformity, iris petal width and length) are
        predicted about as well by their other columns. A leak reads the
        outcome, which the measurements of the case together do not match. A tie
        counts, so leaks that each predict the target perfectly do not hide one
        another. Requiring this only removes suspects, so the false-alarm
        control of the significant list is kept. Not guaranteed: an imperfect
        leak written into two columns is matched by its twin (the echo still
        sees a copy on the target's scale).

        Args:
            h: A skill hypothesis.
            pending: The family.
            apart: Columns never counted in another column's rest (the
                probe's plants, each judged against the real columns only).

        Returns:
            One array of out-of-fold predictions per scored outcome, as
            `Problem.predict` returns; None when no other column has a skill
            design.
        """
        problem = self.problem
        left = {str(c) for c in apart} | set(h.columns)
        others = [
            (p.observed, p.data, p.capped)
            for p in pending
            if p.mechanism == SKILL
            and p.data is not None
            and len(p.columns) == 1
            and p.columns[0] not in left
        ]
        if not others:
            return None
        if problem.task == "regression":
            targets = [problem.y.astype("float64")]
        else:
            targets = [
                (problem.y == k).astype("float64") for k in problem.wanted
            ]
        folds = problem.folds
        stacked = []
        scores = []
        for outcome in targets:
            row = outcome[None, :]
            stack = numpy.column_stack(
                [folds.fit(row, part[1])[0] for part in others]
            )
            fitted = folds.fit(row, stack)
            stacked.append(fitted[0])
            if problem.task == "regression":
                squares = float(((outcome - fitted[0]) ** 2).sum())
                scores.append(1.0 - squares / problem.total)
            else:
                scores.append(float(folds.aucs(fitted, row > 0)[0]))
        skill, design = self.best(others)
        if skill > float(numpy.mean(scores)):
            return problem.predict(design)
        return stacked

    def best(
        self, others: Sequence[tuple[float, numpy.ndarray, bool]]
    ) -> tuple[float, numpy.ndarray]:
        """The other column of highest skill, with its design.

        A capped column's statistic is only its tie bound (`gauge`), so its
        skill is fitted here when the bound could beat the best fitted skill
        so far; the choice is the one every fitted statistic gives.

        Args:
            others: Observed statistic, design and whether it is capped.

        Returns:
            The highest skill and its design.
        """
        ranked = sorted(others, key=lambda part: part[0], reverse=True)
        top, design = -math.inf, ranked[0][1]
        for observed, phi, capped in ranked:
            if observed <= top:
                break
            skill = observed
            if capped:
                skill = float(
                    self.problem.quantify(phi)(self.problem.y[None, :])[0]
                )
            if skill > top:
                top, design = skill, phi
        return top, design

    def reading(
        self, h: Pending, phi: numpy.ndarray, frame: pandas.DataFrame
    ) -> list[numpy.ndarray]:
        """Predictions of a skill suspect, which its rest must not match.

        The better, by observed skill, of the column's smoother and its linear
        reading (`line`), as the rest is the better of a stack and its best
        column (`rival`): a model of one ordered column can always rank by the
        value, and the smoother's ten knots cost a nearly perfect column part of
        its edge. A noisy class code (the binary threshold plant) scores about
        0.993 AUC through its smoother and 0.997 by its rank, which is what
        separates it from a stack of the nine other breast cancer columns
        (about 0.99): read through the smoother, 12 of 200 certificate worlds
        tied with the stack. Both readings are cross-fitted on the same folds,
        so neither reads its own held-out rows. A pair, or a column with few
        values, has the smoother only.

        Args:
            h: A skill hypothesis.
            phi: Its smoother's design (`h.data`).
            frame: The chosen rows.

        Returns:
            One array of out-of-fold predictions per scored outcome, as
            `Problem.predict` returns.
        """
        problem = self.problem
        smooth = problem.predict(phi)
        named = {str(c): c for c in frame.columns}
        design = None
        if len(h.columns) == 1 and h.columns[0] in named:
            design = Column(series=frame[named[h.columns[0]]]).line()
        if design is None:
            return smooth
        score = float(problem.quantify(design)(problem.y[None, :])[0])
        return problem.predict(design) if score > h.observed else smooth


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Proposal:
    """What every hypothesis of one table is formed from.

    Attributes:
        task: `classification` or `regression`.
        cfg: Settings.
        codes: Class code of the binned outcome per row.
        totals: Rows per class.
        structured: Whether rows are grouped or in time blocks, which
            replaces the analytic missingness test by a permutation one.
    """

    task: str
    cfg: leakage.Config
    codes: numpy.ndarray
    totals: numpy.ndarray
    structured: bool

    def hypothesize(
        self, name: str, series: pandas.Series, outcome: pandas.Series
    ) -> list[Pending]:
        """Builds the record-purity and missingness hypotheses of one column.

        Args:
            name: Column name.
            series: The column.
            outcome: The target column.

        Returns:
            No hypotheses when the column is all missing, never missing, or
            the outcome has a single class; otherwise the purity hypothesis
            followed by the missingness hypothesis, when one can be formed.
        """
        codes, totals = self.codes, self.totals
        missing = series.isna().to_numpy()
        if missing.all() or not missing.any() or len(totals) < MIN_CLASSES:
            return []
        recorded = ~missing
        pure = Recorded(flags=recorded).assay()
        found = [
            Pending(
                feature=name,
                mechanism=PURITY,
                observed=float(pure(codes[None, :])[0]),
                statistic=pure,
                binned=True,
            )
        ]
        if self.structured:
            stat = Missing(flags=missing).cramer(totals)
            observed = float(stat(codes[None, :])[0])
            found.append(
                Pending(
                    feature=name,
                    mechanism=MISSING,
                    observed=observed,
                    statistic=stat,
                    binned=True,
                )
            )
            return found
        test = leakage.Missingness.test(series, outcome, self.task, self.cfg)
        if test is not None:
            found.append(
                Pending(
                    feature=name,
                    mechanism=MISSING,
                    observed=test.association,
                    statistic=None,
                    binned=True,
                    p_value=test.p_value,
                    active=False,
                )
            )
        return found

    def propose(
        self,
        frame: pandas.DataFrame,
        target: str,
        names: Sequence[Hashable],
        problem: Problem,
    ) -> tuple[list[Pending], tuple[str, ...]]:
        """Forms every hypothesis of the family, as the scan and `measure` do.

        Per column: skill, record purity and missingness (`hypothesize`) and
        echo (`Echo.forecast`); then the joint skill of each pair of two-level
        columns, while there are no more pairs than candidate columns. A skill
        bounded at or below the ceiling under every pairing is out of the family
        (`Skill.rate`); one whose tie bound is is not fitted (`Skill.gauge`).

        Args:
            frame: The chosen rows, including the target.
            target: Target column.
            names: Candidate columns.
            problem: The encoded target with its folds; its task is `task`.

        Returns:
            The hypotheses with their observed statistics, and a note when the
            pairs were too many to screen.
        """
        ceiling = Pending.caps(self.cfg)[ECHO]
        skill = Pending.caps(self.cfg)[SKILL]
        orbit = Orbit.survey(problem)
        skills, echo = Skill(problem=problem), Echo(problem=problem)
        pending: list[Pending] = []
        for name in names:
            series = frame[name]
            pending.extend(skills.rate(str(name), series, skill, (), orbit))
            pending.extend(self.hypothesize(str(name), series, frame[target]))
            data = echo.forecast(series, frame[target], ceiling)
            if data is not None:
                statistic = echo.reflect(data)
                observed = float(statistic(problem.y[None, :])[0])
                pending.append(
                    Pending(
                        feature=str(name),
                        mechanism=ECHO,
                        observed=observed,
                        statistic=statistic,
                        binned=False,
                        data=data,
                    )
                )
        found = Pair.choose(frame, names)
        if len(found) > len(names):
            note = (
                f"{len(found)} pairs of two-level columns, more than the "
                f"{len(names)} candidate columns, were not screened jointly: a "
                "target split over two columns may remain undetected"
            )
            return pending, (note,)
        for pair in found:
            pending.extend(
                skills.rate(
                    pair.name, pair.joint(frame), skill, pair.columns, orbit
                )
            )
        logger.debug("proposed %d hypotheses", len(pending))
        return pending, ()
