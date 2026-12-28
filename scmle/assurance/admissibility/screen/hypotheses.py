"""How the screen proposes its hypotheses, and the skill of columns and pairs.

Every column raises skill, echo, missingness and record-purity hypotheses
(`mechanisms`) as its values allow; together they form one
Benjamini-Yekutieli family.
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
from scmle.assurance.admissibility.screen.fitting import Column
from scmle.assurance.admissibility.screen.mechanisms import Echo
from scmle.assurance.admissibility.screen.mechanisms import Echoed
from scmle.assurance.admissibility.screen.mechanisms import Gap
from scmle.assurance.admissibility.screen.mechanisms import Learned
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.mechanisms import Pure
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.pairing import Orbit
from scmle.assurance.admissibility.screen.pairing import Pair
from scmle.assurance.admissibility.screen.settings import ECHO
from scmle.assurance.admissibility.screen.settings import MIN_CLASSES
from scmle.assurance.admissibility.screen.settings import SKILL

logger = logging.getLogger(__name__)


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
            Learned(
                feature=name,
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
            aside = Learned(
                feature=name,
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
        targets = problem.targets()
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
            scores.append(problem.rate(row, fitted))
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
        found: list[Pending] = [
            Pure(
                feature=name,
                observed=float(pure(codes[None, :])[0]),
                statistic=pure,
                binned=True,
            )
        ]
        if self.structured:
            stat = Missing(flags=missing).cramer(totals)
            observed = float(stat(codes[None, :])[0])
            found.append(
                Gap(
                    feature=name,
                    observed=observed,
                    statistic=stat,
                    binned=True,
                )
            )
            return found
        test = leakage.Missingness.test(series, outcome, self.task, self.cfg)
        if test is not None:
            found.append(
                Gap(
                    feature=name,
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
                    Echoed(
                        feature=str(name),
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
