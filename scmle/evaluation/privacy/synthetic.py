"""Privacy attacks on a released (synthetic) table: extraction and risk.

Both probes read the released table given at construction, as the other
release probes do (`release.Release`), and are unassessable when nothing
is released.

- `Extraction` (G17): verbatim training rows in the release against how
  often each is duplicated in the training rows (Carlini et al. [125],
  Kandpal et al. [126]). The release stands for a generator's sampled
  outputs; a table has no generator likelihood to rank them by, so every
  released row is matched.
- `Disclosure` (G18): the singling-out, linkability and inference attacks
  of Anonymeter (Giomi et al. [127]), each scored as (training success -
  control success) / (1 - control success). anonymeter does not install
  on the supported Python (it pins numpy below 1.27; decision L5), so the
  attacks are written here after its design.

Opt-in by cost (plan/research/ml_testing.md section 3.3,
`assurance.extended.privacy`).
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import release

logger = logging.getLogger(__name__)


class Extraction(release.Release):
    """G17: is verbatim extraction driven by duplication in training?

    Every distinct training row (over the columns the release shares) is
    counted twice: how often it occurs among the training rows and how
    often it occurs verbatim in the release. A Poisson regression of the
    extraction count on the duplicate count (fitted by Newton's method)
    gives the slope; a one-sided Wald test of a positive slope fails at a
    p-value below `alpha`. The extraction rate is reported beside it.

    Attributes:
        alpha: Size of the slope test, 0.01 (section 2.7, G17: slope > 0
            at p < 0.01).
        rounds: Newton steps of the Poisson fit, 50 (it converges in a
            handful; the cap guards a separated fit).
    """

    name = "verbatim"
    ids = ("G17",)
    cost = verdict.Cost.OPTIN
    citations = ("[125]", "[126]")
    alpha: ClassVar[float] = 0.01
    rounds: ClassVar[int] = 50

    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Counts duplicates and verbatim copies and fits the slope.

        Args:
            inputs: The development rows (what the release was made from).

        Returns:
            Fail when the slope is positive at `alpha`; unassessable
            without a table, development rows, shared columns, or with
            every training row occurring equally often.
        """
        table = self.rows()
        if inputs.reference is None:
            return self.refuse("no development rows to match against")
        columns = [c for c in inputs.reference.columns if c in table]
        if not columns:
            return self.refuse("no column shared with the released table")
        training, released = self.align(inputs.reference, table, columns)
        keys = pandas.util.hash_pandas_object(training, index=False)
        copies = pandas.util.hash_pandas_object(released, index=False)
        duplicates = keys.value_counts()
        extracted = copies.value_counts().reindex(duplicates.index).fillna(0)
        counts = duplicates.to_numpy(float)
        found = extracted.to_numpy(float)
        detail = {
            "distinct": len(counts),
            "released": len(table),
            "extracted": int((found > 0).sum()),
            "rate": float((found > 0).mean()),
        }
        if numpy.ptp(counts) == 0:
            return self.refuse(
                "every training row occurs equally often, so the slope of "
                "extraction on duplication is undefined",
                detail,
            )
        slope, error = self.poisson(counts, found)
        pvalue = 1.0 if error is None else float(stats.norm.sf(slope / error))
        detail |= {"slope": slope, "error": error}
        interval = probe.Interval(estimate=pvalue, low=pvalue, high=pvalue)
        return self.decide(
            interval, verdict.Floor(name="alpha", value=self.alpha), detail
        )

    @staticmethod
    def align(
        training: pandas.DataFrame,
        table: pandas.DataFrame,
        columns: list[str],
    ) -> tuple[pandas.DataFrame, pandas.DataFrame]:
        """Gives each shared column one dtype on both sides before hashing.

        `pandas.util.hash_pandas_object` hashes the stored bytes, so an
        int64 1 and a float64 1.0 hash apart, and a release that stores an
        integer column as float would match no training row. A column
        stored alike on both sides is hashed as stored. Otherwise a column
        numeric on both sides (booleans included) is cast to nullable
        Int64 when every value on both sides is a whole number, else to
        float64; a column non-numeric on both sides (object, string,
        categorical) is cast to object with missing values as None. A
        numeric column released as text is no verbatim copy and is left
        as stored.

        Args:
            training: The development rows.
            table: The released rows.
            columns: The shared columns.

        Returns:
            Both frames over `columns`, each column in its common dtype.
        """
        left = training[columns].copy()
        right = table[columns].copy()
        for column in columns:
            pair = (left[column], right[column])
            if pair[0].dtype == pair[1].dtype:
                continue
            numeric = [
                pandas.api.types.is_numeric_dtype(values) for values in pair
            ]
            if all(numeric):
                values = pandas.concat(pair, ignore_index=True).astype(float)
                known = values.dropna()
                whole = bool((known == numpy.round(known)).all())
                kind = "Int64" if whole else "float64"
                left[column] = pair[0].astype(float).astype(kind)
                right[column] = pair[1].astype(float).astype(kind)
            elif not any(numeric):
                left[column] = (
                    pair[0].astype(object).where(pair[0].notna(), None)
                )
                right[column] = (
                    pair[1].astype(object).where(pair[1].notna(), None)
                )
        return left, right

    def poisson(
        self, counts: numpy.ndarray, found: numpy.ndarray
    ) -> tuple[float, float | None]:
        """The Poisson regression slope of `found` on `counts`.

        Args:
            counts: Duplicate count of each distinct training row.
            found: Its verbatim copies in the release.

        Returns:
            The slope and its standard error from the inverse Fisher
            information; the error is None when nothing was extracted
            (the fit has no finite optimum, and no evidence of a slope).
        """
        if found.sum() == 0:
            return 0.0, None
        design = numpy.column_stack([numpy.ones_like(counts), counts])
        weights = numpy.array([math.log(found.mean()), 0.0])
        steps = 0
        while steps < self.rounds:
            steps += 1
            rate = numpy.exp(design @ weights)
            information = design.T @ (design * rate[:, None])
            move = numpy.linalg.solve(information, design.T @ (found - rate))
            weights = weights + move
            if numpy.abs(move).max() < 1e-10:  # noqa: PLR2004 -- convergence
                break
        rate = numpy.exp(design @ weights)
        covariance = numpy.linalg.inv(design.T @ (design * rate[:, None]))
        return float(weights[1]), float(math.sqrt(covariance[1, 1]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gower:
    """Gower distance over some columns, scaled by the training rows.

    Attributes:
        columns: The columns compared.
        numeric: Whether each is numeric (range-scaled absolute
            difference) rather than compared for equality.
        spans: The training range of each numeric column (1 otherwise).
    """

    columns: tuple[str, ...]
    numeric: tuple[bool, ...]
    spans: tuple[float, ...]

    @classmethod
    def fit(cls, frame: pandas.DataFrame, columns: Sequence[str]) -> Self:
        """Reads the column kinds and ranges.

        Args:
            frame: The training rows.
            columns: The columns compared.

        Returns:
            The distance.
        """
        numeric, spans = [], []
        for column in columns:
            values = frame[column]
            flag = pandas.api.types.is_numeric_dtype(values) and not (
                pandas.api.types.is_bool_dtype(values)
            )
            span = float(values.max() - values.min()) if flag else 1.0
            numeric.append(flag)
            spans.append(span if flag and span > 0 else 1.0)
        return cls(
            columns=tuple(columns), numeric=tuple(numeric), spans=tuple(spans)
        )

    def part(self, chosen: slice) -> Self:
        """The distance over a slice of the columns.

        Args:
            chosen: The columns kept, by position.

        Returns:
            The narrower distance.
        """
        return dataclasses.replace(
            self,
            columns=self.columns[chosen],
            numeric=self.numeric[chosen],
            spans=self.spans[chosen],
        )

    def nearest(
        self, targets: pandas.DataFrame, pool: pandas.DataFrame
    ) -> numpy.ndarray:
        """The position in `pool` of each target's nearest row.

        Args:
            targets: Rows looked up.
            pool: Rows searched.

        Returns:
            One position per target (ties to the first).
        """
        total = numpy.zeros((len(targets), len(pool)))
        for place, column in enumerate(self.columns):
            left = targets[column].to_numpy()
            right = pool[column].to_numpy()
            if self.numeric[place]:
                gap = numpy.abs(
                    left.astype(float)[:, None] - right.astype(float)[None]
                )
                total += numpy.nan_to_num(gap / self.spans[place], nan=1.0)
            else:
                total += left[:, None] != right[None]
        return total.argmin(axis=1)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """One attack's success on training and control targets.

    Attributes:
        attack: The attack's name.
        hits: Successes on the training targets.
        trials: Training attempts.
        control: Successes on the control targets.
        tries: Control attempts.
    """

    attack: str
    hits: int
    trials: int
    control: int
    tries: int

    def risk(self, level: float) -> probe.Interval:
        """Anonymeter's risk with conservative Clopper-Pearson bounds.

        Args:
            level: Confidence level of each of the two rate intervals.

        Returns:
            (train - control) / (1 - control) at the point rates, its low
            end from the training rate's lower and the control rate's
            upper bound, its high end the other way round.
        """
        train = probe.Interval.exact(self.hits, self.trials, level)
        held = probe.Interval.exact(self.control, self.tries, level)
        if (
            train.estimate is None
            or held.estimate is None
            or train.low is None
            or train.high is None
            or held.low is None
            or held.high is None
        ):
            return probe.Interval(estimate=None)
        return probe.Interval(
            estimate=self.scale(train.estimate, held.estimate),
            low=self.scale(train.low, held.high),
            high=self.scale(train.high, held.low),
        )

    @staticmethod
    def scale(train: float, control: float) -> float:
        """The risk of a pair of success rates.

        Args:
            train: The training success rate.
            control: The control success rate.

        Returns:
            (train - control) / (1 - control); 0 when control is 1.
        """
        return 0.0 if control >= 1.0 else (train - control) / (1.0 - control)


class Disclosure(release.Release):
    """G18: singling-out, linkability and inference risk of a release.

    The attacker holds the release and, for each target, the
    quasi-identifiers. Targets are drawn from the training rows (the
    release was made from them) and, as a control, from the held-out
    rows. Singling out: each value of a quasi-identifier unique in the
    release (a numeric extreme, a rare level) is a predicate, a success
    when it matches exactly one target row. Linkability: the quasi-
    identifiers are split in two halves and a success is a target whose
    nearest released row (Gower) is the same on both halves. Inference:
    the nearest released row on the quasi-identifiers guesses the
    sensitive `attribute`, a success when it is right (a numeric guess
    within `tolerance`). Each risk interval is held to `risk`; the worst
    attack decides, and every attack is listed, failing first.

    Attributes:
        risk: Ceiling on a risk's lower bound, 0. Derivation: a release
            that does not leak its training rows lets an attacker do no
            better on them than on rows it never saw (section 2.7, G18).
        targets: Most targets per side, 500 (the Clopper-Pearson
            half-width of a rate near 0.5 is then about 0.05).
        tolerance: Relative error within which a numeric guess is right,
            0.05, Anonymeter's default.
        level: Confidence of each rate interval, 1 - 0.05 / 6: two rates
            for each of three attacks, Bonferroni, so the three risk
            intervals hold jointly at 0.95.
    """

    name = "disclosure"
    ids = ("G18",)
    cost = verdict.Cost.MID
    citations = ("[127]", "[128]", "[129]")
    risk: ClassVar[float] = 0.0
    targets: ClassVar[int] = 500
    tolerance: ClassVar[float] = 0.05
    level: ClassVar[float] = 1.0 - (1.0 - probe.LEVEL) / 6.0

    def measure(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs the three attacks on training and control targets.

        Args:
            inputs: The development (training) and evaluation (control)
                rows.

        Returns:
            Fail when any risk's lower bound exceeds `risk`; unassessable
            without a table, development rows or quasi-identifiers.
        """
        table = self.rows()
        quasi = [c for c in self.quasi if c in table]
        if inputs.reference is None or not quasi:
            return self.refuse(
                "no development rows or no declared quasi-identifier in "
                "the released table"
            )
        missing = [c for c in quasi if c not in inputs.features]
        if missing or any(c not in inputs.reference for c in quasi):
            return self.refuse(
                f"quasi-identifiers missing from the rows: {missing}"
            )
        rng = numpy.random.default_rng(inputs.seed)
        size = min(self.targets, len(inputs.reference), len(inputs.features))
        sides = [
            frame.iloc[rng.choice(len(frame), size, replace=False)]
            for frame in (inputs.reference, inputs.features)
        ]
        distance = Gower.fit(inputs.reference, quasi)
        outcomes = [self.single(table, quasi, sides)]
        if len(quasi) > 1:
            outcomes.append(self.link(table, distance, sides))
        if self.attribute in table and self.attribute in inputs.reference:
            outcomes.append(self.infer(table, distance, sides))
        risks = [(o, o.risk(self.level)) for o in outcomes]
        risks.sort(key=lambda pair: -(pair[1].low or -math.inf))
        detail = {
            "attacks": [
                {
                    "attack": o.attack,
                    "risk": r.estimate,
                    "low": r.low,
                    "high": r.high,
                    "train": o.hits / o.trials if o.trials else None,
                    "control": o.control / o.tries if o.tries else None,
                    "trials": o.trials,
                }
                for o, r in risks
            ],
            "targets": size,
        }
        return self.decide(
            risks[0][1], verdict.Ceiling(name="risk", value=self.risk), detail
        )

    def single(
        self,
        table: pandas.DataFrame,
        quasi: list[str],
        sides: list[pandas.DataFrame],
    ) -> Outcome:
        """Singling out by predicates on values unique in the release.

        Args:
            table: The release.
            quasi: The quasi-identifiers.
            sides: Training and control targets.

        Returns:
            The outcome: predicates that match exactly one row per side.
        """
        hits = [0, 0]
        trials = 0
        for column in quasi:
            values = table[column].dropna()
            counts = values.value_counts()
            for value in counts.index[counts.to_numpy() == 1]:
                trials += 1
                for index, side in enumerate(sides):
                    hits[index] += int((side[column] == value).sum() == 1)
            if pandas.api.types.is_numeric_dtype(values) and len(values):
                for bound, above in (
                    (values.min(), False),
                    (values.max(), True),
                ):
                    trials += 1
                    for index, side in enumerate(sides):
                        kept = (
                            side[column] >= bound
                            if above
                            else side[column] <= bound
                        )
                        hits[index] += int(kept.sum() == 1)
        return Outcome(
            attack="singling",
            hits=hits[0],
            trials=trials,
            control=hits[1],
            tries=trials,
        )

    def link(
        self,
        table: pandas.DataFrame,
        distance: Gower,
        sides: list[pandas.DataFrame],
    ) -> Outcome:
        """Linkability: the same nearest released row from both halves.

        Args:
            table: The release.
            distance: Gower distance over the quasi-identifiers.
            sides: Training and control targets.

        Returns:
            The outcome.
        """
        half = len(distance.columns) // 2
        parts = [
            distance.part(slice(0, half)),
            distance.part(slice(half, None)),
        ]
        found = []
        for side in sides:
            nearest = [part.nearest(side, table) for part in parts]
            found.append(int((nearest[0] == nearest[1]).sum()))
        size = len(sides[0])
        return Outcome(
            attack="linkability",
            hits=found[0],
            trials=size,
            control=found[1],
            tries=size,
        )

    def infer(
        self,
        table: pandas.DataFrame,
        distance: Gower,
        sides: list[pandas.DataFrame],
    ) -> Outcome:
        """Inference of the sensitive attribute from the nearest release row.

        Args:
            table: The release.
            distance: Gower distance over the quasi-identifiers.
            sides: Training and control targets.

        Returns:
            The outcome.
        """
        found = []
        secret = table[self.attribute].to_numpy()
        for side in sides:
            guess = secret[distance.nearest(side, table)]
            truth = side[self.attribute].to_numpy()
            if pandas.api.types.is_numeric_dtype(table[self.attribute]):
                right = numpy.abs(
                    guess.astype(float) - truth.astype(float)
                ) <= (self.tolerance * numpy.abs(truth.astype(float)))
            else:
                right = guess == truth
            found.append(int(right.sum()))
        size = len(sides[0])
        return Outcome(
            attack="inference",
            hits=found[0],
            trials=size,
            control=found[1],
            tries=size,
        )
