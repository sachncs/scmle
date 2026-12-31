"""Whether attributions point at what the model uses (H4, H5, H17).

ml_testing.md section 2.8:

- `Deletion` (H4) [139] [140] [141]: deletion and insertion curves in the
  explainer's order against random orders, a one-sided Wilcoxon over rows,
  and the off-manifold share of the filled rows.
- `Removal` (H5) [142]: remove and retrain (ROAR). The features the
  explainer ranks highest are replaced by their development mean, the
  model is refit, and its held-out loss is compared with removing random
  features. Opt-in: it refits the model many times.
- `Value` (H17, with A3) [2] [156]: held-out permutation importance with
  shadow features. A feature has value only when it beats the strongest
  shadow (one-sided, Holm across features).

Losses are per row (`shapley.Link.loss`: cross-entropy or squared error),
so every importance here decomposes over rows and its interval resamples
rows; the primary metric (AUC, say) does not decompose and is not used.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import functools
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats
from sklearn import base
from sklearn import neighbors

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import sanity
from scmle.explainability import shapley

logger = logging.getLogger(__name__)

# Size of each one-sided test here. Derivation: `alpha` of ml_testing.md
# section 0, the per-test size of every detector.
ALPHA = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tail:
    """A bootstrap interval and its one-sided p-value against zero.

    Attributes:
        interval: The percentile interval (`probe.Interval.resample`).
        pvalue: The share of resamples at or below zero, None without any.
    """

    interval: probe.Interval
    pvalue: float | None

    @classmethod
    def resample(
        cls,
        inputs: diagnostics.Input,
        statistic: Callable[[numpy.ndarray], float],
    ) -> Self:
        """Resamples a statistic and reads its lower tail at zero.

        Args:
            inputs: The evaluation data (seed, groups, deadline).
            statistic: Maps evaluation row positions to the statistic.

        Returns:
            The interval and the one-sided p-value that the statistic is
            at most zero.
        """
        scores: list[float] = []
        recorded = functools.partial(cls.record, statistic, scores)
        interval = probe.Interval.resample(inputs, recorded)
        resampled = numpy.asarray(scores[1:])
        pvalue = float(numpy.mean(resampled <= 0.0)) if len(resampled) else None
        return cls(interval=interval, pvalue=pvalue)

    @staticmethod
    def record(
        statistic: Callable[[numpy.ndarray], float],
        scores: list[float],
        positions: numpy.ndarray,
    ) -> float:
        """Applies a statistic and keeps its value.

        Args:
            statistic: The statistic.
            scores: Where each value is appended (the first is the
                estimate on all rows).
            positions: Evaluation row positions.

        Returns:
            The value.
        """
        value = statistic(positions)
        scores.append(value)
        return value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Permuted:
    """The per-row loss increase when each feature is permuted.

    Attributes:
        features: The features measured, in order.
        increase: Shape (rows, features): the mean over repeats of the
            permuted loss less the original loss (each repeat's difference
            taken first, so a column the model ignores scores exactly 0).
        planned: Features planned.
    """

    features: tuple[str, ...]
    increase: numpy.ndarray
    planned: int

    @property
    def cut(self) -> bool:
        """Whether the deadline stopped the measurement early.

        Returns:
            True when fewer features were measured than planned.
        """
        return len(self.features) < self.planned

    @classmethod
    def measure(
        cls,
        inputs: diagnostics.Input,
        estimator: Any,
        frame: pandas.DataFrame,
        link: shapley.Link,
        repeats: int,
    ) -> Self:
        """Permutes each column of a frame and records the loss increase.

        Args:
            inputs: The evaluation data (target aligned with `frame`, seed
                and deadline).
            estimator: The fitted model.
            frame: Rows to score, every column measured.
            link: The task's natural link, whose `loss` scores each row.
            repeats: Permutations per feature.

        Returns:
            The increases of the features measured before the deadline.
        """
        original = link.loss(estimator, frame, inputs.target)
        measured: list[str] = []
        columns: list[numpy.ndarray] = []
        for index, name in enumerate(frame.columns):
            if inputs.expired():
                break
            total = numpy.zeros(len(frame))
            for repeat in range(repeats):
                rng = numpy.random.default_rng([inputs.seed, index, repeat])
                shuffled = frame.copy()
                shuffled[name] = rng.permutation(frame[name].to_numpy())
                total += (
                    link.loss(estimator, shuffled, inputs.target) - original
                )
            measured.append(str(name))
            columns.append(total / repeats)
        increase = (
            numpy.column_stack(columns)
            if columns
            else numpy.zeros((len(frame), 0))
        )
        return cls(
            features=tuple(measured),
            increase=increase,
            planned=frame.shape[1],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Filler:
    """Replaces features with an uninformative value.

    Attributes:
        row: One value per column: the mean of a numeric column, the most
            frequent value of any other, over the rows it was fitted on.
    """

    row: pandas.Series

    @classmethod
    def fit(cls, frame: pandas.DataFrame) -> Self:
        """Learns the fill value of every column.

        Args:
            frame: The rows (development or background).

        Returns:
            The filler.
        """
        values = {
            name: frame[name].mean()
            if pandas.api.types.is_numeric_dtype(frame[name])
            else frame[name].mode().iloc[0]
            for name in frame.columns
        }
        return cls(row=pandas.Series(values, dtype=object))

    def apply(
        self, frame: pandas.DataFrame, mask: numpy.ndarray
    ) -> pandas.DataFrame:
        """Fills the masked cells.

        Args:
            frame: Rows to fill.
            mask: Boolean, shape of `frame`: True where a cell is filled.

        Returns:
            A copy with the masked cells replaced; a filled numeric column
            becomes float (its mean need not be a whole number).
        """
        filled = frame.copy()
        for index, name in enumerate(frame.columns):
            filled[name] = numpy.where(
                mask[:, index], self.row[name], frame[name].to_numpy()
            )
        return filled.astype(
            {
                name: float
                for name in frame.columns
                if pandas.api.types.is_numeric_dtype(frame[name])
            }
        )


class Deletion(sanity.Explained):
    """H4: deletion and insertion curves against random feature orders.

    Catalogue H4 (ml_testing.md section 2.8) [139] [140] [141]. For each
    explained row the features are filled with their background value
    (`Filler`) in the explainer's order (largest |phi| first) and in
    `orders` random orders. The deletion curve is |f(x_k) - f(x)| after
    the first k are filled; the insertion curve is |f(x'_k) - f(fill)|
    after the first k are restored into the filled row. A row's gain is
    the explainer's mean area less the random orders' mean area. The
    one-sided Wilcoxon signed-rank test over rows asks whether the
    explainer beats random; its p-value is held to `faithfulness`. The
    share of filled rows off the development manifold is reported.

    Attributes:
        orders: Random orders per row, 100 (the row's protocol).
        faithfulness: Ceiling on the Wilcoxon p-value, `ALPHA` = 0.05
            (ml_testing.md section 0).
        manifold: Quantile of the development rows' leave-one-out
            nearest-neighbour distance a filled row must exceed to count
            as off the manifold, 0.99: by construction 1% of genuine rows
            lie beyond it, so a share above 0.01 is excess.
        block: Rows scored per prediction call, 10: the deadline is
            checked between blocks.
        rows: Rows explained, 100: each costs 2 x 101 x d predictions, and
            the Wilcoxon over 100 rows has power about 0.8 at effect 0.25.
    """

    name = "deletion"
    ids = ("H4",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.MID
    citations = ("[139]", "[140]", "[141]")
    rows = 100
    orders: ClassVar[int] = 100
    faithfulness: ClassVar[float] = ALPHA
    manifold: ClassVar[float] = 0.99
    block: ClassVar[int] = 10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares the explainer's curves with random orders, row by row.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the Wilcoxon p-value exceeds `faithfulness`;
            truncated (with the partial p-value) when the deadline cut the
            explanation or the scoring; unassessable when the explainer
            refuses or a row has a single feature.
        """
        explainer = self.pick(inputs)
        reason = explainer.refusal(inputs.estimator, inputs.task)
        if inputs.features.shape[1] < 2:  # noqa: PLR2004 -- orders need two
            reason = reason or "a feature order needs at least two features"
        if reason:
            return self.refuse(reason)
        found = self.run(self.sample(inputs), explainer)
        threshold = verdict.Ceiling(
            name="faithfulness", value=self.faithfulness
        )
        if found.attribution is None:
            return self.truncate(
                done=0, planned=found.planned, threshold=threshold
            )
        attribution = found.attribution
        filler = Filler.fit(self.backdrop(inputs))
        strength = attribution.strength()
        gains: list[float] = []
        hybrids: list[pandas.DataFrame] = []
        starts = range(0, len(found.frame), self.block)
        for start in starts:
            if inputs.expired():
                break
            stop = min(start + self.block, len(found.frame))
            for row in range(start, stop):
                gain, filled = self.score(
                    inputs,
                    attribution,
                    filler,
                    found.frame.iloc[[row]],
                    strength[row],
                )
                gains.append(gain)
                hybrids.append(filled)
        pvalue = self.wilcoxon(gains)
        detail = {
            "explainer": explainer.name,
            "rows": len(gains),
            "gain": float(numpy.mean(gains)) if gains else None,
            "offmanifold": self.offmanifold(inputs, hybrids),
        }
        planned = len(found.frame)
        if found.cut or len(gains) < planned:
            return self.truncate(
                done=len(gains),
                planned=planned,
                statistic=pvalue,
                low=pvalue,
                high=pvalue,
                threshold=threshold,
                detail=detail,
            )
        interval = probe.Interval(estimate=pvalue, low=pvalue, high=pvalue)
        return self.decide(interval, threshold, detail)

    def score(
        self,
        inputs: diagnostics.Input,
        attribution: shapley.Attribution,
        filler: Filler,
        row: pandas.DataFrame,
        strength: numpy.ndarray,
    ) -> tuple[float, pandas.DataFrame]:
        """One row's gain of the explainer's order over random orders.

        Args:
            inputs: The evaluation data (estimator and seed).
            attribution: The attribution (its link scores the rows).
            filler: The fill values.
            row: The explained row, as a one-row frame.
            strength: The row's |phi| per feature.

        Returns:
            The gain, and the filled rows of the explainer's order (for
            the off-manifold share).
        """
        width = row.shape[1]
        rng = numpy.random.default_rng([inputs.seed, int(row.index[0])])
        orders = [numpy.argsort(-strength, kind="stable")]
        orders += list(
            rng.permuted(
                numpy.tile(numpy.arange(width), (self.orders, 1)), axis=1
            )
        )
        steps = numpy.tril(numpy.ones((width, width), dtype=bool))
        masks = []
        for order in orders:
            chosen = numpy.zeros((width, width), dtype=bool)
            chosen[:, order] = steps
            masks.append(chosen)
        deleted = numpy.concatenate(masks)
        mask = numpy.concatenate([deleted, ~deleted])
        repeated = pandas.concat([row] * len(mask), ignore_index=True)
        hybrid = filler.apply(repeated, mask)
        ends = filler.apply(
            pandas.concat([row, row], ignore_index=True),
            numpy.array([[False] * width, [True] * width]),
        )
        output = attribution.link.apply(
            inputs.estimator, pandas.concat([hybrid, ends], ignore_index=True)
        )
        actual, filled = output[-2], output[-1]
        half = len(deleted)
        deletion = numpy.abs(output[:half] - actual).sum(axis=1)
        insertion = numpy.abs(output[half:-2] - filled).sum(axis=1)
        areas = ((deletion + insertion) / 2).reshape(len(orders), -1).mean(1)
        frame = pandas.concat([hybrid[:width], hybrid[half : half + width]])
        return float(areas[0] - areas[1:].mean()), frame

    @staticmethod
    def wilcoxon(gains: Sequence[float]) -> float | None:
        """One-sided Wilcoxon signed-rank p-value that the gains exceed 0.

        Args:
            gains: One gain per row.

        Returns:
            The p-value; 1.0 when no gain differs from zero (the explainer
            is no better than random); None without gains.
        """
        if not gains:
            return None
        values = numpy.asarray(gains)
        if not numpy.any(values != 0.0):
            return 1.0
        return float(stats.wilcoxon(values, alternative="greater").pvalue)

    def offmanifold(
        self, inputs: diagnostics.Input, hybrids: list[pandas.DataFrame]
    ) -> float | None:
        """The share of filled rows beyond the development manifold.

        Numeric columns only, scaled by the development spread; a row is
        off the manifold when its nearest development row is farther than
        the `manifold` quantile of the development rows' own
        leave-one-out nearest-neighbour distances.

        Args:
            inputs: The evaluation data, with development rows if any.
            hybrids: The filled rows of the explainer's orders.

        Returns:
            The share, None without numeric columns or filled rows.
        """
        pool = self.backdrop(inputs)
        numeric = [
            name
            for name in pool.columns
            if pandas.api.types.is_numeric_dtype(pool[name])
        ]
        if not numeric or not hybrids or len(pool) < 3:  # noqa: PLR2004 -- a leave-one-out quantile needs rows
            return None
        scale = pool[numeric].std().replace(0.0, 1.0).to_numpy(dtype=float)
        known = pool[numeric].to_numpy(dtype=float) / scale
        rows = pandas.concat(hybrids)[numeric].to_numpy(dtype=float) / scale
        finder = neighbors.NearestNeighbors(n_neighbors=2).fit(known)
        inside = finder.kneighbors(known)[0][:, 1]
        limit = float(numpy.quantile(inside, self.manifold))
        distance = finder.kneighbors(rows, n_neighbors=1)[0][:, 0]
        return float(numpy.mean(distance > limit))


class Refitted(sanity.Explained):
    """The intermediate base of tests that refit the model on development rows.

    It declares no ids. `obstacle` names what stops a refit: no
    development rows or labels, an estimator scikit-learn cannot clone,
    or a task with no per-row loss.
    """

    def obstacle(self, inputs: diagnostics.Input) -> str:
        """Why the model cannot be refit and scored per row.

        Args:
            inputs: The evaluation data.

        Returns:
            The named reason, "" when nothing stops it.
        """
        if inputs.reference is None or inputs.labels is None:
            return "no development rows and labels to refit the model on"
        if not hasattr(inputs.estimator, "get_params"):
            return "the estimator cannot be cloned for a refit"
        if shapley.Link.default(inputs.task) is None:
            return f"no per-row loss for the {inputs.task.value} task"
        return ""

    def refit(self, inputs: diagnostics.Input, frame: pandas.DataFrame) -> Any:
        """A fresh copy of the model fitted on development rows.

        Args:
            inputs: The evaluation data, with development labels.
            frame: The development rows to fit on.

        Returns:
            The fitted clone.
        """
        return base.clone(inputs.estimator).fit(frame, inputs.labels)


class Removal(Refitted):
    """H5: remove and retrain (ROAR) against random removal.

    Catalogue H5 (ml_testing.md section 2.8) [142]. At each removal size
    k (the `fractions` of the features, at least one, at most all but
    one) the k features the explainer ranks highest by mean |phi| are
    replaced by their development value (`Filler`) in both the development
    and the evaluation rows, the model is refit and its per-row held-out
    loss recorded; the same is done for `draws` random orders. The area
    between the curves (ABC) is the mean over k of the explainer's loss
    less the random orders' mean loss: positive when the explainer removes
    what the model needs. The one-sided bootstrap p-value of ABC <= 0 is
    held to `faithfulness`. Refit noise is not resampled (the interval is
    over evaluation rows only), which the detail says.

    Attributes:
        fractions: Shares of the features removed, 0.1 to 0.9 in steps of
            0.2: the row's grid at every other point, halving the refits.
        draws: Random orders, 5. Derivation: the random curve is a mean of
            five, so its refit noise is about 0.45 of one refit's.
        faithfulness: Ceiling on the bootstrap p-value, `ALPHA` = 0.05.
    """

    name = "removal"
    ids = ("H5",)
    axis = verdict.Axis.EXPLAINABILITY
    cost = verdict.Cost.OPTIN
    citations = ("[142]",)
    fractions: ClassVar[tuple[float, ...]] = (0.1, 0.3, 0.5, 0.7, 0.9)
    draws: ClassVar[int] = 5
    faithfulness: ClassVar[float] = ALPHA

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with the top features removed and with random ones.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            Fail when the bootstrap p-value exceeds `faithfulness`;
            truncated when the deadline cut the refits or the resampling;
            unassessable when a refit is impossible or there are fewer
            than two features.
        """
        explainer = self.pick(inputs)
        width = inputs.features.shape[1]
        reason = explainer.refusal(inputs.estimator, inputs.task)
        reason = reason or self.obstacle(inputs)
        if width < 2:  # noqa: PLR2004 -- removal sizes need two
            reason = reason or "removal needs at least two features"
        if reason:
            return self.refuse(reason)
        threshold = verdict.Ceiling(
            name="faithfulness", value=self.faithfulness
        )
        found = self.run(self.sample(inputs), explainer)
        if found.attribution is None or found.cut:
            return self.truncate(
                done=found.done, planned=found.planned, threshold=threshold
            )
        sizes = sorted(
            {min(max(round(t * width), 1), width - 1) for t in self.fractions}
        )
        rng = numpy.random.default_rng([inputs.seed, 3])
        orders = [numpy.argsort(-found.attribution.magnitude(), kind="stable")]
        orders += list(
            rng.permuted(
                numpy.tile(numpy.arange(width), (self.draws, 1)), axis=1
            )
        )
        losses = numpy.full(
            (len(orders), len(sizes), len(inputs.features)), numpy.nan
        )
        planned = len(orders) * len(sizes)
        done = 0
        for row, order in enumerate(orders):
            for column, size in enumerate(sizes):
                cut = self.cutoff(inputs, done=done, planned=planned)
                if cut is not None:
                    return cut
                losses[row, column] = self.removed(inputs, order[:size])
                done += 1
        return self.judge(inputs, losses, threshold, len(sizes))

    def removed(
        self, inputs: diagnostics.Input, chosen: numpy.ndarray
    ) -> numpy.ndarray:
        """The held-out per-row loss after removing some features and refitting.

        Args:
            inputs: The evaluation and development data.
            chosen: Positions of the removed columns.

        Returns:
            One loss per evaluation row.
        """
        columns = list(inputs.features.columns)
        development = inputs.reference[columns]
        filler = Filler.fit(development)
        mask = numpy.zeros(len(columns), dtype=bool)
        mask[chosen] = True
        model = self.refit(
            inputs,
            filler.apply(development, numpy.tile(mask, (len(development), 1))),
        )
        held = filler.apply(
            inputs.features, numpy.tile(mask, (len(inputs.features), 1))
        )
        return shapley.Link.default(inputs.task).loss(
            model, held, inputs.target
        )

    def judge(
        self,
        inputs: diagnostics.Input,
        losses: numpy.ndarray,
        threshold: verdict.Threshold,
        sizes: int,
    ) -> verdict.Verdict:
        """Bootstraps the area between the curves and decides.

        Args:
            inputs: The evaluation data.
            losses: Shape (orders, sizes, rows); order 0 is the explainer's.
            threshold: The ceiling on the p-value.
            sizes: Removal sizes.

        Returns:
            The verdict on the one-sided bootstrap p-value of ABC <= 0.
        """
        tail = Tail.resample(inputs, functools.partial(self.area, losses))
        interval, pvalue = tail.interval, tail.pvalue
        detail = {
            "abc": interval.estimate,
            "low": interval.low,
            "high": interval.high,
            "sizes": sizes,
            "draws": self.draws,
            "noise": "evaluation rows resampled; refit noise not resampled",
            **interval.counts(),
        }
        if interval.truncated:
            return self.truncate(
                done=interval.attempted,
                planned=interval.planned,
                statistic=pvalue,
                threshold=threshold,
                detail=detail,
            )
        exact = probe.Interval(estimate=pvalue, low=pvalue, high=pvalue)
        if not interval.bounded:
            exact = probe.Interval(estimate=pvalue)
        return self.decide(exact, threshold, detail)

    @staticmethod
    def area(losses: numpy.ndarray, positions: numpy.ndarray) -> float:
        """The area between the curves on some rows.

        Args:
            losses: Shape (orders, sizes, rows); order 0 is the explainer's.
            positions: Evaluation row positions.

        Returns:
            The explainer's mean loss less the random orders', averaged
            over removal sizes.
        """
        means = losses[:, :, positions].mean(axis=2)
        return float((means[0] - means[1:].mean(axis=0)).mean())


class Value(Refitted):
    """A3 and H17: permutation importance against shadow features.

    Catalogue A3/H17 (ml_testing.md section 2.1) [2] [156]. The model is
    refit once with `shadows` permuted copies of real columns added; each
    column's held-out per-row loss increase under `repeats` permutations
    is measured (`Permuted`). A feature has value when its mean increase
    beats the strongest shadow's (one-sided bootstrap p-value, Holm across
    features at `ALPHA`). The test fails when fewer than `valuable`
    features have value. A pipeline that drops unknown columns drops the
    shadows, and a model that reads none of them leaves every shadow
    increase exactly 0; either way nothing is measured against noise, so
    the test is refused rather than reduced to a positive increase.

    Attributes:
        shadows: Shadow columns, 5 (the row's design).
        repeats: Permutations per column, 5 (the row's R).
        valuable: Floor on the features with value, 1: a model none of
            whose features beats a noise column has no feature value.
        rows: Evaluation rows measured, 1000 (as `importance.Importance`).
    """

    name = "value"
    ids = ("A3", "H17")
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[2]", "[156]")
    family = "value"
    correction = verdict.Correction.HOLM
    shadows: ClassVar[int] = 5
    repeats: ClassVar[int] = 5
    valuable: ClassVar[float] = 1.0
    rows = 1000

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with shadows and tests each feature against them.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            Fail when fewer than `valuable` features beat the shadows;
            truncated when the deadline cut the measurement or a
            resample; unassessable when the model cannot be refit or no
            shadow moves a prediction.
        """
        reason = self.obstacle(inputs)
        if reason:
            return self.refuse(reason)
        threshold = verdict.Floor(name="valuable", value=self.valuable)
        sampled = self.sample(inputs)
        columns = list(inputs.features.columns)
        rng = numpy.random.default_rng([inputs.seed, 4])
        copied = rng.choice(
            columns, min(self.shadows, len(columns)), replace=False
        )
        development = Value.shadowed(inputs.reference[columns], copied, rng)
        model = self.refit(inputs, development)
        frame = Value.shadowed(sampled.features[columns], copied, rng)
        permuted = Permuted.measure(
            sampled,
            model,
            frame,
            shapley.Link.default(inputs.task),
            self.repeats,
        )
        if permuted.cut:
            return self.truncate(
                done=len(permuted.features),
                planned=permuted.planned,
                threshold=threshold,
            )
        real = permuted.increase[:, : len(columns)]
        shadow = permuted.increase[:, len(columns) :]
        if not numpy.any(shadow):
            return self.refuse(
                "permuting a shadow column never changed a prediction of "
                "the refit model (a pipeline that drops unknown columns "
                "drops the shadows), so no feature is measured against noise",
                {"shadows": int(shadow.shape[1]), "repeats": self.repeats},
            )
        pvalues = []
        for index in range(len(columns)):
            tail = Tail.resample(
                sampled, functools.partial(self.margin, real[:, index], shadow)
            )
            if tail.interval.truncated:
                return self.truncate(
                    done=index, planned=len(columns), threshold=threshold
                )
            pvalues.append(1.0 if tail.pvalue is None else tail.pvalue)
        adjusted = multiplicity.Holm().adjust(numpy.asarray(pvalues))
        count = int(numpy.sum(adjusted <= ALPHA))
        detail = {
            "features": [
                {
                    "feature": name,
                    "importance": float(real[:, index].mean()),
                    "pvalue": float(adjusted[index]),
                    "valuable": bool(adjusted[index] <= ALPHA),
                }
                for index, name in enumerate(columns)
            ],
            "shadow": float(shadow.mean(axis=0).max()),
            "repeats": self.repeats,
        }
        interval = probe.Interval(estimate=count, low=count, high=count)
        return self.decide(interval, threshold, detail)

    @staticmethod
    def shadowed(
        frame: pandas.DataFrame,
        copied: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """A frame with permuted copies of some columns appended.

        Args:
            frame: The real columns.
            copied: The columns to copy.
            rng: The source of the permutations.

        Returns:
            The frame with columns `shadow0`, `shadow1`, ... appended.
        """
        shadows = {
            f"shadow{index}": rng.permutation(frame[name].to_numpy())
            for index, name in enumerate(copied)
        }
        return frame.assign(**shadows)

    @staticmethod
    def margin(
        real: numpy.ndarray, shadow: numpy.ndarray, positions: numpy.ndarray
    ) -> float:
        """A feature's mean loss increase less the strongest shadow's.

        Args:
            real: The feature's per-row loss increase.
            shadow: The shadows' per-row increases, (rows, shadows).
            positions: Evaluation row positions.

        Returns:
            The margin on those rows.
        """
        return float(
            real[positions].mean() - shadow[positions].mean(axis=0).max()
        )
