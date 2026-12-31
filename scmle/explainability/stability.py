"""Explanation stability: under retraining, shifts, neighbours and seeds.

An explanation worth publishing changes when the model changes and stays
put when nothing that matters changes. The probes here test both sides
(plan/research/ml_testing.md section 2.8):

- `Randomized` (H8): retrained on permuted labels, the model's
  attributions must stop resembling the trained model's.
- `Invariance` (H9): a constant shift of the inputs absorbed by the model
  must leave the attributions unchanged.
- `Neighbours` (H10): close in-distribution rows must get the same top
  features from a sampling explainer (LIME).
- `Convergence` (H11): rerun with other seeds, a sampling explainer must
  keep each row's top feature.
- `Rashomon` (H27): equally good refits must agree on the top features,
  or the features they swap are reported as interchangeable.
- `Sensitivity` (H6): the attributions must beat random explainers on
  infidelity and stay put inside a small ball (max-sensitivity).
"""

import dataclasses
import functools
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import neighbors

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import surrogate

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    """An attribution table: one row per explained row, one column each.

    Attributes:
        values: The attributions.
    """

    values: numpy.ndarray

    def spearman(self, other: "Table") -> numpy.ndarray:
        """Spearman correlation of the absolute attributions, per row.

        Args:
            other: A table of the same shape.

        Returns:
            Each row's rank correlation; NaN where a row is constant.
        """
        left = stats.rankdata(numpy.abs(self.values), axis=1)
        right = stats.rankdata(numpy.abs(other.values), axis=1)
        left = left - left.mean(axis=1, keepdims=True)
        right = right - right.mean(axis=1, keepdims=True)
        scale = numpy.sqrt((left**2).sum(axis=1) * (right**2).sum(axis=1))
        with numpy.errstate(invalid="ignore", divide="ignore"):
            return (left * right).sum(axis=1) / scale

    def leaders(self, top: int) -> numpy.ndarray:
        """The top features of each row by absolute attribution.

        Args:
            top: Features per row.

        Returns:
            Column positions, largest first, one row per explained row.
        """
        order = numpy.argsort(-numpy.abs(self.values), axis=1, kind="stable")
        return order[:, :top]

    def jaccard(self, other: "Table", top: int) -> numpy.ndarray:
        """Jaccard overlap of the top features by absolute attribution.

        Args:
            other: A table of the same shape.
            top: Features in each top set.

        Returns:
            Each row's overlap of the two top sets, in [0, 1].
        """
        shared = numpy.array(
            [
                len(set(a) & set(b))
                for a, b in zip(
                    self.leaders(top), other.leaders(top), strict=True
                )
            ]
        )
        return shared / (2 * top - shared)


class Randomized(surrogate.Examiner):
    """H8: label-randomisation sanity check of the attribution method.

    The candidate is refitted on permuted development labels `refits`
    times; the statistic is the mean, over explained rows, of the Spearman
    correlation between the absolute attributions of the trained model and
    of each randomised refit. An explainer that does not depend on what the
    model learned (one caching the first model's attributions, or one built
    from the data alone) keeps a correlation near 1 and fails. Adebayo et
    al., ml_testing.md section 2.8 row H8, reference [26].

    Attributes:
        refits: Refits on permuted labels, 3: three independent nulls
            average out a randomised model that by chance ranks like the
            trained one.
        similar: Ceiling on the mean rank correlation, 0.5. Derivation:
            unrelated rankings correlate 0 and identical ones 1; at 0.5 a
            quarter of the rank variance is shared, the midpoint kept a
            variable until the wave R3 study sets its operating
            characteristic.
    """

    name = "randomization"
    ids = ("H8",)
    cost = verdict.Cost.MID
    citations = ("[26]",)
    refits: ClassVar[int] = 3
    similar: ClassVar[float] = 0.5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares trained and label-randomised attributions.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The mean rank correlation against `similar`.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels to refit on")
        chosen = self.positions(inputs, self.count)
        narrow = self.narrow(inputs, chosen)
        background = self.background(inputs)
        trained = self.attribute(inputs, narrow.features, background)
        rng = numpy.random.default_rng(inputs.seed)
        tables = []
        for done in range(self.refits):
            cut = self.cutoff(inputs, done=done, planned=self.refits)
            if cut is not None:
                return cut
            labels = inputs.labels.iloc[rng.permutation(len(inputs.labels))]
            refit = self.refit(
                inputs, inputs.reference, labels.reset_index(drop=True)
            )
            if refit is None:
                return self.refuse("the estimator cannot be cloned to refit")
            changed = dataclasses.replace(inputs, estimator=refit)
            random = self.attribute(changed, narrow.features, background)
            tables.append(Table(values=trained).spearman(Table(values=random)))
        with numpy.errstate(invalid="ignore"):
            rows = numpy.nanmean(numpy.vstack(tables), axis=0)
        statistic = functools.partial(self.average, rows)
        interval = probe.Interval.resample(narrow, statistic)
        return self.decide(
            interval,
            verdict.Ceiling(name="similar", value=self.similar),
            {"refits": self.refits, "rows": len(chosen)},
        )


class Shifted:
    """A model that undoes a constant shift of its numeric inputs.

    Shifting the data by `offsets` and the model by `-offsets` leaves every
    prediction unchanged, which is the setting of the input-invariance
    test (H9).

    Attributes:
        estimator: The original fitted model.
        offsets: The shift added to each column.
    """

    def __init__(self, estimator: Any, offsets: pandas.Series) -> None:
        """Binds the shift.

        Args:
            estimator: The original fitted model.
            offsets: The shift added to each column, by column.
        """
        self.estimator = estimator
        self.offsets = offsets

    def restore(self, frame: pandas.DataFrame) -> pandas.DataFrame:
        """Removes the shift from rows.

        Args:
            frame: Shifted rows.

        Returns:
            The rows the original model reads.
        """
        restored = frame.copy()
        columns = list(self.offsets.index)
        restored[columns] = frame[columns] - self.offsets
        return restored

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predicts shifted rows.

        Args:
            frame: Shifted rows.

        Returns:
            The original model's prediction of the restored rows.
        """
        return numpy.asarray(self.estimator.predict(self.restore(frame)))

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Class probabilities of shifted rows.

        Args:
            frame: Shifted rows.

        Returns:
            The original model's probabilities of the restored rows.
        """
        return numpy.asarray(self.estimator.predict_proba(self.restore(frame)))


class Invariance(surrogate.Examiner):
    """H9: input invariance of the attribution under a constant shift.

    Every numeric column is shifted by `offset` of its standard deviation,
    in the data and (undone) in the model (`Shifted`), so every prediction
    is unchanged; the prediction identity is checked first. The statistic
    is the largest change of any attribution, held exactly to
    `tolerance`. A baseline-dependent explainer with a fixed zero
    baseline changes and fails. Kindermans et al., ml_testing.md section
    2.8 row H9, reference [144].

    Attributes:
        offset: The shift in standard deviations of each column, 10: far
            enough that a fixed baseline lands in another region.
        identity: Largest prediction change still read as identical,
            1e-9 (float64 rounding over a model's operations is far
            smaller).
        tolerance: Ceiling on the largest attribution change, 1e-6.
            Derivation: six orders below a unit-scale output and far above
            accumulated float64 rounding, so any real dependence on the
            raw origin of the inputs is caught exactly.
    """

    name = "shift"
    ids = ("H9",)
    cost = verdict.Cost.CHEAP
    citations = ("[144]",)
    offset: ClassVar[float] = 10.0
    identity: ClassVar[float] = 1e-9
    tolerance: ClassVar[float] = 1e-6

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares attributions before and after the shift.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The largest attribution change against `tolerance`;
            unassessable when the shift changed a prediction.
        """
        columns = self.columns(inputs)
        if not columns:
            return self.refuse("no numeric column to shift")
        background = self.background(inputs)
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        spread = background[columns].std().fillna(1.0).replace(0.0, 1.0)
        offsets = spread * self.offset
        moved = Shifted(inputs.estimator, offsets)
        changed = dataclasses.replace(inputs, estimator=moved)
        lifted, ground = rows.copy(), background.copy()
        lifted[columns] = rows[columns] + offsets
        ground[columns] = background[columns] + offsets
        drift = float(
            numpy.abs(
                self.score(inputs, rows) - self.score(changed, lifted)
            ).max()
        )
        if drift > self.identity:
            return self.refuse(
                "the shift changed a prediction, so invariance is undefined",
                {"drift": drift},
            )
        before = self.attribute(inputs, rows, background)
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        after = self.attribute(changed, lifted, ground)
        delta = float(numpy.abs(before - after).max())
        return self.decide(
            probe.Interval(estimate=delta, low=delta, high=delta),
            verdict.Ceiling(name="tolerance", value=self.tolerance),
            {"offset": self.offset, "rows": len(rows)},
        )


class Neighbours(surrogate.Examiner):
    """H10: local stability of LIME between in-distribution neighbours.

    Each sampled evaluation row is explained with LIME (`surrogate.Lime`)
    together with its `near` nearest evaluation rows (standardised
    distance); the statistic is the mean Jaccard overlap of their top
    features, with a bootstrap interval over the sampled rows. A sampling
    explainer with too small a budget, drawing fresh perturbations
    for each row, fails. Alvarez-Melis and
    Jaakkola; Agarwal et al. (OpenXAI); ml_testing.md section 2.8 row H10,
    references [145] [146].

    Attributes:
        near: Neighbours compared per row, 3.
        top: Features in each top set, 1: the feature a reader acts on.
        samples: LIME perturbations per row, 500 (the lime default
            num_samples is 5000; 500 keeps the slope error near
            1/sqrt(500) of the residual spread).
        shared: Whether every row's perturbations share the same draws.
        jaccard: Floor on the mean overlap, 0.5. Derivation: with one top
            feature the overlap is the share of neighbours agreeing, so a
            floor of 0.5 asks that most neighbours agree; kept a variable.
    """

    name = "neighbours"
    ids = ("H10",)
    cost = verdict.Cost.OPTIN
    citations = ("[145]", "[146]")
    count = 30
    near: ClassVar[int] = 3
    top: ClassVar[int] = 1
    samples: ClassVar[int] = 500
    shared: ClassVar[bool] = True
    jaccard: ClassVar[float] = 0.5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Explains sampled rows and their neighbours and compares them.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The mean top-feature overlap against `jaccard`.
        """
        columns = self.columns(inputs)
        if len(columns) <= self.top:
            return self.refuse(f"fewer than {self.top + 1} numeric columns")
        background = self.background(inputs)
        spread = background[columns].std().replace(0.0, 1.0)
        matrix = (inputs.features[columns] / spread).to_numpy(dtype=float)
        search = neighbors.NearestNeighbors(n_neighbors=self.near + 1)
        search.fit(matrix)
        chosen = self.positions(inputs, self.count)
        found = search.kneighbors(matrix[chosen], return_distance=False)
        lime = surrogate.Lime(
            functools.partial(self.score, inputs),
            background,
            columns,
            samples=self.samples,
            seed=inputs.seed,
            shared=self.shared,
        )
        overlap = numpy.zeros(len(chosen))
        for done, row in enumerate(found):
            cut = self.cutoff(inputs, done=done, planned=len(chosen))
            if cut is not None:
                return cut
            frame = inputs.features.iloc[row].reset_index(drop=True)
            table = lime.explain(frame)
            others = table[1:]
            centre = numpy.repeat(table[:1], len(others), axis=0)
            overlap[done] = (
                Table(values=centre)
                .jaccard(Table(values=others), self.top)
                .mean()
            )
        narrow = self.narrow(inputs, chosen)
        statistic = functools.partial(self.average, overlap)
        interval = probe.Interval.resample(narrow, statistic)
        return self.decide(
            interval,
            verdict.Floor(name="jaccard", value=self.jaccard),
            {"samples": self.samples, "near": self.near, "rows": len(chosen)},
        )


class Convergence(surrogate.Examiner):
    """H11: cross-seed convergence of LIME.

    LIME (`surrogate.Lime`) explains each sampled row under `repeats`
    seeds; a row has changed when any seed's top feature differs from its
    most common one. The statistic is the share of changed rows with its
    Clopper-Pearson interval; the median ratio of the top attribution's
    95% half-width to its size is reported. Too small a sampling budget
    (fewer samples than columns) fails. Zhou et al., ml_testing.md
    section 2.8 row H11, reference [147].

    Attributes:
        repeats: Seeds per row, 10 (the catalogue's R >= 10).
        samples: LIME perturbations per row, 500 (as `Neighbours`).
        change: Ceiling on the share of rows whose top feature changes,
            0.10, the catalogue's non-convergence rate.
    """

    name = "convergence"
    ids = ("H11",)
    cost = verdict.Cost.MID
    citations = ("[147]",)
    count = 30
    repeats: ClassVar[int] = 10
    samples: ClassVar[int] = 500
    change: ClassVar[float] = 0.10

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reruns LIME under several seeds and counts changed rows.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The changed-row share against `change`.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns")
        background = self.background(inputs)
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        tables = []
        for done in range(self.repeats):
            cut = self.cutoff(inputs, done=done, planned=self.repeats)
            if cut is not None:
                return cut
            lime = surrogate.Lime(
                functools.partial(self.score, inputs),
                background,
                columns,
                samples=self.samples,
                seed=inputs.seed + done,
            )
            tables.append(lime.explain(rows))
        stack = numpy.stack(tables)
        leaders = numpy.abs(stack).argmax(axis=2)
        modes = stats.mode(leaders, axis=0, keepdims=False).mode
        changed = int((leaders != modes).any(axis=0).sum())
        tops = numpy.take_along_axis(
            stack, modes[None, :, None].repeat(self.repeats, axis=0), axis=2
        )[:, :, 0]
        half = 1.96 * tops.std(axis=0, ddof=1) / numpy.sqrt(self.repeats)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            ratio = numpy.nanmedian(half / numpy.abs(tops.mean(axis=0)))
        return self.decide(
            probe.Interval.exact(changed, len(rows)),
            verdict.Ceiling(name="change", value=self.change),
            {
                "changed": changed,
                "rows": len(rows),
                "samples": self.samples,
                "halfwidth": probe.Interval.finite(ratio),
            },
        )


class Rashomon(surrogate.Examiner):
    """H27: top-feature agreement across equally good refits.

    The candidate is refitted on `refits` bootstrap resamples of the
    development rows; refits whose held-out score (the estimator's own
    `score`) is within `epsilon` of the best are kept, and each one's
    global importance is its mean absolute occlusion attribution. The
    statistic is the mean pairwise Jaccard overlap of their top features;
    features that enter some refit's top set but not all are reported as
    interchangeable. Fisher et al.; Krishna et al.; ml_testing.md section
    2.8 row H27, references [167] [153].

    Attributes:
        refits: Bootstrap refits, 6 (15 pairs).
        epsilon: Largest score deficit from the best refit still counted
            equally good, 0.02 (two points of accuracy or R squared).
        top: Features in each top set, 1.
        jaccard: Floor on the mean pairwise overlap, 0.75. Derivation:
            three refits in four sharing the top set; two interchangeable
            features chosen at random give about 0.5.
    """

    name = "rashomon"
    ids = ("H27",)
    cost = verdict.Cost.OPTIN
    citations = ("[167]", "[153]")
    refits: ClassVar[int] = 6
    epsilon: ClassVar[float] = 0.02
    top: ClassVar[int] = 1
    jaccard: ClassVar[float] = 0.75

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits, keeps the equally good ones and compares top features.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The mean pairwise overlap against `jaccard`.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels to refit on")
        if not hasattr(inputs.estimator, "score"):
            return self.refuse("the estimator has no score method")
        columns = self.columns(inputs)
        background = self.background(inputs)
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        rng = numpy.random.default_rng(inputs.seed)
        scores, importances = [], []
        for done in range(self.refits):
            cut = self.cutoff(inputs, done=done, planned=self.refits)
            if cut is not None:
                return cut
            drawn = rng.integers(
                0, len(inputs.reference), len(inputs.reference)
            )
            refit = self.refit(
                inputs,
                inputs.reference.iloc[drawn].reset_index(drop=True),
                inputs.labels.iloc[drawn].reset_index(drop=True),
            )
            if refit is None:
                return self.refuse("the estimator cannot be cloned to refit")
            scores.append(float(refit.score(inputs.features, inputs.target)))
            changed = dataclasses.replace(inputs, estimator=refit)
            table = self.attribute(changed, rows, background)
            importances.append(numpy.abs(table).mean(axis=0))
        kept = [
            k
            for k, value in enumerate(scores)
            if value >= max(scores) - self.epsilon
        ]
        if len(kept) < surrogate.PAIR:
            return self.refuse("fewer than two refits are equally good")
        matrix = numpy.vstack([importances[k] for k in kept])
        overlap, tau = self.agreement(matrix)
        sets = Table(values=matrix).leaders(self.top)
        shared = set.intersection(*(set(row) for row in sets))
        swapped = sorted(
            {columns[k] for row in sets for k in row}
            - {columns[k] for k in shared}
        )
        return self.decide(
            probe.Interval(estimate=overlap, low=overlap, high=overlap),
            verdict.Floor(name="jaccard", value=self.jaccard),
            {"kept": len(kept), "tau": tau, "interchangeable": swapped},
        )

    def agreement(self, matrix: numpy.ndarray) -> tuple[float, float]:
        """Mean pairwise top-set overlap and Kendall tau of importances.

        Args:
            matrix: One importance vector per kept refit.

        Returns:
            The mean Jaccard overlap and the mean Kendall tau over pairs.
        """
        overlaps, taus = [], []
        for first in range(len(matrix)):
            for second in range(first + 1, len(matrix)):
                pair = matrix[[first]], matrix[[second]]
                overlaps.append(
                    float(
                        Table(values=pair[0]).jaccard(
                            Table(values=pair[1]), self.top
                        )[0]
                    )
                )
                found = stats.kendalltau(matrix[first], matrix[second])
                taus.append(float(numpy.nan_to_num(found.statistic)))
        return float(numpy.mean(overlaps)), float(numpy.mean(taus))


class Sensitivity(surrogate.Examiner):
    """H6: infidelity and max-sensitivity of the attributions, jointly.

    Infidelity (Yeh et al. [143]) with subset-removal perturbations: for
    each explained row, `draws` random subsets of the numeric columns are
    occluded (replaced by each background row, averaged, as the occlusion
    attribution does), and the attribution summed over each subset is
    compared with the score change, after the least-squares scale and
    offset that best fit them (the normalised infidelity; the offset keeps
    an explainer from scoring by the subset size alone, since removal
    subsets are never centred). The explainer's mean
    infidelity is ranked among `nulls` random explainers of the same
    norm; it fails unless it beats all but a `quantile` share of them.
    Max-sensitivity: the largest relative change of a row's attribution
    over `draws` perturbations uniform in an L-infinity ball of `radius`
    standard deviations; its bootstrap mean is held to `bound`. Both must
    pass (ml_testing.md section 2.8, H6).

    Attributes:
        draws: Subsets, and ball perturbations, per row, 20 and 5.
        nulls: Random explainers, 99, so the rank p-value moves in steps
            of 0.01.
        quantile: Ceiling on the explainer's rank p-value, 0.05 (section
            0, `alpha`): it must beat 95% of random explainers.
        radius: Ball radius in standard deviations, 0.1, the evasion
            budget `epsilon` of section 2.4.
        bound: Ceiling on the mean relative max-sensitivity, 1.0.
            Derivation: an attribution that moves by its own norm under a
            perturbation inside measurement noise can reverse its ranking,
            so it explains nothing about the row.
        count: Rows explained, 20.
        inclusion: Chance a column is in a removed subset, 0.5, so every
            subset size is drawn (Yeh et al.'s random subsets).
    """

    name = "sensitivity"
    ids = ("H6",)
    cost = verdict.Cost.OPTIN
    citations = ("[143]",)
    count = 20
    draws: ClassVar[tuple[int, int]] = (20, 5)
    nulls: ClassVar[int] = 99
    quantile: ClassVar[float] = 0.05
    radius: ClassVar[float] = 0.1
    bound: ClassVar[float] = 1.0
    inclusion: ClassVar[float] = 0.5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures infidelity against random explainers, then sensitivity.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail on either measure; unassessable without numeric columns.
        """
        columns = self.columns(inputs)
        if not columns:
            return self.refuse("no numeric column to perturb")
        narrowed = self.narrow(inputs, self.positions(inputs, self.count))
        rows = narrowed.features
        background = self.background(inputs)
        table = self.attribute(inputs, rows, background)
        rng = numpy.random.default_rng(inputs.seed)
        shape = (len(rows), self.draws[0], len(columns))
        masks = rng.random(shape) < self.inclusion
        change = self.removal(inputs, rows, background, masks, columns)
        own = float(numpy.mean(self.infidelity(table, masks, change)))
        norms = numpy.linalg.norm(table, axis=1, keepdims=True)
        nulls = []
        for draw in range(self.nulls):  # noqa: B007 -- one null per draw
            noise = rng.normal(size=table.shape)
            noise *= norms / numpy.linalg.norm(noise, axis=1, keepdims=True)
            nulls.append(
                float(numpy.mean(self.infidelity(noise, masks, change)))
            )
        rank = (1 + sum(value <= own for value in nulls)) / (self.nulls + 1)
        moved = self.sensitivity(inputs, rows, background, table, rng)
        detail = {"infidelity": own, "rank": rank, "rows": len(rows)}
        if rank > self.quantile:
            exact = probe.Interval(estimate=rank, low=rank, high=rank)
            ceiling = verdict.Ceiling(name="quantile", value=self.quantile)
            return self.decide(exact, ceiling, detail)
        interval = probe.Interval.resample(
            narrowed, lambda positions: self.average(moved, positions)
        )
        ceiling = verdict.Ceiling(name="sensitivity", value=self.bound)
        return self.decide(interval, ceiling, detail)

    def removal(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
        masks: numpy.ndarray,
        columns: list[str],
    ) -> numpy.ndarray:
        """The score change when each subset is occluded.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: The explained rows.
            background: The occluding rows.
            masks: rows x draws x columns, True where a column is occluded.
            columns: The numeric columns.

        Returns:
            rows x draws: the score minus the mean occluded score.
        """
        base = self.score(inputs, rows)
        width, draws = len(background), masks.shape[1]
        copies = rows.loc[rows.index.repeat(draws * width)].reset_index(
            drop=True
        )
        copies = copies.astype(dict.fromkeys(columns, float))
        fill = numpy.tile(
            background[columns].to_numpy(float), (len(rows) * draws, 1)
        )
        chosen = numpy.repeat(masks.reshape(-1, len(columns)), width, axis=0)
        values = copies[columns].to_numpy(float)
        copies[columns] = numpy.where(chosen, fill, values)
        occluded = self.score(inputs, copies).reshape(len(rows), draws, width)
        return base[:, None] - occluded.mean(axis=2)

    @staticmethod
    def infidelity(
        table: numpy.ndarray, masks: numpy.ndarray, change: numpy.ndarray
    ) -> numpy.ndarray:
        """The normalised infidelity of each row.

        Args:
            table: rows x columns attributions.
            masks: rows x draws x columns occluded subsets.
            change: rows x draws score changes.

        Returns:
            Per row, the mean squared gap between the subset sums under
            the least-squares scale and offset and the changes, over the
            changes' variance: one minus their squared correlation (0 for
            a perfect explainer, 1 for one unrelated to the changes).
        """
        sums = (masks * table[:, None, :]).sum(axis=2)
        sums = sums - sums.mean(axis=1, keepdims=True)
        change = change - change.mean(axis=1, keepdims=True)
        cross = (sums * change).mean(axis=1)
        power = (sums**2).mean(axis=1)
        energy = (change**2).mean(axis=1)
        explained = numpy.divide(
            cross**2, power, out=numpy.zeros_like(cross), where=power > 0
        )
        return numpy.divide(
            energy - explained,
            energy,
            out=numpy.zeros_like(energy),
            where=energy > 0,
        )

    def sensitivity(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
        table: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Each row's largest relative attribution change inside the ball.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: The explained rows.
            background: The occluding rows.
            table: Their attributions.
            rng: The seeded generator.

        Returns:
            One value per row, NaN where the attribution is all zero.
        """
        columns = self.columns(inputs)
        draws = self.draws[1]
        spread = background[columns].astype(float).std().to_numpy()
        copies = rows.loc[rows.index.repeat(draws)].reset_index(drop=True)
        copies = copies.astype(dict.fromkeys(columns, float))
        steps = rng.uniform(-1.0, 1.0, (len(copies), len(columns)))
        copies[columns] = copies[columns].to_numpy(float) + (
            steps * spread * self.radius
        )
        moved = self.attribute(inputs, copies, background)
        moved = moved.reshape(len(rows), draws, len(columns))
        gaps = numpy.linalg.norm(moved - table[:, None, :], axis=2).max(axis=1)
        norms = numpy.linalg.norm(table, axis=1)
        return numpy.divide(
            gaps, norms, out=numpy.full_like(gaps, numpy.nan), where=norms > 0
        )
