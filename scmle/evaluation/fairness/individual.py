"""Individual fairness: similar people, similar decisions.

Three tests compare a person with similar people or with themselves:

- `Consistency` (C9): AIF360's kNN consistency of the decisions, the
  sensitive columns left out of the distance.
- `Counterfactual` (C21): the share of rows whose decision changes when
  only a sensitive column is set to another level (the causal
  discrimination rate of [58]); AIF360 has no such metric (decision L3).
- `Situation` (C24): situation testing by optimal-transport matching
  (FlipTest, [63]): each unprivileged person is matched to the most
  similar privileged person by an exact assignment, and the two flipsets
  (matched pairs decided differently, in either direction) are compared
  with a permutation null.
"""

import dataclasses
import functools
import logging
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import optimize
from scipy.spatial import distance

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Space:
    """The non-sensitive features as a standardized numeric matrix.

    AIF360 gap: AIF360's consistency takes a ready matrix, so the space the
    individual tests measure distance in is built here.

    Non-numeric columns become their level codes, missing values the
    column median, and every column is scaled to unit variance (a constant
    column to zero), so distances weigh the features alike.

    Attributes:
        matrix: One row per input row.
        columns: The feature names, in matrix column order.
    """

    matrix: numpy.ndarray
    columns: tuple[str, ...]

    @classmethod
    def read(
        cls, features: pandas.DataFrame, sensitive: tuple[str, ...]
    ) -> Self:
        """Builds the matrix of every feature that is not sensitive.

        Args:
            features: The rows.
            sensitive: The sensitive column names, left out.

        Returns:
            The space.

        Raises:
            InputError: When no feature is left.
        """
        names = tuple(
            name for name in features.columns if name not in sensitive
        )
        if not names:
            logger.debug("refused: no feature beside the sensitive columns")
            raise errors.InputError("no feature beside the sensitive columns")
        columns = []
        for name in names:
            column = features[name]
            if pandas.api.types.is_numeric_dtype(column):
                values = column.to_numpy(dtype=float)
            else:
                codes = pandas.factorize(column)[0].astype(float)
                values = numpy.where(codes < 0, numpy.nan, codes)
            middle = (
                numpy.nanmedian(values) if numpy.isfinite(values).any() else 0.0
            )
            values = numpy.where(numpy.isfinite(values), values, middle)
            scale = values.std()
            columns.append(
                (values - values.mean()) / scale if scale > 0 else values * 0.0
            )
        return cls(matrix=numpy.column_stack(columns), columns=names)


class Consistency(audit.Audit):
    """C9: kNN consistency of the decisions (individual fairness).

    Catalogue C9 [46]: AIF360's `consistency_score`, 1 - mean |yhat -
    mean yhat of the k nearest neighbours|, on the standardized
    non-sensitive features (`Space`); for a multiclass task, one-vs-rest
    per class and the worst class decides. The interval resamples rows and
    scores each resample's distinct rows, so it is the interval of a
    subsample of about 63% of the rows; a sparser sample has farther
    neighbours, which lowers its consistency, so the interval leans low
    (conservative for a pass). Threshold: `consistency` = 0.90 (floor): a
    mean disagreement with the neighbourhood of at most 0.10, the parity
    bar applied to individuals (section 3.2); the planted-defect study
    revisits it (section 4.4).

    Attributes:
        neighbours: k, 5 (AIF360's default).
    """

    name = "fairness_consistency"
    ids = ("C9",)
    citations = ("[46]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    neighbours: ClassVar[int] = 5
    consistency: ClassVar[float] = 0.90

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the worst class's consistency.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without a usable sensitive column or
            other features.
        """
        try:
            space = Space.read(inputs.features, inputs.sensitive)
            panel = dataset.Panel.build(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        decisions = [
            bridge.predicted.labels.ravel() for bridge in panel.bridges
        ]
        measure = functools.partial(self.vector, space.matrix, decisions)
        recorder = audit.Recorder(measure, numpy.min)
        interval = probe.Interval.resample(inputs, recorder)
        threshold = verdict.Floor(name="consistency", value=self.consistency)
        return self.settle(
            interval, threshold, None, {"neighbours": self.neighbours}
        )

    def vector(
        self,
        matrix: numpy.ndarray,
        decisions: list[numpy.ndarray],
        positions: numpy.ndarray,
    ) -> numpy.ndarray | None:
        """The consistency of every class on the distinct rows of a resample.

        Args:
            matrix: The standardized features.
            decisions: Each class's 0/1 decisions.
            positions: Zero-based row positions (repeats allowed).

        Returns:
            One consistency per class, None with too few distinct rows.
        """
        distinct = numpy.unique(positions)
        if len(distinct) <= self.neighbours:
            return None
        part = matrix[distinct]
        fairness = library.Library.load("aif360.sklearn.metrics")
        return numpy.array(
            [
                fairness.consistency_score(
                    part, labels[distinct], self.neighbours
                )
                for labels in decisions
            ],
            dtype=float,
        )


class Counterfactual(audit.Audit):
    """C21: protected-attribute flip, the causal discrimination rate.

    AIF360 gap: AIF360 has no counterfactual flip test, so the flip and its
    Clopper-Pearson interval are scmle's.

    Catalogue C21 [58] [1] [5]: every sensitive column that is a model
    input is set, for every row, to each level it takes; a row counts when
    any setting changes its decision. The share of such rows carries the
    exact Clopper-Pearson interval. It sees only direct use of the column:
    a model that relies on a proxy gives 0 (the limit the catalogue row
    documents, and why C24 exists). Threshold: `flips` = 0.05 (ceiling):
    a decision that depends on the column for at most 5 rows in 100 can
    move a group's selection rate by at most about that much, half the
    `parity` bar.
    """

    name = "fairness_counterfactual"
    ids = ("C21",)
    citations = ("[58]", "[1]", "[5]")
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    flips: ClassVar[float] = 0.05

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Sets each sensitive column to each level and counts changes.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; truncated when the deadline cuts the settings.
        """
        try:
            dataset.Coding.read(inputs.features, inputs.sensitive)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        features = inputs.features
        base = numpy.asarray(inputs.estimator.predict(features))
        settings = [
            (name, level)
            for name in inputs.sensitive
            for level in features[name].dropna().unique()
        ]
        changed = numpy.zeros(len(features), dtype=bool)
        threshold = verdict.Ceiling(name="flips", value=self.flips)
        for done, (name, level) in enumerate(settings):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(settings),
                statistic=float(changed.mean()),
            )
            if cut is not None:
                return cut
            moved = features.copy()
            moved[name] = level
            changed |= numpy.asarray(inputs.estimator.predict(moved)) != base
        interval = probe.Interval.exact(int(changed.sum()), len(changed))
        detail = {"settings": len(settings), "changed": int(changed.sum())}
        return self.settle(interval, threshold, None, detail)


class Situation(audit.Audit):
    """C24: situation testing by optimal-transport matching (FlipTest).

    AIF360 gap: AIF360 has no situation test, so the matching, flipsets
    and permutation p-value are scmle's.

    Catalogue C24 [63]: for each sensitive column, up to `sample` rows of
    the privileged level and as many of the rest are drawn; an exact
    optimal-transport map between them (uniform weights and equal sizes
    make it an assignment, `scipy.optimize.linear_sum_assignment`, on the
    squared distance in `Space`) matches each person to their most similar
    counterpart. The positive flipset holds pairs where only the
    privileged member gets the favourable decision, the negative flipset
    the reverse; the statistic is |positive - negative| / pairs, which is
    near 0 when matched people are treated alike. Its p-value is the share
    of `permutations` random relabellings of the pooled rows with a
    statistic at least as large, with its exact Clopper-Pearson interval.
    The features whose matched differences are largest over the flipsets
    are named (names only). The column with the smallest p-value decides,
    held to `alpha` divided by the number of columns (Bonferroni), so
    several columns do not inflate the size. The C19 rule, in its paired
    (McNemar) form (`spread`), asks enough pairs to see an asymmetry of
    `parity`, so a pass on a handful of pairs is unassessable. Threshold:
    `alpha` (0.05, floor on the p-value, over the columns).

    Attributes:
        sample: Rows drawn per side, 200 (an exact assignment costs about
            sample^3 operations).
        permutations: Relabellings for the null, 200 (with none as large,
            the Clopper-Pearson upper bound is 0.018, below `alpha`).
        named: How many features to name.
    """

    name = "fairness_situation"
    ids = ("C24",)
    citations = ("[63]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    sample: ClassVar[int] = 200
    permutations: ClassVar[int] = 200
    named: ClassVar[int] = 3

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Matches the groups, then compares with the permutation null.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict for the column with the smallest p-value.
        """
        try:
            space = Space.read(inputs.features, inputs.sensitive)
            panel = dataset.Panel.build(inputs)
            coding = dataset.Coding.read(inputs.features, inputs.sensitive)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        favourable = panel.bridges[0].predicted.labels.ravel()
        rng = numpy.random.default_rng(inputs.seed)
        planned = len(coding.attributes) * self.permutations
        found = []
        entries: list[tuple[float, float, float]] = []
        for item in coding.attributes:
            codes = coding.frame[item.name].to_numpy()
            inside = numpy.flatnonzero(codes == item.privileged)
            outside = numpy.flatnonzero(codes != item.privileged)
            size = min(len(inside), len(outside), self.sample)
            chosen = numpy.concatenate(
                [
                    rng.choice(outside, size, replace=False),
                    rng.choice(inside, size, replace=False),
                ]
            )
            matrix, decided = space.matrix[chosen], favourable[chosen]
            observed, pairs = self.statistic(
                matrix, decided, numpy.arange(2 * size)
            )
            entries.append(self.spread(decided, pairs))
            exceed = 0
            for done in range(self.permutations):
                cut = self.cutoff(
                    inputs,
                    done=len(found) * self.permutations + done,
                    planned=planned,
                    statistic=observed,
                )
                if cut is not None:
                    return cut
                order = rng.permutation(2 * size)
                exceed += self.statistic(matrix, decided, order)[0] >= observed
            interval = probe.Interval.exact(int(exceed), self.permutations)
            detail = {
                "flipset": observed,
                "features": self.rank(space, matrix, decided, pairs),
                "pairs": size,
            }
            found.append((interval, detail))
        interval, detail = min(found, key=lambda entry: entry[0].estimate)
        # Bonferroni over the columns: the smallest of several p-values is
        # held to alpha / columns, so the family keeps its size.
        threshold = verdict.Floor(
            name="alpha", value=self.alpha / len(coding.attributes)
        )
        return self.settle(
            interval, threshold, self.rule().judge(entries), detail
        )

    @staticmethod
    def statistic(
        matrix: numpy.ndarray, decided: numpy.ndarray, order: numpy.ndarray
    ) -> tuple[float, numpy.ndarray]:
        """The flipset asymmetry of one split of the pooled rows.

        Args:
            matrix: Features of the pooled rows (unprivileged half first).
            decided: Whether each pooled row got the favourable decision.
            order: A permutation of the pooled rows; its first half is
                treated as unprivileged.

        Returns:
            |positive flipset - negative flipset| / pairs, and the matched
            pairs as (unprivileged, privileged) pooled positions.
        """
        half = len(order) // 2
        first, second = order[:half], order[half:]
        cost = distance.cdist(matrix[first], matrix[second], "sqeuclidean")
        rows, columns = optimize.linear_sum_assignment(cost)
        lower, upper = decided[first[rows]], decided[second[columns]]
        positive = numpy.sum((lower == 0) & (upper == 1))
        negative = numpy.sum((lower == 1) & (upper == 0))
        pairs = numpy.column_stack([first[rows], second[columns]])
        return abs(float(positive - negative)) / half, pairs

    @staticmethod
    def spread(
        decided: numpy.ndarray, pairs: numpy.ndarray
    ) -> tuple[float, float, float]:
        """The paired C19 entry of one column's matched pairs.

        A pair contributes +1 to the positive flipset, -1 to the negative
        one, else 0; the per-pair variance of that score is d - g^2, with d
        the discordant share (smoothed as (x + 2) / (n + 4), so a column
        with no flip still needs pairs) and g the asymmetry.

        Args:
            decided: Whether each pooled row got the favourable decision.
            pairs: The matched (unprivileged, privileged) positions.

        Returns:
            The per-pair variance and the pairs, twice (both sides of a
            pair are the same rows count), for `dataset.Power.judge`.
        """
        lower, upper = decided[pairs[:, 0]], decided[pairs[:, 1]]
        positive = float(numpy.sum((lower == 0) & (upper == 1)))
        negative = float(numpy.sum((lower == 1) & (upper == 0)))
        size = float(len(pairs))
        share = (positive + negative + 2) / (size + 4)
        gap = (positive - negative) / size if size else 0.0
        return max(share - gap**2, 0.0), size, size

    def rank(
        self,
        space: Space,
        matrix: numpy.ndarray,
        decided: numpy.ndarray,
        pairs: numpy.ndarray,
    ) -> str:
        """Names the features that differ most across the flipsets.

        Args:
            space: The feature space (for the names).
            matrix: Features of the pooled rows.
            decided: The pooled rows' decisions.
            pairs: The matched pairs.

        Returns:
            The `named` feature names, comma separated ("" with no flip).
        """
        flipped = pairs[decided[pairs[:, 0]] != decided[pairs[:, 1]]]
        if not len(flipped):
            return ""
        gaps = numpy.abs(matrix[flipped[:, 1]] - matrix[flipped[:, 0]]).mean(
            axis=0
        )
        order = numpy.argsort(gaps)[::-1][: self.named]
        return ",".join(space.columns[index] for index in order)
