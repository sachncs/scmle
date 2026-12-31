"""Marginal against conditional views of a model, side by side.

A marginal view moves a column on its own, including into regions with no
data; a conditional view moves it only where the data put it. Where the
columns are correlated the two disagree, and the probes here measure by
how much (plan/research/ml_testing.md section 2.8):

- `Accumulated` (H19): accumulated local effects (ALE, Apley and Zhu)
  beside partial dependence, with the share of partial-dependence rows that
  fall off the data's support. ALE is in-house: alibi cannot be installed
  on the supported Python with numpy 2 (ml_testing.md section 4.1).
- `Divergence` (H16): interventional against observational Shapley values
  (`Coalitions`), exact over a few leading columns.
- `Conditional` (H18): marginal against conditional permutation
  importance with the Watson-Wright paired test.
"""

from collections.abc import Callable
import functools
import itertools
import logging
import math
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import linear_model
from sklearn import neighbors

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import response
from scmle.explainability import surrogate

logger = logging.getLogger(__name__)


class Coalitions:
    """Exact Shapley values over a few columns.

    The value of a coalition S at a row x is the mean model output with
    the columns in S kept at x and the other chosen columns taken from
    background rows; columns outside the chosen ones stay at x. The
    background rows are all of them (interventional, "true to the model")
    or the `near` nearest to x in the coalition's standardised columns
    (observational, "true to the data").

    Attributes:
        score: Maps rows to one model output each.
        background: Typical rows.
        columns: The chosen columns (at most a handful: 2^d coalitions).
        near: Neighbours of the observational value; None for
            interventional.
        spread: Standard deviation of each chosen column.
    """

    def __init__(
        self,
        score: Callable[[pandas.DataFrame], numpy.ndarray],
        background: pandas.DataFrame,
        columns: list[str],
        near: int | None = None,
    ) -> None:
        """Binds the values to a model output and a background.

        Args:
            score: Maps rows to one model output each.
            background: Typical rows, indexed from zero.
            columns: The chosen columns.
            near: Neighbours for the observational value, None for the
                interventional one.
        """
        self.score = score
        self.background = background.reset_index(drop=True)
        self.columns = columns
        self.near = near
        spread = self.background[columns].std().to_numpy(dtype=float)
        self.spread = numpy.where(spread > 0, spread, 1.0)

    def donors(
        self, rows: pandas.DataFrame, subset: tuple[int, ...]
    ) -> numpy.ndarray:
        """The background rows each row averages over.

        Args:
            rows: Rows explained, indexed from zero.
            subset: Positions of the kept columns.

        Returns:
            Background positions, one row per explained row.
        """
        size = len(self.background)
        if self.near is None or not subset:
            return numpy.tile(numpy.arange(size), (len(rows), 1))
        kept = [self.columns[k] for k in subset]
        scale = self.spread[list(subset)]
        search = neighbors.NearestNeighbors(n_neighbors=min(self.near, size))
        search.fit(self.background[kept].to_numpy(dtype=float) / scale)
        return numpy.asarray(
            search.kneighbors(
                rows[kept].to_numpy(dtype=float) / scale, return_distance=False
            )
        )

    def value(
        self, rows: pandas.DataFrame, subset: tuple[int, ...]
    ) -> numpy.ndarray:
        """The value of one coalition at every row.

        Args:
            rows: Rows explained, indexed from zero.
            subset: Positions of the kept columns.

        Returns:
            The mean output per row.
        """
        donors = self.donors(rows, subset)
        width = donors.shape[1]
        grid = rows.iloc[
            numpy.repeat(numpy.arange(len(rows)), width)
        ].reset_index(drop=True)
        moved = [c for k, c in enumerate(self.columns) if k not in subset]
        if moved:
            grid[moved] = self.background[moved].to_numpy()[donors.ravel()]
        return self.score(grid).reshape(len(rows), width).mean(axis=1)

    def values(self, rows: pandas.DataFrame) -> numpy.ndarray:
        """The Shapley value of every chosen column at every row.

        Args:
            rows: Rows explained.

        Returns:
            One row per explained row, one column per chosen column.
        """
        table = rows.reset_index(drop=True)
        size = len(self.columns)
        every = [
            subset
            for count in range(size + 1)
            for subset in itertools.combinations(range(size), count)
        ]
        known = {subset: self.value(table, subset) for subset in every}
        found = numpy.zeros((len(table), size))
        for subset in every:
            weight = (
                math.factorial(len(subset))
                * math.factorial(size - len(subset) - 1)
                / math.factorial(size)
                if len(subset) < size
                else 0.0
            )
            for column in range(size):
                if column not in subset:
                    joined = tuple(sorted((*subset, column)))
                    found[:, column] += weight * (known[joined] - known[subset])
        return found


class Accumulated(surrogate.Examiner):
    """H19: ALE beside partial dependence, with the off-support share.

    For each numeric column, ALE and partial dependence are computed on
    the edges of `bins` quantile bins of the development rows, both
    centred with the bin counts; their mean absolute difference is
    measured in standard deviations of the model output. A partial
    dependence row is off support when its standardised distance to the
    nearest development row exceeds the `reach` quantile of the
    evaluation rows' own nearest distances. A column is flagged when its
    off-support share exceeds `support` and its gap exceeds `bound`; the
    statistic is the largest gap among columns past `support` (0 when
    none is). Apley and Zhu; Molnar et al.; ml_testing.md section 2.8 row
    H19, references [160] [156].

    Attributes:
        bins: Quantile bins of each column, 10.
        reach: Quantile of real rows' nearest-neighbour distance that
            bounds the support, 0.95.
        support: Off-support share past which partial dependence is
            suspect, 0.2 (the catalogue's `support`).
        bound: Ceiling on the gap, 0.2 output standard deviations
            (Cohen's small effect), above which the two views tell a
            reader different stories.
    """

    name = "accumulated"
    ids = ("H19",)
    cost = verdict.Cost.CHEAP
    citations = ("[160]", "[156]")
    count = 100
    bins: ClassVar[int] = 10
    reach: ClassVar[float] = 0.95
    support: ClassVar[float] = 0.2
    bound: ClassVar[float] = 0.2

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Computes ALE, partial dependence and support per column.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The largest off-support gap against `bound`.
        """
        columns = self.columns(inputs)
        if not columns:
            return self.refuse("no numeric column to plot")
        pool = inputs.features if inputs.reference is None else inputs.reference
        rows = self.narrow(inputs, self.positions(inputs, self.count)).features
        spread = pool[columns].std().replace(0.0, 1.0).to_numpy(dtype=float)
        search = neighbors.NearestNeighbors(n_neighbors=2)
        search.fit(pool[columns].to_numpy(dtype=float) / spread)
        own = search.kneighbors(rows[columns].to_numpy(dtype=float) / spread)[0]
        # A sampled row is itself in the pool when the pool is the
        # evaluation rows, so its nearest other row is the second neighbour.
        nearest = own[:, 1] if inputs.reference is None else own[:, 0]
        limit = float(numpy.quantile(nearest, self.reach))
        scale = float(self.score(inputs, rows).std()) or 1.0
        gaps, shares = {}, {}
        for done, column in enumerate(columns):
            cut = self.cutoff(inputs, done=done, planned=len(columns))
            if cut is not None:
                return cut
            edges = numpy.unique(
                numpy.quantile(
                    pool[column], numpy.linspace(0, 1, self.bins + 1)
                )
            )
            if len(edges) < surrogate.PAIR + 1:
                continue
            curves, synthetic = self.curves(inputs, rows, column, edges)
            gaps[column] = curves / scale
            near = search.kneighbors(
                synthetic[columns].to_numpy(dtype=float) / spread, n_neighbors=1
            )[0]
            shares[column] = float((near[:, 0] > limit).mean())
        flagged = [c for c in gaps if shares[c] > self.support]
        worst = max((gaps[c] for c in flagged), default=0.0)
        return self.decide(
            probe.Interval(estimate=worst, low=worst, high=worst),
            verdict.Ceiling(name="bound", value=self.bound),
            {"gaps": gaps, "offsupport": shares, "limit": limit},
        )

    def curves(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        column: str,
        edges: numpy.ndarray,
    ) -> tuple[float, pandas.DataFrame]:
        """The mean absolute gap between centred ALE and partial dependence.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: The sampled rows.
            column: The column moved.
            edges: Bin edges, increasing.

        Returns:
            The gap, and the partial-dependence rows (every row at every
            edge) for the support check.
        """
        size = len(rows)
        grid = rows.iloc[
            numpy.tile(numpy.arange(size), len(edges))
        ].reset_index(drop=True)
        grid[column] = numpy.repeat(edges, size)
        outputs = self.score(inputs, grid).reshape(len(edges), size)
        dependence = outputs.mean(axis=1)
        values = rows[column].to_numpy(dtype=float)
        bins = numpy.clip(
            numpy.searchsorted(edges, values, side="left"), 1, len(edges) - 1
        )
        counts = numpy.bincount(bins, minlength=len(edges))[1:]
        steps = numpy.zeros(len(edges) - 1)
        for step in range(1, len(edges)):
            members = numpy.flatnonzero(bins == step)
            if len(members):
                steps[step - 1] = float(
                    (outputs[step, members] - outputs[step - 1, members]).mean()
                )
        accumulated = numpy.r_[0.0, numpy.cumsum(steps)]
        weights = counts / max(counts.sum(), 1)
        centred = accumulated[1:] - float((accumulated[1:] * weights).sum())
        plain = dependence[1:] - float((dependence[1:] * weights).sum())
        return float(numpy.abs(centred - plain).mean()), grid


class Divergence(surrogate.Examiner):
    """H16: interventional against observational Shapley values.

    Exact Shapley values (`Coalitions`) over the `breadth` columns of
    largest occlusion importance are computed twice, interventionally and
    observationally (the `near` nearest development rows in the
    coalition's columns). Each column's gap is its mean absolute
    difference over the explained rows, divided by the mean total
    absolute interventional attribution; the statistic is the largest gap,
    with a bootstrap interval over the explained rows. A fail means
    attribution moves between correlated columns, so a report must say
    which mode it shows. Janzing et al.; Chen et al.; ml_testing.md
    section 2.8 row H16, references [154] [155].

    Attributes:
        breadth: Columns attributed exactly, 4 (16 coalitions).
        near: Development rows the observational value averages, 20.
        divergence: Ceiling on the largest normalised gap, 0.15.
            Derivation: on independent columns the two modes agree up to
            the nearest-neighbour estimate's noise (a few hundredths);
            0.15 of the total attribution moved is a material share;
            kept a variable.
    """

    name = "divergence"
    ids = ("H16",)
    cost = verdict.Cost.OPTIN
    citations = ("[154]", "[155]")
    count = 30
    width = 100
    breadth: ClassVar[int] = 4
    near: ClassVar[int] = 20
    divergence: ClassVar[float] = 0.15

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Computes both kinds of Shapley values and their gap.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            The largest normalised gap against `divergence`.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns")
        chosen = self.positions(inputs, self.count)
        narrow = self.narrow(inputs, chosen)
        background = self.background(inputs)
        table = self.attribute(inputs, narrow.features, background)
        order = numpy.argsort(-numpy.abs(table).mean(axis=0), kind="stable")
        leading = [columns[k] for k in order[: self.breadth]]
        score = functools.partial(self.score, inputs)
        interventional = Coalitions(score, background, leading).values(
            narrow.features
        )
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        observational = Coalitions(
            score, background, leading, self.near
        ).values(narrow.features)
        statistic = functools.partial(self.gap, interventional, observational)
        return self.decide(
            probe.Interval.resample(narrow, statistic),
            verdict.Ceiling(name="divergence", value=self.divergence),
            {"columns": leading, "near": self.near, "mode": "both"},
        )

    @staticmethod
    def gap(
        interventional: numpy.ndarray,
        observational: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """The largest per-column gap, normalised by total attribution.

        Args:
            interventional: Interventional values, rows by columns.
            observational: Observational values of the same shape.
            positions: Resampled positions.

        Returns:
            The largest column gap, None when the attribution is all zero.
        """
        total = float(numpy.abs(interventional[positions]).sum(axis=1).mean())
        if total <= 0:
            return None
        moved = numpy.abs(interventional[positions] - observational[positions])
        return float(moved.mean(axis=0).max()) / total


class Conditional(surrogate.Examiner):
    """H18: marginal against conditional permutation importance.

    For each numeric column the per-row squared-error increase is measured
    after a marginal permutation and after a conditional draw (the
    column's linear prediction from the other columns plus its residuals
    permuted within `strata` quantile strata of that prediction). The
    Watson-Wright paired one-sided t-test gives each a p-value,
    Holm-corrected across columns. A column is misleading when marginal
    importance is significant but conditional importance is not: the
    credit it gets comes from a correlated column. The statistic is the
    count of misleading columns, held exactly to `misled`. Strobl et al.;
    Watson and Wright; Hooker et al.; ml_testing.md section 2.8 row H18,
    references [156] [157] [158] [159].

    Attributes:
        strata: Quantile strata of the conditional permutation, 5.
        alpha: Family-wise size of the Holm-corrected tests, 0.05
            (section 0).
        misled: Ceiling on misleading columns, 0: any column credited
            only marginally is reported.
    """

    name = "conditional"
    ids = ("H18",)
    cost = verdict.Cost.OPTIN
    citations = ("[156]", "[157]", "[158]", "[159]")
    tasks = frozenset({tasks.Task.BINARY, tasks.Task.REGRESSION})
    count = 400
    strata: ClassVar[int] = 5
    alpha: ClassVar[float] = 0.05
    misled: ClassVar[float] = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Permutes each column both ways and tests the loss increases.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The count of misleading columns against `misled`.
        """
        columns = self.columns(inputs)
        if len(columns) < surrogate.PAIR:
            return self.refuse("fewer than two numeric columns")
        rows = self.narrow(inputs, self.positions(inputs, self.count))
        truth = (
            response.Response.registry[inputs.task].numerify(rows).to_numpy()
        )
        base = (self.score(inputs, rows.features) - truth) ** 2
        rng = numpy.random.default_rng(inputs.seed)
        marginal, conditional = [], []
        for done, column in enumerate(columns):
            cut = self.cutoff(inputs, done=done, planned=len(columns))
            if cut is not None:
                return cut
            values = rows.features[column].to_numpy(dtype=float)
            for drawn, found in (
                (values[rng.permutation(len(base))], marginal),
                (self.within(rows.features, columns, column, rng), conditional),
            ):
                moved = rows.features.copy()
                moved[column] = drawn
                loss = (self.score(inputs, moved) - truth) ** 2
                found.append(self.test(loss - base))
        holm = multiplicity.Procedure.of(verdict.Correction.HOLM)
        wide = holm.adjust(numpy.asarray(marginal))
        narrow = holm.adjust(numpy.asarray(conditional))
        misled = [
            c
            for c, m, n in zip(columns, wide, narrow, strict=True)
            if m < self.alpha <= n
        ]
        count = float(len(misled))
        return self.decide(
            probe.Interval(estimate=count, low=count, high=count),
            verdict.Ceiling(name="misled", value=self.misled),
            {
                "misleading": misled,
                "correction": verdict.Correction.HOLM.value,
                "marginal": wide.tolist(),
                "conditional": narrow.tolist(),
            },
        )

    def within(
        self,
        rows: pandas.DataFrame,
        columns: list[str],
        column: str,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """A conditional draw of one column given the others.

        The column's linear prediction from the other numeric columns is
        kept and its residuals are permuted within quantile strata of the
        prediction, so the draw keeps the column's dependence on the
        others and replaces only what they do not explain.

        Args:
            rows: The evaluation rows.
            columns: The numeric columns.
            column: The column drawn.
            rng: The source of randomness.

        Returns:
            The drawn values, one per row.
        """
        others = [c for c in columns if c != column]
        fit = linear_model.LinearRegression().fit(rows[others], rows[column])
        guess = fit.predict(rows[others])
        residual = rows[column].to_numpy(dtype=float) - guess
        edges = numpy.quantile(
            guess, numpy.linspace(0, 1, self.strata + 1)[1:-1]
        )
        labels = numpy.searchsorted(edges, guess)
        order = numpy.arange(len(rows))
        for label in numpy.unique(labels):
            members = numpy.flatnonzero(labels == label)
            order[members] = rng.permutation(members)
        return guess + residual[order]

    @staticmethod
    def test(increase: numpy.ndarray) -> float:
        """One-sided paired t-test that the loss increase is positive.

        Args:
            increase: Per-row loss after permutation minus before.

        Returns:
            The p-value, 1 when the increase is constant.
        """
        if numpy.ptp(increase) == 0:
            return 1.0
        found = stats.ttest_1samp(increase, 0.0, alternative="greater")
        return float(found.pvalue)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
