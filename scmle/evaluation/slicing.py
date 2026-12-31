"""Slice discovery (L1, L2) and test adequacy (A8).

An average hides the segment where a model fails. `Slicing` searches a
lattice of slices in the manner of SliceLine: every single-column cell
(a level of a categorical or declared sensitive column, a quantile band
of a numeric one) and every conjunction of two cells of different
columns, with a minimum support and the parents' error pruning the
conjunctions. Each slice's mean per-row loss is tested against its
complement's (one-sided Welch z), the family is corrected with
Benjamini-Hochberg, and the worst discovered slice is reported with its
interval. `Adequacy` asks the reverse question: does the evaluation set
reach every cell the development rows populate, so the held-out score
speaks for them.

Slices are named by column and cell position ("band 2 of 4", "level 3 of
5"), never by a row value or a category level.
"""

import abc
import dataclasses
import itertools
import logging
import math
from typing import ClassVar
from typing import TypedDict

import numpy
import pandas
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation import slices
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cells(abc.ABC):
    """The cells one column is cut into, learnt on some rows.

    Attributes:
        column: The column.
        count: Number of cells.
    """

    column: str
    count: int

    @classmethod
    def learn(
        cls, column: str, values: pandas.Series, *, numeric: bool, bands: int
    ) -> "Cells | None":
        """Cuts a column into levels or quantile bands.

        Args:
            column: The column's name.
            values: Its values on the rows the cells are learnt from.
            numeric: Whether the column is numeric in the feature plan.
            bands: Quantile bands for a numeric column with more distinct
                values than bands.

        Returns:
            `Bands` for such a numeric column, `Levels` for a column with
            2 to `slices.MAX_LEVELS` distinct values, else None.
        """
        distinct = values.nunique()
        if numeric and distinct > bands:
            number = pandas.to_numeric(values, errors="coerce").dropna()
            edges = numpy.unique(
                numpy.quantile(number, numpy.arange(1, bands) / bands)
            )
            return Bands(
                column=column, count=len(edges) + 1, edges=tuple(edges)
            )
        if 1 < distinct <= slices.MAX_LEVELS:
            levels = tuple(sorted(values.dropna().unique(), key=str))
            return Levels(column=column, count=len(levels), levels=levels)
        return None

    @abc.abstractmethod
    def assign(self, values: pandas.Series) -> numpy.ndarray:
        """The cell of each value.

        Args:
            values: The column's values on any rows.

        Returns:
            The zero-based cell of each row, -1 where the value is missing
            or was not seen when the cells were learnt.
        """

    @abc.abstractmethod
    def word(self) -> str:
        """The name of one cell, for a slice's label.

        Returns:
            "band" or "level".
        """

    def label(self, cell: int) -> str:
        """A cell's label, without its value.

        Args:
            cell: The zero-based cell.

        Returns:
            For example "signal band 2 of 4".
        """
        return f"{self.column} {self.word()} {cell + 1} of {self.count}"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Levels(Cells):
    """A column cut at its distinct values.

    Attributes:
        levels: The values, sorted by their text (kept in memory, never
            reported).
    """

    levels: tuple[object, ...]

    def assign(self, values: pandas.Series) -> numpy.ndarray:
        """The level of each value.

        Args:
            values: The column's values.

        Returns:
            The index of each value in `levels`, -1 when unseen or missing.
        """
        codes = pandas.Index(list(self.levels)).get_indexer(
            pandas.Index(values)
        )
        return numpy.asarray(codes, dtype=int)

    def word(self) -> str:
        """The name of one cell.

        Returns:
            "level".
        """
        return "level"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bands(Cells):
    """A numeric column cut at quantiles.

    Attributes:
        edges: The interior cut points, ascending.
    """

    edges: tuple[float, ...]

    def assign(self, values: pandas.Series) -> numpy.ndarray:
        """The band of each value.

        Args:
            values: The column's values.

        Returns:
            The band (values equal to an edge go to the upper band), -1
            when missing.
        """
        number = pandas.to_numeric(values, errors="coerce").to_numpy(float)
        found = numpy.searchsorted(self.edges, number, side="right")
        return numpy.where(numpy.isnan(number), -1, found)

    def word(self) -> str:
        """The name of one cell.

        Returns:
            "band".
        """
        return "band"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Slice:
    """One candidate slice of the evaluation rows.

    Attributes:
        columns: The columns it conditions on (one or two).
        label: Its name, by column and cell position.
        mask: Whether each evaluation row is in it.
    """

    columns: tuple[str, ...]
    label: str
    mask: numpy.ndarray

    def join(self, other: "Slice") -> "Slice":
        """The conjunction of two slices.

        Args:
            other: A slice on other columns.

        Returns:
            The rows in both.
        """
        return Slice(
            columns=self.columns + other.columns,
            label=f"{self.label} and {other.label}",
            mask=self.mask & other.mask,
        )


class Lattice:
    """The columns of the evaluation rows cut into cells, and their slices.

    Attributes:
        cells: The cells of every column that can be cut.
        frame: The evaluation features.
    """

    def __init__(self, inputs: diagnostics.Input, bands: int) -> None:
        """Learns each column's cells on the evaluation rows.

        Args:
            inputs: The evaluation data, with the plan and sensitive columns.
            bands: Quantile bands of a numeric column.
        """
        self.frame = inputs.features.reset_index(drop=True)
        plan = inputs.plan
        named = [*plan.numeric, *plan.categorical, *inputs.sensitive]
        numeric = set(plan.numeric) - set(inputs.sensitive)
        found = [
            Cells.learn(
                column,
                self.frame[column],
                numeric=column in numeric,
                bands=bands,
            )
            for column in dict.fromkeys(named)
            if column in self.frame.columns
        ]
        self.cells = [cell for cell in found if cell is not None]

    def singles(self) -> list[Slice]:
        """Every single-column slice.

        Returns:
            One slice per cell of every column.
        """
        found = []
        for cut in self.cells:
            codes = cut.assign(self.frame[cut.column])
            found += [
                Slice(
                    columns=(cut.column,), label=cut.label(k), mask=codes == k
                )
                for k in range(cut.count)
            ]
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Loss:
    """The per-row loss slices are tested on, and the unit of their excess.

    Attributes:
        residual: Each evaluation row's loss beyond what the model itself
            expects there (zero mean for a model that is right about its
            own errors).
        raw: Each evaluation row's raw loss (misclassification or absolute
            error), whose slice gaps are reported beside the decision.
        scale: The overall mean of the raw loss, the unit the excess is
            reported in.
    """

    residual: numpy.ndarray
    raw: numpy.ndarray
    scale: float


class Tested(TypedDict):
    """One tested slice as the slicing verdict reports it.

    Attributes:
        slice: The slice's label.
        rows: Evaluation rows in the slice.
        excess: Residual loss excess, in units of the overall raw loss.
        low: Lower end of the excess's pointwise interval.
        high: Upper end of the excess's pointwise interval.
        pvalue: One-sided p-value of the excess.
        adjusted: Benjamini-Hochberg adjusted p-value.
        raw: Raw loss gap of the slice against the rest, same unit.
    """

    slice: str
    rows: int
    excess: float
    low: float
    high: float
    pvalue: float
    adjusted: float
    raw: float


class Slicing(probe.Probe):
    """L1 and L2: the worst discovered slice of the per-row loss.

    The per-row loss is the residual loss beyond what the model expects
    (`Loss`): for a classifier, the misclassification less the model's own
    error probability (one less its largest class probability), so the
    hard rows near a well-placed boundary, where the model knows it errs,
    are not a slice; for a regressor, the absolute error. The lattice
    holds every single-column slice (L1, declared sensitive columns
    included) and every two-column conjunction (L2) whose parents both
    have a mean residual at least the overall mean, SliceLine's error
    pruning. A slice with fewer than `support` rows, or a complement with
    fewer, is not tested. Each tested slice's mean loss is compared with
    its complement's by a one-sided Welch z test; Benjamini-Hochberg at
    `discovery` picks the discovered slices. The statistic is the
    discovered slice's relative excess loss, (slice mean - complement
    mean) / overall mean raw loss, with its normal interval at
    `probe.LEVEL`; the worst discovered slice (largest lower bound) is
    held to `excess`.
    Without a discovery the worst slice by estimate is reported with its
    simultaneous (Bonferroni) interval over the m tested slices, at level
    1 - (1 - `probe.LEVEL`) / m (`level` in `detail`), and held to
    `excess`: a lower bound above zero there means a one-sided p below
    (1 - `probe.LEVEL`) / (2 m), which Benjamini-Hochberg at a `discovery`
    of at least (1 - `probe.LEVEL`) / 2 would have discovered, so the
    verdict passes and a gate re-reading its interval agrees. Each listed
    slice also carries `raw`, its gap in the raw loss (plain
    misclassification or absolute error) over the overall raw loss, and
    `rawworst` names the slice with the largest raw gap: the worst-group
    metric of the L1 row, reported and never decided on, so a slice the
    model is merely unsure about is still shown. A subclass
    defines the per-row loss of its tasks.
    Catalogue ids L1 and L2, references [13] [14] [207] of ml_testing.md.

    Attributes:
        support: Fewest rows in a slice and in its complement, 30.
            Derivation: `slices.MIN_SUPPORT`, the existing per-slice rule;
            at 30 rows the mean of a bounded loss is near normal, as the
            Welch z test needs.
        discovery: The Benjamini-Hochberg false discovery rate, 0.10.
            Derivation: the `q` of ml_testing.md section 2 for discovery
            families (A3, L2).
        excess: Ceiling on the relative excess loss, 0.5. Derivation: a
            practical bar, a slice whose loss is half again the
            complement's in units of the overall loss; at the minimum
            support of 30 rows and an error rate of 0.15 the standard
            error of the slice's error is 0.065, about 0.43 in these
            units, so 0.5 is near the smallest excess one slice can show.
            Kept as a variable; the planted-slice study of wave R3 sets
            its operating characteristic.
        bands: Quantile bands per numeric column, `slices.BANDS` (4).
        shown: Slices listed in `detail`, worst first, 5 (`slices.WORST`).
    """

    axis = verdict.Axis.SLICES
    cost = verdict.Cost.CHEAP
    citations = ("[13]", "[14]", "[207]")
    family = "slices"
    correction = verdict.Correction.BH
    support: ClassVar[int] = slices.MIN_SUPPORT
    discovery: ClassVar[float] = 0.10
    excess: ClassVar[float] = 0.5
    bands: ClassVar[int] = slices.BANDS
    shown: ClassVar[int] = slices.WORST
    fixed = 0.05
    rowcost = 2.0e-5

    @abc.abstractmethod
    def losses(self, inputs: diagnostics.Input) -> Loss | None:
        """The per-row residual loss of the evaluation rows.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The residual and its unit; None when the model gives no way to
            read what it expects.
        """

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches the lattice, tests each slice and applies BH.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when a discovered slice's excess clears `excess`, pass
            otherwise; unassessable when no slice has the support, the
            loss is zero everywhere or the model gives no probabilities;
            truncated when the deadline cut the search.
        """
        found = self.losses(inputs)
        if found is None:
            return self.refuse(
                "the classifier gives no probabilities, so the error it "
                "expects per row is unknown"
            )
        loss, overall = found.residual, found.scale
        if overall <= 0.0:
            return self.refuse("the model makes no error on these rows")
        singles = Lattice(inputs, self.bands).singles()
        candidates = self.candidates(singles, loss)
        tested: list[tuple[Slice, float, float, float]] = []
        for done, candidate in enumerate(candidates):
            if inputs.expired():
                return self.cut(tested, done, len(candidates), overall)
            tests = self.welch(candidate.mask, loss)
            if tests is not None:
                tested.append((candidate, *tests))
        if not tested:
            return self.refuse(
                f"no slice has {self.support} rows and a complement as large"
            )
        return self.report(tested, found)

    def candidates(
        self, singles: list[Slice], loss: numpy.ndarray
    ) -> list[Slice]:
        """The single slices and the conjunctions their errors allow.

        Args:
            singles: Every single-column slice.
            loss: The per-row loss.

        Returns:
            The single slices with the support, then the conjunctions of
            two of them on different columns whose parents both have a
            mean loss at least the overall mean and that keep the support.
        """
        mean = loss.mean()
        kept = [s for s in singles if s.mask.sum() >= self.support]
        heavy = [s for s in kept if loss[s.mask].mean() >= mean]
        pairs = [
            first.join(second)
            for first, second in itertools.combinations(heavy, 2)
            if first.columns[0] != second.columns[0]
        ]
        return kept + [p for p in pairs if p.mask.sum() >= self.support]

    def welch(
        self, mask: numpy.ndarray, loss: numpy.ndarray
    ) -> tuple[float, float, float] | None:
        """One slice's excess over its complement, its error and p-value.

        Args:
            mask: Whether each row is in the slice.
            loss: The per-row loss.

        Returns:
            The slice mean less the complement mean, its standard error and
            the one-sided p-value of "no excess"; None when the slice or
            its complement has fewer than `support` rows.
        """
        inside, outside = loss[mask], loss[~mask]
        if min(len(inside), len(outside)) < self.support:
            return None
        difference = float(inside.mean() - outside.mean())
        error = math.sqrt(
            inside.var(ddof=1) / len(inside)
            + outside.var(ddof=1) / len(outside)
        )
        if error == 0.0:
            return difference, 0.0, 0.0 if difference > 0.0 else 1.0
        return difference, error, float(stats.norm.sf(difference / error))

    def report(
        self, tested: list[tuple[Slice, float, float, float]], loss: Loss
    ) -> verdict.Verdict:
        """Applies BH and holds the worst discovered slice to `excess`.

        Args:
            tested: Each tested slice with its excess, error and p-value.
            loss: The per-row losses and the overall mean raw loss.

        Returns:
            The verdict on the worst discovered slice; when none is
            discovered, the worst slice by estimate held to `excess` on
            its simultaneous interval (a pass).
        """
        overall, raw = loss.scale, loss.raw
        adjusted = stats.false_discovery_control([t[3] for t in tested])
        reach = float(stats.norm.ppf(0.5 + probe.LEVEL / 2.0))
        rows: list[Tested] = [
            {
                "slice": item[0].label,
                "rows": int(item[0].mask.sum()),
                "excess": item[1] / overall,
                "low": (item[1] - reach * item[2]) / overall,
                "high": (item[1] + reach * item[2]) / overall,
                "pvalue": item[3],
                "adjusted": float(adjusted[k]),
                "raw": float(
                    raw[item[0].mask].mean() - raw[~item[0].mask].mean()
                )
                / overall,
            }
            for k, item in enumerate(tested)
        ]
        found = [r for r in rows if r["adjusted"] <= self.discovery]
        shown = sorted(rows, key=lambda r: -r["excess"])[: self.shown]
        detail = {
            "tested": len(rows),
            "discovered": len(found),
            "overall": overall,
            "worst": shown,
            "rawworst": max(rows, key=lambda r: r["raw"]),
        }
        threshold = verdict.Ceiling(name="excess", value=self.excess)
        if not found:
            worst = shown[0]
            level = 1.0 - (1.0 - probe.LEVEL) / len(rows)
            wide = float(stats.norm.ppf(0.5 + level / 2.0))
            spread = (worst["high"] - worst["low"]) / 2.0 * wide / reach
            return self.decide(
                probe.Interval(
                    estimate=worst["excess"],
                    low=worst["excess"] - spread,
                    high=worst["excess"] + spread,
                ),
                threshold,
                {**detail, "level": level},
            )
        worst = max(found, key=lambda r: r["low"])
        return self.decide(
            probe.Interval(
                estimate=worst["excess"], low=worst["low"], high=worst["high"]
            ),
            threshold,
            {**detail, "slice": worst["slice"]},
        )

    def cut(
        self,
        tested: list[tuple[Slice, float, float, float]],
        done: int,
        planned: int,
        overall: float,
    ) -> verdict.Verdict:
        """The truncated verdict of a search the deadline stopped.

        Args:
            tested: The slices tested so far.
            done: Candidates examined.
            planned: Candidates in the lattice.
            overall: The overall mean raw loss.

        Returns:
            Truncated, with the largest excess so far as the partial
            statistic.
        """
        largest = max((t[1] / overall for t in tested), default=None)
        return self.truncate(
            done=done,
            planned=planned,
            statistic=largest,
            threshold=verdict.Ceiling(name="excess", value=self.excess),
            detail={"tested": len(tested), "complete": False},
        )


class Misclassified(Slicing):
    """L1 and L2 for classification: misclassification beyond expectation."""

    name = "slices_classification"
    ids = ("L1", "L2")
    tasks = diagnostics.CLASSIFICATION

    def losses(self, inputs: diagnostics.Input) -> Loss | None:
        """Each row's misclassification less the model's error probability.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The residual (1 for a wrong label, 0 for a right one, less one
            minus the largest class probability) and the error rate; None
            for a model without `predict_proba`.
        """
        estimator = inputs.estimator
        if not hasattr(estimator, "predict_proba"):
            return None
        predicted = numpy.asarray(estimator.predict(inputs.features))
        wrong = (predicted != inputs.target.to_numpy()).astype(float)
        believed = numpy.asarray(estimator.predict_proba(inputs.features))
        expected = 1.0 - believed.max(axis=1)
        return Loss(
            residual=wrong - expected, raw=wrong, scale=float(wrong.mean())
        )


class Residual(Slicing):
    """L1 and L2 for regression: the per-row loss is the absolute error."""

    name = "slices_regression"
    ids = ("L1", "L2")
    tasks = diagnostics.REGRESSION_ONLY

    def losses(self, inputs: diagnostics.Input) -> Loss | None:
        """The absolute error of each evaluation row.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            `|prediction - target|` as the residual and its mean as the
            unit.
        """
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        error = numpy.abs(predicted - inputs.target.to_numpy(dtype=float))
        return Loss(residual=error, raw=error, scale=float(error.mean()))


class Adequacy(probe.Probe):
    """A8: whether the evaluation rows reach every populated cell.

    Each column is cut into cells on the development rows (`Cells.learn`
    with `cells` quantile bands). A cell enters the check when the
    development share predicts at least `expect` evaluation rows in it; it
    is covered when the evaluation rows hold at least one. The statistic
    is the covered share, an exact count (low = high). For a tree model
    (one with `apply`) the share of the development rows' leaves the
    evaluation rows reach is reported beside it, not decided on: deep
    trees hold many single-row leaves. An adequacy signal, never a
    correctness gate (ml_testing.md section 2.1). Catalogue id A8,
    references [34] [35] of ml_testing.md.

    Attributes:
        cells: Quantile bands per numeric column, 10. Derivation: deciles,
            fine enough that a shift of half a standard deviation empties
            the outermost cell.
        expect: Fewest expected evaluation rows for a cell to be checked,
            10. Derivation: a cell expecting 10 rows is empty by chance
            with probability about exp(-10) = 4.5e-5, so even 1000
            checked cells give a chance false alarm under 0.05 (the size
            `alpha` of section 0); an empty cell is a real gap.
        adequacy: Floor on the covered share, 1.0. Derivation: a
            deterministic check (section 0): every checked cell must be
            reached, the chance emptiness being bounded by `expect`.
    """

    name = "adequacy"
    ids = ("A8",)
    axis = verdict.Axis.SLICES
    cost = verdict.Cost.CHEAP
    citations = ("[34]", "[35]")
    tasks = diagnostics.EVERYTHING
    cells: ClassVar[int] = 10
    expect: ClassVar[float] = 10.0
    adequacy: ClassVar[float] = 1.0
    passes = 0.0
    fixed = 0.01
    rowcost = 2.0e-6

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Counts the populated cells the evaluation rows reach.

        Args:
            inputs: The evaluation data, with the development rows.

        Returns:
            Fail when the covered share is under `adequacy`, pass
            otherwise; unassessable without development rows or without a
            checkable cell; truncated when the deadline cut the columns.
        """
        reference = inputs.reference
        if reference is None:
            return self.refuse("no development rows to define the cells")
        plan = inputs.plan
        named = [*plan.numeric, *plan.categorical, *inputs.sensitive]
        columns = [
            c
            for c in dict.fromkeys(named)
            if c in reference.columns and c in inputs.features.columns
        ]
        checked = covered = 0
        empty: list[str] = []
        for done, column in enumerate(columns):
            late = self.cutoff(inputs, done=done, planned=len(columns))
            if late is not None:
                return late
            found = self.reach(inputs, reference, column)
            checked += found[0]
            covered += found[0] - len(found[1])
            empty += found[1]
        if checked == 0:
            return self.refuse(
                f"no cell expects {self.expect:g} evaluation rows"
            )
        share = covered / checked
        return self.decide(
            probe.Interval(estimate=share, low=share, high=share),
            verdict.Floor(name="adequacy", value=self.adequacy),
            {
                "checked": checked,
                "covered": covered,
                "empty": empty,
                "leaves": self.leaves(inputs, reference),
            },
        )

    def reach(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        column: str,
    ) -> tuple[int, list[str]]:
        """One column's checked cells and those left empty.

        Args:
            inputs: The evaluation data.
            reference: The development rows.
            column: The column.

        Returns:
            The number of cells checked and the labels of the empty ones.
        """
        cut = Cells.learn(
            column,
            reference[column],
            numeric=column in set(inputs.plan.numeric),
            bands=self.cells,
        )
        if cut is None:
            return 0, []
        before = numpy.bincount(
            cut.assign(reference[column]) + 1, minlength=cut.count + 1
        )[1:]
        after = numpy.bincount(
            cut.assign(inputs.features[column]) + 1, minlength=cut.count + 1
        )[1:]
        expected = before / len(reference) * len(inputs.features)
        checked = expected >= self.expect
        empty = [
            cut.label(int(k)) for k in numpy.flatnonzero(checked & (after == 0))
        ]
        return int(checked.sum()), empty

    @staticmethod
    def leaves(
        inputs: diagnostics.Input, reference: pandas.DataFrame
    ) -> float | None:
        """The share of the development rows' leaves the evaluation reaches.

        Args:
            inputs: The fitted candidate and evaluation data.
            reference: The development rows.

        Returns:
            The share of (tree, leaf) pairs holding a development row that
            also hold an evaluation row; None for a model without `apply`.
        """
        apply = getattr(inputs.estimator, "apply", None)
        if apply is None:
            return None
        before = numpy.asarray(apply(reference)).reshape(len(reference), -1)
        after = numpy.asarray(apply(inputs.features)).reshape(
            len(inputs.features), -1
        )
        seen = reached = 0
        for tree in range(before.shape[1]):
            populated = set(before[:, tree].tolist())
            seen += len(populated)
            reached += len(populated & set(after[:, tree].tolist()))
        return reached / seen if seen else None
