"""Counterfactual explanations: the smallest change that flips a prediction.

Starting from one row, the search changes one actionable column at a time to
the background value that moves the prediction most toward the wanted outcome,
stops as soon as the outcome is reached, then drops every change that turned
out to be unnecessary. Columns that are not listed as actionable are never
touched, so the answer stays something a person could actually do.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any

import numpy
import pandas

logger = logging.getLogger(__name__)

QUANTILE_STEPS = 21
MAX_CATEGORIES = 30
MIN_SCALE = 1e-9


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lever:
    """One actionable column: the values worth trying and its cost unit.

    Attributes:
        choices: Candidate replacement values, in the order they are tried.
        scale: What one unit of numeric change costs: the column's spread
            for numbers, 1.0 for categories.
    """

    choices: tuple[Any, ...]
    scale: float

    @classmethod
    def read(cls, column: pandas.Series) -> "Lever":
        """Surveys the background values of one actionable column.

        Args:
            column: Background values of the column; missing values are
                ignored.

        Returns:
            For a numeric (non-boolean) column, the sorted distinct values
            at `QUANTILE_STEPS` evenly spaced quantiles, priced by the
            largest of the interquartile range, the standard deviation and
            `MIN_SCALE`. Otherwise the up to `MAX_CATEGORIES` most frequent
            values, most frequent first, each change priced at 1.0.
        """
        present = column.dropna()
        if pandas.api.types.is_numeric_dtype(present) and not (
            pandas.api.types.is_bool_dtype(present)
        ):
            grid = numpy.quantile(present, numpy.linspace(0, 1, QUANTILE_STEPS))
            low, high = numpy.quantile(present, [0.25, 0.75])
            return cls(
                choices=tuple(sorted({float(v) for v in grid})),
                scale=float(max(high - low, present.std(), MIN_SCALE)),
            )
        return cls(
            choices=tuple(
                present.value_counts().head(MAX_CATEGORIES).index.tolist()
            ),
            scale=1.0,
        )

    def cost(self, old: Any, new: Any) -> float:
        """Price of changing the column from one value to another.

        Args:
            old: Original value.
            new: Replacement value.

        Returns:
            The absolute numeric change divided by `scale` when `new` is a
            number (booleans excluded), otherwise 1.0.
        """
        if isinstance(new, (int, float, numpy.number)) and not isinstance(
            new, bool
        ):
            return abs(float(new) - float(old)) / self.scale
        return 1.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Counterfactual:
    """The outcome of a counterfactual search.

    Attributes:
        found: Whether the wanted outcome was reached.
        original: The row as given (actionable and fixed columns).
        changed: Column to (old value, new value) for every change made.
        row: The row after the changes.
        distance: Total cost of the changes: each numeric change in units of
            the column's interquartile range, each category change as 1.
        prediction: The model's prediction for `row`.
    """

    found: bool
    original: Mapping[str, Any]
    changed: Mapping[str, tuple[Any, Any]]
    row: Mapping[str, Any]
    distance: float
    prediction: Any

    @property
    def edits(self) -> int:
        """The number of columns changed."""
        return len(self.changed)


class Recourse:
    """Greedy search over actionable columns with a pruning pass."""

    def __init__(
        self,
        progress: Callable[[pandas.DataFrame], numpy.ndarray],
        reached: Callable[[pandas.DataFrame], numpy.ndarray],
        predict: Callable[[pandas.DataFrame], numpy.ndarray],
        background: pandas.DataFrame,
        actionable: Sequence[str],
        sparsity: int = 3,
    ) -> None:
        """Binds the search to a model and to the values it may try.

        Args:
            progress: Score per row; larger means closer to the outcome.
            reached: Whether each row already has the wanted outcome.
            predict: Prediction per row (reported in the result).
            background: Typical rows; their values are the candidates.
            actionable: Columns the search may change.
            sparsity: Most columns it may change.
        """
        self.progress = progress
        self.reached = reached
        self.predict = predict
        self.actionable = list(actionable)
        self.sparsity = sparsity
        self.levers = {c: Lever.read(background[c]) for c in actionable}

    def distance(
        self, original: Mapping[str, Any], current: Mapping[str, Any]
    ) -> float:
        """Total cost of the differences between two rows.

        Args:
            original: The row as given.
            current: The changed row.

        Returns:
            The summed lever cost over the actionable columns whose values
            differ.
        """
        return float(
            sum(
                self.levers[c].cost(original[c], current[c])
                for c in self.actionable
                if current[c] != original[c]
            )
        )

    def candidates(
        self, current: dict[str, Any], locked: set[str]
    ) -> tuple[pandas.DataFrame, list[tuple[str, Any]]]:
        """Every one-column change from `current`, as a batch of rows.

        Args:
            current: The row being changed.
            locked: Columns that have already been changed and are skipped.

        Returns:
            A frame with one row per candidate change, and the matching list
            of (column, new value) moves in the same order.
        """
        rows, moves = [], []
        for column in self.actionable:
            if column in locked:
                continue
            for value in self.levers[column].choices:
                if value != current[column]:
                    rows.append({**current, column: value})
                    moves.append((column, value))
        return pandas.DataFrame(rows), moves

    def search(self, row: Mapping[str, Any]) -> Counterfactual:
        """Finds a small change reaching the wanted outcome, if one exists.

        Args:
            row: The row to change, holding every column the model needs.

        Returns:
            The search outcome. When the outcome is reached, unnecessary
            changes have been reverted; otherwise `found` is False and the
            changes made before the search stopped are reported.
        """
        original = dict(row)
        current = dict(row)
        changed: dict[str, Any] = {}
        while not self.reached(pandas.DataFrame([current]))[0]:
            if len(changed) >= self.sparsity:
                break
            batch, moves = self.candidates(current, set(changed))
            if batch.empty:
                break
            scores = self.progress(batch)
            baseline = float(self.progress(pandas.DataFrame([current]))[0])
            order = numpy.argsort(-scores, kind="stable")
            best = order[0]
            if scores[best] <= baseline:
                break
            column, value = moves[best]
            current[column] = value
            changed[column] = value
        found = bool(self.reached(pandas.DataFrame([current]))[0])
        if found:
            current, changed = self.prune(original, current, changed)
        frame = pandas.DataFrame([current])
        logger.debug(
            "counterfactual search %s after %d changes",
            "succeeded" if found else "failed",
            len(changed),
        )
        return Counterfactual(
            found=found,
            original=original,
            changed={c: (original[c], current[c]) for c in changed},
            row=current,
            distance=self.distance(original, current),
            prediction=self.predict(frame)[0],
        )

    def prune(
        self,
        original: dict[str, Any],
        current: dict[str, Any],
        changed: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reverts changes that were not needed, largest cost first.

        Args:
            original: The row as given.
            current: The row after all changes.
            changed: The changed columns and their new values.

        Returns:
            The row after reverting every change whose reversal keeps the
            outcome reached, and the changes that remain.
        """
        kept = dict(changed)
        order = sorted(
            kept,
            key=lambda c: -self.levers[c].cost(original[c], current[c]),
        )
        for column in order:
            trial = {**current, column: original[column]}
            if self.reached(pandas.DataFrame([trial]))[0]:
                current = trial
                del kept[column]
        return current, kept
