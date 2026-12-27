"""Stored fold models for CV+ intervals (regression).

`conformal.Plus.bounds` needs the K models that were each fit without one
held-out fold, the fold of every calibration row and the absolute error of
that row under the model that did not see it. `Ensemble` keeps exactly
that, so a served bundle can answer with the CV+ interval of Barber, Candes,
Ramdas and Tibshirani (arXiv:1905.02928) instead of a margin pooled from
scores of different refits.

The rule needs every calibration row to be held out in exactly one fold.
`Plan.holdouts` checks it and returns the fold index of each row; with
overlapping held-out sets (repeated or expanding-window folds) it returns
None and the caller keeps the pooled split-conformal margin. The size of the
stored models is bounded by `MAX_BYTES` (a charter's `uncertainty` block may
set another cap): a larger ensemble is not kept and the run says why, so a
bundle does not grow by a factor of K without notice. From
`MIN_ROWS_FOR_SPLIT` calibration rows the pooled out-of-fold scores alone are
served and no model is kept (`Plan.strategize`).
"""

from collections.abc import Sequence
import dataclasses
import io
import logging
from typing import Any
from typing import Self

import joblib
import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import conformal

logger = logging.getLogger(__name__)

MAX_BYTES = 200_000_000
MIN_ROWS_FOR_SPLIT = 1000
POOLED = "pooled_out_of_fold"
FOLD_MODELS = "cv_plus"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """How the calibration scores of a regression bundle are served.

    Attributes:
        mode: `pooled_out_of_fold` (one margin from the scores of all
            held-out rows, each scored by the model that did not see it) or
            `cv_plus` (the margin as before, and the K fold models kept for
            CV+ intervals).
        folds: Fold index of each calibration row when the models are kept.
        reason: Why the fold models are not kept, None when they are.
    """

    mode: str
    folds: numpy.ndarray | None
    reason: str | None

    @staticmethod
    def holdouts(
        held: Sequence[Sequence[int]], rows: int
    ) -> numpy.ndarray | None:
        """Fold index of each held-out row when no row is held out twice.

        Args:
            held: Positions held out by each fold, in fold order.
            rows: Number of development rows.

        Returns:
            An array with the fold of each held-out row, ordered by fold and
            then by position within the fold (the order calibration scores
            are stored), or None when a position is held out twice or lies
            outside `0..rows-1`. Rows held out by no fold are not detected.
        """
        seen: set[int] = set()
        order: list[int] = []
        for index, positions in enumerate(held):
            for position in positions:
                if position in seen or not 0 <= position < rows:
                    return None
                seen.add(position)
                order.append(index)
        return numpy.asarray(order, dtype=int)

    @staticmethod
    def measure(models: Sequence[Any]) -> int:
        """Bytes the fold models take when written with joblib.

        Args:
            models: The fold models.

        Returns:
            The size in bytes of the serialized list of models.
        """
        buffer = io.BytesIO()
        joblib.dump(list(models), buffer)
        return buffer.getbuffer().nbytes

    @classmethod
    def strategize(
        cls,
        held: Sequence[Sequence[int]],
        rows: int,
        observed: int,
        models: Sequence[Any],
        limit: int = MAX_BYTES,
    ) -> Self:
        """Chooses between the pooled out-of-fold scores and the CV+ models.

        The pooled out-of-fold margin is always available. With
        `MIN_ROWS_FOR_SPLIT` or more calibration rows it is what the bundle
        serves and no fold model is kept. Below that, the K fold models are
        kept for CV+ when the held-out sets partition the rows and the
        models fit in `limit` bytes.

        Args:
            held: Positions held out by each fold, in fold order.
            rows: Number of development rows.
            observed: Number of calibration scores.
            models: The fold models.
            limit: Largest serialized size of the models to keep.

        Returns:
            A plan with mode `cv_plus`, the fold of each calibration row and
            no reason when the fold models are kept; otherwise mode
            `pooled_out_of_fold`, no folds and the reason they are not kept
            (overlapping or out-of-range folds, or folds that do not match
            `observed`; `observed` at or above `MIN_ROWS_FOR_SPLIT`; models
            larger than `limit`, checked in that order).
        """
        folds = cls.holdouts(held, rows)
        reason = None
        if folds is None or len(folds) != observed:
            reason = "held-out folds overlap; no CV+ ensemble"
        elif observed >= MIN_ROWS_FOR_SPLIT:
            reason = (
                f"{observed} calibration rows; pooled margin is used "
                f"from {MIN_ROWS_FOR_SPLIT}"
            )
        elif cls.measure(models) > limit:
            reason = f"fold models exceed {limit} bytes"
        if reason is not None or folds is None:
            logger.info("CV+ fold models not kept: %s", reason)
            return cls(mode=POOLED, folds=None, reason=reason)
        return cls(mode=FOLD_MODELS, folds=folds, reason=None)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ensemble(conformal.Plus):
    """The K fold models with the residuals and folds of the calibration rows.

    Attributes:
        models: One fitted model per fold, each trained without that fold.
        folds: Fold index of each calibration row.
        residuals: Absolute out-of-fold error of each calibration row.
    """

    models: tuple[Any, ...]

    def __post_init__(self) -> None:
        """Checks the array lengths, the row count and the fold references.

        Raises:
            InputError: If `folds` and `residuals` differ in length, there
                are fewer than `conformal.MIN_CALIBRATION_ROWS` calibration
                rows, or a row names a fold that has no model.
        """
        if len(self.folds) != len(self.residuals):
            logger.debug(
                "refused: %d folds, %d residuals",
                len(self.folds),
                len(self.residuals),
            )
            raise errors.InputError("folds and residuals differ in length")
        if len(self.residuals) < conformal.MIN_CALIBRATION_ROWS:
            logger.debug("refused: %d calibration rows", len(self.residuals))
            raise errors.InputError(
                f"need at least {conformal.MIN_CALIBRATION_ROWS} "
                "calibration rows"
            )
        if len(self.folds) and (
            self.folds.min() < 0 or self.folds.max() >= len(self.models)
        ):
            logger.debug("refused: a fold without a model")
            raise errors.InputError("a row names a fold without a model")

    def interval(
        self,
        features: pandas.DataFrame,
        coverage: float = conformal.DEFAULT_COVERAGE,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Lower and upper CV+ limits at new rows.

        The guarantee of the paper is a coverage of at least `1 - 2a` for
        the nominal `1 - a`; the measured coverage on held-out data is what
        this package reports.

        Args:
            features: New rows to predict for.
            coverage: Nominal coverage of the interval.

        Returns:
            The lower and the upper limit, each with one value per row of
            `features`. A side is infinite where its rank falls outside
            the calibration rows. A coverage outside (0, 1) makes
            `conformal.Plus.bounds` raise InputError.
        """
        predictions = numpy.column_stack(
            [
                numpy.asarray(m.predict(features), dtype=float)
                for m in self.models
            ]
        )
        return self.bounds(predictions, coverage)
