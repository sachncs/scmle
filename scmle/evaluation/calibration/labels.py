"""Calibration of ordinal levels and of multiple labels."""

import dataclasses
import logging
from typing import Any

import numpy

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation.calibration import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Labels:
    """Held-out labels and the probabilities a model gave them.

    Attributes:
        truth: For ordinal levels, the true level rank of each row,
            `0..levels-1`; for multiple labels, a 0/1 matrix with one column
            per label.
        probabilities: For ordinal levels, the predicted probability of
            each level, one column per level in order, rows summing to one;
            for multiple labels, the predicted probability matrix of the
            same shape as `truth`.
    """

    truth: Any
    probabilities: Any

    def ordinal(self, level: float = verdict.LEVEL) -> verdict.Claim:
        """Tests cumulative probabilities at every threshold between levels.

        Args:
            level: Family-wise size of the tests.

        Returns:
            The ordinal claim, one check per threshold `level <= k`.

        Raises:
            InputError: If a row does not sum to one, a rank is not a
                column, or the shapes disagree.
        """
        matrix = numpy.asarray(self.probabilities, dtype=float)
        if matrix.ndim != 2 or not numpy.allclose(matrix.sum(axis=1), 1.0):  # noqa: PLR2004 -- a matrix has two dimensions
            raise errors.InputError(
                "level probabilities must sum to one per row"
            )
        ranks = verdict.Values(raw=self.truth, name="levels").vector(
            matrix.shape[0]
        )
        if ((ranks < 0) | (ranks >= matrix.shape[1]) | (ranks % 1 != 0)).any():
            raise errors.InputError(
                "every level must name a probability column"
            )
        cumulative = numpy.clip(numpy.cumsum(matrix, axis=1), 0.0, 1.0)
        checks = tuple(
            verdict.Check.bernoulli(
                f"level <= {k}", cumulative[:, k], ranks <= k
            )
            for k in range(matrix.shape[1] - 1)
        )
        return verdict.Claim(
            task=tasks.Task.ORDINAL,
            statement=verdict.STATEMENTS[tasks.Task.ORDINAL],
            checks=checks,
            level=level,
        )

    def multilabel(
        self,
        names: tuple[str, ...] | None = None,
        level: float = verdict.LEVEL,
    ) -> verdict.Claim:
        """Tests the probability of every label.

        Args:
            names: Label names in column order; positions when None.
            level: Family-wise size of the tests.

        Returns:
            The multilabel claim, one check per label.

        Raises:
            InputError: If the shapes disagree, a probability is outside
                `[0, 1]` or the names do not match the columns.
        """
        matrix = verdict.Values(
            raw=self.probabilities, name="probabilities"
        ).probabilities()
        marks = numpy.asarray(self.truth, dtype=float)
        if matrix.ndim != 2 or marks.shape != matrix.shape:  # noqa: PLR2004 -- a matrix has two dimensions
            raise errors.InputError(
                "truth and probabilities must share a shape"
            )
        titles = names or tuple(str(i) for i in range(matrix.shape[1]))
        if len(titles) != matrix.shape[1]:
            raise errors.InputError("give as many names as label columns")
        checks = tuple(
            verdict.Check.bernoulli(f"label {title}", matrix[:, j], marks[:, j])
            for j, title in enumerate(titles)
        )
        return verdict.Claim(
            task=tasks.Task.MULTILABEL,
            statement=verdict.STATEMENTS[tasks.Task.MULTILABEL],
            checks=checks,
            level=level,
        )
