"""Partial dependence: how the average prediction moves with one feature."""

import logging
from typing import Any

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.explainability import response

logger = logging.getLogger(__name__)

MAX_FEATURES = 3
MIN_DISTINCT_VALUES = 2
GRID_POINTS = 8
MAX_ROWS = 200
LOW_QUANTILE = 0.05
HIGH_QUANTILE = 0.95


class Dependence(diagnostics.Diagnostic):
    """Average prediction over a grid of one feature.

    Covers the numeric features most associated with the target (binary
    classification and regression).
    """

    name = "partial_dependence"
    tasks = diagnostics.BINARY_ONLY | diagnostics.REGRESSION_ONLY

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        """Sweeps each selected feature over its central range.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            For each selected feature, the grid and the mean prediction (the
            positive-class probability for binary targets).
        """
        columns = list(inputs.plan.sourced)
        numeric = [c for c in inputs.plan.numeric if c in columns]
        sample = inputs.features[columns].head(MAX_ROWS)
        outcome = (
            response.Response.registry[inputs.task]
            .numerify(inputs)
            .head(MAX_ROWS)
        )
        ranked = sorted(
            numeric,
            key=lambda c: -self.association(sample, c, outcome),
        )
        report = {}
        for column in ranked[:MAX_FEATURES]:
            values = sample[column].dropna()
            if values.nunique() < MIN_DISTINCT_VALUES:
                logger.debug("partial dependence skipped a constant feature")
                continue
            grid = numpy.unique(
                numpy.quantile(
                    values,
                    numpy.linspace(LOW_QUANTILE, HIGH_QUANTILE, GRID_POINTS),
                )
            )
            report[column] = {
                "grid": [float(g) for g in grid],
                "mean_prediction": [
                    float(self.prediction(inputs, sample, column, g).mean())
                    for g in grid
                ],
            }
        return {"features": report}

    @staticmethod
    def association(
        sample: pandas.DataFrame, name: str, outcome: pandas.Series
    ) -> float:
        """Absolute Spearman correlation of a feature with the outcome.

        Args:
            sample: Rows holding the feature.
            name: Column of `sample` to correlate.
            outcome: Numeric outcome aligned by position with `sample`.

        Returns:
            The absolute rank correlation, or 0.0 when it is undefined.
        """
        values = pandas.Series(sample[name].to_numpy(), dtype=float)
        return abs(values.corr(outcome, method="spearman") or 0.0)

    @staticmethod
    def prediction(
        inputs: diagnostics.Input,
        sample: pandas.DataFrame,
        column: str,
        value: float,
    ) -> numpy.ndarray:
        """Predicts for the sample with one column held at `value`.

        Args:
            inputs: The diagnostic inputs holding the task and estimator.
            sample: Rows to predict for.
            column: Column of `sample` that is overwritten.
            value: Value written into every row of `column`.

        Returns:
            One prediction per row: the regression value, or the
            positive-class probability for binary classification.
        """
        return response.Response.registry[inputs.task].score(
            inputs, sample.assign(**{column: value})
        )
