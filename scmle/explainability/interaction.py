"""Bounded pairwise interaction explanations."""

from typing import Any

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import diagnostics

MAX_INTERACTION_FEATURES = 10
MAX_INTERACTION_ROWS = 200
MIN_NUMERIC_FEATURES = 2


def rank(item: dict[str, object]) -> tuple[float, tuple[str, ...]]:
    """Orders interaction terms by strength and feature names.

    Args:
        item: One interaction term with its feature pair and mean
            absolute interaction.

    Returns:
        The negated strength followed by the feature names, so that
        ascending sorting puts the strongest term first.

    Raises:
        errors.KindError: If the strength is not a number or the features
            are not a list.
    """
    score = item["mean_absolute_interaction"]
    features = item["features"]
    if not isinstance(score, (int, float)) or not isinstance(features, list):
        raise errors.KindError("interaction term has an invalid shape")
    return (-float(score), tuple(str(value) for value in features))


class Pairwise(diagnostics.Diagnostic):
    """Measure model-output interaction between pairs of numeric features.

    The score is the mean absolute second-order difference after replacing
    each feature with its observed value or a training-independent median from
    the evaluation rows. It describes model behaviour in feature space; it is
    not a causal interaction effect.
    """

    name = "pairwise_interaction"
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        """Returns deterministic interaction strengths for bounded pairs.

        Only the first `MAX_INTERACTION_FEATURES` numeric features and the
        first `MAX_INTERACTION_ROWS` rows are used. Pairs are visited in
        declaration order until the diagnostic's time allowance is spent.

        Args:
            inputs: The fitted candidate, evaluation data, feature plan and
                time allowance.

        Returns:
            The compared pairs (`features`) ordered by decreasing
            `mean_absolute_interaction`, then by feature names; the numeric
            features considered; the number of rows used; whether the pair
            loop was cut short (`truncated`); and the stated limitations.
            When fewer than two numeric features or no rows are available,
            `features` is empty and the limitations say so.
        """
        columns = list(inputs.plan.sourced)
        numeric = [
            column for column in inputs.plan.numeric if column in columns
        ][:MAX_INTERACTION_FEATURES]
        sample = inputs.features[columns].head(MAX_INTERACTION_ROWS).copy()
        if len(numeric) < MIN_NUMERIC_FEATURES or sample.empty:
            return {
                "features": [],
                "features_considered": numeric,
                "rows": len(sample),
                "truncated": False,
                "limitations": [
                    "At least two numeric features are required.",
                    "The result is feature-space and associational.",
                ],
            }
        medians = {
            column: float(
                pandas.to_numeric(sample[column], errors="coerce").median()
            )
            for column in numeric
        }
        terms: list[dict[str, object]] = []
        truncated = False
        for left_index, left in enumerate(numeric[:-1]):
            for right in numeric[left_index + 1 :]:
                if inputs.expired():
                    truncated = True
                    break
                interaction = self.interact(
                    inputs, sample, medians, (left, right)
                )
                terms.append(
                    {
                        "features": [left, right],
                        "mean_absolute_interaction": float(
                            numpy.mean(numpy.abs(interaction))
                        ),
                    }
                )
            if truncated:
                break

        terms.sort(key=rank)
        return {
            "features": terms,
            "features_considered": numeric,
            "rows": len(sample),
            "truncated": truncated,
            "limitations": [
                "Only the first ten declared numeric features are compared.",
                "The statistic describes model output, not causal interaction.",
                "Categorical and raw-modality interactions are not measured.",
            ],
        }

    def interact(
        self,
        inputs: diagnostics.Input,
        sample: pandas.DataFrame,
        medians: dict[str, float],
        pair: tuple[str, str],
    ) -> numpy.ndarray:
        """The second-order difference of the model output for one pair.

        Args:
            inputs: The fitted candidate.
            sample: The evaluation rows used.
            medians: The median of each numeric feature on `sample`.
            pair: The two features.

        Returns:
            Per row, the output with both features observed, minus the
            output with each one alone replaced by its median, plus the
            output with both replaced. A replaced column is rebuilt whole,
            so an integer feature becomes float holding the exact median
            rather than being truncated or refused by pandas.
        """
        left, right = pair
        left_only = sample.assign(**{right: medians[right]})
        right_only = sample.assign(**{left: medians[left]})
        neither = sample.assign(
            **{left: medians[left], right: medians[right]}
        )
        return numpy.asarray(
            self.score(inputs, sample)
            - self.score(inputs, left_only)
            - self.score(inputs, right_only)
            + self.score(inputs, neither)
        )

    @staticmethod
    def score(
        inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Returns one comparable model-output score per row.

        Args:
            inputs: The diagnostic inputs holding the task and estimator.
            frame: Rows to score.

        Returns:
            The regression prediction, the positive-class probability for
            binary tasks, or the largest class probability otherwise.
        """
        if inputs.task in diagnostics.REGRESSION_ONLY:
            return numpy.asarray(inputs.estimator.predict(frame), dtype=float)
        probabilities = numpy.asarray(inputs.estimator.predict_proba(frame))
        if inputs.task in diagnostics.BINARY_ONLY:
            return probabilities[:, 1]
        return numpy.asarray(probabilities.max(axis=1))
