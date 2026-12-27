"""Model-agnostic global feature importance."""

import logging
from typing import Any

import numpy

from scmle.evaluation import diagnostics

logger = logging.getLogger(__name__)

IMPORTANCE_REPEATS = 5
IMPORTANCE_ROWS = 1000


class Importance(diagnostics.Diagnostic):
    """Model-agnostic feature importance on the evaluation data."""

    name = "permutation_importance"

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        """Measures the metric drop when each feature is shuffled.

        The cost grows with the number of features, so rows are capped, the
        features are visited in a random order and the loop stops when the
        diagnostic's time allowance is spent. The report then covers a random
        subset of the features and says so.

        Args:
            inputs: The fitted candidate, evaluation data, metric, seed and
                time allowance.

        Returns:
            `available` False, the metric name and the reason when the
            metric is not finite on the evaluation rows; otherwise the
            metric name, whether the feature loop was cut short
            (`truncated`), the counts of features measured and available,
            and the measured features ranked by mean metric drop, largest
            first, each with its mean `importance` and standard deviation
            `std` over the shuffle repeats.
        """
        columns = list(inputs.plan.sourced)
        rng = numpy.random.default_rng(inputs.seed)
        rows = rng.permutation(len(inputs.features))[:IMPORTANCE_ROWS]
        features = inputs.features[columns].iloc[rows].reset_index(drop=True)
        target = inputs.target.iloc[rows].reset_index(drop=True)
        scorer = inputs.metric.scorer(inputs.positive)
        baseline = scorer(inputs.estimator, features, target)
        if not numpy.isfinite(baseline):
            # A drop from an undefined score is undefined: ROC AUC on rows
            # of one class (both minority rows of a binary table kept for
            # development) has no value, so no importance does either.
            logger.debug(
                "permutation importance is unavailable: %s is undefined",
                inputs.metric.name,
            )
            return {
                "available": False,
                "metric": inputs.metric.name,
                "reason": (
                    f"{inputs.metric.name} is undefined on the evaluation "
                    f"rows ({len(set(target))} distinct labels), so no "
                    "drop in it can be measured"
                ),
            }
        measured = []
        for index in rng.permutation(len(columns)):
            if inputs.expired():
                break
            drops = []
            for repeat in range(IMPORTANCE_REPEATS):
                shuffler = numpy.random.default_rng(
                    [inputs.seed, index, repeat]
                )
                shuffled = features.copy()
                shuffled[columns[index]] = shuffler.permutation(
                    features[columns[index]].to_numpy()
                )
                drops.append(
                    baseline - scorer(inputs.estimator, shuffled, target)
                )
            measured.append((columns[index], drops))
        if len(measured) < len(columns):
            logger.info(
                "permutation importance measured %d of %d features",
                len(measured),
                len(columns),
            )
        ranked = sorted(measured, key=lambda item: -float(numpy.mean(item[1])))
        return {
            "metric": inputs.metric.name,
            "truncated": len(measured) < len(columns),
            "features_measured": len(measured),
            "features_total": len(columns),
            "features": [
                {
                    "feature": name,
                    "importance": float(numpy.mean(drops)),
                    "std": float(numpy.std(drops)),
                }
                for name, drops in ranked
            ],
        }
