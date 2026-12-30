"""Meta-learning: dataset fingerprints and a nearest-neighbour model prior.

Historical runs influence only the *ordering* of the search; every candidate is
still evaluated on the new data, and runs on the same dataset are excluded so
past results never leak into their own evaluation.
"""

import logging
import math

import numpy

from scmle.contracts import data
from scmle.contracts import experiments
from scmle.contracts import tasks

FIELDS = (
    "log_rows",
    "log_features",
    "categorical_share",
    "missing_rate",
    "log_imbalance",
    "mean_abs_skew",
)
NEIGHBORS = 5
"""Most similar past datasets whose winning models vote, each weighted by
its closeness (`Recommender.recommend`)."""

logger = logging.getLogger(__name__)


class Recommender:
    """Recommends models by similarity to historical datasets.

    Attributes:
        history: Past runs.
        neighbors: How many similar datasets vote.
    """

    def __init__(
        self,
        history: list[experiments.Precedent],
        neighbors: int = NEIGHBORS,
    ) -> None:
        """Initializes the learner.

        Args:
            history: Past runs.
            neighbors: How many similar datasets vote.
        """
        self.history = history
        self.neighbors = neighbors

    @staticmethod
    def fingerprint(profile: data.Portrait) -> dict[str, float]:
        """Summarizes a dataset as a small numeric vector.

        Args:
            profile: Dataset profile.

        Returns:
            A mapping with one float per entry of `FIELDS`.
        """
        plan = profile.plan
        stats = profile.statistics
        features = tuple(c for c in plan.features if c in stats)
        skews = [
            abs(stats[c].get("skew", 0.0)) for c in plan.numeric if c in stats
        ]
        imbalance = profile.summary.get("imbalance_ratio", 1.0)
        missing = (
            float(numpy.mean([stats[c]["missing_rate"] for c in features]))
            if features
            else 0.0
        )
        return {
            "log_rows": math.log10(max(profile.manifest.rows, 1)),
            "log_features": math.log10(max(len(features), 1)),
            "categorical_share": len(plan.categorical) / max(len(features), 1),
            "missing_rate": missing,
            "log_imbalance": math.log10(max(imbalance, 1.0)),
            "mean_abs_skew": float(numpy.mean(skews)) if skews else 0.0,
        }

    def eligible(
        self, task: tasks.Task, dataset_id: str, data_hash: str
    ) -> list[experiments.Precedent]:
        """Selects past runs on a different dataset with the same task.

        Args:
            task: Resolved task type.
            dataset_id: Identity of the new dataset, which is excluded.
            data_hash: Content hash of the new dataset, which is excluded.

        Returns:
            The past runs with the same task, a different dataset identity and
            content hash, and a score that is not NaN.
        """
        return [
            run
            for run in self.history
            if run.task == task.value
            and run.dataset != dataset_id
            and run.digest != data_hash
            and not math.isnan(run.score)
        ]

    def recommend(
        self,
        current: dict[str, float],
        task: tasks.Task,
        dataset_id: str,
        data_hash: str,
    ) -> list[tuple[str, float]]:
        """Scores models that won on the most similar past datasets.

        Args:
            current: Fingerprint of the new dataset.
            task: Resolved task type.
            dataset_id: Identity of the new dataset (excluded from history).
            data_hash: Content hash of the new dataset (excluded as well).

        Returns:
            `(model, weight)` pairs, best first; empty without history.
        """
        pool = self.eligible(task, dataset_id, data_hash)
        if not pool:
            logger.debug("no comparable history for %s", task.value)
            return []
        matrix = numpy.array([[r.fingerprint[f] for f in FIELDS] for r in pool])
        target = numpy.array([current[f] for f in FIELDS])
        scale = numpy.vstack([matrix, target]).std(axis=0)
        scale[scale == 0] = 1.0
        distances = numpy.linalg.norm((matrix - target) / scale, axis=1)
        order = numpy.argsort(distances)[: self.neighbors]
        weights: dict[str, float] = {}
        for index in order:
            model = pool[index].model
            weights[model] = weights.get(model, 0.0) + 1.0 / (
                1.0 + float(distances[index])
            )
        return sorted(weights.items(), key=lambda pair: -pair[1])
