"""Success criteria: did the model reach what the problem statement asked?

A project can state the scores it must reach on the locked rows (for example
ROC-AUC of at least 0.8, or RMSE of at most 12). After the one test release,
each criterion is compared with the achieved score in the metric's own
direction, and the outcome is reported beside the scores themselves.
"""

import dataclasses
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.evaluation import metrics

HIGHER = "higher"
LOWER = "lower"


@dataclasses.dataclass(frozen=True)
class Criterion:
    """One success criterion against the achieved score.

    Attributes:
        metric: Metric name.
        required: The threshold from the problem statement.
        achieved: The locked-test score (NaN when it could not be computed).
        direction: The metric's direction.
        met: Whether the score satisfies the threshold.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    metric: str
    required: float
    achieved: float
    direction: bool
    met: bool

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of every field of the result, with the metric's
            direction as `higher` or `lower`.
        """
        record = dataclasses.asdict(self)
        record["direction"] = HIGHER if self.direction else LOWER
        return record


def check(
    criteria: dict[str, float],
    test_metrics: dict[str, float],
    catalog: metrics.Repertoire = metrics.CATALOG,
) -> list[Criterion]:
    """Compares each criterion with the achieved score.

    Args:
        criteria: Required score per metric name.
        test_metrics: Achieved score per metric name.
        catalog: Metric catalog giving each metric's direction.

    Returns:
        One result per criterion, in the order of `criteria`. A criterion is
        met when the score is at least (higher-is-better metrics) or at most
        (otherwise) the required value.

    Raises:
        ConfigError: If a criterion names a metric that was not reported
            for this task.
    """
    results = []
    for name, required in criteria.items():
        if name not in test_metrics:
            raise errors.ConfigError(
                f"success criterion '{name}' is not a metric of this task; "
                f"reported: {sorted(test_metrics)}"
            )
        achieved = float(test_metrics[name])
        higher = catalog.metrics[name].maximize
        met = achieved >= required if higher else achieved <= required
        results.append(
            Criterion(name, float(required), achieved, higher, bool(met))
        )
    return results
