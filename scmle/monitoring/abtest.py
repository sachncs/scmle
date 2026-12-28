"""A/B test analysis: two models served to different requests.

Unlike champion-challenger (both score the same rows), each request here is
answered by exactly one model, so the two score different rows and the
difference needs an interval from independent resampling of the two arms.
The verdict is `adopt` only when the whole interval favours the treatment,
`keep` when it clearly favours the control, and `inconclusive` otherwise or
when an arm has too few rows to say.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import metrics
from scmle.evaluation import replay

logger = logging.getLogger(__name__)

BOOTSTRAPS = 300
MIN_ROWS = 100
# Share of the planned resamples that must be scorable for an interval.
# Policy: below half, the percentiles come from a different, selected set of
# resamples (those that kept every class), so no interval is reported.
KEPT = 0.5


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """What one model served and what then happened.

    Attributes:
        predictions: Predicted labels or values for the arm's requests.
        outcomes: True outcomes aligned with the predictions.
        probabilities: Class probabilities, if the model has them.
        classes: Class labels in probability-column order.
    """

    predictions: numpy.ndarray
    outcomes: numpy.ndarray
    probabilities: numpy.ndarray | None = None
    classes: numpy.ndarray | None = None

    def tally(
        self,
        rows: numpy.ndarray,
        metric: Any,
        task: tasks.Task,
    ) -> float:
        """Scores a subset of this arm's requests.

        Args:
            rows: Positions of the requests to score.
            metric: The metric, from the catalog.
            task: Resolved task type.

        Returns:
            The metric on those requests, in natural units.
        """
        outcomes = pandas.Series(self.outcomes[rows])
        classification = task.classification
        stand_in = (
            replay.Predictions(
                self.predictions[rows],
                None
                if self.probabilities is None
                else self.probabilities[rows],
                self.classes,
            )
            if classification
            else replay.Replayed(self.predictions[rows])
        )
        positive = None
        if task is tasks.Task.BINARY and self.classes is not None:
            positive = self.classes[1]
        return float(
            metric.score(
                stand_in,
                pandas.DataFrame(index=outcomes.index),
                outcomes,
                positive,
            )
        )

    def gains(
        self,
        control: "Arm",
        metric: Any,
        task: tasks.Task,
        bootstraps: int,
        seed: int,
    ) -> list[float]:
        """Bootstraps this arm's score minus the control's, each resampled.

        Args:
            control: The arm this one is compared with.
            metric: The metric, from the catalog.
            task: Resolved task type.
            bootstraps: Resamples of each arm.
            seed: Random seed.

        Returns:
            The raw score difference on every resample that could be scored;
            a resample missing a class is left out.
        """
        gains = []
        for draw in range(bootstraps):
            rng = numpy.random.default_rng([seed, draw])
            first = rng.integers(
                0, len(control.outcomes), len(control.outcomes)
            )
            second = rng.integers(0, len(self.outcomes), len(self.outcomes))
            try:
                gains.append(
                    self.tally(second, metric, task)
                    - control.tally(first, metric, task)
                )
            except (
                ValueError
            ):  # handled: counted in `dropped`; too many make it inconclusive
                continue
        return gains


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """Outcome of an A/B comparison.

    Attributes:
        metric: Metric used.
        control_score: Score of the control arm.
        treatment_score: Score of the treatment arm.
        advantage: Treatment minus control in the metric's favour.
        interval: 95% bootstrap interval of the advantage.
        control_rows: Requests the control served.
        treatment_rows: Requests the treatment served.
        decision: `adopt`, `keep` or `inconclusive`.
        dropped: Resamples that could not be scored (a resample missing a
            class) and are not in the interval.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {},
        groups={
            "scores": {
                "control_score": "control",
                "treatment_score": "treatment",
            },
            "rows": {"control_rows": "control", "treatment_rows": "treatment"},
        },
    )

    metric: str
    control_score: float
    treatment_score: float
    advantage: float
    interval: tuple[float, float]
    control_rows: int
    treatment_rows: int
    decision: str
    dropped: int = 0

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record.

        Returns:
            A dict of all fields, the arm scores under `scores` and the arm
            sizes under `rows`.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def compare(
        cls,
        task: tasks.Task,
        metric_name: str,
        control: Arm,
        treatment: Arm,
        bootstraps: int = BOOTSTRAPS,
        seed: int = 0,
        min_rows: int = MIN_ROWS,
    ) -> "Comparison":
        """Compares two arms with independent bootstrap resampling.

        Resamples that miss a class are skipped.

        Args:
            task: Resolved task type.
            metric_name: Metric to compare on.
            control: The model currently serving.
            treatment: The model being tried.
            bootstraps: Resamples of each arm.
            seed: Random seed.
            min_rows: Fewest requests per arm for a verdict.

        Returns:
            The result with its 95% interval and decision: `adopt` if the
            whole interval is above zero, `keep` if it is below, otherwise (or
            if an arm has fewer than `min_rows` requests) `inconclusive`.
            Resamples that cannot be scored are counted in `dropped`; when
            fewer than `KEPT` of them remain the interval is NaN and the
            decision `inconclusive`.
        """
        metric = metrics.CATALOG.resolve(metric_name, task)
        sign = 1.0 if metric.maximize else -1.0
        every = {
            "control": numpy.arange(len(control.outcomes)),
            "treatment": numpy.arange(len(treatment.outcomes)),
        }
        control_score = control.tally(every["control"], metric, task)
        treatment_score = treatment.tally(every["treatment"], metric, task)
        gains = treatment.gains(control, metric, task, bootstraps, seed)
        gains = [sign * gain for gain in gains]
        dropped = bootstraps - len(gains)
        scant = len(gains) < bootstraps * KEPT
        low, high = (
            (math.nan, math.nan)
            if scant
            else numpy.percentile(gains, [2.5, 97.5])
        )
        thin = min(len(every["control"]), len(every["treatment"])) < min_rows
        if thin or scant or low <= 0 <= high:
            decision = "inconclusive"
        else:
            decision = "adopt" if low > 0 else "keep"
        logger.info(
            "A/B comparison on %s: %s (%d resamples dropped)",
            metric.name,
            decision,
            dropped,
        )
        return cls(
            metric=metric.name,
            control_score=control_score,
            treatment_score=treatment_score,
            advantage=sign * (treatment_score - control_score),
            interval=(float(low), float(high)),
            control_rows=len(every["control"]),
            treatment_rows=len(every["treatment"]),
            decision=decision,
            dropped=dropped,
        )
