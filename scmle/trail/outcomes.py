"""Observed outcomes against the approved expectation.

The cost of one served case is the cell ``c[action][outcome]`` of the
chartered decision-cost model. The observed mean cost per case gets a normal
approximation interval; that interval, not the mean, is compared with the
range the stakeholder approved. The statement it returns says what the
interval does and does not show.
"""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

Z95 = 1.959964
FEWEST = 2  # a sample variance needs two values
WITHIN = "within"
ABOVE = "above"
BELOW = "below"
INSUFFICIENT = "insufficient"
ABSENT = "absent"
UNCERTAINTY = (
    "The interval is a normal-approximation 95% interval for the mean cost "
    "per case over the {n} cases whose outcome had arrived. It is not a "
    "forecast and not a guarantee for later cases. A cost that is above the "
    "approved range is a finding to act on; one inside it does not show "
    "the model caused any business result, because no counterfactual was "
    "observed."
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Interval:
    """A mean with its normal-approximation 95% interval.

    Attributes:
        mean: The mean.
        low: The lower bound.
        high: The upper bound.
    """

    mean: float
    low: float
    high: float

    @classmethod
    def estimate(cls, values: list[float]) -> "Interval":
        """Computes the mean and a normal-approximation 95% interval.

        Args:
            values: Costs of the cases; at least one.

        Returns:
            The interval; both bounds equal the mean when there is a single
            value.
        """
        n = len(values)
        mean = math.fsum(values) / n
        if n < FEWEST:
            return cls(mean=mean, low=mean, high=mean)
        spread = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
        half = Z95 * math.sqrt(spread / n)
        return cls(mean=mean, low=mean - half, high=mean + half)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Costs:
    """The chartered decision-cost model.

    Attributes:
        cells: The cost model with ``c_00``, ``c_01``, ``c_10``, ``c_11`` (the
            first index is the action, the second the outcome).
    """

    cells: Mapping[str, float]

    def optimise(self) -> float:
        """Computes the cut on the probability that minimises expected cost.

        Returns:
            The probability at which acting and not acting cost the same.
        """
        positive = self.cells["c_10"] - self.cells["c_00"]
        negative = self.cells["c_01"] - self.cells["c_11"]
        return positive / (positive + negative)

    def track(
        self,
        feed: Mapping[str, Any] | None,
        expectation: Mapping[str, Any],
        minimum: int,
    ) -> dict[str, Any]:
        """Compares the observed cost per case with the approved range.

        Args:
            feed: The retained ``observed_outcomes.json``, or None.
            expectation: The stakeholder's approved range (``low``, ``high``).
            minimum: Fewest cases before the comparison is made.

        Returns:
            A JSON-ready record; ``status`` is ``within``, ``above``,
            ``below``, ``insufficient`` or ``absent``. ``above`` means the
            interval lies wholly over the approved range, ``below`` wholly
            under it, ``within`` that it overlaps the range. ``absent`` (no
            feed or no batches) returns only ``status`` and ``cases`` (0); the
            other statuses also carry the threshold, mean cost, interval,
            level, approved range, per-batch means, source and uncertainty
            statement.
        """
        if not feed or not feed.get("batches"):
            return {"status": ABSENT, "cases": 0}
        threshold = float(feed["threshold"])
        batches = []
        every: list[float] = []
        for batch in feed["batches"]:
            found = []
            for probability, outcome in zip(
                batch["probability"], batch["label"], strict=True
            ):
                action = 1 if probability >= threshold else 0
                found.append(float(self.cells[f"c_{action}{int(outcome)}"]))
            every.extend(found)
            batches.append(
                {
                    "batch": batch["batch"],
                    "cases": len(found),
                    "mean_cost": math.fsum(found) / len(found),
                }
            )
        interval = Interval.estimate(every)
        status = WITHIN
        if len(every) < minimum:
            status = INSUFFICIENT
        elif interval.low > float(expectation["high"]):
            status = ABOVE
        elif interval.high < float(expectation["low"]):
            status = BELOW
        logger.debug("outcome tracking over %d cases: %s", len(every), status)
        return {
            "status": status,
            "cases": len(every),
            "threshold": threshold,
            "mean_cost": interval.mean,
            "interval": [interval.low, interval.high],
            "level": 0.95,
            "approved_range": [expectation["low"], expectation["high"]],
            "batches": batches,
            "source": feed.get("source", ""),
            "uncertainty": UNCERTAINTY.format(n=len(every)),
        }
