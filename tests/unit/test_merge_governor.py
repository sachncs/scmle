"""A preparation overrun shrinks the reserve before the first trial."""

import time

from scmle.contracts import tasks
from scmle.pipeline import pricing
from scmle.runtime import budget
from scmle.runtime import limits

# A wide validation table (gina: rows, feature columns, classes) at 30 s.
SHAPE = (3468, 970, 2)
BUDGET = 30


class TestMergeGovernor:
    """The merge governor tests."""

    @staticmethod
    def governor(overrun: float) -> limits.Governor:
        """A governor whose preparation took `overrun` seconds past its estimate."""
        estimated = pricing.Price.estimate(*SHAPE, BUDGET)
        started = time.monotonic() - (estimated + overrun)
        made = limits.Governor(tasks.Resources(budget=BUDGET), started)
        made.reserve.provision(*SHAPE, pricing.Price.estimate)
        return made

    def test_the_first_trial_starts_after_a_preparation_overrun(self):
        made = self.governor(4.0)
        planned = made.reserve.total
        assert made.skip(first=True) is None
        assert made.reserve.total < planned
        rows, columns, classes = SHAPE
        shape = budget.Shape(rows=rows, columns=columns, classes=classes)
        least = sum(shape.floor(BUDGET).values())
        assert made.reserve.total >= least

    def test_a_later_trial_does_not_settle_the_reserve_again(self):
        made = self.governor(4.0)
        planned = made.reserve.total
        assert made.skip(first=False) is not None
        assert made.reserve.total == planned

    def test_an_overrun_past_the_floor_still_closes_the_window(self):
        made = self.governor(8.0)
        assert "trial window closed" in made.skip(first=True)
