"""The short list of questions only a person can answer.

A question is raised only if the data and the request cannot fill it, a
tipping-point test shows it changes the verdict, and it has a closed form (a
number in a range, a date, a yes or no). The test varies the unknown over its
plausible range and recomputes the verdict. If the verdict never changes,
nothing is asked and the range is reported as robust; if it flips, the
question carries the tipping value.
"""

from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import TypedDict

import numpy
from numpy.typing import ArrayLike

from scmle.assurance.framing import costs

logger = logging.getLogger(__name__)

GRID_POINTS = 41
BISECTION_WIDTH = 1e-12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Question:
    """A question raised for a named person.

    Attributes:
        slot: The unknown.
        form: The closed form of the answer.
        low: Lowest plausible value.
        high: Highest plausible value.
        tipping: Value at which the verdict changes.
        verdicts: The verdict at each end of the range.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    slot: str
    form: str
    low: float
    high: float
    tipping: float
    verdicts: tuple[str, str]

    def encode(self) -> dict[str, Any]:
        """Returns the question as a JSON-ready record.

        Returns:
            A mapping of every field to its value, with `verdicts` as a
            list.
        """
        record = dataclasses.asdict(self)
        record["verdicts"] = list(self.verdicts)
        return record


class Robust(TypedDict):
    """An unknown whose plausible range never changes the decision.

    Attributes:
        slot: The slot's name.
        low: Lowest plausible value.
        high: Highest plausible value.
        verdict: The rule preferred over the whole range.
    """

    slot: str
    low: float
    high: float
    verdict: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unknown:
    """A quantity the request does not fix.

    Attributes:
        name: Slot name, for example `cost_threshold`.
        low: Lowest plausible value.
        high: Highest plausible value.
        form: The closed form of the answer asked for.
        verdict: Maps a value to a verdict label.
    """

    name: str
    low: float
    high: float
    form: str
    verdict: Callable[[float], str]

    def tipover(self) -> Question | None:
        """Finds where the verdict changes as the unknown varies.

        The range is scanned on a grid of `GRID_POINTS` values and the first
        change is located by bisection.

        Returns:
            The question, carrying the tipping value, or None if the verdict
            never changes over the range.
        """
        grid = numpy.linspace(self.low, self.high, GRID_POINTS)
        labels = [self.verdict(float(v)) for v in grid]
        if len(set(labels)) == 1:
            return None
        first = next(
            i for i in range(1, len(labels)) if labels[i] != labels[i - 1]
        )
        low, high = float(grid[first - 1]), float(grid[first])
        while high - low > BISECTION_WIDTH:
            middle = (low + high) / 2.0
            if self.verdict(middle) == labels[first - 1]:
                low = middle
            else:
                high = middle
        return Question(
            slot=self.name,
            form=self.form,
            low=self.low,
            high=self.high,
            tipping=(low + high) / 2.0,
            verdicts=(labels[0], labels[-1]),
        )

    @staticmethod
    def ask(
        unknowns: Sequence["Unknown"], derivable: Collection[str] = ()
    ) -> tuple[list[Question], list[Robust]]:
        """Decides which unknowns need a question and which are robust.

        Args:
            unknowns: What the request leaves open.
            derivable: Slots the data or the request already fill.

        Returns:
            (questions, robust), where `robust` lists each unknown whose
            range leaves the verdict unchanged, with that verdict.
        """
        questions: list[Question] = []
        robust: list[Robust] = []
        for unknown in unknowns:
            if unknown.name in derivable:
                continue
            found = unknown.tipover()
            if found is None:
                robust.append(
                    {
                        "slot": unknown.name,
                        "low": unknown.low,
                        "high": unknown.high,
                        "verdict": unknown.verdict(unknown.low),
                    }
                )
            else:
                questions.append(found)
        logger.info(
            "%d question(s) for a person, %d robust unknown(s)",
            len(questions),
            len(robust),
        )
        return questions, robust


class Contest:
    """The model rule against the baseline, judged at a threshold.

    Attributes:
        outcomes: Outcomes, 0 or 1.
        actions: Actions of the model rule, 0 or 1.
        decisions: Decisions of the baseline, 0 or 1.
    """

    def __init__(self, y: ArrayLike, a: ArrayLike, b: ArrayLike) -> None:
        """Stores the rows the two rules are compared on.

        Args:
            y: Outcomes, 0 or 1.
            a: Actions of the model rule, 0 or 1.
            b: Decisions of the baseline, 0 or 1.
        """
        self.outcomes = y
        self.actions = a
        self.decisions = b

    def verdict(self, t: float) -> str:
        """Labels which rule has the higher net benefit at threshold `t`.

        Args:
            t: Threshold, strictly between 0 and 1.

        Returns:
            `model_better` when the mean gain of the model over the baseline
            is positive there, otherwise `baseline_better`.
        """
        gain = float(
            numpy.mean(
                costs.Outcomes(self.outcomes).advantage(
                    self.actions, self.decisions, t
                )
            )
        )
        return "model_better" if gain > 0 else "baseline_better"
