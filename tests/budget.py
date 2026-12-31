"""Load-robust time budgets for tests that run the product end to end.

A test that trains a real project states the small budget it wants (15 to
60 s). On a loaded machine preparation alone can use that budget, and the
product then correctly refuses to start: either before the run
("the 15 s time budget cannot fit the minimum run ...") or after
preparation ("preparation took 21.3 s and left no time for a first trial
...").  Both refusals are `BlockedError`s that name the smallest budget
that fits, as text ("the smallest budget that fits is about N s") and as
`details["smallest_budget_seconds"]`.

`attempt` runs with the stated budget first. Only when the product refuses
in that way does it check that the refusal is correct and informative (the
figure is in the message and the details, agrees between them, and exceeds
the refused budget) and then retry once with `HEADROOM` times the figure.
Any other error, a refusal that does not name a figure, a figure that does
not exceed the refused budget, or a second refusal fails the test with the
product's own messages. So the helper never hides a wrong refusal; it only
lets an honest one on a busy machine lead to the run the test checks, and
the test reads back the budget the run actually had.

Under load a first trial can also start and then find its window closed,
so the run ends "all trials failed" with no figure. When every trial error
says the trial window closed (`closed`), that is the same honest outcome,
and the retry gets `HEADROOM` times the seconds the refused run took; any
other trial error still fails the test.

A refusal that reaches the test only as text, such as a failed job's
reason, is read with `attempt`'s `reason` and checked the same way
(`figure`).

A test whose own hang guard (a `pytest.mark.timeout`) is a wall-clock bound
on work the product does not hold to a budget scales it with `stretch`, by
the machine's load when the module is imported, so a busy machine is not
mistaken for a hang while a real hang is still caught.
"""

from collections.abc import Callable
import math
import os
import re
import time
from typing import Any

import pytest

from scmle.contracts import errors

# The phrase both refusals use to name the smallest budget that fits
# (`scmle.runtime.budget.Reserve.admit` and the training stage).
PHRASE = re.compile(r"the smallest budget that fits is about (\d+) s")
# Multiple of the refusal's figure the one retry is given. The figure is the
# preparation the refused run measured plus the cheapest trial and the
# reserve's floor, so it fits exactly when the retry meets the same load. The
# retry starts seconds later, while the one-minute load average that slowed
# the first run still holds; doubling lets that load double in the meantime
# (preparation time scales about linearly with the run queue on a saturated
# machine). It is not tuned to pass: a second refusal fails the test and
# shows both figures, so a headroom that is too small is reported, not
# hidden.
HEADROOM = 2.0
# How the product ends a run none of whose trials succeeded
# (`scmle.evaluation.selection`).
EXHAUSTED = "all trials failed"
# How a trial says it ran out of time: it found its window closed before it
# started (`scmle.runtime.limits`), or its fit outran the hard time ceiling
# the budget gives it and was killed.
STARVED = ("trial window closed", "hard time ceiling")
# The baseline every run trains; a run where only it succeeded selected no
# model that learned anything.
BASELINE = "dummy"
# The most a wall-clock bound is stretched for load (`stretch`): the worst
# load the suite has been seen under, a one-minute load average of 90 on 12
# cores (`tests/unit/test_memory_growth.py`), is a run queue 7.5 times the
# cores, and a CPU-bound step then takes up to 7.5 times as long. A bound
# stretched further would only delay catching a hang.
WORST_LOAD = 7.5


class Budget:
    """The budget helpers."""

    @staticmethod
    def figure(message: str, budget: float) -> int:
        """Reads and checks the smallest budget a refusal names.

        Args:
            message: The refusal's text.
            budget: The budget the refused run had.

        Returns:
            The smallest budget that fits, in whole seconds.

        Raises:
            pytest.fail.Exception: If the message names no figure, or a figure
                that does not exceed the refused budget (a refusal that says a
                budget it refused would fit is wrong).
        """
        found = PHRASE.search(message)
        if found is None:
            pytest.fail(f"the refusal names no smallest budget: {message}")
        smallest = int(found.group(1))
        if smallest <= budget:
            pytest.fail(
                f"the {budget} s budget was refused, yet the refusal says "
                f"{smallest} s fits: {message}"
            )
        return smallest

    @staticmethod
    def retry(smallest: int) -> int:
        """Returns the budget the one retry runs with.

        Args:
            smallest: The smallest budget the refusal named.

        Returns:
            `HEADROOM` times the figure, rounded up to whole seconds.
        """
        return math.ceil(HEADROOM * smallest)

    @staticmethod
    def check(refusal: errors.BlockedError, budget: float) -> int:
        """Checks that a raised refusal is correct and informative.

        Args:
            refusal: The product's refusal.
            budget: The budget the refused run had.

        Returns:
            The smallest budget that fits, in whole seconds.

        Raises:
            pytest.fail.Exception: If the text and the details disagree or the
                figure is missing or not above the refused budget.
        """
        smallest = Budget.figure(str(refusal), budget)
        stated = refusal.details.get("smallest_budget_seconds")
        if stated != smallest:
            pytest.fail(
                f"the refusal's details name {stated!r} s but its text "
                f"{smallest} s: {refusal}"
            )
        return smallest

    @staticmethod
    def closed(error: errors.ScmleError) -> bool:
        """Tells whether every trial of a run failed for want of time.

        Under load a first trial can start and then find its window closed, or
        outrun its hard time ceiling, so the run ends "all trials failed" with
        no figure instead of a refusal. Only a run whose every trial error says
        it ran out of time (`STARVED`) counts; any other trial error is a
        product failure the test must see.

        Args:
            error: The product's error.

        Returns:
            Whether it is an all-trials failure caused only by the trial window.
        """
        found = error.details.get("errors") or []
        return (
            str(error).startswith(EXHAUSTED)
            and bool(found)
            and all(
                any(phrase in str(entry) for phrase in STARVED)
                for entry in found
            )
        )

    @staticmethod
    def starved(run: Any) -> errors.ScmleError | None:
        """Reads a completed run in which only the baseline had time to fit.

        Under load every trial but the baseline can run out of time, and the
        run then completes with the baseline selected. That is the same honest
        outcome as `closed`, reported as a result rather than raised.

        Args:
            run: The product's run result, with its `trials`.

        Returns:
            The "all trials failed" error the learning trials amount to, for
            `closed` to check, or None if a learning trial succeeded.
        """
        others = [t for t in run.trials if t.model != BASELINE]
        if any(getattr(t.status, "value", t.status) == "ok" for t in others):
            return None
        return errors.ScmleError(
            EXHAUSTED, {"errors": [str(t.error) for t in others]}
        )

    @staticmethod
    def describe(problem: Any) -> str:
        """Words a refusal for a failure message, with its trial errors if any.

        Args:
            problem: The product's error or the text it reported.

        Returns:
            The text, followed by each distinct trial error it carries.
        """
        found = getattr(problem, "details", {}).get("errors") or []
        distinct = sorted({str(entry) for entry in found})
        return "; ".join([str(problem), *distinct])

    @staticmethod
    def room(problem: Any, budget: int, elapsed: float) -> int | None:
        """Returns the retry budget for an honest refusal, else None.

        Args:
            problem: The product's error, or the text it reported, or None.
            budget: The budget the refused run had.
            elapsed: Seconds the refused run took.

        Returns:
            `HEADROOM` times the figure a refusal names, or `HEADROOM` times the
            seconds a run took to close its trial window (`closed`); None when
            `problem` is no refusal.

        Raises:
            pytest.fail.Exception: If a refusal is not correct and informative.
        """
        if isinstance(problem, errors.BlockedError) and PHRASE.search(
            str(problem)
        ):
            return Budget.retry(Budget.check(problem, budget))
        if isinstance(problem, errors.ScmleError) and Budget.closed(problem):
            return math.ceil(HEADROOM * max(elapsed, budget))
        if isinstance(problem, str) and PHRASE.search(problem):
            return Budget.retry(Budget.figure(problem, budget))
        return None

    @staticmethod
    def attempt(
        call: Callable[[int], Any],
        budget: int,
        reason: Callable[[Any], Any] = lambda result: None,
    ) -> tuple[Any, int]:
        """Runs with the stated budget, retrying once after an honest refusal.

        Args:
            call: Runs the product with the budget in seconds it is given and
                returns its result.
            budget: The budget the test states.
            reason: Reads a refusal the product reported in its result rather
                than raised (a failed job's reason as text, or the error it
                stands for), or None if there is none.

        Returns:
            The result and the budget the run that produced it had.

        Raises:
            pytest.fail.Exception: If the refusal is not correct and
                informative, or the retry is refused too.
        """
        started = time.monotonic()
        try:
            result = call(budget)
        except errors.ScmleError as error:
            larger = Budget.room(error, budget, time.monotonic() - started)
            if larger is None:
                raise
            first = error
        else:
            first = reason(result)
            larger = Budget.room(first, budget, time.monotonic() - started)
            if larger is None:
                return result, budget
        try:
            result = call(larger)
        except errors.ScmleError as error:
            if Budget.room(error, larger, 0.0) is None:
                raise
            pytest.fail(
                f"refused at {budget} s ({Budget.describe(first)}) and again at "
                f"{larger} s ({Budget.describe(error)})"
            )
        again = reason(result)
        if Budget.room(again, larger, 0.0) is not None:
            pytest.fail(
                f"refused at {budget} s ({Budget.describe(first)}) and again at "
                f"{larger} s ({Budget.describe(again)})"
            )
        return result, larger

    @staticmethod
    def stretch(seconds: float) -> int:
        """Scales a wall-clock bound by how loaded the machine is now.

        On an idle machine the bound is unchanged. On a busy one it grows by the
        one-minute load average per core, never more than `WORST_LOAD` times.

        Args:
            seconds: The bound on an idle machine.

        Returns:
            The bound in whole seconds.
        """
        try:
            load = os.getloadavg()[0]
        except OSError:
            return math.ceil(seconds)
        ratio = min(max(1.0, load / (os.cpu_count() or 1)), WORST_LOAD)
        return math.ceil(seconds * ratio)
