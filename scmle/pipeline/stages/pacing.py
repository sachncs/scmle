"""The seconds each post-training step takes, against its stage's end.

The diagnostics and the refit on every row run under hard deadlines
(`summary.Summary.sweep`, `assessment.Order.dispatch`), the streamed pass stops
within one batch of the stage's end (`remedy.Remedy.relearn`), and the fits of
packaging check the clock before they start (`cost.Schedule.halt`). A step that
can be skipped is refused before it starts when its priced cost does not fit
what is left of its stage (`Watch.admit`). The other steps of the final
evaluation and packaging (the development refit, scoring the test rows, the
decision, the evaluation record, building, saving and certifying the bundle)
run to completion in the main process, because the bundle and its record need
them; one that starts priced past its stage's end is noted before it starts
(`Watch.admit`). Their length is priced in the reserve; a `Watch` times them,
and when a stage ends past the time it had to end by (the final evaluation
before the packaging reserve, packaging before the run's end), it records a
note naming the steps and their seconds (`Journal.forgo`), so an overrun is
never silent.
"""

from collections.abc import Callable
from collections.abc import Generator
import contextlib
import dataclasses
import logging
import time
from typing import Any

from scmle.pipeline import engine
from scmle.runtime import limits

logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True, kw_only=True)
class Watch:
    """Times a stage's steps and notes when the stage ends past its end.

    A stage counts as late when it ends more than `limits.SLACK_SECONDS`
    after `due`: the enforcement slack, the only excess the product allows
    itself past a deadline (a poll interval plus the kill time).

    Attributes:
        stage: The stage's recorded name.
        due: Monotonic time the stage must end by (None = no limit).
        forgo: Records the note (`Journal.forgo`).
        clock: Monotonic seconds, or None to read `time.monotonic` at
            each call.
        laps: Seconds taken by each step, in the order the steps ran.
        started: Monotonic time the watch was made.
    """

    stage: str
    due: float | None
    forgo: Callable[[str, str], None]
    clock: Callable[[], float] | None = None
    laps: dict[str, float] = dataclasses.field(default_factory=dict)
    started: float = dataclasses.field(default=0.0)

    def __post_init__(self) -> None:
        """Starts the stage's clock."""
        self.started = self.read()

    def read(self) -> float:
        """Reads the clock.

        Returns:
            Monotonic seconds: from `clock`, else from `time.monotonic`,
            looked up at each call.
        """
        return time.monotonic() if self.clock is None else self.clock()

    @contextlib.contextmanager
    def lap(self, step: str) -> Generator[None, None, None]:
        """Times one step, adding its seconds to `laps`.

        Args:
            step: The step's name.

        Yields:
            Nothing; the step runs in the block.
        """
        began = self.read()
        try:
            yield
        finally:
            self.laps[step] = self.laps.get(step, 0.0) + self.read() - began

    def run(self, step: str, call: Callable[..., Any], *args: Any) -> Any:
        """Runs `call(*args)` as one timed step.

        Args:
            step: The step's name.
            call: The step.
            *args: Its arguments.

        Returns:
            What the step returned.
        """
        with self.lap(step):
            return call(*args)

    def admit(self, step: str, seconds: float, instead: str) -> str | None:
        """Why a step priced at `seconds` would end past `due`, or None.

        The reason is recorded with `forgo`, followed by what is done
        instead: the step skipped or degraded, or, for a step the stage
        cannot do without, run anyway, so a step started late is never
        silent. A step priced at 0 s is noted only when `due` has passed.

        Args:
            step: The step's name.
            seconds: Its priced length (`cost`).
            instead: What is done because it does not fit.

        Returns:
            The reason, or None when the step ends by `due` (or there is no
            `due`).
        """
        if self.due is None:
            return None
        left = self.due - self.read()
        if seconds <= left and left > 0:
            return None
        reason = (
            f"{step} needs about {seconds:.1f} s but {max(left, 0.0):.1f} s "
            f"remain before {self.stage} must end; {instead}"
        )
        logger.info("a step is priced past its stage's end")
        self.forgo(step, reason)
        return reason

    def close(self) -> str | None:
        """Records a note when the stage ended past its end.

        Returns:
            The note's reason, or None when the stage ended in time (or has
            no end).
        """
        if self.due is None:
            return None
        now = self.read()
        late = now - self.due
        if late <= limits.SLACK_SECONDS:
            return None
        steps = ", ".join(
            f"{step} {seconds:.2f} s"
            for step, seconds in sorted(
                self.laps.items(), key=lambda pair: -pair[1]
            )
        )
        reason = (
            f"ended {late:.2f} s past the time it had to end by, after "
            f"{now - self.started:.2f} s; nothing was skipped, the steps "
            f"took: {steps or 'none timed'}"
        )
        logger.info("a stage ended past the time it had to end by")
        self.forgo(f"{self.stage} time", reason)
        return reason

    @classmethod
    def begin(
        cls, board: engine.Board, stage: str, due: float | None
    ) -> "Watch":
        """Starts timing a stage whose notes go to the run's journal.

        Args:
            board: The run's board; its journal is looked up only when a
                note is recorded.
            stage: The stage's recorded name.
            due: Monotonic time the stage must end by (None = no limit).

        Returns:
            The watch.
        """
        return cls(
            stage=stage,
            due=due,
            forgo=lambda work, reason: board.journal.forgo(work, reason),  # noqa: PLW0108
        )
