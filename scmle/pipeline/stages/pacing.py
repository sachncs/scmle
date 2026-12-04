"""The seconds each post-training step takes, against its stage's end.

The diagnostics run under hard deadlines (`summary.sweep`), and the fits of
packaging check the clock before they start (`cost.halt`). The other steps
of the final evaluation and packaging (scoring the test rows, the decision,
the evaluation record, building, saving and certifying the bundle) run to
completion in the main process, because the bundle and its record need
them. Their length is priced in the reserve instead; a `Watch` times them,
and when a stage ends past the time it had to end by (the final evaluation
before the packaging reserve, packaging before the run's end), it records a
note naming the steps and their seconds (`Journal.forgo`), so an overrun is
never silent.
"""

from collections.abc import Callable
from collections.abc import Generator
import contextlib
import dataclasses
import time
from typing import Any

from scmle.pipeline import engine
from scmle.runtime import limits


def now() -> float:
    """The monotonic clock, read through `time` at each call."""
    return time.monotonic()


@dataclasses.dataclass
class Watch:
    """Times a stage's steps and notes when the stage ends past its end.

    A stage counts as late when it ends more than `limits.SLACK_SECONDS`
    after `due`: the enforcement slack, the only excess the product allows
    itself past a deadline (a poll interval plus the kill time).

    Attributes:
        stage: The stage's recorded name.
        due: Monotonic time the stage must end by (None = no limit).
        forgo: Records the note (`Journal.forgo`).
        clock: Monotonic seconds.
        laps: Seconds taken by each step, in the order the steps ran.
        started: Monotonic time the watch was made.
    """

    stage: str
    due: float | None
    forgo: Callable[[str, str], None]
    clock: Callable[[], float] = now
    laps: dict[str, float] = dataclasses.field(default_factory=dict)
    started: float = dataclasses.field(default=0.0)

    def __post_init__(self) -> None:
        """Starts the stage's clock."""
        self.started = self.clock()

    @contextlib.contextmanager
    def lap(self, step: str) -> Generator[None, None, None]:
        """Times one step, adding its seconds to `laps`.

        Args:
            step: The step's name.

        Yields:
            Nothing; the step runs in the block.
        """
        began = self.clock()
        try:
            yield
        finally:
            self.laps[step] = self.laps.get(step, 0.0) + self.clock() - began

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

    def close(self) -> str | None:
        """Records a note when the stage ended past its end.

        Returns:
            The note's reason, or None when the stage ended in time (or has
            no end).
        """
        if self.due is None:
            return None
        now = self.clock()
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
        self.forgo(f"{self.stage} time", reason)
        return reason


def begin(board: engine.Board, stage: str, due: float | None) -> Watch:
    """Starts timing a stage whose notes go to the run's journal.

    Args:
        board: The run's board; its journal is looked up only when a note
            is recorded.
        stage: The stage's recorded name.
        due: Monotonic time the stage must end by (None = no limit).

    Returns:
        The watch.
    """
    return Watch(
        stage,
        due,
        lambda work, reason: board.journal.forgo(work, reason),  # noqa: PLW0108
    )
