"""The transcript: what the demo did and whether each step held."""

import dataclasses
import logging
import time
from typing import IO
from typing import Any

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One recorded step of the demo.

    Attributes:
        name: Description of the step.
        ok: Whether the step held.
        seconds: Wall-clock seconds the step took.
        detail: Measured values and findings of the step.
    """

    name: str
    ok: bool
    seconds: float
    detail: dict[str, Any]


class Transcript:
    """The ordered record of what the demo did and whether it held.

    Attributes:
        steps: The recorded steps, in order.
        stream: Where each step is written as it is recorded, or None to
            keep the steps without writing them; the command line passes
            its standard output.
    """

    def __init__(self, stream: IO[str] | None = None) -> None:
        """Starts empty.

        Args:
            stream: Where each step is written as it is recorded, or None.
        """
        self.steps: list[Step] = []
        self.stream = stream

    def record(
        self, name: str, started: float, ok: bool, **detail: Any
    ) -> None:
        """Appends a step and writes it to `stream`.

        Args:
            name: Description of the step.
            started: Value of `time.monotonic()` when the step began.
            ok: Whether the step held.
            **detail: Measured values and findings, kept on the step and
                written.
        """
        step = Step(
            name=name,
            ok=ok,
            seconds=round(time.monotonic() - started, 3),
            detail=detail,
        )
        self.steps.append(step)
        logger.info("demo step %s held: %s", name, ok)
        if self.stream is None:
            return
        self.stream.write(
            f"[{'ok' if ok else 'FAIL'}] {name} ({step.seconds}s)\n"
        )
        for key, value in detail.items():
            self.stream.write(f"      {key}: {value}\n")
        self.stream.flush()

    @property
    def passed(self) -> bool:
        """Whether at least one step was recorded and every step held."""
        return bool(self.steps) and all(step.ok for step in self.steps)

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-compatible record.

        Returns:
            A dict with `passed` and `steps` (each step as a dict).
        """
        return {
            "passed": self.passed,
            "steps": [dataclasses.asdict(step) for step in self.steps],
        }
