"""The evidence workspace every local fault scenario writes into."""

import dataclasses
import json
import logging
import pathlib
import subprocess  # nosec B404 - bounded child process is the fault target.
import sys
from typing import Any
from typing import ClassVar

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import reliability
import scmle.governance.reliability

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Workspace:
    """An isolated evidence workspace and the artifacts written into it.

    Each scenario class names the scenarios it rehearses in `handles`, with
    the method that rehearses each; defining the class registers them in
    `handlers`, which the executor dispatches through.

    Attributes:
        root: The workspace directory.
        handles: The scenarios this class rehearses, each with the name of
            the method that rehearses it.
        handlers: Every registered scenario with its method's name.
    """

    handles: ClassVar[dict[reliability.Contingency, str]] = {}
    handlers: ClassVar[dict[reliability.Contingency, str]] = {}

    root: pathlib.Path

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the scenarios a scenario class declares in `handles`.

        Args:
            **kwargs: Passed on to the parent hook.

        Raises:
            InputError: If a scenario is already registered to another
                method or its method is not defined on the class.
        """
        # Named, not bare: the slotted dataclass is a new class, so the bare
        # form's implicit class cell is not a base of `cls` before 3.14.
        super(Workspace, cls).__init_subclass__(**kwargs)
        for scenario, name in vars(cls).get("handles", {}).items():
            if Workspace.handlers.get(scenario, name) != name or not callable(
                getattr(cls, name, None)
            ):
                logger.debug("refused the handler %s of %s", name, scenario)
                raise errors.InputError(
                    f"scenario {scenario.value} needs one handler; "
                    f"{cls.__qualname__}.{name} is a second or undefined"
                )
            Workspace.handlers[scenario] = name

    def __post_init__(self) -> None:
        """Creates and validates the isolated evidence workspace."""
        workspace = pathlib.Path(self.root).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        object.__setattr__(self, "root", workspace)

    def artifact(
        self,
        scenario: reliability.Contingency,
        kind: str,
        observation: str,
        details: dict[str, Any],
    ) -> scmle.governance.reliability.Emission:
        """Builds an evidence artifact that records a safe outcome as observed.

        The outcome is always marked as observed; nothing here checks that
        `details` supports it.

        Args:
            scenario: The scenario the evidence belongs to.
            kind: The kind of evidence.
            observation: What was observed.
            details: Facts recorded with the observation; they must be JSON
                serializable.

        Returns:
            The artifact: compact, key-sorted ASCII JSON bytes holding the
            scenario value, evidence type, observation and details, with the
            safe-outcome-observed outcome and the observation text.
        """
        content = json.dumps(
            {
                "scenario": scenario.value,
                "evidence_type": kind,
                "observation": observation,
                "details": details,
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return scmle.governance.reliability.Emission(
            kind=kind,
            content=content,
            outcome=reliability.Outcome.SAFE_OUTCOME_OBSERVED,
            observation=observation,
        )

    def write(self, path: pathlib.Path, record: dict[str, Any]) -> None:
        """Writes JSON with the evidence harness's atomic, synced write.

        Args:
            path: The destination file.
            record: The content, written as compact sorted JSON.
        """
        durability.disk.write(
            path,
            json.dumps(
                record,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8"),
        )

    def halt(self) -> tuple[bool, int | None]:
        """Starts a sleeping child process, terminates it and reports how.

        The child is a Python interpreter that sleeps for 60 seconds. It is
        given 0.05 seconds to exit on its own, then terminated and waited for
        up to 2 seconds. A child that outlives that is killed and
        `subprocess.TimeoutExpired` propagates.

        Returns:
            A pair: whether the child had to be terminated, and its exit code
            (negative signal number on POSIX after a termination).
        """
        child = subprocess.Popen(  # nosec B603 - constant local rehearsal command.
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        terminated = False
        try:
            try:
                child.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                # handled: a timed-out child is terminated and reported so
                child.terminate()
                child.wait(timeout=2)
                terminated = True
                logger.debug("terminated the rehearsal child %d", child.pid)
            return terminated, child.returncode
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)
