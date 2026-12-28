"""Which task types have passed a measured gate?

`task_gate_status.json` lists every `Task` as `passed`, `failed` or
`no_referent`. A type that has not passed may still run, but its outputs are
capped at the `unverified` tier. The file is written by hand from the
certificates in `scmle/certificates/uncertainty_certificates.json`; a
test keeps it complete.
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

from scmle.contracts import tasks

logger = logging.getLogger(__name__)

STATUS_PATH = Path(__file__).with_name("task_gate_status.json")
PASSED = "passed"
STATUSES = (PASSED, "failed", "no_referent")
UNVERIFIED = "unverified"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gate:
    """The gate status of every task type, as the status file lists it.

    Attributes:
        records: The per-task records of `task_gate_status.json`, keyed by
            task type name.
    """

    records: dict[str, Any]

    @classmethod
    def load(cls, path: Path | None = None) -> "Gate":
        """Reads the status file.

        Args:
            path: The status file; `None` reads the shipped one, resolved
                here so the checkout path stays out of the signature.

        Returns:
            The gate holding the file's per-task records.
        """
        source = STATUS_PATH if path is None else path
        records: dict[str, Any] = json.loads(
            source.read_text(encoding="utf-8")
        )["tasks"]
        return cls(records=records)

    def status(self, task: tasks.Task) -> str:
        """Returns the gate status of a task type (`no_referent` when unlisted).

        Args:
            task: The task type.

        Returns:
            `passed`, `failed` or `no_referent`.
        """
        row = self.records.get(task.value)
        return row["status"] if row else "no_referent"

    def cap(self, task: tasks.Task, tier: str) -> str:
        """Caps a tier at `unverified` unless the task type passed its gate.

        Args:
            task: The task type.
            tier: The tier earned so far.

        Returns:
            `tier` if the task type passed its gate, otherwise `unverified`.
        """
        if self.status(task) == PASSED:
            return tier
        logger.info("task type %s has not passed its gate", task.value)
        return UNVERIFIED
