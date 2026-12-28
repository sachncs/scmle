"""Verdict labels and the `Finding` and `Verification` records."""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import records

logger = logging.getLogger(__name__)

PASS = "pass"  # noqa: S105 -- a verdict label, not a credential # nosec B105
FAIL = "fail"
SKIPPED = "skipped"
TOLERANCE = 1e-12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One verification step.

    Attributes:
        name: What was checked.
        status: `pass`, `fail` or `skipped` (the input does not exist or
            does not apply; a skip never counts as a pass).
        detail: One sentence.
    """

    name: str
    status: str
    detail: str

    def encode(self) -> dict[str, str]:
        """Builds a JSON-ready record.

        Returns:
            A dict with `name`, `status` and `detail`.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verification:
    """The result of `Audit.verify`.

    Attributes:
        directory: The directory verified.
        findings: Every step, in order.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"run_dir": "directory"}
    )

    directory: str
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        """True when no step failed."""
        return all(f.status != FAIL for f in self.findings)

    @property
    def verified(self) -> int:
        """The number of steps that passed."""
        return sum(1 for f in self.findings if f.status == PASS)

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record.

        Returns:
            A dict with the directory (`directory`), `ok`, the pass count and
            the findings.
        """
        return self.spelling.write(
            {
                "run_dir": self.directory,
                "ok": self.ok,
                "passed": self.verified,
                "findings": [f.encode() for f in self.findings],
            }
        )
