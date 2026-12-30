"""`Tracer`, one derivation over one trail folder, and its `Derived` result."""

from collections.abc import Mapping
import dataclasses
import logging
from pathlib import Path
from typing import Any

from scmle.trail import records
from scmle.trail.trace import evidence
from scmle.trail.trace import finding
from scmle.trail.trace import planning
from scmle.trail.trace import release

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Derived:
    """What a derivation over one trail folder found.

    Attributes:
        steps: The ten steps in the order of `KINDS` (without chain fields).
        findings: Every problem, in the order found.
        reports: The exploratory report, the experiment comparison and the
            outcome tracking, by file name under ``reports/``; a report that
            could not be rebuilt is None.
    """

    steps: tuple[dict[str, Any], ...]
    findings: tuple[finding.Finding, ...]
    reports: Mapping[str, Any]

    @classmethod
    def read(
        cls, directory: str | Path, keys: Mapping[str, str | bytes | None]
    ) -> "Derived":
        """Derives every step and finding from a folder's retained records.

        Args:
            directory: The trail folder.
            keys: Verification keys by role: ``analyst``, ``stakeholder``,
                ``reviewer``. A missing key makes the signature it covers
                unverifiable, which is reported as unsigned.

        Returns:
            The ten steps in order, every finding, and the derived reports
            (None for a report that could not be rebuilt). Problems are
            recorded as findings rather than raised.
        """
        folder = Path(directory)
        tracer = Tracer(folder, keys)
        path = folder / records.INPUTS
        if path.is_file():
            try:
                tracer.inputs = records.File(path).read()
            except ValueError:
                # handled: recorded as trace problem
                tracer.problem(
                    finding.TAMPERED, "stakeholder", "inputs.json is not JSON"
                )
        else:
            tracer.problem(
                finding.MISSING_LINK, "stakeholder", "inputs.json is absent"
            )
        tracer.question()
        tracer.framing()
        tracer.exploration()
        tracer.experiments()
        tracer.selection()
        tracer.observe()
        tracer.stakeholder()
        tracer.quality()
        tracer.approval()
        tracer.deployment()
        logger.debug(
            "derived %d trail steps with %d findings",
            len(finding.KINDS),
            len(tracer.findings),
        )
        return cls(
            steps=tuple(tracer.steps[k] for k in finding.KINDS),
            findings=tuple(tracer.findings),
            reports={
                "exploratory_report.json": tracer.derived.get(
                    records.EXPLORATORY
                ),
                "experiment_comparison.json": tracer.derived.get(
                    records.EXPERIMENTS
                ),
                "outcome_tracking.json": tracer.derived.get(
                    records.OUTCOME_TRACKING
                ),
            },
        )


class Tracer(planning.Planning, evidence.Evidence, release.Release):
    """One derivation over one trail folder, with every step of `KINDS`.

    The state and record access are `reader.Reader`'s; the steps are the
    planning, evidence and release steps. `Derived.read` runs them.
    """
