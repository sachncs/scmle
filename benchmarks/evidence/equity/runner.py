"""Runs the C16 rows and writes the document, failures first.

docs/preregistration/c16.md, What is reported if it fails: the rows that
failed come first, then every arm's error, unassessable, truncated and
skipped counts, then the passing rows. The document records the stream,
the seeds per arm, whether the run is the registered one and the digest of
the code that ran.
"""

import dataclasses
import json
import logging
import pathlib

from benchmarks import acceptance
from benchmarks import sources
from benchmarks.evidence.equity import design
from benchmarks.evidence.equity import plants
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The stored document of the registered run (`--write`).
DOCUMENT = pathlib.Path(__file__).resolve().parents[1] / "equity.json"
# The stream module name: `equity.development` and `equity.validation`.
MODULE = "equity"
# The outcomes reported before the passing rows.
UNDECIDED = (
    arms.ERROR,
    str(verdict.Status.UNASSESSABLE),
    str(verdict.Status.TRUNCATED),
    str(verdict.Status.SKIPPED),
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """One run of the registered rows on one stream.

    Attributes:
        stream: The seed stream.
        seeds: Problems per arm.
        labels: Rows to run (their c16.md names); empty runs every row.
    """

    stream: streams.Stream
    seeds: int
    labels: tuple[str, ...] = ()

    def chosen(self, plan: design.Plan) -> list[design.Row]:
        """The rows this run covers.

        Args:
            plan: The registered plan.

        Returns:
            Every row, or those named in `labels`, in c16.md's order.

        Raises:
            ValueError: When a label names no registered row.
        """
        rows = plan.rows()
        if not self.labels:
            return rows
        known = {row.label for row in rows}
        unknown = sorted(set(self.labels) - known)
        if unknown:
            raise ValueError(f"no C16 row named {', '.join(unknown)}")
        return [row for row in rows if row.label in self.labels]

    def execute(
        self, variables: dict[str, acceptance.Variable] | None = None
    ) -> dict[str, object]:
        """Runs the rows and builds the document.

        Args:
            variables: As `acceptance.load` returns them; read when None.

        Returns:
            The document, failures first.
        """
        found = acceptance.load() if variables is None else variables
        settings = design.Settings.load(found)
        rows = self.chosen(design.Plan(settings=settings))
        logger.info(
            "C16 run on %s: %d rows, %d seeds per arm",
            self.stream.label,
            len(rows),
            self.seeds,
        )
        findings = [row.run(self.stream, self.seeds, found) for row in rows]
        failed = [item for item in findings if not item.passed]
        held = [item for item in findings if item.passed]
        registered = (
            self.stream.split is streams.Split.VALIDATION
            and self.seeds == settings.seeds
            and not self.labels
        )
        return {
            "claim": "C16",
            "registration": "docs/preregistration/c16.md",
            "stream": self.stream.label,
            "seeds": self.seeds,
            "registered": registered,
            "decides": registered,
            "passed": registered and not failed,
            "graded": "by its builder (c16.md, Grader)",
            "digest": self.digest(),
            "failed": [item.label for item in failed],
            "undecided": self.undecided(findings),
            "rows": [item.encode() for item in failed + held],
        }

    def undecided(self, findings: list[design.Finding]) -> list[object]:
        """Every arm's outcomes that are neither pass nor fail.

        Args:
            findings: The findings of the run.

        Returns:
            One entry per arm or row with a nonzero count of `UNDECIDED`
            outcomes.
        """
        found: list[object] = []
        for item in findings:
            for side, counts in item.counts.items():
                kept = {key: counts.get(key, 0) for key in UNDECIDED}
                kept = {key: value for key, value in kept.items() if value}
                if kept:
                    found.append({"row": item.label, "arm": side, **kept})
        return found

    def digest(self) -> str:
        """The hash of the code that ran.

        Returns:
            `benchmarks.sources.digest` of this package, the generator and
            the product code they load.
        """
        return sources.digest(design, plants, arms, families, Run)

    def write(self, document: dict[str, object]) -> pathlib.Path:
        """Writes the document to `DOCUMENT`.

        Args:
            document: As `execute` returns it.

        Returns:
            The path written.
        """
        DOCUMENT.write_text(
            json.dumps(document, indent=1, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        logger.info("wrote %s", DOCUMENT.name)
        return DOCUMENT
