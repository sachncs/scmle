"""A Part B arm's run directory, written and read as a run's (Amendment 1).

docs/preregistration/c20.md, Amendment 1. Once the holistic suite has run
an arm's probes, its assessment is written the way the summary stage
writes a run's (`diagnostics/<name>.json` per probe and
`diagnostics/assessment.json`, through `store.Workspace`), the product's
Card v3 (`governance.model_card.Card`, its evidence filled by
`findings.Findings.fill`) is written to `model_card.json`, and the run
report (`artifacts.report.Renderer`) to `report.html`. The rows then read
the verdicts, the matrix, the card and the report back from those files,
never from the objects that wrote them.

Part B packages no model, so the card's identity and provenance fields and
the report's run facts outside the holistic assessment (leaderboard,
metrics, profile, plan) are fixed placeholders named here; they state no
measured number and no row reads them.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import html
import json
import logging
import pathlib
import re
from typing import ClassVar

import pandas

import scmle
from scmle.artifacts import report
from scmle.artifacts import store
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict
from scmle.governance import findings
from scmle.governance import model_card

logger = logging.getLogger(__name__)

# The heading of the report's coverage matrix.
HEADING = "<h2>Coverage matrix</h2>"
# One row of the report's coverage table: status, id, axis, test.
ROW = re.compile(
    r"<tr><td>([^<]*)</td><td>([^<]*)</td><td>([^<]*)</td><td>([^<]*)</td>"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """The data profile the run report reads; Part B profiles no data.

    Attributes:
        quality: Data-quality findings (none).
        risks: Data risks (none).
        admonition: The leakage-screen warning (none).
    """

    quality: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    admonition: str | None = None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """The experiment plan the run report reads; Part B plans nothing.

    Attributes:
        text: The plan's summary.
    """

    text: str = "c20 Part B: the holistic suite on a planted problem"

    def summary(self) -> str:
        """The plan's summary.

        Returns:
            `text`.
        """
        return self.text


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Page:
    """The run record `report.Renderer` reads, holding the stored assessment.

    Every field but `assessment` is a placeholder: Part B trains and
    packages no model through the pipeline.

    Attributes:
        identifier: The arm's run name.
        assessment: `diagnostics/assessment.json` as read back.
        model: The model's name.
        evaluation: The final evaluation record (no metric).
        diagnostics: The report diagnostics (none).
        profile: The data profile.
        plan: The experiment plan.
    """

    identifier: str
    assessment: Mapping[str, object]
    model: str = "planted"
    evaluation: Mapping[str, object] = dataclasses.field(
        default_factory=lambda: {"metrics": {}}
    )
    diagnostics: Mapping[str, object] = dataclasses.field(default_factory=dict)
    profile: Profile = dataclasses.field(default_factory=Profile)
    plan: Plan = dataclasses.field(default_factory=Plan)

    def salience(self) -> pandas.DataFrame:
        """Permutation importance; Part B measures none.

        Returns:
            An empty frame.
        """
        return pandas.DataFrame()

    def summary(self) -> str:
        """The run's one-line result.

        Returns:
            The run name and that it is a C20 Part B arm.
        """
        return f"{self.identifier}: c20 Part B arm"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folder:
    """One arm's run directory.

    Attributes:
        directory: The run directory (a temporary one per arm).
        name: The arm's run name.
        card: The card's file, relative to the directory.
        page: The report's file, relative to the directory.
        stored: The stored assessment's file.
    """

    card: ClassVar[str] = "model_card.json"
    page: ClassVar[str] = "report.html"
    stored: ClassVar[str] = "diagnostics/assessment.json"

    directory: pathlib.Path
    name: str

    @property
    def workspace(self) -> store.Workspace:
        """The product's writer over the directory.

        Returns:
            The workspace.
        """
        return store.Workspace(self.name, self.directory)

    def write(self, assessed: assessment.Assessment) -> None:
        """Writes the diagnostics, the card and the report.

        Args:
            assessed: The arm's assessment.
        """
        space = self.workspace
        for name, layout in assessed.layouts().items():
            space.write(f"diagnostics/{name}.json", layout)
        space.write(self.stored, assessed.encode())
        space.write(self.card, self.publish(assessed).encode())
        layout = json.loads(space.path(self.stored).read_text("utf-8"))
        page = Page(identifier=self.name, assessment=layout)
        space.save(
            self.page, report.Renderer().render(page, pandas.DataFrame())
        )
        logger.debug("wrote run directory %s", self.name)

    def publish(self, assessed: assessment.Assessment) -> model_card.Card:
        """The product's Card v3 of the assessment.

        Args:
            assessed: The arm's assessment.

        Returns:
            The card: its evidence filled by `findings.Findings.fill`, its
            identity and provenance placeholders.
        """
        stated = findings.Findings.fill(assessed)
        text = json.dumps(assessed.encode(), sort_keys=True, default=str)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return model_card.Card(
            model="planted",
            version="0",
            fingerprint=digest,
            task=assessed.table.task.value,
            metric="none",
            dataset="c20",
            snapshot=self.name,
            use="C20 Part B: no model is packaged or served.",
            excluded=model_card.EXCLUSIONS,
            limitations=model_card.Card.caveat(stated),
            features=(),
            artifacts=(),
            support="none",
            evidence=stated,
            provenance=model_card.Lineage(
                run=self.name,
                software=scmle.__version__,
                configuration="none",
                dataset="c20",
                snapshot=self.name,
                data="none",
                source=None,
                python="none",
                platform="none",
                signed=False,
            ),
            reporting=model_card.Reporting.answer({}, {}),
        )

    def verdicts(self, names: tuple[str, ...]) -> dict[str, verdict.Verdict]:
        """The verdicts read back from `diagnostics/<name>.json`.

        Args:
            names: The probe names to read; a name without a file is left
                out, as a probe that recorded nothing.

        Returns:
            Probe name to its verdict.
        """
        found = {}
        for name in names:
            path = self.workspace.path(f"diagnostics/{name}.json")
            if path.exists():
                layout = json.loads(path.read_text("utf-8"))
                found[name] = verdict.Verdict.decode(layout)
        return found

    def table(self) -> matrix.Matrix:
        """The coverage matrix read back from the stored assessment.

        Returns:
            The matrix.
        """
        layout = json.loads(self.workspace.path(self.stored).read_text("utf-8"))
        return assessment.Assessment.decode(layout).table

    def read(self) -> model_card.Card:
        """The card read back from `model_card.json`.

        Returns:
            The card.
        """
        return model_card.Card.read(self.workspace.path(self.card))

    def render(self) -> str:
        """The report read back from `report.html`.

        Returns:
            The HTML.
        """
        return self.workspace.path(self.page).read_text("utf-8")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Printed:
    """What an arm's card and report print, checked against its files.

    Reported beside the rows; it decides nothing (Amendment 1).

    Attributes:
        card: The card read back.
        page: The report read back.
    """

    card: model_card.Card
    page: str

    def defects(
        self, verdicts: Mapping[str, verdict.Verdict], table: matrix.Matrix
    ) -> list[str]:
        """Where the card or the report disagrees with the run's files.

        Args:
            verdicts: The verdicts read from `diagnostics/<name>.json`.
            table: The matrix read from `diagnostics/assessment.json`.

        Returns:
            `card:<N2 defect>` for each defect of the printed statements
            reconciled against the verdicts, `card-cell:<id>/<name>` for a
            cell the card's coverage misstates or lacks, `report-cell:
            <id>/<name>` for one the report's coverage table misstates or
            lacks, `report-order` when a failed row follows another, and
            `report-first` when the coverage matrix is not the report's
            first section.
        """
        evidence = self.card.evidence
        found = reconcile.Reconciler().reconcile(
            evidence.statements(), evidence.present(), verdicts
        )
        labels = [
            f"card:{item}"
            for item in sorted(
                str(d) for d in found.outcome.detail.get("defects", [])
            )
        ]
        stated = {(row.code, row.name): row.status for row in evidence.coverage}
        start = self.page.find(HEADING)
        rows = ROW.findall(self.page[start : self.page.find("</table>", start)])
        shown = {
            (html.unescape(code), html.unescape(name)): html.unescape(status)
            for status, code, axis, name in rows
        }
        for cell in table.cells:
            key = (cell.code, cell.name)
            if stated.get(key) is not cell.status:
                labels.append(f"card-cell:{cell.code}/{cell.name}")
            if shown.get(key) != cell.status.value:
                labels.append(f"report-cell:{cell.code}/{cell.name}")
        statuses = [html.unescape(row[0]) for row in rows]
        failed = statuses.count(verdict.Status.FAIL.value)
        if statuses[:failed] != [verdict.Status.FAIL.value] * failed:
            labels.append("report-order")
        if start < 0 or start > self.page.find("<h2>Findings</h2>"):
            labels.append("report-first")
        return labels
