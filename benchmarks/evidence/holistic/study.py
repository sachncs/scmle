"""Runs both parts of C20 and writes `benchmarks/evidence/holistic.json`.

docs/preregistration/c20.md, Decision rule. Each deciding row passes when
no project shows a defect (`C20_allowed` = 0); beside it the one-sided
Clopper-Pearson upper bound of the per-project defect rate is reported
against `C20_defect`. A project whose case cannot be built counts as a
defect on every row of its part, never dropped. The Part B refusal shares
are reported against the shared `detect` floor and `alarm` ceiling and do
not decide C20. Failed rows are listed first.
"""

import dataclasses
import datetime
import hashlib
import json
import logging
import pathlib

import numpy

from benchmarks import acceptance
from benchmarks.evidence.holistic import card
from benchmarks.evidence.holistic import carry
from benchmarks.evidence.holistic import catalogue
from benchmarks.evidence.holistic import population
from benchmarks.evidence.holistic import rows
from benchmarks.evidence.holistic import specification
from benchmarks.evidence.planted import streams
from scmle.evaluation.holistic import matrix

logger = logging.getLogger(__name__)

# Where the registered run's raw results are written.
DOCUMENT = pathlib.Path(__file__).resolve().parents[1] / "holistic.json"
# The package the module grades, hashed into the result.
GRADED = pathlib.Path(__file__).resolve().parents[3] / "scmle" / "evaluation"
# Projects whose defect labels are listed per failed row.
SHOWN = 5


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Count:
    """One row's count and decision.

    Attributes:
        row: The row's name.
        arm: The arm it reads.
        projects: Projects checked, the trials.
        hits: Projects with at least one defect.
        allowed: `C20_allowed`.
        passed: Whether `hits <= allowed`.
        bound: The one-sided Clopper-Pearson upper bound of the rate.
        ceiling: `C20_defect`.
        within: Whether the bound meets the ceiling.
        shown: The first projects with a defect, with their labels.
    """

    row: str
    arm: str
    projects: int
    hits: int
    allowed: float
    passed: bool
    bound: float
    ceiling: float
    within: bool
    shown: dict[str, list[str]]

    def encode(self) -> dict[str, object]:
        """The count as a JSON-ready mapping.

        Returns:
            Every field.
        """
        return {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    """C20 on one stream.

    Attributes:
        stream: The named seed stream.
        projects: Part A projects.
        runs: Part B projects.
        variables: As returned by `acceptance.load`.
    """

    stream: streams.Stream
    projects: int
    runs: int
    variables: dict[str, acceptance.Variable]

    def context(self, found: catalogue.Catalogue) -> rows.Context:
        """The context every row is checked with.

        Args:
            found: The registry snapshot.

        Returns:
            The context.
        """
        return rows.Context(
            specification=specification.Specification(catalogue=found),
            alpha=self.variables["alpha"].value,
        )

    def case(self, generator: population.Generator, index: int) -> rows.Case:
        """Builds one Part A project with its matrices and cards.

        Args:
            generator: The project generator.
            index: The project's index.

        Returns:
            The case.
        """
        project, twin = generator.pair(index)
        registry = generator.catalogue.registry
        tables = [
            matrix.Matrix.build(
                item.verdicts,
                task=item.task,
                requirement=item.requirement,
                optouts=item.optouts,
                registry=registry,
            )
            for item in (project, twin)
        ]
        writer = card.Writer()
        faithful = writer.write(project.verdicts)
        offset = self.variables["C20_misstatement"].value
        planted = tuple(
            kind(offset).plant(
                faithful,
                numpy.random.default_rng(self.stream.seed("card", index, name)),
            )
            for name, kind in card.Planted.registry.items()
        )
        return rows.Case(
            project=project,
            twin=twin,
            table=tables[0],
            clean=tables[1],
            faithful=(faithful, writer.write(twin.verdicts)),
            planted=planted,
        )

    def run(self) -> dict[str, object]:
        """Runs both parts and decides every row.

        Returns:
            The result document: failed rows first, then the reported
            refusal rows, then the passing rows, and every project record.
        """
        found = catalogue.Catalogue.load()
        context = self.context(found)
        generator = population.Generator(catalogue=found, stream=self.stream)
        carrier = carry.Carrier(
            stream=self.stream,
            count=int(self.variables["C20_families"].value),
        )
        labels: dict[str, list[list[str]]] = {
            name: [] for name in rows.Row.registry
        }
        records: dict[str, list[dict[str, object]]] = {
            "verdicts": [],
            "runs": [],
        }
        sizes = {"verdicts": self.projects, "runs": self.runs}
        arms: list[rows.Pair] = []
        for part, size in sizes.items():
            for index in range(size):
                case, record = self.build(part, generator, carrier, index)
                if part == "runs" and case is not None:
                    arms.append(case)
                record["defects"] = self.assess(part, case, context, labels)
                records[part].append(record)
        counts = [
            self.count(name, kind.arm, labels[name])
            for name, kind in rows.Row.registry.items()
        ]
        return self.document(
            found,
            counts,
            Tally(variables=self.variables).reported(arms),
            records,
        )

    def build(
        self,
        part: str,
        generator: population.Generator,
        carrier: carry.Carrier,
        index: int,
    ) -> tuple[rows.Case | rows.Pair | None, dict[str, object]]:
        """Builds one project of one part, or records why it could not.

        Args:
            part: `verdicts` or `runs`.
            generator: The Part A generator.
            carrier: The Part B carrier.
            index: The project's index.

        Returns:
            The case (None when building raised) and its record.
        """
        record: dict[str, object] = {"index": index}
        try:
            if part == "verdicts":
                case: rows.Case | rows.Pair = self.case(generator, index)
                record.update(case.project.realised())
            else:
                planted, clean = carrier.pair(index)
                case = rows.Pair(planted=planted, clean=clean)
                record.update(planted=planted.encode(), clean=clean.encode())
        except Exception as caught:  # noqa: BLE001 -- handled: a project that cannot be built is a defect on every row of its part (c20.md, Exclusions)
            logger.warning(
                "%s project %d raised %s", part, index, type(caught).__name__
            )
            record["raised"] = type(caught).__name__
            return None, record
        return case, record

    def assess(
        self,
        part: str,
        case: rows.Case | rows.Pair | None,
        context: rows.Context,
        labels: dict[str, list[list[str]]],
    ) -> dict[str, list[str]]:
        """Applies every row of one part to one project.

        Args:
            part: `verdicts` or `runs`.
            case: The project, None when it could not be built.
            context: The rows' context.
            labels: Row name to each project's labels, appended to.

        Returns:
            Row name to the project's defect labels.
        """
        found: dict[str, list[str]] = {}
        for name, kind in rows.Row.registry.items():
            if kind.part != part:
                continue
            if case is None:
                defects = ["unbuilt"]
            else:
                try:
                    defects = kind(context).defects(case)
                except Exception as caught:  # noqa: BLE001 -- handled: a row that raises is a defect of that project (c20.md, Exclusions)
                    logger.warning(
                        "row %s raised %s", name, type(caught).__name__
                    )
                    defects = [f"raised:{type(caught).__name__}"]
            labels[name].append(defects)
            found[name] = defects
        return found

    def count(self, name: str, arm: str, found: list[list[str]]) -> Count:
        """Decides one row.

        Args:
            name: The row.
            arm: Its arm.
            found: Each project's defect labels.

        Returns:
            The count.
        """
        alpha = self.variables["alpha"].value
        rule = acceptance.ceiling("C20_defect", self.variables)
        hits = sum(1 for defects in found if defects)
        allowed = self.variables["C20_allowed"].value
        shown = {
            str(index): defects
            for index, defects in enumerate(found)
            if defects
        }
        return Count(
            row=name,
            arm=arm,
            projects=len(found),
            hits=hits,
            allowed=allowed,
            passed=bool(found) and hits <= allowed,
            bound=rule.limit(hits, len(found), alpha),
            ceiling=rule.bound,
            within=rule.passes(hits, len(found), alpha),
            shown=dict(list(shown.items())[:SHOWN]),
        )

    def document(
        self,
        found: catalogue.Catalogue,
        counts: list[Count],
        reported: list[dict[str, object]],
        records: dict[str, list[dict[str, object]]],
    ) -> dict[str, object]:
        """The result document, failures first.

        Args:
            found: The registry snapshot.
            counts: The deciding rows.
            reported: The reported rows.
            records: Every project's record, by part.

        Returns:
            The JSON-ready document.
        """
        failed = [c.encode() for c in counts if not c.passed]
        passing = [c.encode() for c in counts if c.passed]
        return {
            "claim": "C20",
            "registration": "docs/preregistration/c20.md",
            "stream": self.stream.label,
            "decides": self.decides(),
            "graded": "builder-graded: no row yet meets the graders rule",
            "passed": not failed,
            "failed": failed,
            "reported": sorted(reported, key=lambda r: bool(r["passed"])),
            "passing": passing,
            "catalogue": found.encode(),
            "digest": Archive().digest(),
            "source": Archive().source(),
            "written": datetime.datetime.now(datetime.UTC).isoformat(),
            "projects": records,
        }

    def decides(self) -> bool:
        """Whether this run can decide C20 (c20.md, What counts as a failure).

        Returns:
            True only on the validation stream at the planned size in both
            parts.
        """
        planned = int(self.variables["seeds"].value)
        return (
            self.stream.split is streams.Split.VALIDATION
            and self.projects >= planned
            and self.runs >= planned
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tally:
    """The reported Part B rows, beside the deciding rows; none decides C20.

    Attributes:
        variables: As returned by `acceptance.load`.
    """

    variables: dict[str, acceptance.Variable]

    def reported(self, arms: list[rows.Pair]) -> list[dict[str, object]]:
        """The Part B refusal rows (reported, not deciding).

        Args:
            arms: Every built Part B project.

        Returns:
            The planted refusal share against `detect` and the clean-twin
            refusal share against `alarm`.
        """
        alpha = self.variables["alpha"].value
        found = []
        for arm, variable in (("planted", "detect"), ("clean", "alarm")):
            refused = sum(1 for pair in arms if getattr(pair, arm).refused)
            rule = self.variables[variable].rule
            if rule is None:
                raise ValueError(f"{variable} has no rule")
            found.append(
                {
                    "row": f"refusal-{arm}",
                    "variable": variable,
                    "threshold": self.variables[variable].value,
                    "projects": len(arms),
                    "refused": refused,
                    "bound": rule.limit(refused, len(arms), alpha),
                    "passed": rule.passes(refused, len(arms), alpha),
                    "deciding": False,
                    "pairings": self.breakdown(arms, arm),
                }
            )
        found.extend(self.printed(arms, arm) for arm in ("planted", "clean"))
        return found

    def printed(self, arms: list[rows.Pair], arm: str) -> dict[str, object]:
        """One arm's card and report check (Amendment 1; reported only).

        Args:
            arms: Every built Part B project.
            arm: `planted` or `clean`.

        Returns:
            The projects whose Card v3 or run report disagrees with the
            run's files, counted as the deciding rows count (`C20_allowed`,
            the bound against `C20_defect`), with the first labels.
        """
        alpha = self.variables["alpha"].value
        rule = acceptance.ceiling("C20_defect", self.variables)
        labels = [getattr(pair, arm).shown() for pair in arms]
        hits = sum(1 for found in labels if found)
        shown = {
            str(pair.planted.index): found
            for pair, found in zip(arms, labels, strict=True)
            if found
        }
        return {
            "row": f"printed-{arm}",
            "variable": "C20_allowed",
            "threshold": self.variables["C20_allowed"].value,
            "projects": len(arms),
            "refused": hits,
            "bound": rule.limit(hits, len(arms), alpha),
            "passed": bool(arms)
            and hits <= self.variables["C20_allowed"].value,
            "deciding": False,
            "shown": dict(list(shown.items())[:SHOWN]),
        }

    def breakdown(
        self, arms: list[rows.Pair], arm: str
    ) -> dict[str, dict[str, int]]:
        """One arm's counts per pairing and per status (c20.md, Statistic).

        Args:
            arms: Every built Part B project.
            arm: `planted` or `clean`.

        Returns:
            Family name to status (or `error`) to the number of projects.
        """
        found: dict[str, dict[str, int]] = {}
        for pair in arms:
            for family, status in getattr(pair, arm).statuses().items():
                counts = found.setdefault(family, {})
                counts[status] = counts.get(status, 0) + 1
        return {
            family: dict(sorted(counts.items()))
            for family, counts in sorted(found.items())
        }


class Archive:
    """Fingerprints the grading script and the graded code, and writes."""

    def digest(self) -> str:
        """SHA-256 over this package's Python files (the grading script).

        Returns:
            The hex digest.
        """
        found = hashlib.sha256()
        folder = pathlib.Path(__file__).resolve().parent
        for path in sorted(folder.glob("*.py")):
            found.update(path.name.encode())
            found.update(hashlib.sha256(path.read_bytes()).digest())
        return found.hexdigest()

    def source(self) -> str:
        """SHA-256 over the graded holistic package.

        Returns:
            The hex digest.
        """
        found = hashlib.sha256()
        for path in sorted((GRADED / "holistic").glob("*.py")):
            found.update(path.name.encode())
            found.update(hashlib.sha256(path.read_bytes()).digest())
        return found.hexdigest()

    def write(self, document: dict[str, object]) -> pathlib.Path:
        """Writes the result document.

        Args:
            document: The result.

        Returns:
            The path written.
        """
        DOCUMENT.write_text(json.dumps(document, indent=1), encoding="utf-8")
        logger.info("wrote %s", DOCUMENT.name)
        return DOCUMENT
