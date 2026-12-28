"""The run wiring of the screen: a certified scan, its probe and evidence."""

from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Self

import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen.planning import Certificates
from scmle.assurance.admissibility.screen.planning import Probe
from scmle.assurance.admissibility.screen.planning import Scope
from scmle.assurance.admissibility.screen.records import Declarations
from scmle.assurance.admissibility.screen.report import Finding
from scmle.assurance.admissibility.screen.report import Screen
from scmle.assurance.admissibility.screen.scanner import Scanner
from scmle.assurance.admissibility.screen.settings import Budget
from scmle.assurance.admissibility.screen.settings import DATED
from scmle.assurance.admissibility.screen.settings import DATED_ID
from scmle.assurance.admissibility.screen.settings import DECLARED
from scmle.assurance.admissibility.screen.settings import DETECTORS
from scmle.assurance.admissibility.screen.settings import LATE
from scmle.assurance.admissibility.screen.settings import MAX_CERTIFIED_CLASSES
from scmle.assurance.admissibility.screen.settings import MECHANISM_DEFECTS
from scmle.assurance.admissibility.screen.settings import ROWS
from scmle.assurance.admissibility.screen.settings import SCAN_SECONDS
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import trace

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Vetting:
    """The run wiring of the screen: certified settings, probe, declarations.

    Attributes:
        scanner: The screen of the run's target with the certified settings.
    """

    scanner: Scanner

    @classmethod
    def certified(cls, target: str, task: str, seed: int) -> Self:
        """Builds the run wiring with the certified settings.

        Args:
            target: Target column.
            task: `classification` or `regression`.
            seed: Run seed for every random stream.

        Returns:
            The wiring of a scanner with `CERTIFIED` settings and `seed`.
        """
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=seed)
        return cls(scanner=Scanner(target=target, task=task, cfg=cfg))

    def kind(self) -> leakage.Target:
        """Finds the kind of the scanner's target for the probe and certificate.

        A task that is neither kind is read as classes: the scan itself
        refuses it (`report.Refusal.pose`) and says why, so the refused report
        still carries its certificate note instead of the run raising.

        Returns:
            The kind of `scanner.task`, or `leakage.Categorical` for any other
            task.
        """
        kinds = leakage.Target.kinds
        return kinds.get(self.scanner.task, leakage.Categorical)()

    def vet(
        self,
        frame: pandas.DataFrame,
        features: Sequence[Hashable],
        group_column: str | None = None,
        time_column: str | None = None,
        time_budget_seconds: float | None = None,
        cutoff: str | None = None,
        known: Mapping[str, str] | None = None,
        counted: pandas.DataFrame | None = None,
    ) -> Screen:
        """Screens training data with the certified settings.

        Groups and a time column structure the rows as `Scope.arrange`
        describes. Every suspect may block; `probe` records what a clean result
        means on these rows (see the module docstring). With a declared
        prediction time, every date column with values after it is late
        (`records.Declarations.dated`), and every column declared known only
        after the outcome is declared (`records.Declarations.declared`); those
        readings need no budget and run even when the scan is declined.

        Args:
            frame: Training rows including the target and any structure columns.
            features: Candidate columns.
            group_column: Entity column, or None. Ignored when it is not a
                column of `frame`.
            time_column: Time column, or None. Ignored when it is not a column
                of `frame` or when `group_column` is used.
            time_budget_seconds: The project's declared time budget; the real
                scan and the probe together may take `Budget.share` of it,
                predicted from the table's shape before proposing
                (`Scope.foresee`) and from the proposed family before drawing
                (`Account.reckon`), and a scan predicted not to fit is declined
                with the reason recorded. None means no cap beyond
                `MAX_PERMUTATIONS`.
            cutoff: The declared prediction time (`Dataset.cutoff`), or None.
            known: When each column becomes known (`Dataset.known`), or None.
            counted: Every row the split saw (development and test), with the
                columns of `frame`, for the duplication test alone; None counts
                `frame`. A copy and its source on opposite sides of the split
                are each a singleton among the development rows, so the copies
                that straddle it, the ones that leak, are seen only on all the
                rows. The test rows enter only as their records' multiplicity
                counts (`f1`, `f2`, `f3`); no value of theirs is fitted, and
                the skill, echo and record tests read `frame` alone.

        Returns:
            The report, using the scanner's settings (`certified`). A screen
            that was declined says so in `unchecked` and `warning`. A `features`
            entry that is not a candidate column, or a missing `target`, raises
            as in `Scanner.screen`.
        """
        scanner = self.scanner
        target, task, cfg = scanner.target, scanner.task, scanner.cfg
        present = [c for c in features if c in frame.columns]
        declarations = Declarations(frame=frame, names=present)
        late = Lateness(
            dates=declarations.dated(cutoff),
            told=declarations.declared(known),
            cutoff=cutoff,
        )
        scope = Scope(
            frame=frame, target=target, task=task, cfg=cfg, names=features
        ).arrange(group_column, time_column)
        rows, grouping, block_size = scope.frame, scope.groups, scope.block
        limit = Budget(seconds=time_budget_seconds).share()
        report = scope.admit(limit)
        if report is None:
            report = scanner.screen(
                rows,
                features,
                grouping,
                block_size,
                dict.fromkeys(MECHANISM_DEFECTS, certificates.Authority.GATING),
                counted=counted,
                limit=limit,
            )
        classes = int(frame[target].nunique()) if len(frame) else 0
        report = self.assess(report, scope, list(features), limit, classes)
        return late.stamp(report)

    def assess(
        self,
        report: Screen,
        scope: Scope,
        features: list[Hashable],
        limit: float | None,
        classes: int,
    ) -> Screen:
        """Probes the planted leaks after the real scan and records evidence.

        Args:
            report: The real scan's report.
            scope: The arranged rows, groups and time blocks of the scan.
            features: Candidate columns.
            limit: Seconds the real scan and the probe may take, or None.
            classes: Number of classes of the target, for the certificate.

        Returns:
            The report with the probe's findings and the published certificate
            in its notes; when the scan itself stopped at its work limit, the
            certificate and a note that the probe did not run.
        """
        if limit is not None and report.rationale.startswith("work limit"):
            unrun = "probe not run: the screen itself did not run"
            notes = (*report.notes, self.evidence(classes), unrun)
            return dataclasses.replace(report, notes=notes)
        left = (
            None if limit is None else limit - max(report.seconds, SCAN_SECONDS)
        )
        found = self.probe(
            scope.frame, features, scope.groups, scope.block, left
        )
        published = self.evidence(classes)
        return Probe(
            found=found, published=published, left=left, limit=limit
        ).disclose(report)

    def probe(
        self,
        rows: pandas.DataFrame,
        features: list[Hashable],
        groups: pandas.Series | None,
        block_size: int | None,
        limit: float | None = None,
    ) -> dict[str, bool]:
        """Finds whether the screen catches each planted leak on these rows.

        The planted copy is screened with the same settings and structure as the
        real one, when its predicted seconds (`Scope.foresee`, then
        `Account.reckon`) fit `limit`. Each plant is found when it is a suspect
        by the mechanism its type belongs to; the plants are named apart from
        every column (`plants.Plants.names`), so a user column named like a leak
        type stays.

        Args:
            rows: The rows to screen, in screening order, with the target.
            features: Candidate columns.
            groups: Group label per row, or None.
            block_size: Rows per time block, or None.
            limit: Seconds left of the screen's share after the real scan, or
                None for no cap.

        Returns:
            Leak type to whether its plant was found; empty when the planted
            copy did not fit `limit` (nothing was drawn).
        """
        scanner = self.scanner
        target, task, cfg = scanner.target, scanner.task, scanner.cfg
        if limit is not None and limit < SCAN_SECONDS:
            return {}
        source = rows[[*features, target]]
        labels = plants.Plants.names(source.columns)
        plant = plants.Plants(seed=cfg.seed, continuous=self.kind().continuous)
        planted = plant.table(source, target)
        names = [*features, *labels.values()]
        if limit is not None:
            before = Scope(
                frame=planted,
                target=target,
                task=task,
                cfg=cfg,
                names=names,
                groups=groups,
                block=block_size,
            ).foresee()
            if before is not None and before > limit:
                return {}
        report = scanner.screen(
            planted,
            names,
            groups,
            block_size,
            None,
            apart=tuple(labels.values()),
            counted=plant.copy(planted),
            limit=limit,
        )
        if report.unchecked:
            return {}
        owner = {d: m for m, ds in MECHANISM_DEFECTS.items() for d in ds}
        where = {**labels, plants.DUPLICATES: ROWS}
        return {
            defect: any(
                f.suspect
                and f.feature == where[defect]
                and f.mechanism == owner[defect]
                for f in report.findings
            )
            for defect in plants.KINDS
        }

    def evidence(self, classes: int) -> str:
        """States the published certificate for this kind of target.

        Args:
            classes: Number of classes of the target.

        Returns:
            One sentence naming the kind and whether its certificate is current,
            stale or missing.
        """
        kind = self.kind().family(classes, MAX_CERTIFIED_CLASSES)
        if kind is None:
            return "no published certificate covers this kind of target"
        store = Certificates.bundled()
        state = (
            "missing"
            if store is None
            else store.state(DETECTORS[kind], Vetting.fingerprint()).value
        )
        return f"published certificate for {kind} targets: {state}"

    @staticmethod
    def fingerprint() -> str:
        """Hash of the code the screen's decisions depend on.

        The key of its certificate: `Scanner` and every function, class and
        constant of the package it reaches, the plants it is measured on and the
        certified settings (`trace.Trace.digest`). Run wiring the certificate
        does not measure, such as `Vetting`, is outside the hash, so it can
        change without staling the certificate.

        Returns:
            The traced hash.
        """
        return trace.Trace().digest(Scanner, plants.Plants, leakage.CERTIFIED)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lateness:
    """The findings of the user's declarations of when columns are known.

    Attributes:
        dates: The findings of `records.Declarations.dated`.
        told: The findings of `records.Declarations.declared`.
        cutoff: The declared prediction time, or None.
    """

    dates: Sequence[Finding]
    told: Sequence[Finding]
    cutoff: str | None

    def stamp(self, report: Screen) -> Screen:
        """Adds the findings of the user's declarations to a report.

        Args:
            report: The screen's report.

        Returns:
            The report with each declaration's findings, its mechanism gating at
            ceiling `LATE`, and a note: with a cutoff, how many date columns
            were read and the certificate; with columns declared known after the
            outcome, which. Unchanged when neither was declared.
        """
        dates, told, cutoff = self.dates, self.told, self.cutoff
        findings, mechanisms, notes = [*report.findings], [], [*report.notes]
        if cutoff is not None:
            store = Certificates.bundled()
            state = (
                "missing"
                if store is None
                else store.state(DATED_ID, Lateness.digest()).value
            )
            findings += dates
            mechanisms.append(DATED)
            notes.append(
                f"prediction time {cutoff} declared: {len(dates)} date "
                "column(s) hold values after it; published certificate for "
                f"dated columns: {state}"
            )
        if told:
            findings += told
            mechanisms.append(DECLARED)
            notes.append(
                "declared known only after the outcome: "
                + ", ".join(f.feature for f in told)
            )
        if not mechanisms:
            return report
        return dataclasses.replace(
            report,
            findings=tuple(findings),
            gates={
                **report.gates,
                **dict.fromkeys(mechanisms, certificates.Authority.GATING),
            },
            ceilings={**report.ceilings, **dict.fromkeys(mechanisms, LATE)},
            notes=tuple(notes),
        )

    @staticmethod
    def digest() -> str:
        """Hash of the code the dated check depends on, its certificate's key.

        Returns:
            The traced hash of `records.Declarations.dated`.
        """
        return trace.Trace().digest(Declarations.dated)
