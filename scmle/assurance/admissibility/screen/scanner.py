"""The scan: the screen's procedure on chosen rows, with its settings.

The certificate digest (`vetting.Vetting.fingerprint`) reads this class and
not the run wiring of `vetting`, so a change to how a run calls the screen
leaves the certificate current.
"""

from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import logging

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.hypotheses import Proposal
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.permutation import Permutations
from scmle.assurance.admissibility.screen.planning import Account
from scmle.assurance.admissibility.screen.planning import Subsample
from scmle.assurance.admissibility.screen.records import Encodings
from scmle.assurance.admissibility.screen.records import Table
from scmle.assurance.admissibility.screen.report import Refusal
from scmle.assurance.admissibility.screen.report import Screen
from scmle.assurance.admissibility.screen.report import Trial
from scmle.assurance.admissibility.screen.settings import MAX_PERMUTATIONS
from scmle.assurance.admissibility.screen.settings import MECHANISM_DEFECTS
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import budget
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scanner:
    """The leakage screen of one target under fixed settings.

    Attributes:
        target: Name of the target column.
        task: `classification` or `regression`.
        cfg: Settings; `alpha` is the Benjamini-Yekutieli level and the
            ceilings are pre-registered, never tuned on the data.
    """

    target: str
    task: str
    cfg: leakage.Config

    def screen(
        self,
        frame: pandas.DataFrame,
        features: Sequence[Hashable] | None = None,
        groups: pandas.Series | None = None,
        block_size: int | None = None,
        gates: Mapping[str, certificates.Authority] | None = None,
        time_budget_seconds: float | None = None,
        apart: Sequence[Hashable] = (),
        counted: pandas.DataFrame | None = None,
        limit: float | None = None,
    ) -> Screen:
        """Screens the candidate columns of training data for leakage suspicion.

        Args:
            frame: Training (or exploration) rows including the target, which
                must be one of its columns. For time blocks the rows must be in
                time order.
            features: Columns to test; defaults to all but the target.
            groups: Group label per row; permutations and folds keep groups
                whole.
            block_size: Consecutive rows per time block; exclusive with
                `groups`.
            gates: Gate status per mechanism; None means every mechanism is
                descriptive. `Vetting.vet` sets it from the probe.
            time_budget_seconds: Declared time budget; bounds the work through
                `Budget.allowance`. None means no cap beyond `MAX_PERMUTATIONS`.
            apart: Columns never counted in another column's rest
                (`Skill.rival`): the probe's plants, each judged against the
                real columns only.
            counted: The rows the duplication test counts, with every candidate
                column and the target; None counts `frame`. `Vetting.vet` passes
                every row the split saw; the probe passes its copied rows.
            limit: Seconds the scan may take (`scan`); None for no cap.

        Returns:
            The report. Nothing is raised for a degenerate target or too few
            rows: the report is empty and says why.

        Raises:
            ValueError: If the arguments are inconsistent (`check`).
        """
        target, task, cfg = self.target, self.task, self.cfg
        chosen = self.check(frame, features, groups, block_size, counted)
        chosen_gates = dict.fromkeys(
            MECHANISM_DEFECTS, certificates.Authority.DESCRIPTIVE
        )
        chosen_gates.update(gates or {})
        group_values = None if groups is None else groups.to_numpy()
        # Read before Problem.form encodes it; an unknown task abstains there.
        kind, labels = leakage.Target.kinds.get(task), frame[target].to_numpy()
        classes = None if kind is None or kind.continuous else labels
        drawn = Subsample.draw(
            len(frame), group_values, block_size, cfg.seed, classes
        )
        rows, blocks = drawn.rows, drawn.block
        sample = frame.iloc[rows].reset_index(drop=True)
        sample_groups = None if group_values is None else group_values[rows]
        table = Table(frame=frame if counted is None else counted, names=chosen)
        copied = table.duplication(target, cfg)
        return self.scan(
            sample,
            chosen,
            sample_groups,
            blocks,
            chosen_gates,
            time_budget_seconds,
            apart,
            () if copied is None else (copied,),
            limit,
        )

    def check(
        self,
        frame: pandas.DataFrame,
        features: Sequence[Hashable] | None,
        groups: pandas.Series | None,
        block_size: int | None,
        counted: pandas.DataFrame | None,
    ) -> list[Hashable]:
        """Checks the arguments of `screen` and names the columns to test.

        Args:
            frame: Training rows including the target.
            features: Columns to test, or None for all but the target.
            groups: Group label per row, or None.
            block_size: Consecutive rows per time block, or None.
            counted: The rows the duplication test counts, or None.

        Returns:
            The columns to test.

        Raises:
            ValueError: If both `groups` and `block_size` are given, `groups`
                differs in length from `frame`, `features` names a column
                that is missing or is the target, or `counted` lacks a
                candidate column or the target.
        """
        target = self.target
        if groups is not None and block_size is not None:
            logger.debug("screen refused: groups and time blocks both given")
            raise errors.InputError("use groups or block_size, not both")
        if groups is not None and len(groups) != len(frame):
            logger.debug("screen refused: groups of another length")
            raise errors.InputError(
                "groups and frame must have the same length"
            )
        names: list[Hashable] = [c for c in frame.columns if c != target]
        chosen = names if features is None else list(features)
        unknown = [c for c in chosen if c not in names]
        if unknown:
            logger.debug("screen refused: %d unknown columns", len(unknown))
            raise errors.InputError(f"not feature columns: {unknown}")
        if counted is not None:
            absent = [c for c in [*chosen, target] if c not in counted.columns]
            if absent:
                logger.debug("screen refused: counted rows lack columns")
                raise errors.InputError(f"counted rows lack columns: {absent}")
        return chosen

    def scan(
        self,
        frame: pandas.DataFrame,
        names: Sequence[Hashable],
        groups: numpy.ndarray | None,
        block_size: int | None,
        gates: Mapping[str, certificates.Authority],
        time_budget_seconds: float | None = None,
        apart: Sequence[Hashable] = (),
        extra: Sequence[Pending] = (),
        limit: float | None = None,
    ) -> Screen:
        """Runs the screen on rows that are already chosen.

        Args:
            frame: The chosen rows, including the target.
            names: Candidate columns.
            groups: Group label per row, or None.
            block_size: Consecutive rows per time block, or None.
            gates: Gate status per mechanism.
            time_budget_seconds: Declared time budget; None for no cap.
            apart: Columns kept out of every other column's rest.
            extra: Hypotheses formed on all rows (duplication), for a family.
            limit: Seconds the scan may take, or None (`Demand.confine`).

        Returns:
            The report; one that stopped (an invalid outcome, too few rows, no
            column to test, a limit) says why and lists `unchecked` columns.
        """
        refusal = Refusal(cfg=self.cfg, gates=gates)
        posed = refusal.pose(
            frame, self.target, self.task, groups, block_size, names
        )
        return posed.follow(
            functools.partial(
                self.run,
                frame=frame,
                names=names,
                groups=groups,
                block_size=block_size,
                refusal=refusal,
                budgets=(time_budget_seconds, limit),
                apart=apart,
                extra=extra,
            )
        )

    def run(
        self,
        problem: Problem,
        *,
        frame: pandas.DataFrame,
        names: Sequence[Hashable],
        groups: numpy.ndarray | None,
        block_size: int | None,
        refusal: Refusal,
        budgets: tuple[float | None, float | None],
        apart: Sequence[Hashable],
        extra: Sequence[Pending],
    ) -> Screen:
        """Runs the screen on chosen rows whose outcome could be encoded.

        Args:
            problem: The encoded outcome and its folds (`Refusal.pose`).
            frame: The chosen rows, including the target.
            names: Candidate columns.
            groups: Group label per row, or None.
            block_size: Consecutive rows per time block, or None.
            refusal: The reports of a scan that stops, with its gates.
            budgets: The declared time budget and the seconds the scan may
                take (`scan`), each None for no cap.
            apart: Columns kept out of every other column's rest.
            extra: Hypotheses formed on all rows (duplication), for a family.

        Returns:
            The report; one that stopped (no column to test, a limit) says
            why and lists `unchecked` columns.
        """
        target, task, cfg = self.target, self.task, self.cfg
        gates = refusal.gates
        n = len(frame)
        alpha = budget.Amount(name="alpha").exact(cfg.alpha)
        labels = Trial.tally(frame[target], task)
        structured = groups is not None or block_size is not None
        pending, notes = self.form(frame, names, problem, labels, structured)
        pending += list(extra) if pending else []
        family = len(Pending.members(pending))
        if family == 0:
            return refusal.abstain(
                n, "screen not run: no column could be tested", names
            )
        permutations = Permutations(alpha=alpha)
        total = max(cfg.permutations, permutations.resamples(family))
        trial = Trial(
            problem=problem,
            frame=frame,
            classes=labels,
            cfg=cfg,
            groups=groups,
            apart=apart,
        )
        account = Account(problem=problem, frame=frame, names=names, cfg=cfg)
        demand, overrun, settled = account.ration(
            pending,
            trial,
            refusal,
            (n, family, total),
            budgets,
            MAX_PERMUTATIONS,
        )
        if overrun is not None:
            return overrun
        trial.permute(pending, permutations, total, block_size)
        findings = trial.conclude(pending, (total, alpha), gates)
        logger.info("screen scanned %d hypotheses on %d rows", family, n)
        return Screen(
            findings=tuple(findings),
            rows=n,
            family=family,
            permutations=total,
            alpha=cfg.alpha,
            gates=gates,
            ceilings=Pending.caps(cfg),
            notes=(*notes, *trial.omit(pending), *settled, *trial.faint()),
            seconds=demand.seconds,
        )

    def form(
        self,
        frame: pandas.DataFrame,
        names: Sequence[Hashable],
        problem: Problem,
        labels: tuple[numpy.ndarray, numpy.ndarray],
        structured: bool,
    ) -> tuple[list[Pending], tuple[str, ...]]:
        """Forms the hypotheses of every column and the encoding tests.

        Args:
            frame: The chosen rows, including the target.
            names: Candidate columns.
            problem: The encoded outcome and its folds.
            labels: Class codes per row and rows per class (`Trial.tally`).
            structured: Whether the rows have groups or time blocks.

        Returns:
            The hypotheses, and notes on the columns that formed none.
        """
        proposal = Proposal(
            task=self.task,
            cfg=self.cfg,
            codes=labels[0],
            totals=labels[1],
            structured=structured,
        )
        found = proposal.propose(frame, self.target, names, problem)
        encodings = Encodings(frame=frame, names=names, problem=problem)
        return found[0] + encodings.propose(self.cfg), found[1]
