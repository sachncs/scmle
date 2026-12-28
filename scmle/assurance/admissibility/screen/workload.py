"""Counts the work of a scan on given rows without drawing any."""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.hypotheses import Pending
from scmle.assurance.admissibility.screen.hypotheses import Proposal
from scmle.assurance.admissibility.screen.planning import Account
from scmle.assurance.admissibility.screen.planning import Demand
from scmle.assurance.admissibility.screen.planning import Scope
from scmle.assurance.admissibility.screen.records import Encodings
from scmle.assurance.admissibility.screen.records import Table
from scmle.assurance.admissibility.screen.settings import MAX_PERMUTATIONS

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Workload:
    """The rows and settings of a scan whose work is to be counted.

    Attributes:
        frame: Rows to screen, with the target.
        target: Target column.
        task: `classification` or `regression`.
        cfg: Settings.
        names: Candidate columns.
        groups: Group label per row, or None.
        block: Rows per time block, or None.
    """

    frame: pandas.DataFrame
    target: str
    task: str
    cfg: leakage.Config
    names: Sequence[Hashable]
    groups: pandas.Series | None = None
    block: int | None = None

    def measure(self) -> Demand | None:
        """Counts the work of `screen` on these rows without drawing any.

        It chooses the rows as `screen` does and forms the same hypotheses,
        so the count equals the scan's; forming them is itself the work
        `Scope.foresee` predicts.

        Returns:
            The demand (`Account.reckon`); None when the scan will stop before
            drawing (`ready`, nothing to test, or the permutation limit),
            which costs no more than `SCAN_SECONDS`.
        """
        frame, target, task = self.frame, self.target, self.task
        cfg, names = self.cfg, self.names
        found = Scope(
            frame=frame,
            target=target,
            task=task,
            cfg=cfg,
            names=names,
            groups=self.groups,
            block=self.block,
        ).ready()
        if found is None:
            return None
        sample, grouping, blocks, problem = found
        classes = leakage.Target.named(task).bucket(sample[target])
        codes = pandas.factorize(classes, sort=True)[0].astype("int64")
        totals = numpy.bincount(codes).astype("float64")
        structured = grouping is not None or blocks is not None
        proposal = Proposal(
            task=problem.task,
            cfg=cfg,
            codes=codes,
            totals=totals,
            structured=structured,
        )
        pending = proposal.propose(sample, target, names, problem)[0]
        pending += Encodings(
            frame=sample, names=names, problem=problem
        ).propose(cfg)
        table = Table(frame=frame, names=names)
        copied = table.duplication(target, cfg) if pending else None
        pending += [] if copied is None else [copied]
        live = Pending.sift(pending, cfg)
        account = Account(problem=problem, frame=sample, names=names, cfg=cfg)
        demand = account.reckon(pending)
        if not pending or (live and demand.permutations > MAX_PERMUTATIONS):
            logger.debug("the scan stops before drawing; no demand")
            return None
        return demand
