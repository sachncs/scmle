"""Counts the work of a scan on given rows without drawing any."""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.hypotheses import propose
from scmle.assurance.admissibility.screen.hypotheses import sift
from scmle.assurance.admissibility.screen.planning import Demand
from scmle.assurance.admissibility.screen.planning import ready
from scmle.assurance.admissibility.screen.planning import reckon
from scmle.assurance.admissibility.screen.records import duplication
from scmle.assurance.admissibility.screen.records import encodings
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
        `foresee` predicts.

        Returns:
            The demand (`reckon`); None when the scan will stop before
            drawing (`ready`, nothing to test, or the permutation limit),
            which costs no more than `SCAN_SECONDS`.
        """
        frame, target, task = self.frame, self.target, self.task
        cfg, names = self.cfg, self.names
        found = ready(frame, target, task, cfg, names, self.groups, self.block)
        if found is None:
            return None
        sample, grouping, blocks, problem = found
        classes = leakage.bucket(sample[target], task)
        codes = pandas.factorize(classes, sort=True)[0].astype("int64")
        totals = numpy.bincount(codes).astype("float64")
        structured = grouping is not None or blocks is not None
        pending = propose(
            sample,
            target,
            names,
            problem,
            cfg,
            codes,
            totals,
            structured=structured,
        )[0]
        pending += encodings(sample, names, problem, cfg)
        copied = duplication(frame, names, target, cfg) if pending else None
        pending += [] if copied is None else [copied]
        live = sift(pending, cfg)
        demand = reckon(pending, problem, sample, names, cfg)
        if not pending or (live and demand.permutations > MAX_PERMUTATIONS):
            logger.debug("the scan stops before drawing; no demand")
            return None
        return demand
