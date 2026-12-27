"""Counts the work of a scan on given rows without drawing any."""

from collections.abc import Hashable
from collections.abc import Sequence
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


def measure(
    frame: pandas.DataFrame,
    target: str,
    task: str,
    cfg: leakage.Config,
    names: Sequence[Hashable],
    groups: pandas.Series | None,
    block_size: int | None,
) -> Demand | None:
    """Counts the work of `screen` on these rows without drawing any.

    It chooses the rows as `screen` does and forms the same hypotheses, so
    the count equals the scan's; forming them is itself the work `foresee`
    predicts.

    Args:
        frame: Rows to screen, with the target.
        target: Target column.
        task: `classification` or `regression`.
        cfg: Settings.
        names: Candidate columns.
        groups: Group label per row, or None.
        block_size: Rows per time block, or None.

    Returns:
        The demand (`reckon`); None when the scan will stop before drawing
        (`ready`, nothing to test, or the permutation limit), which costs no
        more than `SCAN_SECONDS`.
    """
    found = ready(frame, target, task, cfg, names, groups, block_size)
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
        return None
    return demand
