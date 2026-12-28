"""Differential missingness of outcomes in a randomized rollout.

A rollout whose outcomes go missing more often in one arm cannot be read
from the observed units alone: the observed arms are no longer comparable.
Under randomization, if an outcome is missing independently of the arm, the
units whose outcome is missing are themselves assigned to the challenger
with the recorded probability `q`. So the sample-ratio Bayes factor of
`design.Allocation.weigh`, applied to the units whose outcome is missing,
is a likelihood-ratio martingale under "missingness does not depend on the
arm", and by Ville's inequality `P(sup BF >= 1 / level) <= level` however
often it is read.

What this does and does not do. It detects missingness that depends on the
arm. It does not remove the bias of missingness that is balanced across arms
but depends on the outcome, and it does not correct an estimate: the rollout
rule still analyses the observed units only. A flag is a description with the
label `missingness_not_handled`; the rollout's
promote rule is unchanged, so a user who sees the flag decides. Its false
alarm rate is the Ville bound, checked by simulation in
`tests/unit/test_decision_missing.py`; no certificate for its power exists,
so it carries no decision.
"""

import dataclasses
import logging
from typing import Any

import numpy
from numpy.typing import ArrayLike

from scmle.contracts import errors
from scmle.decision import design

logger = logging.getLogger(__name__)

LABEL = "missingness_not_handled"
NOTE = (
    "the check detects missingness that depends on the arm; the rollout "
    "does not handle missing outcomes, so a flag means the observed arms "
    "may not be comparable and a person decides"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attrition:
    """The anytime-valid check of outcomes missing differently by arm.

    Attributes:
        probability: The recorded probability of the challenger.
        level: Level of the anytime-valid test, in (0, 1).
    """

    probability: float
    level: float

    def contrast(self, arm: ArrayLike, observed: ArrayLike) -> dict[str, Any]:
        """Whether outcomes are missing differently by arm, read at every unit.

        Args:
            arm: 1 for the challenger, 0 for the champion, in unit order.
            observed: Whether the unit's outcome is available.

        Returns:
            A mapping with `status` (always `described`), `label`,
            `differential` (whether the Bayes factor ever reached
            `1 / level`), `missing_units`, `log_bayes_factor` at the last
            unit (0.0 when no unit is missing), `first_unit` (the 1-based
            unit at which it first crossed, or None), `level` and `note`.

        Raises:
            ValueError: If `arm` and `observed` are not one-dimensional and
                of equal length, if `arm` holds values other than 0 and 1, or
                if `probability` or `level` lies outside (0, 1).
        """
        a = numpy.asarray(arm, dtype=float)
        seen = numpy.asarray(observed, dtype=bool)
        if a.shape != seen.shape or a.ndim != 1:
            raise errors.InputError(
                "arm and observed must be one-dimensional and equal"
            )
        if numpy.any((a != 0.0) & (a != 1.0)):
            raise errors.InputError("arm must be 0 or 1")
        if not 0.0 < self.probability < 1.0 or not 0.0 < self.level < 1.0:
            raise errors.InputError(
                "assignment_prob and level must lie in (0, 1)"
            )
        gone = ~seen
        totals = numpy.cumsum(gone)
        challenger = numpy.cumsum(a * gone)
        positive = totals > 0
        factor = numpy.full(a.shape, -numpy.inf)
        if positive.any():
            factor[positive] = design.Allocation(
                probability=self.probability
            ).weigh(challenger[positive], totals[positive])
        crossed = factor >= -numpy.log(self.level)
        first = int(numpy.argmax(crossed)) + 1 if crossed.any() else None
        if crossed.any():
            logger.warning("outcomes go missing differently by arm")
        return {
            "status": "described",
            "label": LABEL,
            "differential": bool(crossed.any()),
            "missing_units": int(gone.sum()),
            "log_bayes_factor": float(factor[-1])
            if a.size and positive.any()
            else 0.0,
            "first_unit": first,
            "level": self.level,
            "note": NOTE,
        }
