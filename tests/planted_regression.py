"""Planted regression problems with a group bias, for the CM9 regression arm.

`tests.planted` holds the shared generator; this module adds a regression
whose target is shifted for `group` 1, so a regressor that cannot read the
group leaves a residual gap between the groups.
"""

import logging
from typing import Any

from sklearn import linear_model

from scmle.contracts import tasks
from tests import planted

logger = logging.getLogger(__name__)


class Regression:
    """Constructors of biased regression problems."""

    @classmethod
    def biased(
        cls,
        seed: int = 0,
        rows: int = planted.ROWS,
        shift: float = 1.0,
        model: Any = None,
    ) -> planted.Planted:
        """A regression whose target is `shift` higher for `group` 1.

        Args:
            seed: The seed.
            rows: Development rows (as many again are held out).
            shift: Added to the target of every `group` 1 row, in units of
                `signal`'s standard deviation.
            model: The unfitted regressor; a linear regression when None.

        Returns:
            The problem, `group` sensitive.
        """
        draw = planted.Draw(seed, rows)
        noise = draw.rng.normal(0.0, 0.5, len(draw.frame))
        target = draw.frame.signal + shift * draw.frame.group + noise
        logger.debug("planted a group shift of %s on %d rows", shift, rows)
        return planted.Planted.split(
            draw,
            target,
            linear_model.LinearRegression() if model is None else model,
            task=tasks.Task.REGRESSION,
            defect="biased",
            columns=planted.SENSITIVE,
        )
