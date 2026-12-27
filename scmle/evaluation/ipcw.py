"""Inverse-probability-of-censoring weights that may depend on covariates.

The weights in `scmle.evaluation.survival` come from one Kaplan-Meier curve of
the censoring times, which is right only when censoring does not depend on
the covariates. When it does, the weights are biased and so are the scores
built on them. Here the censoring survival function of row `i` is
`G(t | x_i)`, fitted by a Cox model for the censoring time (the censoring
event plays the role of the event), or by the marginal curve when the charter
declares censoring independent of covariates. Every weight is floored and the
number of floored weights is returned, never hidden.

`Censoring.uno` is the IPCW concordance of Uno et al. (2011, eq. 2.4, read):
over pairs with an observed event of `i`, `T_i < T_j` and `T_i < tau`,
weighted by `Ghat(T_i)^-2` with `Ghat` the Kaplan-Meier curve of the censoring
times.
`tau` must have `G(tau) > 0` and must be fixed in the charter: statistics
cannot choose it. Three departures from the paper are this module's own: tied
risks count 1/2 (Uno counts them 0 in the numerator); with
covariate-dependent censoring the pair weight is
`1/(G(T_i given x_i) G(T_i given x_j))`, while Uno assumes censoring
independent of covariates; and `G` is floored. The estimator is checked by
simulation and against the Harrell index when nothing is censored, not
against survC1 or scikit-survival.
"""

from collections.abc import Callable
import dataclasses
import logging
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.models.survival import estimators

logger = logging.getLogger(__name__)

MIN_CENSORING_PROBABILITY = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Censoring:
    """Inverse-probability-of-censoring weights at each row's own time.

    Attributes:
        weights: `1 / max(G(T_i | x_i), floor)` per row.
        floor: The lower bound applied to `G`.
        floored: Rows whose `G` was below the floor.
        dependent: Whether the censoring model used covariates.
        survival: `(time, rows) -> G(time | x_j)` for the given row
            positions, used for the pair weights of the concordance.
    """

    weights: numpy.ndarray
    floor: float
    floored: int
    dependent: bool
    survival: Callable[[float, numpy.ndarray], numpy.ndarray] | None = None

    @classmethod
    def reweight(
        cls,
        duration: numpy.ndarray,
        event: numpy.ndarray,
        features: numpy.ndarray | None = None,
        floor: float = MIN_CENSORING_PROBABILITY,
        penalty: float = 1e-3,
    ) -> Self:
        """Fits the censoring distribution and returns the weights.

        Args:
            duration: Observed times.
            event: 1 where the event was observed (0 means censored).
            features: Covariates for a covariate-dependent censoring model, or
                None for the marginal Kaplan-Meier curve.
            floor: Lower bound on the censoring survival probability.
            penalty: Ridge strength of the Cox censoring model.

        Returns:
            The weights `1 / max(G, floor)` per row, the floor, the number of
            floored rows, whether covariates were used, and the function giving
            `G` at another time for chosen rows.

        Raises:
            ValueError: If `floor` is not strictly between 0 and 1, or
                `duration`, `event` and `features` differ in length.
        """
        if not 0.0 < floor < 1.0:
            logger.debug("refused censoring weights: floor %r", floor)
            raise errors.InputError("floor must lie strictly between 0 and 1")
        time = numpy.asarray(duration, dtype=float)
        seen = numpy.asarray(event, dtype=float)
        if len(time) != len(seen):
            logger.debug("refused censoring weights: lengths differ")
            raise errors.InputError("duration and event differ in length")
        censored = 1.0 - seen
        if features is None:
            curve = estimators.Curve.estimate(time, censored)
            raw = curve.at(time, 1.0)

            def survive(moment: float, rows: numpy.ndarray) -> numpy.ndarray:
                level = curve.at(numpy.array([moment]), 1.0)[0]
                return numpy.full(len(rows), level)

            lookup = survive
        else:
            matrix = numpy.asarray(features, dtype=float)
            if len(matrix) != len(time):
                logger.debug("refused censoring weights: features differ")
                raise errors.InputError(
                    "features and duration differ in length"
                )
            model = estimators.Hazards(penalty).fit(matrix, time, censored)
            cumulative = model.baseline_.at(time, 0.0)
            relative = numpy.exp(model.predict(matrix) - model.scale_)
            raw = numpy.exp(-cumulative * relative)

            def survive(moment: float, rows: numpy.ndarray) -> numpy.ndarray:
                level = model.baseline_.at(numpy.array([moment]), 0.0)[0]
                survival: numpy.ndarray = numpy.exp(-level * relative[rows])
                return survival

            lookup = survive
        floored = raw < floor
        return cls(
            weights=1.0 / numpy.maximum(raw, floor),
            floor=floor,
            floored=int(floored.sum()),
            dependent=features is not None,
            survival=lookup,
        )

    def uno(
        self,
        duration: numpy.ndarray,
        event: numpy.ndarray,
        risk: numpy.ndarray,
        tau: float,
    ) -> float:
        """IPCW concordance truncated at `tau` (Uno et al. 2011).

        Pairs `(i, j)` with an observed event of `i` before `tau` and
        `T_i < T_j` are comparable. Row `j` must still be uncensored at `T_i`,
        so the pair weight is `1 / (G(T_i | x_i) G(T_i | x_j))`; with a marginal
        curve and no floored weights it is Uno's `G(T_i)^-2`. Tied risks count
        1/2, unlike Uno's eq. 2.4, which counts them 0 in the numerator.

        Args:
            duration: Observed times.
            event: 1 where the event was observed.
            risk: Predicted risk (larger means earlier event).
            tau: Truncation time fixed in the charter.

        Returns:
            The concordance, NaN when no pair is comparable.
        """
        time = numpy.asarray(duration, dtype=float)
        seen = numpy.asarray(event, dtype=bool) & (time < tau)
        score = numpy.asarray(risk, dtype=float)
        numerator = 0.0
        denominator = 0.0
        for index in numpy.flatnonzero(seen):
            later = numpy.flatnonzero(time > time[index])
            if later.size == 0:
                continue
            if self.survival is None:
                partner = numpy.full(later.size, 1.0 / self.weights[index])
            else:
                partner = numpy.maximum(
                    self.survival(float(time[index]), later), self.floor
                )
            pair = self.weights[index] / partner
            ties = score[index] == score[later]
            wins = (score[index] > score[later]) + 0.5 * ties
            denominator += float(pair.sum())
            numerator += float((pair * wins).sum())
        return numerator / denominator if denominator else float("nan")
