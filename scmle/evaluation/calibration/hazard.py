"""Calibration of predicted survival curves against Kaplan-Meier."""

import dataclasses
import logging
from typing import Any
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation.calibration import verdict
from scmle.models.survival import estimators

logger = logging.getLogger(__name__)

QUARTILES = (0.25, 0.5, 0.75)
"""Default survival horizons, as quantiles of the observed event times:
early, median and late follow-up, each with a quarter of the events beyond
or before it to estimate from."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Hazard:
    """Follow-up of held-out rows, against which survival curves are tested.

    Attributes:
        duration: Follow-up time of each row.
        event: 1 (or True) where the event was observed, 0 where censored.
    """

    duration: numpy.ndarray
    event: numpy.ndarray

    @classmethod
    def observe(cls, duration: Any, event: Any) -> Self:
        """Checks raw follow-up and holds it.

        Args:
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored.

        Returns:
            The follow-up, as finite float vectors of one length.

        Raises:
            InputError: If either is not a finite vector or their lengths
                differ.
        """
        time = verdict.Values(raw=duration, name="durations").vector()
        seen = verdict.Values(raw=event, name="events").vector(len(time))
        return cls(duration=time, event=seen)

    def meier(self, moment: float) -> tuple[float, float]:
        """Kaplan-Meier survival at one time, with Greenwood's variance.

        The point estimate is `estimators.Curve.estimate` read at `moment`.

        Args:
            moment: The time.

        Returns:
            The estimate and its variance `S^2 * sum d / (n (n - d))` over
            the event times up to `moment`; zero variance once the curve
            reaches 0.
        """
        time = numpy.asarray(self.duration, dtype=float)
        seen = numpy.asarray(self.event).astype(bool)
        curve = estimators.Curve.estimate(time, seen)
        moments = curve.moments
        estimate = float(curve.at(numpy.array([moment]), 1.0)[0])
        if estimate == 0.0:
            return 0.0, 0.0
        early = moments[moments <= moment]
        ordered = numpy.sort(time)
        risk = len(ordered) - numpy.searchsorted(ordered, early, side="left")
        deaths = numpy.sort(time[seen])
        counts = numpy.searchsorted(
            deaths, early, side="right"
        ) - numpy.searchsorted(deaths, early, side="left")
        return estimate, estimate**2 * float(
            numpy.sum(counts / (risk * (risk - counts)))
        )

    def quartiles(self) -> numpy.ndarray:
        """Default horizons: the `QUARTILES` of the observed event times.

        Not `scmle.evaluation.survival.Censored.horizons`, which spreads a
        grid over the 10-90% quantiles of every follow-up time.

        Returns:
            The distinct horizons, ascending.

        Raises:
            InputError: If no event was observed.
        """
        seen = numpy.asarray(self.event).astype(bool)
        if not seen.any():
            raise errors.InputError("no event observed: no horizon to test")
        time = numpy.asarray(self.duration, dtype=float)
        return numpy.unique(numpy.quantile(time[seen], QUARTILES))

    def horizon(self, predicted: numpy.ndarray, moment: float) -> verdict.Check:
        """Tests the predicted event-free probability at one horizon.

        Groups need `EXPECTED` predicted events and `EXPECTED` rows still
        followed at the horizon. A group's variance is Greenwood's, but
        never below the binomial variance `S (1 - S) / n` of an uncensored
        group, which censoring can only raise.

        Args:
            predicted: Predicted event-free probability at the horizon.
            moment: The horizon.

        Returns:
            The test of this horizon.
        """
        time = numpy.asarray(self.duration, dtype=float)
        seen = numpy.asarray(self.event)
        found = []
        for members in verdict.Check.partition(
            numpy.argsort(-predicted, kind="stable"),
            (1 - predicted, (time >= moment).astype(float)),
            verdict.EXPECTED,
        ):
            estimate, variance = Hazard(
                duration=time[members], event=seen[members]
            ).meier(moment)
            mean = float(predicted[members].mean())
            found.append(
                verdict.Group(
                    count=len(members),
                    predicted=mean,
                    observed=estimate,
                    variance=max(variance, mean * (1 - mean) / len(members)),
                )
            )
        return verdict.Check(subject=f"horizon {moment:g}", groups=tuple(found))

    def claim(
        self, curve: Any, times: Any = None, level: float = verdict.LEVEL
    ) -> verdict.Claim:
        """Tests predicted event-free probabilities at each horizon.

        Args:
            curve: Predicted event-free probability, one column per horizon.
            times: The horizons of the columns; `quartiles()` when None, and
                `curve` must then have been read at those.
            level: Family-wise size of the tests.

        Returns:
            The survival claim, one check per horizon.

        Raises:
            InputError: If the shapes disagree or a probability is outside
                `[0, 1]`.
        """
        moments = (
            self.quartiles()
            if times is None
            else verdict.Values(raw=times, name="times").vector()
        )
        matrix = verdict.Values(raw=curve, name="survival").probabilities()
        if matrix.shape != (len(self.duration), len(moments)):
            raise errors.InputError(
                "survival needs one row per duration and one column per horizon"
            )
        checks = tuple(
            self.horizon(matrix[:, j], float(moment))
            for j, moment in enumerate(moments)
        )
        return verdict.Claim(
            task=tasks.Task.SURVIVAL,
            statement=verdict.STATEMENTS[tasks.Task.SURVIVAL],
            checks=checks,
            level=level,
        )
