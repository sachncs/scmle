"""Selective prediction: does the model's confidence rank its own errors?

A model that abstains on its least confident rows should make fewer
errors on the rows it keeps. The risk-coverage curve plots the error rate
of the kept rows against the share kept, most confident first; its area
(AURC) is the error rate a random ordering would also reach on average,
less whatever the confidence ranks correctly, and E-AURC is its excess
over the best possible ordering (Geifman and El-Yaniv; ml_testing.md
[193]).

`Selective` (J11) reports AURC and E-AURC as point values and decides the
gain over a random ordering, error rate minus AURC, by its bootstrap
interval: a confidence that ranks errors first (anti-informative) fails.
"""

import dataclasses
import logging
from typing import ClassVar
from typing import Self

import numpy

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ranking:
    """Errors ordered by confidence, most confident first.

    Attributes:
        missed: 1.0 where the row's prediction is wrong, most confident
            row first (ties in a seeded random order).
    """

    missed: numpy.ndarray

    @classmethod
    def order(
        cls, confidence: numpy.ndarray, missed: numpy.ndarray, seed: int
    ) -> Self:
        """Orders rows by confidence, breaking ties at random.

        Args:
            confidence: Each row's confidence.
            missed: Whether each row's prediction is wrong.
            seed: Seed of the tie-break.

        Returns:
            The ordered errors.
        """
        noise = numpy.random.default_rng(seed).random(len(confidence))
        ranks = numpy.lexsort((noise, -numpy.asarray(confidence, float)))
        return cls(missed=numpy.asarray(missed, dtype=float)[ranks])

    def area(self) -> float:
        """AURC: the mean error rate of the kept rows over every coverage.

        Returns:
            The area under the risk-coverage curve.
        """
        kept = numpy.arange(1, len(self.missed) + 1)
        return float(numpy.mean(numpy.cumsum(self.missed) / kept))

    def optimum(self) -> float:
        """The AURC of the best ordering: every error kept last.

        Returns:
            The smallest attainable area for this many errors.
        """
        best = numpy.sort(self.missed)
        kept = numpy.arange(1, len(best) + 1)
        return float(numpy.mean(numpy.cumsum(best) / kept))

    def gain(self) -> float:
        """The error rate less AURC: what the confidence ranks right.

        A random ordering has expected AURC equal to the error rate, so
        the gain is zero for an uninformative confidence and negative for
        one that ranks errors first.

        Returns:
            The gain.
        """
        return float(numpy.mean(self.missed)) - self.area()


class Selective(probe.Probabilistic):
    """J11: AURC, E-AURC and the gain of confidence over a random order.

    The confidence is the top-label probability and an error a wrong top
    label. The verdict fails when the gain's bootstrap interval lies below
    `gain`: the confidence ranks errors ahead of correct rows, so
    abstaining on low confidence would keep the errors. Cites [193].

    Attributes:
        gain: Floor on error rate minus AURC, 0.0 (a random ordering's
            expected gain; ml_testing.md 2.10, anti-informative confidence
            fails).
    """

    name = "selective_prediction"
    ids = ("J11",)
    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    citations = ("[193]",)
    tasks = diagnostics.CLASSIFICATION
    rowcost = 2e-6
    units = 2
    gain: ClassVar[float] = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the risk-coverage curve and decides the gain.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict against `gain`.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        confidence = matrix.max(axis=1)
        missed = (classes[matrix.argmax(axis=1)] != inputs.target).to_numpy()
        ranking = Ranking.order(confidence, missed, inputs.seed)
        detail = {
            "aurc": ranking.area(),
            "excess": ranking.area() - ranking.optimum(),
            "error": float(missed.mean()),
        }
        interval = probe.Interval.resample(
            inputs,
            lambda positions: Ranking.order(
                confidence[positions], missed[positions], inputs.seed
            ).gain(),
        )
        return self.decide(
            interval, verdict.Floor(name="gain", value=self.gain), detail
        )
