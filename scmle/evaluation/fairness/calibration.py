"""Calibration within groups (C27), from AIF360 counts."""

import logging
from typing import ClassVar

import numpy

from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import scores
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Calibration(scores.Generalized):
    """C27: calibration within groups, each group's calibration in the large.

    Catalogue C27 [44]. AIF360 has no calibration metric (decision L3
    names the gap), so the statistic is composed from AIF360 counts: for
    each group of each comparison, the base rate minus the mean score (the
    calibration intercept on the probability scale), where the mean score
    is (generalized true positives + generalized false positives) / rows.
    The bound is simultaneous over the groups (`audit.Gap.simultaneous`), so it
    fails when some group's miscalibration is shown above the bar. It is a
    detection test with a practical floor, so the three-way rule does not
    apply (`strict` False). The per-group Spiegelhalter test and slope are
    not computed in R1. Threshold: `calibration` = 0.02 (ceiling), the
    calibration gate's `ece` floor (section 3.2: the practical floor above
    estimator bias at n >= 1000, per [178]).
    """

    name = "fairness_calibration"
    ids = ("C27",)
    citations = ("[44]",)
    cost = verdict.Cost.CHEAP
    strict = False
    calibration: ClassVar[float] = 0.02

    def misses(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[float]:
        """Base rate minus mean score of each group of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The unprivileged group's, then the privileged group's.
        """
        metric = bridge.metric(attribute)
        found = []
        for side in (False, True):
            scores = metric.num_generalized_true_positives(
                privileged=side
            ) + metric.num_generalized_false_positives(privileged=side)
            mean = scores / metric.num_instances(privileged=side)
            found.append(metric.base_rate(privileged=side) - mean)
        return found

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """The larger |miss| of the two groups of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            max |base rate - mean score| over the groups.
        """
        return float(max(map(abs, self.misses(bridge, attribute))))

    def vector(
        self, panel: dataset.Panel, positions: numpy.ndarray
    ) -> numpy.ndarray:
        """Every group's signed miss on some rows.

        Args:
            panel: The panel on all rows.
            positions: Zero-based row positions.

        Returns:
            Two values per comparison.
        """
        part = panel.subset(positions)
        values = [self.misses(bridge, item) for bridge, item in part.pairs()]
        return numpy.array(values, dtype=float).ravel()

    def worst(self, values: numpy.ndarray) -> float:
        """The largest |miss|.

        Args:
            values: Signed misses.

        Returns:
            max |value|.
        """
        return float(numpy.max(numpy.abs(values)))

    def conclude(
        self, recorder: audit.Recorder, interval: probe.Interval
    ) -> probe.Interval:
        """The simultaneous bound over the groups.

        Args:
            recorder: The signed misses.
            interval: The percentile interval of the worst.

        Returns:
            `audit.Gap.simultaneous`.
        """
        return self.simultaneous(recorder, interval)

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """Positives and rows by group (the outcome the scores predict).

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            One comparison's counts.
        """
        return self.outcomes(bridge, attribute)

    def threshold(self) -> verdict.Threshold:
        """The `calibration` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="calibration", value=self.calibration)
