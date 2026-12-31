"""Survival calibration of predicted curves (J7).

`Horizon` tests a survival model's predicted curves two ways: survival
D-calibration over ten bins with censored rows spread, and 1-calibration
at the median event time (`hazard.Hazard.horizon`), Bonferroni-combined.
"""

import logging
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import hazard
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Horizon(probe.Probe):
    """J7: survival D-calibration and 1-calibration at the median horizon.

    D-calibration (Haider et al.; ml_testing.md [187]): under a calibrated
    model the predicted survival at each row's event time is uniform, so
    its ten-bin histogram (a censored row's mass spread uniformly below
    its survival at censoring) is tested against uniform by chi-square.
    1-calibration compares predicted and Kaplan-Meier survival at the
    median event time within risk groups (`hazard.Hazard.horizon`). The
    two p-values are Bonferroni-combined and the verdict fails when the
    combined p is below `alpha`.

    Attributes:
        bins: D-calibration bins, 10 ([187]).
        alpha: Size of the combined test, 0.05 (ml_testing.md section 0).
        most: Rows read for D-calibration, 2000: the survival matrix at
            every row's own time is rows squared, 4 million cells here.
    """

    name = "calibration_survival"
    ids = ("J7",)
    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    citations = ("[187]",)
    tasks = frozenset({tasks.Task.SURVIVAL})
    passes = 3.0
    bins: ClassVar[int] = 10
    alpha: ClassVar[float] = 0.05
    most: ClassVar[int] = 2000

    def spread(self, survival: numpy.ndarray, event: numpy.ndarray) -> float:
        """The D-calibration chi-square p-value.

        Args:
            survival: Predicted survival at each row's own time.
            event: Whether each row's event was observed.

        Returns:
            The upper chi-square tail with `bins - 1` degrees of freedom.
        """
        edges = numpy.linspace(0.0, 1.0, self.bins + 1)
        level = numpy.clip(survival, 0.0, 1.0)[:, None]
        low, high = edges[None, :-1], edges[None, 1:]
        inside = ((level >= low) & (level < high)) | (
            (level == 1.0) & (high == 1.0)
        )
        overlap = numpy.clip(numpy.minimum(high, level) - low, 0.0, None)
        censored = numpy.where(
            level > 0, overlap / numpy.maximum(level, 1e-12), low == 0.0
        )
        mass = numpy.where(event[:, None], inside, censored).sum(axis=0)
        expected = len(survival) / self.bins
        statistic = float(numpy.sum((mass - expected) ** 2 / expected))
        return float(stats.chi2.sf(statistic, self.bins - 1))

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests the predicted survival curves.

        Args:
            inputs: A fitted survival estimator (`event_column`,
                `predict_survival`) and its evaluation rows; the target is
                the follow-up time.

        Returns:
            The verdict against `alpha`, or unassessable without an event
            column or an observed event.
        """
        column = getattr(inputs.estimator, "event_column", None)
        if column is None or column not in inputs.features:
            return self.refuse("the survival estimator names no event column")
        follow = hazard.Hazard.observe(
            inputs.target, inputs.features[column].to_numpy(dtype=float)
        )
        seen = follow.event.astype(bool)
        if not seen.any():
            return self.refuse("no event observed in the evaluation rows")
        moment = float(numpy.median(follow.duration[seen]))
        curve = numpy.asarray(
            inputs.estimator.predict_survival(inputs.features, [moment])
        )[:, 0]
        check = follow.horizon(curve, moment)
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        rows = numpy.random.default_rng(inputs.seed).permutation(
            len(follow.duration)
        )[: self.most]
        own = numpy.diag(
            numpy.asarray(
                inputs.estimator.predict_survival(
                    inputs.features.iloc[rows], follow.duration[rows]
                )
            )
        )
        tests = [self.spread(own, seen[rows])]
        if check.tested:
            tests.append(check.pvalue)
        combined = min(1.0, len(tests) * min(tests))
        detail = {
            "dcalibration": tests[0],
            "horizon": moment,
            "onecalibration": check.pvalue if check.tested else None,
            "error": check.error if check.tested else None,
            "rows": len(rows),
        }
        return self.decide(
            probe.Interval(estimate=combined, low=combined, high=combined),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )
