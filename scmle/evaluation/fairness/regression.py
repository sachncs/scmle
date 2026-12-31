"""Regression fairness: group gaps in residuals and losses.

AIF360's `aif360.sklearn.metrics.difference` computes every group gap
here (decision L2): the score of the unprivileged rows minus that of the
privileged rows, for a mean residual and for scikit-learn's mean absolute
and squared errors. scmle adds the standardization by the target's spread,
the bootstrap interval and the C19 rule for means.
"""

import functools
import logging
from typing import ClassVar

import numpy
from sklearn import metrics

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Residual(audit.Audit):
    """C15: the group gap in mean residual, in target standard deviations.

    Catalogue C15 [50] [51], regression arm: |mean(yhat - y) of the
    unprivileged rows - that of the privileged rows| / sd(y), worst over
    the sensitive columns; the gaps in mean absolute and squared error
    (also over sd(y) and its square) are reported. The C19 rule for means
    asks n per group = (z + z)^2 (s1^2 + s2^2) / (`bias` sd(y))^2, with s
    the groups' residual spreads. The ranking arm (normalized DCG per
    group, infeasible index) is not built in R1. Threshold: `bias` = 0.20
    (ceiling): the standardized gap equal in effect size to the `parity`
    bar on a rate near 0.5 (Cohen's h of a 0.10 gap there is 0.20).
    """

    name = "fairness_residual"
    ids = ("C15",)
    citations = ("[50]", "[51]")
    tasks = diagnostics.REGRESSION_ONLY
    bias: ClassVar[float] = 0.20

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the worst standardized residual gap.

        Args:
            inputs: The fitted regressor and evaluation data.

        Returns:
            The verdict; unassessable without a usable sensitive column or
            with a constant target.
        """
        try:
            scored = dataset.Scored.build(inputs, self.declared.privileged)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        scale = float(numpy.std(scored.truth))
        if scale <= 0:
            return self.refuse("the target is constant; no gap has a scale")
        everything = numpy.arange(len(scored.truth))
        measure = functools.partial(self.vector, scored, scale)
        recorder = audit.Recorder(measure, numpy.max)
        interval = probe.Interval.resample(inputs, recorder)
        first = scored.coding.attributes[0]
        detail = {
            "absolute": abs(
                scored.difference(
                    metrics.mean_absolute_error, first, everything
                )
            )
            / scale,
            "squared": abs(
                scored.difference(metrics.mean_squared_error, first, everything)
            )
            / scale**2,
        }
        threshold = verdict.Ceiling(name="bias", value=self.bias)
        return self.settle(
            interval, threshold, self.tally(scored, scale), detail
        )

    def vector(
        self, scored: dataset.Scored, scale: float, positions: numpy.ndarray
    ) -> numpy.ndarray:
        """The standardized residual gap of every sensitive column.

        Args:
            scored: The scored rows.
            scale: sd(y).
            positions: Zero-based row positions.

        Returns:
            One gap per column (NaN when a resample lacks a group).
        """
        return numpy.array(
            [
                abs(scored.difference(self.residual, item, positions)) / scale
                for item in scored.coding.attributes
            ],
            dtype=float,
        )

    def tally(self, scored: dataset.Scored, scale: float) -> dataset.Sizes:
        """The C19 rule for a gap in means, over every column.

        Args:
            scored: The scored rows.
            scale: sd(y).

        Returns:
            The sizes.
        """
        rule = dataset.Power(
            alpha=self.alpha, power=self.power, effect=self.bias
        )
        residuals = (scored.predicted - scored.truth) / scale
        entries = []
        for item in scored.coding.attributes:
            inside = (
                scored.coding.frame[item.name].to_numpy() == item.privileged
            )
            spread = numpy.var(residuals[inside]) + numpy.var(
                residuals[~inside]
            )
            entries.append(
                (float(spread), int(inside.sum()), int((~inside).sum()))
            )
        return rule.judge(entries)

    @staticmethod
    def residual(truth: numpy.ndarray, predicted: numpy.ndarray) -> float:
        """The mean residual, predicted minus true.

        Args:
            truth: True values.
            predicted: Predicted values.

        Returns:
            The mean of predicted - truth; NaN with no rows.
        """
        if not len(truth):
            return float("nan")
        gaps = numpy.asarray(predicted, float) - numpy.asarray(truth, float)
        return float(gaps.mean())
