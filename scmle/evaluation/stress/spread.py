"""Underspecification under stress: seed refits that part ways (I12).

Refits that differ only in their seed score alike on data like the
development rows yet can part ways under stress, when each relies on a
different one of several redundant features (D'Amour et al. [11]).
`Spread` compares the seed variance of the metric on stressed evaluation
rows with its seed variance on the clean rows.
"""

import logging
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import underspecification
from scmle.evaluation.stress import corruption

logger = logging.getLogger(__name__)


class Spread(probe.Probe):
    """I12: seed refits whose scores spread under stress.

    The candidate is refitted `refits` times with its seed parameters set
    to `inputs.seed + k` (`underspecification.Refits`) and each refit is
    scored by the primary metric on the evaluation rows and on a stressed
    copy of them: Gaussian noise of 0.1 `severity` standard deviations on
    every numeric column (`corruption.Gaussian`, the I6 noise at its
    middle severity). The statistic is the one-sided F-test p-value of
    the stressed seed variance over the clean seed variance with
    (`refits` - 1, `refits` - 1) degrees of freedom, held to `alpha`;
    the variance ratio and the mean pairwise disagreement of the refits'
    stressed predictions (churn) are reported beside it. Opt-in group
    `shift`. Catalogue id I12, references [11] [1] of ml_testing.md.

    Attributes:
        refits: Seed refits, 20. Derivation: the M >= 20 of the I12 row
            of ml_testing.md section 2.9; an F-test with (19, 19) degrees
            of freedom detects a variance ratio of 3.2 at size 0.05 with
            power 0.8.
        severity: Noise severity, 3. Derivation: the middle of the I6
            severities 1, 3 and 5 (0.3 standard deviations).
        alpha: Floor on the p-value, 0.05. Derivation: the per-test size
            of ml_testing.md section 0.
        resolution: Seed deviations of the metric below 1e-9 count as
            zero. Derivation: a metric summed over a few thousand rows in
            float64 carries round-off near 1e-13 of its scale (refits that
            agree to the last bit still differ there); 1e-9 is four orders
            above it and far below any seed effect worth reporting.
    """

    name = "shift_underspecification"
    ids = ("I12",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.OPTIN
    citations = ("[11]", "[1]")
    tasks = tasks.STANDARD_TASKS
    refits: ClassVar[int] = 20
    severity: ClassVar[int] = 3
    alpha: ClassVar[float] = 0.05
    resolution: ClassVar[float] = 1e-9
    passes = 3.0 * refits
    units = refits

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits across seeds and compares the stressed and clean spread.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when the F-test p-value is below `alpha`, pass otherwise;
            unassessable when the model cannot be refitted, has no seed,
            or its refits score identically clean and stressed; truncated
            when the deadline cut the refits.
        """
        refits = underspecification.Refits(inputs=inputs)
        reason = refits.refusal()
        if reason is not None:
            return self.refuse(reason)
        names = refits.seeds()
        if not names:
            return self.refuse(
                "the model declares no random_state: its seed variance is "
                "not defined"
            )
        stressed = corruption.Gaussian.grade(self.severity).corrupt(
            inputs.features, inputs, numpy.random.default_rng(inputs.seed)
        )
        sign = 1.0 if inputs.metric.maximize else -1.0
        clean: list[float] = []
        stress: list[float] = []
        predictions: list[numpy.ndarray] = []
        for k in range(self.refits):
            late = self.cutoff(inputs, done=k, planned=self.refits)
            if late is not None:
                return late
            model = refits.fit(dict.fromkeys(names, inputs.seed + k))
            clean.append(refits.gain(model))
            stress.append(
                sign
                * inputs.metric.score(
                    model, stressed, inputs.target, inputs.positive
                )
            )
            predictions.append(numpy.asarray(model.predict(stressed)))
        return self.test(inputs, clean, stress, predictions)

    def test(
        self,
        inputs: diagnostics.Input,
        clean: list[float],
        stress: list[float],
        predictions: list[numpy.ndarray],
    ) -> verdict.Verdict:
        """The F-test of the stressed over the clean seed variance.

        Args:
            inputs: The evaluation data, for the churn.
            clean: Each refit's clean metric, larger is better.
            stress: Each refit's stressed metric, larger is better.
            predictions: Each refit's stressed predictions.

        Returns:
            The decision on the p-value; unassessable when neither
            deviation reaches `resolution`. A zero clean variance with a
            positive stressed one gives an infinite ratio and a p-value
            of 0.
        """
        inner = float(numpy.var(clean, ddof=1))
        outer = float(numpy.var(stress, ddof=1))
        if inner**0.5 < self.resolution:
            inner = 0.0
        if outer**0.5 < self.resolution:
            outer = 0.0
        if inner == 0.0 and outer == 0.0:
            return self.refuse(
                "the seed refits score identically, clean and stressed: "
                "the seed changes nothing"
            )
        freedom = len(clean) - 1
        ratio = outer / inner if inner > 0.0 else float("inf")
        pvalue = float(stats.f.sf(ratio, freedom, freedom))
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            verdict.Floor(name="alpha", value=self.alpha),
            {
                "ratio": ratio if inner > 0.0 else None,
                "clean": inner**0.5,
                "stressed": outer**0.5,
                "churn": underspecification.Seeds.disagreement(
                    inputs, predictions
                ),
                "severity": self.severity,
            },
        )
