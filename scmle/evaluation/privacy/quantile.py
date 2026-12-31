"""G6: the quantile-regression membership attack, FPR controlled by design.

`Quantile` reuses `membership.Attack` (the signal, the development rows,
the bootstrapped AUC and the TPR at `fpr`) but decides on the TPR at 1% FPR
with its Clopper-Pearson interval, the statistic the privacy release gate
reads for G6 (plan/research/ml_testing.md sections 2.7 and 3.2).
"""

import logging
from typing import ClassVar

import numpy
from sklearn import ensemble

from scmle.contracts import records
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import separation

logger = logging.getLogger(__name__)


class Quantile(membership.Attack):
    """G6: quantile-regression membership attack, FPR controlled by design.

    A gradient-boosted quantile regressor learns q(x), the (1 - `fpr`)
    quantile of the non-member signal given the features, on half the
    non-members; the attack score is the signal minus q(x), on the members
    and the other non-members (section 2.7, G6; Bertran et al. [111]).
    One extra fit, so it runs by default. The deciding statistic is the
    TPR at `fpr` with its Clopper-Pearson interval (what the privacy
    release gate holds to `ratio` x `fpr`); the AUC is reported in
    `detail`. Scoring half the non-members, it needs 2 x `resolution` /
    `fpr` evaluation rows.

    Attributes:
        rounds: Boosting iterations, 100 (scikit-learn's default for
            HistGradientBoostingRegressor).
        share: Share of the non-members q(x) is fitted on, 0.5 (the rest
            score the attack, so no non-member is reused).
    """

    variables = ("leak",)
    name = "quantile_membership"
    ids = ("G6",)
    cost = verdict.Cost.CHEAP
    citations = ("[111]",)
    rounds: ClassVar[int] = 100
    share: ClassVar[float] = 0.5

    def attack(self, inputs: diagnostics.Input) -> separation.Membership:
        """Fits q(x) on half the non-members and scores the rest.

        Args:
            inputs: The fitted model and its data.

        Returns:
            Signal minus q(x) of the members and the held-out non-members.
        """
        reference, labels = self.development(inputs)
        signal = self.signal(inputs)
        columns = self.numeric(inputs)
        rng = numpy.random.default_rng(inputs.seed)
        outside = signal.score(inputs.features, inputs.target)
        fit = rng.random(len(outside)) < self.share
        model = ensemble.HistGradientBoostingRegressor(
            loss="quantile",
            quantile=1.0 - self.fpr,
            max_iter=self.rounds,
            random_state=inputs.seed,
        )
        frame = inputs.features[columns].astype(float)
        model.fit(frame[fit], outside[fit])
        inside = signal.score(reference, labels)
        bound = model.predict(reference[columns].astype(float))
        return separation.Membership.of(
            inside - bound, outside[~fit] - model.predict(frame[~fit])
        )

    def conclude(
        self,
        interval: probe.Interval,
        rate: probe.Interval | None,
        bar: float,
        detail: records.Layout,
    ) -> verdict.Verdict:
        """Holds the TPR at `fpr` to its bar: G6's statistic is the TPR.

        The AUC and its interval are reported beside it, so the privacy
        release gate reads the TPR at 1% FPR from `statistic`, `low` and
        `high`.

        Args:
            interval: The bootstrapped attack AUC (reported).
            rate: The TPR at `fpr`, None when unresolved.
            bar: The TPR bar, `multiple` x the achieved FPR.
            detail: The verdict detail.

        Returns:
            Unassessable when too few non-members resolve `fpr`; truncated
            when the deadline cut the AUC bootstrap; else fail when the
            TPR's lower bound exceeds the bar, pass otherwise.
        """
        merged = {
            **detail,
            **interval.counts(),
            "auc": {
                "estimate": interval.estimate,
                "low": interval.low,
                "high": interval.high,
            },
        }
        if rate is None:
            return self.refuse(str(detail["tpr"]), merged)
        threshold = verdict.Ceiling(name="tpr", value=bar)
        if interval.truncated:
            return self.truncate(
                done=interval.attempted,
                planned=interval.planned,
                statistic=rate.estimate,
                low=rate.low,
                high=rate.high,
                threshold=threshold,
                detail=merged,
            )
        return self.decide(rate, threshold, merged)
