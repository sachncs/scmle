"""Coverage of the studentized ranking-metric interval (claim C3).

The C3 ranking world (`targets`: 15 queries of 20 documents, the queries
given as groups) recorded the percentile interval of NDCG, MAP and
precision and recall at 10 at 0.908 to 0.917, the method's own
`P(|t_14| < 1.96 sqrt(14 / 15)) = 0.921`. The bootstrap-t interval over
whole queries (`influence.Queries`) must cover at the nominal 0.95.
"""

import numpy
import sklearn
import support_statistics

from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import targets
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics


class TestRankingCoverage:
    """The pooled coverage of the four liberal ranking metrics."""

    # The four metrics, run in turn so the pooled trials exercise each.
    names = ("ndcg", "map", "precision_at_10", "recall_at_10")
    # Trials: at 1,000 the `support_statistics` limit of 3.5 binomial
    # standard errors at 0.95 is 0.024, so the percentile rate (0.921
    # expected) lies 4.2 standard errors below the target and fails.
    trials = 1000
    # Resamples per interval: 1,000 puts 25 resamples beyond each 2.5
    # percent pivot quantile, half the product's 2,000 for time; fewer
    # make the ends noisy and the interval too narrow (500 measured 0.940
    # over 1,200 trials, 2,000 measured 0.945 to 0.958 per metric over
    # 800).
    resamples = 1000

    def test_bootstrap_t_covers_at_the_nominal_rate(self):
        rng = numpy.random.default_rng(20261226)
        task = tasks.Task.RANKING
        catalog = {n: metrics.CATALOG.resolve(n, task) for n in self.names}
        truths = {
            n: targets.truth(task, m, numpy.random.default_rng(1))
            for n, m in catalog.items()
        }
        uncertainty = bootstrap.Uncertainty()
        uncertainty.resamples = self.resamples
        hits = 0
        with sklearn.config_context():
            coverage.prepare()
            for trial in range(self.trials):
                name = self.names[trial % len(self.names)]
                features, target = targets.simulate(
                    task, rng, coverage.TEST_ROWS
                )
                inputs = diagnostics.Input(
                    estimator=targets.Predictor(task),
                    features=features,
                    target=target,
                    task=task,
                    metric=catalog[name],
                    plan=targets.plan(task),
                    seed=trial,
                    groups=features[targets.QUERY],
                )
                low, high = uncertainty.compute(inputs)["ci_95"]
                hits += low <= truths[name] <= high
        support_statistics.assert_rate_near(
            hits / self.trials, 0.95, self.trials, "ranking bootstrap-t"
        )
