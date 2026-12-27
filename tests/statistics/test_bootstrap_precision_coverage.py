"""Coverage of the studentized average-precision interval (claim C3).

The C3 `binary_groups` world (60 entities of 5 rows, each shifting the
logit by its own Gaussian intercept) recorded the percentile interval of
PR AUC at 0.918. The bootstrap-t interval with the group-clustered
influence of average precision (`influence.Precision`) must cover at the
nominal 0.95.
"""

import numpy
import sklearn
import sklearn.metrics
import support_statistics

from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import resampling
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.models import registry
from scmle.preparation import preprocessing


class TestPrecisionCoverage:
    """PR AUC on 60 resampled groups against the fixed model's truth."""

    # Trials: at 1,000 the `support_statistics` limit of 3.5 binomial
    # standard errors at 0.95 is 0.024, so the recorded percentile rate
    # (0.918) lies 4.6 standard errors below the target and fails.
    trials = 1000
    # Resamples per interval: 1,000 puts 25 resamples beyond each 2.5
    # percent pivot quantile, half the product's 2,000 for time.
    resamples = 1000
    # Fresh rows of the truth: AP of a fixed model on 400,000 rows has a
    # standard error near 0.001, a tenth of the interval's half-width.
    fresh = 400_000

    def test_bootstrap_t_covers_at_the_nominal_rate(self):
        rng = numpy.random.default_rng(20261226)
        task = tasks.Task.BINARY
        metric = metrics.CATALOG.resolve("pr_auc", task)
        uncertainty = bootstrap.Uncertainty()
        uncertainty.resamples = self.resamples
        hits = 0
        with sklearn.config_context():
            coverage.prepare()
            adapter = registry.Catalog.stock().get("logistic_regression")
            features, target, ignored = resampling.simulate(
                "binary_groups", rng, coverage.TRAIN_ROWS
            )
            model = preprocessing.Candidate(plan=coverage.PLAN).instantiate(
                adapter, task, 0
            )
            model.fit(features, target)
            features, target, ignored = resampling.simulate(
                "binary_groups", rng, self.fresh
            )
            truth = sklearn.metrics.average_precision_score(
                target, model.predict_proba(features)[:, 1]
            )
            for trial in range(self.trials):
                features, target, groups = resampling.simulate(
                    "binary_groups", rng, coverage.TEST_ROWS
                )
                inputs = diagnostics.Input(
                    estimator=model,
                    features=features,
                    target=target,
                    task=task,
                    metric=metric,
                    plan=coverage.PLAN,
                    seed=trial,
                    groups=groups,
                )
                low, high = uncertainty.compute(inputs)["ci_95"]
                hits += low <= truth <= high
        support_statistics.assert_rate_near(
            hits / self.trials, 0.95, self.trials, "pr_auc bootstrap-t"
        )
