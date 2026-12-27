"""Golden outputs of the comparison, fairness-repair and gating helpers."""

import numpy
import pandas
from sklearn import linear_model

from scmle.contracts import evaluation
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.evaluation import balance
from scmle.evaluation import comparison
from scmle.evaluation import criteria
from scmle.evaluation import fit_health
from scmle.evaluation import metrics
from scmle.evaluation import mitigation
from scmle.evaluation import policies
from scmle.evaluation import resources
from scmle.evaluation import reweighing
from scmle.evaluation import selection
from scmle.evaluation import task_gate
import scmle.models.registry


class Trials:
    """Successful trials with fixed scores."""

    @staticmethod
    def make(
        name,
        score,
        strategy=experiments.DEFAULT_STRATEGY,
        folds=(),
        training=(),
    ):
        return experiments.Trial(
            f"t_{name}_{strategy}",
            name,
            experiments.Termination.OK,
            "m",
            score=score,
            strategy=strategy,
            folds=list(folds),
            training=list(training),
        )


class TestComparison:
    def test_pair(self, golden):
        first = [0.81, 0.79, 0.84, 0.80, 0.82]
        second = [0.78, 0.80, 0.79, 0.77, 0.81]
        golden.check(
            "comparison",
            {
                "plain": comparison.Comparison.pair(first, second),
                "rope": comparison.Comparison.pair(first, second, rope=0.01),
                "correlated": comparison.Comparison.pair(
                    first, second, correlation=0.5
                ),
                "equal": comparison.Comparison.pair(first, first),
                "short": golden.attempt(
                    comparison.Comparison.pair, [0.1, 0.2], [0.1, 0.3]
                ),
            },
        )


class TestReweighing:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(20)
        groups = pandas.Series(rng.choice(["a", "b", "c"], size=60))
        labels = pandas.Series(
            (rng.random(60) < numpy.where(groups == "a", 0.7, 0.3)).astype(int)
        )
        golden.check(
            "reweighing",
            {
                "bins": [
                    reweighing.Reweighing.bins(r)
                    for r in (1, 10, 50, 200, 5000)
                ],
                "discretise": reweighing.Reweighing.discretise(
                    pandas.Series(rng.normal(size=40))
                ),
                "weigh": reweighing.Reweighing(
                    groups=groups, labels=labels
                ).weigh(),
            },
        )


class TestMitigation:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(21)
        rows = 400
        groups = pandas.Series(rng.choice(["a", "b"], size=rows))
        shift = numpy.where(groups == "a", 0.15, -0.1)
        probabilities = numpy.clip(rng.random(rows) * 0.8 + shift, 0, 1)
        actual = rng.random(rows) < probabilities
        flagged = probabilities >= 0.5
        found = {}
        for criterion in mitigation.CRITERIA:
            found[criterion] = {
                "rates": mitigation.Rate.of(criterion, groups, actual).rates(
                    flagged
                ),
                "gap": mitigation.Rate.of(criterion, groups, actual).gap(
                    flagged
                ),
                "cutoffs": mitigation.Rate.of(
                    criterion, groups, actual
                ).cutoffs(probabilities, 0.5),
                "judge": mitigation.Mitigation.judge(
                    probabilities,
                    groups,
                    actual,
                    "g",
                    criterion,
                    0.5,
                    0.02,
                    0.5,
                    0.05,
                ),
                "untriggered": mitigation.Mitigation.judge(
                    probabilities,
                    groups,
                    actual,
                    "g",
                    criterion,
                    0.5,
                    0.9,
                    0.5,
                    0.05,
                ),
            }
        golden.check("mitigation", found)


class TestBalance:
    def test_randomisation(self, golden):
        rng = numpy.random.default_rng(22)
        features = pandas.DataFrame(
            {
                "a": rng.normal(size=80),
                "b": rng.normal(size=80),
                "c": rng.choice(["x", "y"], size=80),
            }
        )
        features.loc[::9, "b"] = numpy.nan
        fair = rng.integers(0, 2, size=80)
        biased = (features.a > 0).astype(int).to_numpy()
        golden.check(
            "balance",
            {
                "impute": balance.Balance(
                    features=features, treatment=fair
                ).impute(),
                "contrast": balance.Balance.contrast(
                    fair,
                    balance.Balance(features=features, treatment=fair).impute(),
                ),
                "random": balance.Balance(
                    features=features, treatment=fair, permutations=99
                ).test(),
                "biased": balance.Balance(
                    features=features, treatment=biased, seed=1, permutations=99
                ).test(),
                "empty": golden.attempt(
                    balance.Balance(
                        features=features[["c"]],
                        treatment=fair,
                        permutations=19,
                    ).test
                ),
            },
        )


class TestHealth:
    def test_assess(self, golden):
        golden.check(
            "fithealth",
            {
                "healthy": fit_health.Health.assess(
                    [0.82, 0.83, 0.81], [0.80, 0.81, 0.79], 0.5
                ),
                "overfit": fit_health.Health.assess(
                    [0.99, 0.99, 0.99], [0.70, 0.72, 0.69], 0.5
                ),
                "underfit": fit_health.Health.assess(
                    [0.51, 0.52, 0.50], [0.50, 0.51, 0.50], 0.5
                ),
                "unstable": fit_health.Health.assess(
                    [0.9, 0.8, 0.95], [0.9, 0.4, 0.85], 0.5
                ),
            },
        )

    def test_sanity(self, golden):
        baseline = Trials.make("dummy", 0.5, folds=[0.5, 0.52, 0.48])
        good = Trials.make(
            "ridge", 0.8, folds=[0.8, 0.79, 0.81], training=[0.85, 0.84, 0.86]
        )
        bare = Trials.make("lasso", 0.8)
        golden.check(
            "fitsanity",
            {
                "greater": fit_health.Health.sanity(
                    good, [baseline, good], True
                ),
                "lower": fit_health.Health.sanity(
                    good, [baseline, good], False
                ),
                "nobaseline": fit_health.Health.sanity(good, [good], True),
                "noscores": fit_health.Health.sanity(
                    bare, [baseline, bare], True
                ),
            },
        )


class TestCriteria:
    def test_check(self, golden):
        achieved = {"roc_auc": 0.81, "log_loss": 0.45, "accuracy": 0.7}
        results = criteria.Criterion.check(
            {"roc_auc": 0.8, "log_loss": 0.4, "accuracy": 0.75}, achieved
        )
        golden.check(
            "criteria",
            {
                "results": results,
                "fields": [
                    [r.metric, r.required, r.achieved, r.direction, r.met]
                    for r in results
                ],
                "unknown": golden.attempt(
                    criteria.Criterion.check, {"rmse": 1.0}, achieved
                ),
            },
        )


class TestPolicies:
    def test_derive(self, golden):
        policy = policies.Policy(
            task=tasks.Task.BINARY,
            metric="roc_auc",
            greater=True,
            criteria={"roc_auc": 0.8},
        ).derive()
        golden.check(
            "policies",
            {
                "derived": policy,
                "regression": policies.Policy(
                    task=tasks.Task.REGRESSION,
                    metric="rmse",
                    greater=False,
                    criteria={"rmse": 2.0, "mae": 1.5},
                ).derive(),
                "none": policies.Policy(
                    task=tasks.Task.BINARY,
                    metric="roc_auc",
                    greater=True,
                    criteria={},
                ).derive(),
                "unknown": golden.attempt(
                    policies.Policy(
                        task=tasks.Task.BINARY,
                        metric="roc_auc",
                        greater=True,
                        criteria={"goldennothing": 1.0},
                    ).derive
                ),
                "release": policies.Policy.release(
                    [
                        evaluation.Hurdle(
                            metric="rmse",
                            direction=evaluation.Orientation.MINIMIZE,
                            threshold=2.0,
                        )
                    ]
                ),
            },
        )


class TestTaskGate:
    def test_functions(self, golden):
        gate = task_gate.Gate.load()
        golden.check(
            "taskgate",
            {
                "load": gate.records,
                "status": {t.value: gate.status(t) for t in tasks.Task},
                "cap": {
                    t.value: {
                        tier: gate.cap(t, tier)
                        for tier in ("confirmed", "provisional", "unverified")
                    }
                    for t in tasks.Task
                },
            },
        )


class TestResources:
    def test_constraints(self, golden):
        usage = resources.Usage(
            size=12.5, latency=8.0, timed=50, machine="test"
        )
        strict = resources.Constraints(size=10.0, latency=10.0, headroom=2.0)
        loose = resources.Constraints(size=100.0)
        golden.check(
            "resources",
            {
                "usage": usage,
                "strictactive": strict.active,
                "strict": strict.violations(usage),
                "looseactive": loose.active,
                "loose": loose.violations(usage),
                "idle": resources.Constraints().active,
            },
        )

    def test_measure(self, golden):
        rng = numpy.random.default_rng(23)
        features = pandas.DataFrame({"a": rng.normal(size=30)})
        model = linear_model.LinearRegression().fit(features, features.a * 2)
        usage = resources.Usage.measure(model, features, rows=5)
        golden.check(
            "resourcesmeasure",
            {
                "timed": usage.timed,
                "positive": [usage.size > 0, usage.latency >= 0],
                "keys": sorted(usage.encode()),
            },
        )


class TestSelection:
    def test_averager(self, golden):
        registry = scmle.models.registry.Catalog.stock()
        trials = [
            Trials.make("random_forest", 0.81, folds=[0.8, 0.82, 0.81]),
            Trials.make(
                "logistic_regression", 0.805, folds=[0.81, 0.80, 0.805]
            ),
            Trials.make("dummy", 0.5, folds=[0.5, 0.5, 0.5]),
            Trials.make("decision_tree", 0.70, folds=[0.6, 0.8, 0.7]),
        ]
        auc = metrics.CATALOG.metrics["roc_auc"]
        rules = {
            "default": None,
            "tolerance": tasks.Selection(tolerance=0.01),
            "standard": tasks.Selection(uncertainty="one_standard_error"),
            "bayesian": tasks.Selection(uncertainty="bayesian"),
            "variance": tasks.Selection(
                tolerance=0.01, tiebreaker="lower_variance"
            ),
        }
        found = {}
        for name, rule in rules.items():
            policy = selection.Averager(rule)
            found[name] = {
                "description": policy.description,
                "rank": [t.model for t in policy.rank(trials, auc, registry)],
                "select": policy.select(trials, auc, registry).model,
                "equivalent": policy.uncertainty.equivalent(
                    trials[0], trials[1], 1
                ),
            }
        golden.check("selection", found)
