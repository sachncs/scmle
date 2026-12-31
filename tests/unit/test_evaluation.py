"""Tests for the metric catalog and selection policy."""

import numpy
import pandas
import pytest
from sklearn import dummy

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.evaluation import metrics
from scmle.evaluation import selection
import scmle.models.registry


class TestEvaluation:
    """The evaluation tests."""

    def test_defaults_and_multiclass_alias(self):
        assert (
            metrics.CATALOG.resolve(None, tasks.Task.BINARY).name == "roc_auc"
        )
        assert (
            metrics.CATALOG.resolve(None, tasks.Task.REGRESSION).name == "rmse"
        )
        assert metrics.CATALOG.resolve(
            "roc_auc", tasks.Task.MULTICLASS
        ).name == ("roc_auc_ovr")

    def test_unknown_and_incompatible_metrics(self):
        with pytest.raises(errors.ConfigError, match="unknown"):
            metrics.CATALOG.resolve("nope", tasks.Task.BINARY)
        with pytest.raises(errors.ConfigError, match="not defined"):
            metrics.CATALOG.resolve("pr_auc", tasks.Task.MULTICLASS)

    def test_orientation_natural_units(self):
        assert metrics.CATALOG.metrics["rmse"].naturalise(-2.0) == 2.0
        assert metrics.CATALOG.metrics["roc_auc"].naturalise(0.8) == 0.8

    def test_evaluate_classification_and_regression(self):
        features = pandas.DataFrame({"a": numpy.arange(40.0)})
        labels = pandas.Series([0, 1] * 20)
        classifier = dummy.DummyClassifier(strategy="prior").fit(
            features, labels
        )
        scores = metrics.CATALOG.evaluate(
            classifier, features, labels, tasks.Task.BINARY
        )
        assert scores["roc_auc"] == 0.5
        assert scores["log_loss"] == pytest.approx(0.6931, abs=1e-3)
        values = pandas.Series(numpy.arange(40.0))
        regressor = dummy.DummyRegressor().fit(features, values)
        scores = metrics.CATALOG.evaluate(
            regressor, features, values, tasks.Task.REGRESSION
        )
        assert scores["rmse"] > 0 and scores["mae"] > 0
        assert scores["r2"] == pytest.approx(0.0, abs=1e-9)

    def test_evaluate_reports_nan_for_undefined_metric(self):
        features = pandas.DataFrame({"a": numpy.arange(40.0)})
        labels = pandas.Series([0, 1] * 20)
        classifier = dummy.DummyClassifier(strategy="prior").fit(
            features, labels
        )
        single_class = pandas.Series([1] * 40)
        scores = metrics.CATALOG.evaluate(
            classifier, features, single_class, tasks.Task.BINARY
        )
        assert numpy.isnan(scores["roc_auc"])

    @staticmethod
    def make_trial(name, score, status=experiments.Termination.OK):
        return experiments.Trial(f"t_{name}", name, status, "m", score=score)

    @pytest.fixture(scope="module")
    def registry(self):
        return scmle.models.registry.Catalog.stock()

    def test_best_mean_respects_orientation(self, registry):
        policy = selection.Averager()
        trials = [
            self.make_trial("decision_tree", 0.7),
            self.make_trial("random_forest", 0.9),
        ]
        higher = metrics.CATALOG.metrics["roc_auc"]
        lower = metrics.CATALOG.metrics["rmse"]
        assert policy.select(trials, higher, registry).model == "random_forest"
        assert policy.select(trials, lower, registry).model == "decision_tree"

    def test_ties_prefer_cheaper_model_and_baseline_excluded(self, registry):
        policy = selection.Averager()
        trials = [
            self.make_trial("random_forest", 0.8),
            self.make_trial("decision_tree", 0.8),
            self.make_trial("dummy", 0.99),
        ]
        winner = policy.select(
            trials, metrics.CATALOG.metrics["roc_auc"], registry
        )
        assert winner.model == "decision_tree"

    def test_baseline_selected_only_when_alone(self, registry):
        policy = selection.Averager()
        trials = [
            self.make_trial("dummy", 0.5),
            self.make_trial("ridge", 0.0, experiments.Termination.FAILED),
        ]
        winner = policy.select(
            trials, metrics.CATALOG.metrics["roc_auc"], registry
        )
        assert winner.model == "dummy"

    def test_all_failed_raises(self, registry):
        policy = selection.Averager()
        trials = [self.make_trial("ridge", 0.0, experiments.Termination.FAILED)]
        with pytest.raises(errors.ScmleError, match="all trials failed"):
            policy.select(trials, metrics.CATALOG.metrics["rmse"], registry)

    @staticmethod
    def string_problem():
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame({"a": rng.normal(size=200)})
        labels = pandas.Series(
            numpy.where(features.a + rng.normal(size=200) > 0, "true", "false")
        )
        return features, labels

    @pytest.mark.parametrize("name", ["pr_auc", "f1", "roc_auc"])
    def test_binary_metrics_work_with_string_labels(self, name):
        from sklearn import linear_model

        features, labels = self.string_problem()
        model = linear_model.LogisticRegression().fit(features, labels)
        metric = metrics.CATALOG.metrics[name]
        positive = metrics.Repertoire.positive(labels, tasks.Task.BINARY)
        assert positive == "true"
        score = metric.score(model, features, labels, positive)
        assert 0.6 < score <= 1.0

    def test_pr_auc_is_oriented_to_the_real_positive_class(self):
        from sklearn import linear_model

        features, labels = self.string_problem()
        model = linear_model.LogisticRegression().fit(features, labels)
        metric = metrics.CATALOG.metrics["pr_auc"]
        as_true = metric.score(model, features, labels, "true")
        as_false = metric.score(model, features, labels, "false")
        assert as_true != pytest.approx(as_false)

    def test_evaluate_reports_f1_for_string_labels_instead_of_nan(self):
        from sklearn import linear_model

        features, labels = self.string_problem()
        model = linear_model.LogisticRegression().fit(features, labels)
        scores = metrics.CATALOG.evaluate(
            model, features, labels, tasks.Task.BINARY
        )
        assert not any(numpy.isnan(value) for value in scores.values()), scores

    def test_positive_label_is_none_outside_binary_tasks(self):
        labels = pandas.Series([0, 1, 2])
        assert (
            metrics.Repertoire.positive(labels, tasks.Task.MULTICLASS) is None
        )
        assert (
            metrics.Repertoire.positive(
                pandas.Series([3, 7, 3]), tasks.Task.BINARY
            )
            == 7
        )

    @staticmethod
    def scored_trial(name, score, std, folds=5):
        return experiments.Trial(
            f"t_{name}",
            name,
            experiments.Termination.OK,
            "m",
            score=score,
            deviation=std,
            folds=[score] * folds,
        )

    def test_tolerance_turns_small_gaps_into_ties_resolved_by_simplicity(
        self, registry
    ):
        trials = [
            self.scored_trial("random_forest", 0.801, 0.01),
            self.scored_trial("decision_tree", 0.800, 0.01),
        ]
        auc = metrics.CATALOG.metrics["roc_auc"]
        strict = selection.Averager().select(trials, auc, registry)
        assert strict.model == "random_forest"
        loose = selection.Averager(tasks.Selection(tolerance=0.005)).select(
            trials, auc, registry
        )
        assert loose.model == "decision_tree"  # cheaper wins the tie

    def test_one_standard_error_rule_treats_noise_as_a_tie(self, registry):
        trials = [
            self.scored_trial("random_forest", 0.810, 0.05),
            self.scored_trial("decision_tree", 0.790, 0.05),
        ]
        auc = metrics.CATALOG.metrics["roc_auc"]
        rule = tasks.Selection(uncertainty="one_standard_error")
        policy = selection.Averager(rule)
        assert policy.select(trials, auc, registry).model == "decision_tree"
        assert "one standard error" in policy.description

    def test_lower_variance_tie_breaker_prefers_the_steadier_model(
        self, registry
    ):
        trials = [
            self.scored_trial("decision_tree", 0.800, 0.08),
            self.scored_trial("random_forest", 0.800, 0.01),
        ]
        auc = metrics.CATALOG.metrics["roc_auc"]
        policy = selection.Averager(
            tasks.Selection(tiebreaker="lower_variance")
        )
        assert policy.select(trials, auc, registry).model == "random_forest"
        default = selection.Averager().select(trials, auc, registry)
        assert default.model == "decision_tree"

    def test_maximize_sets_the_metric_and_conflicts_are_rejected(self):
        spec = tasks.Config(
            data=tasks.Dataset(uri="x", target="y"),
            selection=tasks.Selection(maximize="pr_auc"),
        )
        assert spec.primary == "pr_auc"
        with pytest.raises(ValueError, match="conflicts with metric"):
            tasks.Config(
                data=tasks.Dataset(uri="x", target="y"),
                metric="roc_auc",
                selection=tasks.Selection(maximize="pr_auc"),
            )

    def test_latency_safety_factor_scales_the_measured_latency(self):
        from scmle.evaluation import resources

        usage = resources.Usage(
            size=1.0, latency=10.0, timed=30, machine="test machine"
        )
        plain = resources.Constraints(latency=15.0)
        assert plain.violations(usage) == []
        slower = resources.Constraints(latency=15.0, headroom=2.0)
        assert "safety factor 2" in slower.violations(usage)[0]

    @staticmethod
    def folds_trial(name, scores):
        return experiments.Trial(
            f"t_{name}",
            name,
            experiments.Termination.OK,
            "m",
            score=float(numpy.mean(scores)),
            deviation=float(numpy.std(scores)),
            folds=scores,
        )

    def test_bayesian_selection_prefers_the_simpler_model_when_gain_is_noise(
        self,
        registry,
    ):
        policy = selection.Averager(tasks.Selection(uncertainty="bayesian"))
        noisy_winner = self.folds_trial(
            "random_forest", [0.80, 0.86, 0.78, 0.85, 0.79]
        )
        simpler = self.folds_trial(
            "decision_tree", [0.83, 0.82, 0.82, 0.82, 0.83]
        )

        winner = policy.select(
            [noisy_winner, simpler],
            metrics.CATALOG.metrics["roc_auc"],
            registry,
        )

        assert noisy_winner.score > simpler.score - 0.01
        assert winner.model == "decision_tree"

    def test_bayesian_selection_keeps_a_credibly_better_model(self, registry):
        policy = selection.Averager(tasks.Selection(uncertainty="bayesian"))
        clear_winner = self.folds_trial(
            "random_forest", [0.90, 0.91, 0.90, 0.92, 0.91]
        )
        simpler = self.folds_trial(
            "decision_tree", [0.80, 0.81, 0.80, 0.82, 0.81]
        )

        winner = policy.select(
            [clear_winner, simpler],
            metrics.CATALOG.metrics["roc_auc"],
            registry,
        )

        assert winner.model == "random_forest"
        assert "probability" in policy.description

    def test_a_rope_makes_negligible_gains_ties(self, registry):
        policy = selection.Averager(
            tasks.Selection(uncertainty="bayesian", rope=0.02)
        )
        slightly_better = self.folds_trial(
            "random_forest", [0.851, 0.852, 0.851, 0.852, 0.851]
        )
        simpler = self.folds_trial(
            "decision_tree", [0.84, 0.84, 0.84, 0.84, 0.84]
        )

        winner = policy.select(
            [slightly_better, simpler],
            metrics.CATALOG.metrics["roc_auc"],
            registry,
        )

        assert winner.model == "decision_tree"

    def test_a_lower_is_better_positive_label_metric_scores_sign_adjusted(self):
        import sklearn.metrics

        import scmle.contracts.metrics

        metric = scmle.contracts.metrics.Binary(
            name="false_f1",
            scoring="f1",
            maximize=False,
            tasks=frozenset({tasks.Task.BINARY}),
            function=sklearn.metrics.f1_score,
            methods=("predict",),
        )
        target = pandas.Series(["a", "b", "a", "b"])
        features = pandas.DataFrame({"x": [0.0, 1.0, 0.0, 1.0]})
        fitted = dummy.DummyClassifier(strategy="most_frequent").fit(
            features, target
        )

        scorer = metric.scorer("a")

        assert scorer(fitted, features, target) <= 0
        assert metric.score(fitted, features, target, "a") >= 0

    def test_positive_label_needs_two_distinct_labels(self):
        with pytest.raises(ValueError, match="two distinct labels"):
            metrics.Repertoire.positive(
                pandas.Series([1, 1, 1]), tasks.Task.BINARY
            )
