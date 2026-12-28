"""Characterisation of the census helpers of `scmle.models`.

Every census helper of `scmle.models` (a module-level function the refactor
moves onto a class) is called on fixed, seeded inputs and its result (or
error) is recorded. The tests name each helper, its module and its owning
class themselves, so nothing outside the repository is read. Functions are
found through `Golden.locate`, so the record stays valid when the refactor
moves a function onto the class named in the census.
"""

import importlib
import os

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import tree

from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models import custom
from scmle.models import registry
from scmle.models import thresholds
from scmle.models.deeplearning import training
from scmle.runtime import plugins
from tests.golden import extras


class Samples:
    """Builds seeded inputs and describes estimators."""

    @staticmethod
    def described(estimator):
        """The class and parameters of an estimator, as plain data."""
        params = {
            key: value
            for key, value in estimator.get_params(deep=False).items()
            if not hasattr(value, "get_params")
        }
        nested = {
            key: type(value).__name__
            for key, value in estimator.get_params(deep=False).items()
            if hasattr(value, "get_params")
        }
        return {
            "class": type(estimator).__name__,
            "params": params,
            "nested": nested,
        }

    @staticmethod
    def frame(rows=80, seed=0):
        """A seeded two-feature frame with a binary target."""
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        noise = rng.normal(scale=0.5, size=rows)
        target = pandas.Series((features.a + noise > 0).astype(int))
        return features, target


class TestBoosting:
    """Early stopping wrapper of `scmle.models.boosting.stopping`."""

    def test_wrap(self, golden):
        extras.Extras.need("boosting")
        lightgbm = importlib.import_module("lightgbm")
        wrap = golden.locate(
            "scmle.models.boosting.stopping", "wrap", "Holdout"
        )
        features, target = Samples.frame(rows=120)
        classifier = wrap(
            lightgbm.LGBMClassifier(n_estimators=40, verbose=-1), rounds=5
        )
        regressor = wrap(
            lightgbm.LGBMRegressor(n_estimators=40, verbose=-1), seed=3
        )
        classifier.fit(features, target)
        regressor.fit(features, features.b)
        small = wrap(lightgbm.LGBMClassifier(n_estimators=5, verbose=-1))
        small.fit(features.iloc[:30], target.iloc[:30])
        golden.check(
            "models.boosting.wrap",
            {
                "classifier": Samples.described(classifier),
                "regressor": Samples.described(regressor),
                "library": classifier.library,
                "best": [
                    classifier.best_iteration_,
                    regressor.best_iteration_,
                    small.best_iteration_,
                ],
                "classes": classifier.classes_,
                "proba": classifier.predict_proba(features.iloc[:5]),
                "predict": regressor.predict(features.iloc[:5]),
            },
        )


class TestConformance:
    """Toy problems and contract checks of `scmle.models.conformance`."""

    def test_toy(self, golden):
        found = {}
        for task in tasks.Task:
            features, target = conformance.Toy.draw(task, seed=1)
            found[task.value] = {
                "features": features.iloc[:4],
                "target": target.iloc[:6],
                "shape": [len(features), getattr(target, "shape", None)],
                "sum": float(numpy.asarray(target, dtype=float).sum()),
            }
        golden.check("models.conformance.toy", found)

    @staticmethod
    def audit(golden, names):
        """Contract check results for the named built-in adapters."""
        catalog = registry.Catalog.stock(user=False)
        found = {}
        for name in names:
            adapter = catalog.get(name)
            task = min(adapter.capabilities.tasks, key=lambda t: t.value)
            features, target = conformance.Toy.draw(task)
            audit = conformance.Audit(adapter)
            found[name] = {
                "task": task.value,
                "smoke": golden.attempt(audit.smoke, task, features, target),
                "searchable": golden.attempt(
                    audit.searchable, task, features, target
                ),
                "comply": golden.attempt(audit.comply),
            }
        return found

    def test_checks(self, golden):
        extras.Extras.need("boosting")
        found = self.audit(
            golden,
            (
                "lightgbm",
                "bagged_knn",
                "multilabel_logistic",
                "ordinal_ridge",
                "cox_ph",
                "pairwise_linear_ranker",
                "uplift_linear_t_learner",
            ),
        )
        source = registry.Catalog.stock(user=False).get("lightgbm")

        class Hollow(type(source)):
            """A lightgbm adapter that declares no tasks."""

        hollow = Hollow.__new__(Hollow)
        vars(hollow).update(vars(source))
        hollow.capabilities = type(source.capabilities)(tasks=frozenset())
        found["no_tasks"] = {
            "comply": golden.attempt(conformance.Audit(hollow).comply)
        }
        golden.check("models.conformance.checks", found)

    def test_classical(self, golden):
        golden.check(
            "models.conformance.classical",
            self.audit(
                golden,
                (
                    "logistic_regression",
                    "decision_tree",
                    "ridge",
                    "dummy",
                    "hist_gradient_boosting",
                ),
            ),
        )


class TestCustom:
    """User model registration of `scmle.models.custom`.

    A registered model is a subclass of `classical.Learner`.
    """

    def test_register(self, golden):
        kind = plugins.Kind.ESTIMATORS
        name = "golden_custom_tree"
        plugins.REGISTRY.withdraw(kind, name)
        try:
            adapter = custom.Registration(
                name=name,
                classifier=tree.DecisionTreeClassifier,
                regressor=tree.DecisionTreeRegressor,
                cost=2,
            ).register()
            duplicate = golden.attempt(
                custom.Registration(
                    name=name, classifier=tree.DecisionTreeClassifier
                ).register
            )
            replaced = custom.Registration(
                name=name, regressor=linear_model.Ridge, family="linear"
            ).register(replace=True)
            listed = name in plugins.REGISTRY.entries(kind)
            again = replaced.spec.adapter()
        finally:
            plugins.REGISTRY.withdraw(kind, name)
        features, target = Samples.frame()
        fitted = adapter.build(tasks.Task.BINARY, 0).fit(features, target)
        golden.check(
            "models.custom.register",
            {
                "adapter": {
                    "name": adapter.name,
                    "family": adapter.family,
                    "capabilities": adapter.capabilities,
                    "candidate": adapter.candidate,
                },
                "replaced": {
                    "family": replaced.family,
                    "capabilities": replaced.capabilities,
                },
                "rebuilt": {
                    "name": again.name,
                    "capabilities": again.capabilities,
                },
                "duplicate": duplicate,
                "listed": listed,
                "removed": name
                not in plugins.REGISTRY.entries(plugins.Kind.ESTIMATORS),
                "builtin": golden.attempt(
                    custom.Registration(
                        name="ridge", regressor=linear_model.Ridge
                    ).register
                ),
                "neither": golden.attempt(
                    custom.Registration(name="golden_empty").register
                ),
                "unregister_unknown": golden.attempt(
                    plugins.REGISTRY.withdraw, kind, "golden_none"
                ),
                "predict": fitted.predict(features.iloc[:10]),
            },
        )


class TestDeepLearning:
    """Optional-dependency helpers of `scmle.models.deeplearning`."""

    def test_contracts(self, golden):
        resolve = golden.locate(
            "scmle.models.deeplearning.contracts", "resolve", "Boundary"
        )
        golden.check(
            "models.deeplearning.resolve",
            {
                name: resolve(name)
                for name in ("ft_transformer", "mlp", "residual", "unknown")
            },
        )

    @staticmethod
    def batching(setting, rows):
        """Rows per step for a batch-size setting and a row count."""
        return training.Batching(setting=setting).size(rows)

    @staticmethod
    def anneal(step, total, base, warmup, kind):
        """The learning rate of a step under a named schedule."""
        return training.Schedule.pick(
            kind=kind, base=base, warmup=warmup, total=total
        ).rate(step)

    def test_training(self, golden):
        golden.check(
            "models.deeplearning.training",
            {
                "batching": [
                    golden.attempt(self.batching, setting, rows)
                    for setting, rows in (
                        ("auto", 0),
                        ("auto", 10),
                        ("auto", 1000),
                        ("auto", 100000),
                        ("auto", 10**8),
                        (32, 10),
                        (32, 1000),
                        (0, 10),
                        (-1, 10),
                        ("big", 10),
                        (2.5, 10),
                    )
                ],
                "anneal": [
                    golden.attempt(self.anneal, step, 10, 0.1, warmup, kind)
                    for step, warmup, kind in (
                        (0, 0, "constant"),
                        (0, 2, "constant"),
                        (1, 2, "cosine"),
                        (2, 2, "cosine"),
                        (6, 2, "cosine"),
                        (10, 2, "cosine"),
                        (20, 0, "cosine"),
                        (0, 0, "linear"),
                    )
                ],
            },
        )

    @staticmethod
    def optional(golden, monkeypatch):
        """Embeddings and Keras as the visible extras leave them."""
        embeddings = "scmle.models.deeplearning.embeddings"
        shared = golden.locate(embeddings, "shared", "Embedder")
        available = golden.locate(embeddings, "available", "Embedder")
        describe = golden.locate(embeddings, "describe", "Embedder")
        load = golden.locate(
            "scmle.models.deeplearning.keras_engine", "load", "Trainer"
        )
        monkeypatch.setenv("KERAS_BACKEND", "torch")
        present = available()
        return {
            "available": present,
            "describe": describe(),
            "embed": None
            if present
            else type(golden.attempt(shared, "absent-model")).__name__,
            "keras": type(golden.attempt(load)).__name__,
            "backend": os.environ["KERAS_BACKEND"],
        }

    def test_optional(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        golden.check(
            "models.deeplearning.optional", self.optional(golden, monkeypatch)
        )

    @pytest.mark.parametrize("extra", ["deeplearning", "embeddings"])
    def test_extra(self, golden, monkeypatch, extra):
        extras.Extras.need(extra, *extras.Extras.CARRIES.get(extra, ()))
        extras.Extras.hide(monkeypatch, keep=(extra,))
        golden.check(
            f"models.deeplearning.{extra}", self.optional(golden, monkeypatch)
        )


class TestArchives:
    """File digests of the document and image archives."""

    def test_digest(self, golden, tmp_path):
        path = tmp_path / "blob.bin"
        path.write_bytes(bytes(range(256)) * 4096 + b"tail")
        empty = tmp_path / "empty.bin"
        empty.write_bytes(b"")
        found = {}
        for module in (
            "scmle.models.documents.archive",
            "scmle.models.images.archive",
        ):
            digest = golden.locate(module, "checksum", "Archive")
            found[module] = [
                digest(path),
                digest(empty),
                type(golden.attempt(digest, tmp_path / "absent")).__name__,
            ]
        golden.check("models.archives.digest", found)


class TestForecast:
    """Smoothing loss and scale of `scmle.models.forecast.families`."""

    def test_families(self, golden):
        module = "scmle.models.forecast.families"
        loss = golden.locate(module, "loss", "Smoothing")
        scale = golden.locate(module, "scale", "Boosted")
        series = numpy.array([3.0, 5.0, 4.0, 8.0, 7.5, 9.0])
        golden.check(
            "models.forecast.families",
            {
                "loss": [loss(alpha, series) for alpha in (0.0, 0.3, 1.0)],
                "loss_single": loss(0.5, numpy.array([1.0])),
                "scale": [
                    scale(values)
                    for values in (
                        series,
                        numpy.array([1.0]),
                        numpy.array([2.0, 2.0, 2.0]),
                        numpy.array([]),
                    )
                ],
            },
        )


class TestMultitarget:
    """Forest builder of `scmle.models.multitarget.estimators`."""

    def test_forest(self, golden):
        forest = golden.locate(
            "scmle.models.multitarget.estimators", "forest", "Ensemble"
        )
        rng = numpy.random.default_rng(4)
        features = pandas.DataFrame(
            rng.normal(size=(60, 2)), columns=["a", "b"]
        )
        targets = pandas.DataFrame(
            {
                "first": (features.a > 0).astype(int),
                "second": (features.b > 0).astype(int),
            }
        )
        classifier = forest(True, 3).set_params(estimator__n_estimators=10)
        regressor = forest(False, 3)
        classifier.fit(features, targets)
        golden.check(
            "models.multitarget.forest",
            {
                "classifier": Samples.described(classifier),
                "inner": Samples.described(classifier.estimator),
                "regressor_inner": Samples.described(regressor.estimator),
                "predict": classifier.predict(features.iloc[:6]),
                "proba": classifier.predict_proba(features.iloc[:3]),
            },
        )


class TestRanking:
    """Group sizes of `scmle.models.ranking.estimators`."""

    def test_sizes(self, golden):
        sizes = golden.locate(
            "scmle.models.ranking.estimators", "sizes", "Pairwise"
        )
        golden.check(
            "models.ranking.sizes",
            [
                golden.attempt(sizes, group, rows)
                for group, rows in (
                    (None, 5),
                    ([2, 3], 5),
                    ([2, 2], 5),
                    ([6, -1], 5),
                    (numpy.array([1, 1, 1]), 3),
                    ([], 0),
                )
            ],
        )


class TestRegistry:
    """User adapters in the shared registry and the built-in inventory."""

    def test_calls(self, golden):
        inventory = golden.locate(
            "scmle.models.registry", "inventory", "Catalog"
        )
        kind = plugins.Kind.ESTIMATORS
        adapter = registry.Catalog.stock(user=False).get("ridge")
        clone = type(adapter).__new__(type(adapter))
        vars(clone).update(vars(adapter))
        clone.name = "golden_adopted"
        before = sorted(plugins.REGISTRY.entries(kind))
        plugins.REGISTRY.enrol(kind, clone.name, clone)
        twice = golden.attempt(plugins.REGISTRY.enrol, kind, clone.name, clone)
        plugins.REGISTRY.enrol(kind, clone.name, clone, replace=True)
        during = "golden_adopted" in plugins.REGISTRY.entries(kind)
        plugins.REGISTRY.withdraw(kind, "golden_adopted")
        plugins.REGISTRY.withdraw(kind, "golden_adopted")
        after = "golden_adopted" in plugins.REGISTRY.entries(kind)
        golden.check(
            "models.registry.calls",
            {
                "golden_before": [n for n in before if n.startswith("golden")],
                "twice": twice,
                "during": during,
                "after": after,
                "inventory": inventory(),
            },
        )


class TestClassical:
    """Committee sizing and seed shifts of `scmle.models.sklearn.classical`."""

    def test_helpers(self, golden):
        module = "scmle.models.sklearn.classical"
        convene = golden.locate(module, "convene", "Boosted")
        shift = golden.locate(module, "shift", "Boosted")
        golden.check(
            "models.classical.helpers",
            {
                "convene": [
                    convene(rows, columns, classes)
                    for rows, columns, classes in (
                        (100, 5, 2),
                        (5000, 20, 2),
                        (20000, 50, 3),
                        (1e6, 100, 2),
                        (100, 5, 10),
                    )
                ],
                "shift": [
                    shift(state, offset)
                    for state, offset in (
                        (None, 1),
                        (0, 1),
                        (41, 7),
                        (2**31, 3),
                        (numpy.random.RandomState(5), 1),
                    )
                ],
            },
        )


class TestTrees:
    """Symmetric tree helpers of `scmle.models.sklearn.trees`."""

    def test_helpers(self, golden):
        module = "scmle.models.sklearn.trees"
        indicators = golden.locate(module, "indicators", "Symmetric")
        from scmle.models.sklearn import trees

        features, target = Samples.frame(rows=60)
        labels = numpy.where(target == 1, "yes", "no")
        grown = trees.Tree(max_depth=3, random_state=0).fit(features, labels)
        forest = trees.Forest(n_estimators=4, max_depth=3, random_state=0)
        forest.fit(features, labels)
        extra = trees.Extra(n_estimators=3, max_depth=2, random_state=0)
        extra.fit(features, labels)
        plain = grown.plain()
        golden.check(
            "models.trees.helpers",
            {
                "indicators": indicators(["b", "a", "c", "a"]),
                "indicators_numbers": indicators(numpy.array([2, 2, 1])),
                "indicators_matrix": golden.attempt(
                    indicators, numpy.zeros((2, 2))
                ),
                "tree": {
                    "classes": grown.classes_,
                    "nodes": grown.tree_.node_count,
                    "values": grown.tree_.value[:3],
                    "impurity": grown.tree_.impurity[:3],
                    "proba": grown.predict_proba(features.iloc[:5]),
                    "predict": grown.predict(features.iloc[:8]),
                },
                "forest": {
                    "members": [type(m).__name__ for m in forest.estimators_],
                    "nodes": [m.tree_.node_count for m in forest.estimators_],
                    "proba": forest.predict_proba(features.iloc[:5]),
                },
                "extra": {
                    "members": [type(m).__name__ for m in extra.estimators_],
                    "proba": extra.predict_proba(features.iloc[:3]),
                },
                # A non-symmetric estimator is not converted (the ONNX
                # exporter passes it through), so it keeps its own type.
                "stock": [type(plain).__name__, int.__name__],
                "stock_proba": plain.predict_proba(features.iloc[:3]),
                "refused": golden.attempt(
                    trees.Forest(oob_score=True).fit, features, labels
                ),
                "subsample": golden.attempt(
                    trees.Forest(class_weight="balanced_subsample").fit,
                    features,
                    labels,
                ),
                "weighted": trees.Tree(
                    max_depth=2, class_weight="balanced", random_state=0
                )
                .fit(features, labels, sample_weight=numpy.ones(60))
                .predict_proba(features.iloc[:3]),
            },
        )

    def test_parts(self, golden):
        module = "scmle.models.sklearn.trees"
        reshape = golden.locate(module, "reshape", "Symmetric")
        adopt = golden.locate(module, "adopt", "Symmetric")
        classify = golden.locate(module, "classify", "Symmetric")
        features, target = Samples.frame(rows=40)
        classes = numpy.array([0, 1])
        targets = numpy.eye(2)[target.to_numpy()]
        grown = tree.DecisionTreeRegressor(max_depth=2, random_state=0)
        grown.fit(features, targets)
        shaped = reshape(grown.tree_, 2)
        member = tree.DecisionTreeClassifier()
        adopt(member, grown, classes)
        own = {
            "criterion": "gini",
            "min_impurity_decrease": 0.0,
            "ccp_alpha": 0.0,
        }
        made = classify(tree.DecisionTreeClassifier, grown, classes, own)
        golden.check(
            "models.trees.parts",
            {
                "reshape": {
                    "shape": shaped.value.shape,
                    "values": shaped.value,
                    "impurity": shaped.impurity,
                    "classes": shaped.n_classes,
                },
                "adopt": {
                    "classes": member.classes_,
                    "count": member.n_classes_,
                    "outputs": member.n_outputs_,
                    "features": member.n_features_in_,
                },
                "classify": {
                    "params": made.get_params(),
                    "proba": made.predict_proba(features.iloc[:5]),
                },
            },
        )


class TestSurvival:
    """Kaplan-Meier and step lookup of `scmle.models.survival.estimators`."""

    def test_curves(self, golden):
        module = importlib.import_module("scmle.models.survival.estimators")
        duration = numpy.array([5.0, 3.0, 3.0, 8.0, 1.0, 9.0, 6.0, 3.0])
        event = numpy.array([1, 1, 0, 1, 1, 0, 1, 1])
        curve = module.Curve.estimate(duration, event)
        censored = module.Curve.estimate(
            numpy.array([1.0, 2.0]), numpy.array([0, 0])
        )
        empty = module.Curve(moments=numpy.array([]), levels=numpy.array([]))
        golden.check(
            "models.survival.curves",
            {
                "kaplan_meier": [curve.moments, curve.levels],
                "kaplan_meier_censored": (censored.moments, censored.levels),
                "stair": curve.at(
                    numpy.array([0.0, 1.0, 2.5, 3.0, 100.0]), 1.0
                ),
                "stair_empty": empty.at(numpy.array([1.0]), 0.7),
            },
        )


class TestThresholds:
    """Threshold search and wrappers of `scmle.models.thresholds`."""

    def test_search(self, golden):
        rewrap = thresholds.Wrapper.transplant
        rng = numpy.random.default_rng(6)
        actual = rng.integers(0, 2, 200)
        probabilities = numpy.clip(actual * 0.3 + rng.random(200) * 0.7, 0, 1)
        objectives = {
            name: thresholds.Objective.named(name, alarm=1.0, miss=5.0)
            for name in thresholds.Objective.kinds
        }
        features, target = Samples.frame(rows=60)
        folds = [
            (range(40), range(40, 60)),
            (range(20, 60), range(20)),
        ]
        probs, positions = thresholds.Folds(pairs=folds).heldout(
            linear_model.LogisticRegression, features, target
        )
        fitted = linear_model.LogisticRegression().fit(features, target)
        other = linear_model.LogisticRegression(C=0.1).fit(features, target)
        wrapped = thresholds.Classifier.around(fitted, 0.3)
        segmented = thresholds.Segmenter(
            wrapped, "a", thresholds.Grouper(), {"x": 0.2}, 0.4
        )
        again = rewrap(segmented, other)
        golden.check(
            "models.thresholds.search",
            {
                "objectives": sorted(thresholds.Objective.kinds),
                "argmax": {
                    name: golden.attempt(
                        objective.argmax, probabilities, actual
                    )
                    for name, objective in objectives.items()
                },
                "argmax_grid": objectives["f1"].argmax(
                    probabilities, actual, grid=(0.2, 0.5, 0.8)
                ),
                "heldout": [probs, positions],
                "rewrap_plain": rewrap(fitted, other) is other,
                "rewrap_classifier": [
                    type(rewrap(wrapped, other)).__name__,
                    rewrap(wrapped, other).threshold,
                    rewrap(wrapped, other).estimator_ is other,
                ],
                "rewrap_segmenter": [
                    type(again).__name__,
                    again.column,
                    again.thresholds,
                    again.fallback,
                    type(again.estimator).__name__,
                    again.estimator.estimator_ is other,
                ],
                "classifier_predict": wrapped.predict(features.iloc[:10]),
                "segmenter_predict": segmented.predict(features.iloc[:10]),
            },
        )


class TestUplift:
    """Outcome models of `scmle.models.uplift.estimators`."""

    def test_models(self, golden):
        found = importlib.import_module("scmle.models.uplift.estimators")
        label = found.Learner(classify=True, kind="linear")
        number = found.Learner(classify=False, kind="linear")
        split = found.Learner.split
        features, target = Samples.frame(rows=80)
        single = pandas.Series(numpy.ones(80, dtype=int))
        zeros = pandas.Series(numpy.zeros(80, dtype=int))
        linear_fit = label.train(features, target)
        ridge_fit = number.train(features, features.b)
        constant = label.train(features, single)
        absent = label.train(features, zeros)
        golden.check(
            "models.uplift.models",
            {
                "booster": [
                    Samples.described(
                        found.Boosted(classify=True, seed=1).fresh()
                    ),
                    Samples.described(
                        found.Boosted(classify=False, seed=1).fresh()
                    ),
                ],
                "linear": [
                    Samples.described(
                        found.Linear(classify=True, seed=1).fresh()
                    ),
                    Samples.described(
                        found.Linear(classify=False, seed=1).fresh()
                    ),
                ],
                "model": [
                    golden.attempt(
                        lambda kind=kind: Samples.described(
                            found.Family.named(
                                kind, classify=True, seed=2
                            ).fresh()
                        )
                    )
                    for kind in ("linear", "boosting", "forest")
                ],
                "train": [
                    Samples.described(linear_fit),
                    Samples.described(ridge_fit),
                    Samples.described(constant),
                ],
                "expected": [
                    label.expected(linear_fit, features.iloc[:5]),
                    number.expected(ridge_fit, features.iloc[:5]),
                    label.expected(constant, features.iloc[:3]),
                    label.expected(absent, features.iloc[:3]),
                ],
                "split": split([1, 0, 1, 1, 0]),
                "split_text": split(pandas.Series(["1", "0", "1"])),
            },
        )
