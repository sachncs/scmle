"""Golden outputs of the data preparation layer (`scmle.preparation`)."""

import types

import numpy
import pandas
from sklearn import base
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline
from sklearn import tree

from scmle.contracts import data
from scmle.contracts import tasks
import scmle.models.registry
from scmle.preparation import anonymity
from scmle.preparation import forecasters
from scmle.preparation import forecasting
from scmle.preparation import preprocessing
from scmle.preparation import pseudo_labeling
from scmle.preparation import resampling
from scmle.preparation import selection
from scmle.preparation import survival
from scmle.preparation import synthesis
from scmle.preparation import uplift
from scmle.preparation import weighting
from scmle.preparation import wrappers
from scmle.preparation.strategies import interface
from tests.golden import extras

CATALOG = scmle.models.registry.Catalog.stock()


class Table:
    """Seeded tables."""

    @staticmethod
    def mixed(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.exponential(size=rows),
                "c": rng.choice(list("xyz"), rows),
            }
        )
        frame.loc[::11, "a"] = numpy.nan
        signal = frame.a.fillna(0) + 0.5 * frame.b + (frame.c == "x")
        target = (signal + rng.normal(scale=0.5, size=rows) > 0.8).astype(int)
        return frame, pandas.Series(target, name="y")

    @staticmethod
    def plan(**changes):
        return data.Blueprint(numeric=("a", "b"), categorical=("c",), **changes)

    @staticmethod
    def steps(model):
        """Names the steps and classes of a fitted pipeline or wrapper."""
        if isinstance(model, pipeline.Pipeline):
            return [[name, type(step).__name__] for name, step in model.steps]
        return type(model).__name__

    @staticmethod
    def fit(model, features, target, rows=8):
        fitted = model.fit(features, target)
        found = {"steps": Table.steps(fitted)}
        found["predict"] = fitted.predict(features.head(rows))
        if hasattr(fitted, "predict_proba"):
            try:
                found["proba"] = fitted.predict_proba(features.head(rows))
            except AttributeError:
                found["proba"] = None
        return found


class Recorder(base.BaseEstimator):
    """A final step that records what it was fitted on."""

    def fit(self, features, target, *extra, event=None):
        self.features_ = numpy.asarray(features)
        self.target_ = numpy.asarray(target)
        self.extra_ = extra
        self.event_ = event
        return self

    def predict(self, features):
        return numpy.asarray(features).sum(axis=1)

    def predict_survival(self, features, times):
        rows = numpy.asarray(features).sum(axis=1)
        return numpy.outer(rows, numpy.asarray(times, dtype=float))


class TestPreprocessing:
    def test_functions(self, golden):
        plan = Table.plan(monotonic={"a": 1})
        options = data.Preprocessing(scale=True, construct=True, select=True)
        adapter = CATALOG.get("logistic_regression")
        built = preprocessing.Layout(plan=plan).build(data.Preprocessing())
        frame = Table.mixed()[0]
        golden.check(
            "preparationfunctions",
            {
                "build": [
                    [name, type(step).__name__, list(columns)]
                    for name, step, columns in built.transformers
                ],
                "fitted": list(built.fit(frame).get_feature_names_out()),
                "overflow": [
                    preprocessing.Overflow.block(("c",))[0],
                    type(preprocessing.Overflow.block(("c",))[2]),
                ],
                "encode": [
                    Table.steps(encoder)
                    if (
                        encoder := preprocessing.Cardinality.members.get(
                            name, preprocessing.Onehot
                        )().encoder()
                    )
                    is not None
                    else None
                    for name in ("onehot", "ordinal", "target", "none")
                ],
                "mask": [
                    preprocessing.Layout.mask(None),
                    Table.steps(
                        preprocessing.Layout.mask(
                            preprocessing.Onehot().encoder()
                        )
                    ),
                ],
                "partition": preprocessing.Layout(plan=plan).partition(
                    ["a", "c"]
                ),
                "monotonicity": preprocessing.Layout(plan=plan).monotonicity(1),
                "misalignment": [
                    preprocessing.Layout(plan=plan).misalignment(
                        True, "median"
                    ),
                    preprocessing.Layout(plan=plan).misalignment(
                        False, "median"
                    ),
                    preprocessing.Layout(plan=Table.plan()).misalignment(
                        True, "iterative"
                    ),
                ],
                "isolate": preprocessing.Cardinality.pick(
                    options.cardinality
                ).special(plan),
                "frontend": Table.steps(
                    preprocessing.Candidate(plan=plan).frontend(options)
                ),
                "default": [
                    preprocessing.Candidate(plan=plan).default(adapter),
                    preprocessing.Candidate(plan=plan).default(
                        CATALOG.get("random_forest")
                    ),
                ],
                "suffix": preprocessing.Overflow.suffix(
                    built.fit(frame), ["a", "b", "c"]
                ),
            },
        )

    def test_instantiate(self, golden):
        frame, target = Table.mixed()
        found = {}
        for task, name in (
            (tasks.Task.BINARY, "logistic_regression"),
            (tasks.Task.BINARY, "random_forest"),
            (tasks.Task.BINARY, "knn"),
            (tasks.Task.REGRESSION, "ridge"),
            (tasks.Task.REGRESSION, "decision_tree"),
        ):
            values = target if task is tasks.Task.BINARY else frame.b * 2
            model = preprocessing.Candidate(plan=Table.plan()).instantiate(
                CATALOG.get(name), task, 0
            )
            found[f"{task.value}-{name}"] = Table.fit(model, frame, values)
        weighted = preprocessing.Candidate(
            plan=Table.plan(weight="w")
        ).instantiate(
            CATALOG.get("logistic_regression"),
            tasks.Task.BINARY,
            0,
        )
        found["weighted"] = golden.outcome(
            Table.fit,
            weighted,
            frame.assign(w=numpy.linspace(0.5, 2, 200)),
            target,
        )
        options = data.Preprocessing(scale=True, skewed=True)
        found["options"] = Table.fit(
            preprocessing.Candidate(plan=Table.plan()).instantiate(
                CATALOG.get("logistic_regression"),
                tasks.Task.BINARY,
                0,
                params={"C": 0.5},
                options=options,
            ),
            frame,
            target,
        )
        plain = preprocessing.Candidate(plan=Table.plan()).preprocess(
            data.Preprocessing(), tasks.Task.BINARY, 0
        )
        found["preprocess"] = Table.steps(plain)
        found["wrap"] = type(
            preprocessing.Candidate(plan=Table.plan()).wrap(
                linear_model.LogisticRegression(),
                tasks.Task.BINARY,
            )
        )
        found["weigh"] = type(
            preprocessing.Candidate(plan=Table.plan(weight="w")).weigh(
                linear_model.LogisticRegression(), 0
            )
        )
        golden.check("preparationinstantiate", found)

    def test_kinds(self, golden):
        rng = numpy.random.default_rng(3)
        rows = 120
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(list("xy"), rows),
                "q": numpy.repeat(numpy.arange(12), 10),
                "e": rng.integers(0, 2, rows),
                "t": rng.integers(0, 2, rows),
            }
        )
        found = {}
        cases = {
            "multioutput": (
                Table.plan(targets=("y1", "y2")),
                "multioutput_ridge",
                tasks.Task.MULTIOUTPUT,
                pandas.DataFrame({"y1": frame.a * 2, "y2": frame.b - 1}),
            ),
            "multilabel": (
                Table.plan(targets=("y1", "y2")),
                "multilabel_logistic",
                tasks.Task.MULTILABEL,
                pandas.DataFrame(
                    {
                        "y1": (frame.a > 0).astype(int),
                        "y2": (frame.b > 0).astype(int),
                    }
                ),
            ),
            "ranking": (
                Table.plan(query="q"),
                "pairwise_linear_ranker",
                tasks.Task.RANKING,
                pandas.Series(rng.integers(0, 3, rows)),
            ),
            "survival": (
                Table.plan(event="e"),
                "cox_ph",
                tasks.Task.SURVIVAL,
                pandas.Series(rng.exponential(size=rows) + 0.1),
            ),
            "uplift": (
                Table.plan(treatment="t"),
                "uplift_linear_t_learner",
                tasks.Task.UPLIFT,
                pandas.Series((frame.a + frame.t > 0.5).astype(int)),
            ),
        }
        for name, (plan, model, task, values) in cases.items():
            built = golden.outcome(
                preprocessing.Candidate(plan=plan).instantiate,
                CATALOG.get(model),
                task,
                0,
            )
            features, target = frame, values
            if isinstance(values, pandas.DataFrame):
                features = frame.assign(y2=values.y2)
                target = values.y1
            found[name] = (
                built
                if isinstance(built, dict)
                else golden.outcome(Table.fit, built, features, target, 5)
            )
        golden.check("preparationkinds", found)


class TestWrappers:
    def test_wrappers(self, golden):
        frame, target = Table.mixed()
        numeric = frame[["b"]].assign(a=frame.a.fillna(0))
        labels = target.map({0: "no", 1: "yes"})
        found = {
            "encoded": Table.fit(
                wrappers.Encoded(linear_model.LogisticRegression()),
                numeric,
                labels,
            ),
            "flattener": Table.fit(
                wrappers.Flattener(linear_model.LogisticRegression()),
                numeric,
                target.to_frame(),
            ),
            "forwarder": Table.fit(
                wrappers.Forwarder(
                    tree.DecisionTreeClassifier(random_state=0),
                    {"sample_weight": numpy.ones(200)},
                ),
                numeric,
                target,
            ),
            "curried": Table.fit(
                wrappers.Curried(
                    pipeline.Pipeline([("model", linear_model.Ridge())]),
                    {"model__sample_weight": numpy.ones(200)},
                ),
                numeric,
                frame.b,
            ),
            "monotoneclassifier": golden.outcome(
                Table.fit,
                wrappers.Classifier(
                    tree.DecisionTreeClassifier(random_state=0),
                    "monotonic_cst",
                    (1, 0),
                ),
                numeric,
                target,
            ),
            "monotoneregressor": golden.outcome(
                Table.fit,
                wrappers.Regressor(
                    tree.DecisionTreeRegressor(random_state=0),
                    "monotonic_cst",
                    (1, -1),
                ),
                numeric,
                frame.b,
            ),
        }
        reweighter = weighting.Reweighter.of(
            linear_model.LogisticRegression(), "w", 0
        )
        weighed = numeric.assign(w=numpy.linspace(0.1, 1, 200))
        found["weighted"] = [
            type(reweighter),
            Table.fit(reweighter, weighed, target),
            reweighter.weightable(linear_model.LogisticRegression()),
            [
                golden.outcome(getattr, reweighter, name)
                for name in (
                    "event_column",
                    "treatment_column",
                    "value_column",
                    "target_columns",
                    "query_column",
                )
            ],
        ]
        found["regressor"] = Table.fit(
            weighting.Regressor(linear_model.Ridge(), "w", 0),
            weighed,
            frame.b,
        )
        golden.check("preparationwrappers", found)

    def test_sidecolumns(self, golden):
        select = compose.ColumnTransformer([("x", "passthrough", ["x"])])
        chain = pipeline.Pipeline([("select", select), ("model", Recorder())])
        frame = pandas.DataFrame({"x": [1.0, 2.0, 3.0], "e": [1, 0, 1]})
        fitted = survival.Estimator(chain, "e").fit(frame, [5, 6, 7])
        unseen = pandas.DataFrame({"x": [4.0]})
        arm = pandas.DataFrame({"x": [1.0, 2.0], "arm": [1.0, 0.0]})
        lifted = uplift.Estimator(chain, "arm").fit(arm, [0, 1])
        series = pandas.DataFrame(
            {
                "g": ["b", "a", "a", "b", "a", "b"],
                "t": [1, 3, 1, 2, 2, 3],
                "v": [10.0, 3.0, 1.0, 20.0, 2.0, 30.0],
            }
        )
        dataset = tasks.Dataset(
            uri="m",
            target="v",
            value="v",
            horizon=2,
            time="t",
            group="g",
        )
        naive = forecasters.Naive(
            target_columns=("v__h1", "v__h2"), value_column="v"
        )
        golden.check(
            "preparationsidecolumns",
            {
                "survival": [
                    fitted.model_.features_,
                    fitted.model_.target_,
                    fitted.model_.event_,
                    fitted.predict(unseen),
                    fitted.predict_survival(unseen, [1, 2]),
                ],
                "uplift": [
                    lifted.model_.features_,
                    lifted.model_.extra_,
                    lifted.predict(pandas.DataFrame({"x": [7.0]})),
                ],
                "augment": forecasting.Series(spec=dataset).augment(series),
                "ungrouped": forecasting.Series(
                    spec=tasks.Dataset(
                        uri="m",
                        target="v",
                        value="v",
                        horizon=1,
                        time="t",
                    ),
                ).augment(series[["t", "v"]]),
                "noseries": golden.outcome(
                    forecasting.Series(
                        spec=tasks.Dataset(uri="m", target="v")
                    ).augment,
                    series,
                ),
                "naive": [
                    naive.fit(None, None) is naive,
                    naive.predict(pandas.DataFrame({"v": [1, "x", 2.5]})),
                ],
                "forecaster": vars(
                    forecasters.Forecaster("e", ("v__h1",), value_column="v")
                ),
            },
        )


class TestSampling:
    def test_resampling(self, golden):
        frame, target = Table.mixed()
        numeric = frame[["b"]].assign(a=frame.a.fillna(0))
        rng = numpy.random.default_rng(0)
        found = {
            "over": resampling.Oversampler().indices(target, rng),
            "under": resampling.Undersampler().indices(
                target, numpy.random.default_rng(0)
            ),
        }
        for name, sampler in (
            ("oversampler", resampling.Oversampler()),
            ("undersampler", resampling.Undersampler()),
            ("jittered", resampling.Jittered()),
            ("copula", synthesis.Generator()),
        ):
            features, labels = sampler.resample(numeric, target, 0)
            found[name] = {
                "shape": list(features.shape),
                "counts": labels.value_counts().sort_index().to_dict(),
                "head": features.head(3),
            }
        found["resampled"] = Table.fit(
            resampling.Resampled(
                linear_model.LogisticRegression(), resampling.Oversampler()
            ),
            numeric,
            target,
        )
        found["density"] = Table.fit(
            resampling.Density(
                pipeline.Pipeline([("model", linear_model.Ridge())])
            ),
            numeric,
            frame.b,
        )
        found["weights"] = resampling.Density(linear_model.Ridge()).weights(
            frame.b.to_numpy()
        )[:10]
        found["preprocessed"] = golden.outcome(
            Table.fit,
            resampling.Preprocessed(
                compose.ColumnTransformer([("n", "passthrough", ["a", "b"])]),
                resampling.Undersampler(),
                linear_model.LogisticRegression(),
            ),
            numeric,
            target,
        )
        copula = synthesis.Copula().fit(numeric)
        found["copula"] = {
            "correlate": copula.correlate(numeric),
            "sample": copula.sample(5, numpy.random.default_rng(1)),
        }
        found["generator"] = golden.outcome(
            synthesis.Generator().resample, numeric, target, 0
        )
        golden.check("preparationresampling", found)

    def test_selection(self, golden):
        frame, target = Table.mixed()
        numeric = frame[["b"]].assign(
            a=frame.a.fillna(0), d=numpy.arange(200) % 7
        )
        constructor = selection.Constructor(top=3).fit(numeric, target)
        selector = selection.Selector().fit(numeric, target)
        mask = anonymity.Mask(floor=40).fit(
            frame[["c"]].assign(
                k=numpy.where(numpy.arange(200) < 10, "rare", "common")
            )
        )
        golden.check(
            "preparationselection",
            {
                "constructed": constructor.transform(numeric).head(4),
                "constructednames": constructor.get_feature_names_out(),
                "selected": selector.get_feature_names_out(
                    list(numeric.columns)
                ),
                "selectedhead": selector.transform(numeric.to_numpy())[:3],
                "mask": mask.transform(
                    pandas.DataFrame(
                        {"c": ["x", "y", "q"], "k": ["rare", "common", "z"]}
                    )
                ),
                "masknames": mask.get_feature_names_out(),
                "maskframe": anonymity.Mask.frame([[1, 2]]),
            },
        )

    def test_pseudo(self, golden):
        frame, target = Table.mixed(160)
        numeric = frame[["b"]].assign(a=frame.a.fillna(0))
        labelled, unlabelled = numeric.iloc[:80], numeric.iloc[80:]
        known = target.iloc[:80].reset_index(drop=True)
        labelled = labelled.reset_index(drop=True)
        unlabelled = unlabelled.reset_index(drop=True)
        fitted = linear_model.LogisticRegression().fit(labelled, known)
        labeller = pseudo_labeling.Labeller(
            unlabeled=unlabelled, confidence=0.8
        )
        rows, labels = labeller.assured(fitted)
        model, added = labeller.selftrain(fitted, labelled, known)
        folds = [
            (list(range(40)), list(range(40, 80))),
            (list(range(40, 80)), list(range(40))),
        ]

        def accuracy(estimator, features, truth):
            return float((estimator.predict(features) == truth).mean())

        outcome = golden.outcome(
            pseudo_labeling.Outcome.judge,
            linear_model.LogisticRegression(),
            labelled,
            known,
            folds,
            pseudo_labeling.Labeller(unlabeled=unlabelled),
            accuracy,
        )
        golden.check(
            "preparationpseudo",
            {
                "assured": [rows, labels],
                "selftrain": [type(model), added],
                "judge": outcome,
            },
        )


class TestStrategies:
    @staticmethod
    def portrait(summary=None, stats=None, **plan):
        values = {
            "numeric": [],
            "categorical": [],
            "cardinal": [],
            "monotonic": {},
            "informative": None,
        }
        values.update(plan)
        return types.SimpleNamespace(
            summary=summary or {},
            statistics=stats or {},
            plan=types.SimpleNamespace(**values),
        )

    @staticmethod
    def sampled():
        """The strategies of the module that reads the 'sampling' extra."""
        return [
            name
            for name in sorted(interface.Strategy.registry)
            if type(interface.Strategy.lookup(name)).__module__
            == "scmle.preparation.strategies.rebalancing"
        ]

    def applicable(self, golden, names):
        """Why each of `names` applies or not, per profile, model and task."""
        profiles = {
            "empty": self.portrait(),
            "skewed": self.portrait(
                {"imbalance_ratio": 3.0, "skew": 3.0},
                {"a": {"skew": 1.5, "min": 0.0, "missing_rate": 0.4}},
                numeric=["a", "b"],
                categorical=["c"],
                cardinal=["c"],
                informative=["a"],
            ),
            "wide": self.portrait(
                {"imbalance_ratio": 1.0},
                numeric=list("abcdef"),
                categorical=list("gh"),
            ),
        }
        found = {}
        for strategy in names:
            item = interface.Strategy.lookup(strategy)
            found[strategy] = {
                "class": type(item),
                "why": {
                    f"{profile}-{model}-{task.value}": golden.outcome(
                        item.applicability,
                        portrait,
                        task,
                        CATALOG.get(model),
                    )
                    for profile, portrait in profiles.items()
                    for model in (
                        "dummy",
                        "logistic_regression",
                        "knn",
                        "ridge",
                        "random_forest",
                    )
                    for task in (tasks.Task.BINARY, tasks.Task.REGRESSION)
                },
            }
        return found

    def built(self, golden, names):
        """What each of `names` builds and predicts on the mixed table."""
        frame, target = Table.mixed()
        found = {}
        for strategy in names:
            item = interface.Strategy.lookup(strategy)
            task, model, values = tasks.Task.BINARY, "knn", target
            if strategy in ("target_transform", "rare_target_weighting"):
                task, model, values = tasks.Task.REGRESSION, "ridge", frame.b
            elif strategy == "class_weight":
                model = "logistic_regression"
            built = golden.outcome(
                item.build, Table.plan(), CATALOG.get(model), task, 0
            )
            found[strategy] = (
                built
                if isinstance(built, dict)
                else golden.outcome(Table.fit, built, frame, values, 5)
            )
        return found

    def test_applicability(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        found = {
            "names": sorted(interface.Strategy.registry),
            "experimental": sorted(interface.Strategy.experimental()),
            "optin": sorted(interface.Strategy.optionals()),
            "defaults": sorted(interface.Strategy.defaults()),
            "unknown": golden.outcome(interface.Strategy.lookup, "nope"),
            **self.applicable(golden, sorted(interface.Strategy.registry)),
        }
        golden.check("preparationapplicability", found)

    def test_builds(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        golden.check(
            "preparationbuilds",
            self.built(golden, sorted(interface.Strategy.registry)),
        )

    def test_sampling(self, golden, monkeypatch):
        extras.Extras.need("sampling")
        extras.Extras.hide(monkeypatch, keep=("sampling",))
        names = self.sampled()
        golden.check(
            "preparationsampling",
            {
                "applicability": self.applicable(golden, names),
                "builds": self.built(golden, names),
            },
        )
