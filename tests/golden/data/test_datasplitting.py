"""Golden tests of `scmle.data.splitting`."""

import numpy
import pandas
from sklearn import linear_model
from sklearn import model_selection

from scmle.contracts import tasks
from scmle.contracts.data import profiles
from scmle.data.splitting import duplicates
from scmle.data.splitting import inner_cv
from scmle.data.splitting import iterative
from scmle.data.splitting.splitters import lockbox
from scmle.data.splitting.splitters import partitions
from scmle.data.splitting.splitters import splitter
from scmle.data.splitting.splitters import temporal

ROWS = 120


class Rows:
    """A seeded frame carrying every role column a strategy can read."""

    @staticmethod
    def frame():
        """The frame."""
        rng = numpy.random.default_rng(11)
        index = numpy.arange(ROWS)
        return pandas.DataFrame({
            "a": rng.normal(size=ROWS),
            "b": rng.normal(size=ROWS),
            "y": (index % 3 == 0).astype(int),
            "grp": [f"g{i % 12}" for i in index],
            "t": pandas.date_range("2026-01-01", periods=ROWS, freq="D"),
            "x": rng.uniform(0, 1000, size=ROWS),
            "north": rng.uniform(0, 1000, size=ROWS),
            "e": (index % 4 != 0).astype(int),
            "arm": (index % 2).astype(int),
            "l1": (index % 2 == 0).astype(int),
            "l2": (index % 5 == 0).astype(int),
            "split_side": (index >= 100).astype(int),
        })

    @staticmethod
    def config(strategy, task, **data):
        """A project specification for one strategy."""
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data),
            task=task.value,
            validation={"strategy": strategy, "folds": 3, "test": 0.2, "seed": 3},
        )

    @staticmethod
    def summary(split):
        """The token-free content of a split."""
        return {
            "manifest": split.manifest.to_dict(),
            "fingerprint": split.manifest.fingerprint,
            "features": list(split.features.columns),
            "rows": len(split.features),
            "target": split.target.tolist()[:10],
            "test": [split.test.ids, split.test.opened],
        }


class TestSplitter:
    """`splitters`: every validation strategy through `Splitter`."""

    def teststrategies(self, golden):
        frame = Rows.frame()
        binary = tasks.Task.BINARY
        cases = {
            "auto": ("auto", binary, {}),
            "autoregression": ("auto", tasks.Task.REGRESSION, {}),
            "random": ("random", binary, {}),
            "stratified": ("stratified", binary, {}),
            "events": ("stratified_events", tasks.Task.SURVIVAL, {"event": "e"}),
            "multilabel": ("multilabel_stratified", tasks.Task.MULTILABEL, {"targets": ["y", "l1", "l2"]}),
            "treatment": ("treatment_stratified", tasks.Task.UPLIFT, {"treatment": "arm"}),
            "group": ("group", binary, {"group": "grp"}),
            "temporal": ("temporal", binary, {"time": "t"}),
            "temporalgroup": ("temporal", binary, {"time": "t", "group": "grp"}),
            "rolling": ("rolling", binary, {"time": "t"}),
            "grouped": ("grouped_temporal", binary, {"time": "t", "group": "grp"}),
            "spatial": ("spatial_block", binary, {}),
        }
        observed = {}
        for name, (strategy, task, data) in cases.items():
            spec = golden.capture(Rows.config, strategy, task, **data)
            if isinstance(spec, dict):
                observed[name] = spec
                continue
            manager = golden.capture(splitter.Splitter, spec, task)
            if isinstance(manager, dict):
                observed[name] = manager
                continue
            result = golden.capture(manager.split, frame)
            observed[name] = {
                "scheme": splitter.scheme(spec, task),
                "strategy": manager.strategy,
                "select": golden.capture(manager.select, frame),
                "split": result if isinstance(result, dict) else Rows.summary(result),
            }
        preset = splitter.STRATEGIES["preset"](Rows.config("stratified", binary), binary)
        observed["preset"] = golden.capture(preset.partition, frame)
        observed["presetregression"] = golden.capture(
            splitter.STRATEGIES["preset"](Rows.config("random", tasks.Task.REGRESSION), tasks.Task.REGRESSION).partition,
            frame,
        )
        observed["absent"] = splitter.absent(
            frame["y"].to_numpy(),
            partitions.Partition(numpy.arange(100), numpy.arange(100, 120), [(numpy.arange(50), numpy.arange(50, 100))]),
            {"1": 3},
        )
        observed["tuplify"] = partitions.tuplify(numpy.array([3, 1, 2]))
        golden.check("strategies", observed)

    def testtemporal(self, golden):
        times = numpy.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        folds = [(numpy.array([0, 1, 2, 3]), numpy.array([3, 4, 5])), (numpy.array([0, 1, 2, 3, 4, 5]), numpy.array([6, 7]))]
        entities = numpy.array(["a", "b", "a", "c", "b", "c", "a", "d", "d", "e"])
        observed = {
            "untie": temporal.untie(times, folds, 1),
            "untieleast": golden.capture(temporal.untie, times, folds, 5),
            "apart": temporal.apart(entities, folds, 1, 0),
            "apartleast": golden.capture(temporal.apart, entities, folds, 9, 0),
        }
        golden.check("temporal", observed)

    def testlockbox(self, golden):
        features = pandas.DataFrame({"a": [1.0, 2.0]})
        target = pandas.Series([0, 1])
        box = lockbox.Resident(features, target, (5, 6))
        token = box.mint()
        early = golden.capture(box.open, "wrong")
        box.bind("digest")
        unbound = golden.capture(box.open, token)
        opened = box.open(token, "digest")
        again = golden.capture(box.open, token, "digest")
        box.close()
        observed = {
            "early": early,
            "unbound": unbound,
            "opened": opened,
            "again": again,
            "state": [box.ids, box.opened, box.binding],
            "rebind": golden.capture(box.bind, "other"),
        }
        golden.check("lockbox", observed)


class TestInner:
    """`inner_cv`, `iterative` and `duplicates`."""

    def testinner(self, golden):
        frame = Rows.frame()
        labels = frame["y"]
        plans = {
            "plain": profiles.Blueprint(numeric=("a", "b"), categorical=()),
            "group": profiles.Blueprint(numeric=("a", "b"), categorical=(), group="grp"),
            "time": profiles.Blueprint(numeric=("a", "b"), categorical=(), timestamp="t"),
        }
        observed = {}
        for name, plan in plans.items():
            for classification in (True, False):
                cv = inner_cv.tailor(plan, classification, 3, 0)
                observed[f"{name}-{classification}"] = {
                    "splits": cv.get_n_splits(frame, labels),
                    "folds": golden.capture(lambda c: [[train.tolist(), test.tolist()] for train, test in c.split(frame, labels)], cv),
                }
        observed["shrink"] = [
            repr(inner_cv.shrink(model_selection.KFold(5), 2)),
            repr(inner_cv.shrink(model_selection.StratifiedKFold(5, shuffle=True, random_state=0), 3)),
            repr(inner_cv.shrink(3, 2)),
        ]
        calibrated = inner_cv.Calibrated(linear_model.LogisticRegression(), cv=3)
        calibrated.fit(frame[["a", "b"]], labels)
        observed["calibrated"] = calibrated.predict_proba(frame[["a", "b"]].head(5))
        labels = numpy.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [1, 1]])
        observed["assign"] = iterative.assign(labels, [0.6, 0.2, 0.2], 0)
        dupes = pandas.DataFrame({"a": [1, 2, 1, 3, 2], "b": ["x", "y", "x", "z", "q"]})
        observed["group"] = [duplicates.group(dupes, ["a", "b"]), duplicates.group(dupes, ["a"])]
        golden.check("inner", observed)
