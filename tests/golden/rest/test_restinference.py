"""Golden tests for scmle.inference (evidence, guard, mapping, novelty,
validation, export and lowering)."""

import json
import threading
import time
import types

import numpy
import pandas
from sklearn import compose
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
import sklearn.preprocessing

from scmle.contracts import artifacts
from scmle.contracts import data
from scmle.contracts import lineage
from scmle.contracts import tasks
from scmle.data.validation import columns
from scmle.inference import evidence
from scmle.inference import export
from scmle.inference import guard
from scmle.inference import lowering
from scmle.inference import mapping
from scmle.inference import novelty
from scmle.inference import validation
from scmle.models import registry
from scmle.preparation import preprocessing
from tests.golden import extras

STAMP = "2026-10-20T10:00:00+00:00"


class TestEvidence:
    """Link and Linker."""

    def graph(self, path):
        graph = lineage.Graph(
            (
                lineage.Node(
                    identifier="source",
                    kind=lineage.Kind.RAW_SOURCE,
                    digest="sha256:src",
                ),
                lineage.Node(
                    identifier="bundle",
                    kind=lineage.Kind.BUNDLE,
                    digest="sha256:bundle",
                ),
            )
        )
        graph.connect(
            lineage.Edge(
                source="source", target="bundle", relationship="packages"
            )
        )
        record = graph.encode()
        record["graph_digest"] = graph.digest()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")

    def test_link(self, golden, tmp_path):
        path = tmp_path / "evidence" / "graph.json"
        self.graph(path)
        linker = evidence.Linker(path)
        fields = {
            "event": "event-1",
            "payload": "sha256:in",
            "prediction": "sha256:out",
            "bundle": "sha256:bundle",
            "timestamp": STAMP,
        }
        first = linker.link(**fields)
        second = linker.link(**fields)
        other = linker.link(**{**fields, "event": "event-2"})
        nobundle = tmp_path / "nobundle.json"
        nobundle.write_text(
            json.dumps(lineage.Graph().encode()), encoding="utf-8"
        )
        tampered = tmp_path / "tampered.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["graph_digest"] = "0" * 64
        tampered.write_text(json.dumps(record), encoding="utf-8")
        listed = tmp_path / "list.json"
        listed.write_text("[]", encoding="utf-8")
        golden.stamps = False
        golden.check(
            {
                "first": first.encode(),
                "second_same": first == second,
                "other": other.encode(),
                "node": first.node().encode(),
                "file": json.loads(path.read_text(encoding="utf-8")),
                "files": sorted(p.name for p in path.parent.iterdir()),
                "load": linker.load().encode(),
                "conflict": golden.attempt(
                    linker.link, **{**fields, "prediction": "x"}
                ),
                "wrong_bundle": golden.attempt(
                    linker.link, **{**fields, "bundle": "sha256:z"}
                ),
                "no_bundle": golden.attempt(
                    evidence.Linker(nobundle).link, **fields
                ),
                "tampered": golden.attempt(evidence.Linker(tampered).load),
                "listed": golden.attempt(evidence.Linker(listed).load),
                "blank": golden.attempt(
                    linker.link, **{**fields, "event": " "}
                ),
                "naive": golden.attempt(
                    linker.link,
                    **{**fields, "timestamp": "2026-10-20T10:00:00"},
                ),
                "badtime": golden.attempt(
                    linker.link, **{**fields, "timestamp": "never"}
                ),
            }
        )

    def test_write(self, golden, tmp_path):
        target = tmp_path / "a" / "b.json"
        evidence.Linker(target).write({"z": 1, "a": "é"})
        golden.check(
            {
                "text": target.read_text(encoding="utf-8"),
                "files": sorted(p.name for p in target.parent.iterdir()),
            }
        )


class TestGuard:
    """Readiness, Admission, assess, wellformed, mint and abandoned."""

    def snapshot(self, readiness):
        state = readiness.snapshot()
        state["completed"] = sorted(state["completed"])
        return state

    def test_readiness(self, golden):
        readiness = guard.Readiness()
        trail = [self.snapshot(readiness)]
        trail.append(golden.attempt(readiness.begin, guard.Phase.LOADING))
        trail.append(golden.attempt(readiness.complete, guard.Phase.VERIFYING))
        for step in guard.STEPS:
            readiness.begin(step)
            trail.append(self.snapshot(readiness))
            readiness.complete(step, note=f"{step.value} done")
            trail.append(self.snapshot(readiness))
        trail.append(readiness.ready)
        trail.append(golden.attempt(readiness.begin, guard.Phase.VERIFYING))
        trail.append(golden.attempt(readiness.begin, guard.Phase.READY))
        readiness.fail("broken")
        trail.append(self.snapshot(readiness))
        trail.append(golden.attempt(readiness.begin, guard.Phase.VERIFYING))
        golden.check(
            {
                "trail": trail,
                "phases": [p.value for p in guard.Phase],
                "steps": [s.value for s in guard.STEPS],
                "categories": [
                    guard.UnreadyError.category,
                    guard.OverloadedError.category,
                    guard.DeadlineError.category,
                ],
            }
        )

    def test_admission(self, golden):
        admission = guard.Admission(2, 5.0)
        results = {
            "limits": [
                golden.attempt(guard.Admission, 0, 1.0),
                golden.attempt(guard.Admission, 1, 0.0),
                golden.attempt(guard.Admission, 1, 1.0, strikes=0),
            ]
        }
        results["run"] = admission.run(lambda: 41 + 1)
        results["abandoned_inside"] = admission.run(guard.Admission.abandoned)
        results["abandoned_outside"] = guard.Admission.abandoned()

        def boom():
            raise TimeoutError("own timeout")

        results["raises"] = golden.attempt(admission.run, boom)
        with admission.admit(), admission.admit():
            results["overloaded"] = golden.attempt(admission.admit().__enter__)
        results["state"] = admission.state()
        results["flags"] = [admission.clear, admission.alive]
        readiness = guard.Readiness()
        for step in guard.STEPS:
            readiness.begin(step)
            readiness.complete(step)
        assessed = dict(readiness.assess(admission))
        assessed["completed"] = sorted(assessed["completed"])
        results["assess"] = assessed
        admission.close()
        golden.check(results)

    def test_timeout(self, golden):
        admission = guard.Admission(1, 0.05, strikes=1)
        release = threading.Event()
        seen = []

        def slow():
            release.wait(5)
            seen.append(guard.Admission.abandoned())
            return "late"

        results = {"timeout": golden.attempt(admission.run, slow)}
        results["state"] = admission.state()
        results["flags"] = [admission.clear, admission.alive]
        results["busy"] = golden.attempt(admission.run, lambda: 1)
        readiness = guard.Readiness()
        for step in guard.STEPS:
            readiness.begin(step)
            readiness.complete(step)
        assessed = dict(readiness.assess(admission))
        assessed["completed"] = sorted(assessed["completed"])
        results["assess"] = assessed
        release.set()
        deadline = time.monotonic() + 5
        while admission.state()["busy"] and time.monotonic() < deadline:
            time.sleep(0.01)
        results["after"] = admission.state()
        results["seen"] = seen
        results["recovered"] = admission.run(lambda: "ok")
        results["after_success"] = admission.state()
        admission.close()
        golden.check(results)

    def test_ids(self, golden):
        minted = guard.Ticket.mint()
        golden.check(
            {
                "wellformed": {
                    value: guard.Ticket.wellformed(value)
                    for value in (
                        "abc",
                        "A1._:-z",
                        "-start",
                        "",
                        "x" * 128,
                        "x" * 129,
                        "has space",
                        "ünicode",
                    )
                },
                "mint_shape": [
                    minted[:4],
                    len(minted),
                    guard.Ticket.wellformed(minted),
                ],
                "mint_unique": minted != guard.Ticket.mint(),
            }
        )


class TestMapping:
    """Mapper."""

    def test_apply(self, golden):
        frame = pandas.DataFrame(
            {" Age ": [1], "INCOME": [2], "old": [3], "keep": [4], "x": [5]}
        )
        expected = ["age", "income", "new", "keep"]
        golden.check(
            {
                "exact": list(mapping.Mapper().apply(frame, expected).columns),
                "renames": list(
                    mapping.Mapper(renames={"old": "new"})
                    .apply(frame, expected)
                    .columns
                ),
                "loose": list(
                    mapping.Mapper(
                        renames={"old": "new"},
                        insensitive=True,
                        whitespace=True,
                    )
                    .apply(frame, expected)
                    .columns
                ),
                "case_only": list(
                    mapping.Mapper(insensitive=True)
                    .apply(frame, expected)
                    .columns
                ),
                "normalize": [
                    mapping.Mapper().normalize(" A "),
                    mapping.Mapper(insensitive=True).normalize(" A "),
                    mapping.Mapper(whitespace=True).normalize(" A "),
                ],
                "unknown": golden.attempt(
                    mapping.Mapper(renames={"old": "zzz"}).apply,
                    frame,
                    expected,
                ),
                "clash": golden.attempt(
                    mapping.Mapper(renames={"old": "keep"}).apply,
                    frame,
                    expected,
                ),
                "double": golden.attempt(
                    mapping.Mapper(renames={"old": "new", "x": "new"}).apply,
                    frame,
                    expected,
                ),
                "unchanged": list(frame.columns),
            }
        )


class TestNovelty:
    """Strangeness."""

    def frame(self, rows, seed):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y"], rows),
            }
        )

    def test_score(self, golden):
        train = self.frame(300, 0)
        detector = novelty.Strangeness.fit(train, ("a", "b"), ("c",), seed=3)
        probe = pandas.concat(
            [
                self.frame(4, 1),
                pandas.DataFrame(
                    {
                        "a": [12.0, None, "text"],
                        "b": [0.0, 30.0, 0.0],
                        "c": ["x", "z", None],
                    }
                ),
            ],
            ignore_index=True,
        )
        categorical = novelty.Strangeness.fit(train, (), ("c",))
        golden.check(
            {
                "threshold": detector.threshold,
                "fences": detector.fences,
                "score": detector.score(probe.astype({"a": object})),
                "empty": novelty.Strangeness.fit(train, (), ()),
                "categorical": categorical.score(probe[["c"]].head(3)),
                "fence": novelty.Strangeness.fence(
                    pandas.DataFrame(
                        {"n": [1, 2, 3, 4, None], "t": list("abcde")}
                    ),
                    ("n", "t"),
                ),
            }
        )


class TestValidation:
    """Validator."""

    def schema(self):
        return artifacts.Interface(
            target="y",
            task="binary_classification",
            numeric=("a", "b"),
            categorical=("c",),
            dtypes={"a": "float64", "b": "float64", "c": "object"},
            categories={"c": ["x", "y"]},
            classes=(0, 1),
        )

    def test_report(self, golden):
        validator = validation.Validator(self.schema())
        frame = pandas.DataFrame(
            {
                "a": [1.0, None, 3.0],
                "c": ["x", "q", None],
                "y": [0, 1, 0],
                "extra": [1, 2, 3],
            }
        )
        good = pandas.DataFrame({"a": [1.0], "b": [2.0], "c": ["new"]})
        bad = pandas.DataFrame({"a": ["one"], "b": [2.0], "c": ["x"]})
        golden.check(
            {
                "report": validator.report(frame),
                "valid": validator.report(frame).valid,
                "describe": validator.describe(frame),
                "describe_empty": validator.describe(frame[["y"]]),
                "check_missing": golden.attempt(validator.check, frame),
                "check_good": golden.attempt(validator.check, good),
                "check_bad": golden.attempt(validator.check, bad),
                "many_unseen": validator.report(
                    pandas.DataFrame(
                        {
                            "a": [1.0] * 25,
                            "b": [1.0] * 25,
                            "c": [f"v{n:02d}" for n in range(25)],
                        }
                    )
                ),
            }
        )


class Exports:
    """Fitted pipelines and stand-in bundles for the ONNX helpers."""

    plan = data.Blueprint(numeric=("num",), categorical=("cat", "kind"))

    @classmethod
    def frame(cls, rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        cat = rng.choice(["a", "b", "c"], rows).astype(object)
        for index, level in enumerate(f"r{n}" for n in range(6)):
            cat[index * 7 : index * 7 + 2] = level
        cat[::31] = None
        return pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "cat": cat,
                "kind": rng.choice(["x", "y"], rows),
            }
        )

    @classmethod
    def bundle(cls):
        features = cls.frame()
        target = pandas.Series(numpy.where(features.num > 0.2, "yes", "no"))
        fitted = (
            preprocessing.Candidate(plan=cls.plan)
            .instantiate(
                registry.Catalog.stock().get("logistic_regression"),
                tasks.Task.BINARY,
                0,
            )
            .fit(features, target)
        )
        return types.SimpleNamespace(
            pipeline=fitted,
            schema=types.SimpleNamespace(
                numeric=("num",),
                categorical=("cat", "kind"),
                task="binary_classification",
            ),
            classes=("no", "yes"),
            calibrator=None,
            info=types.SimpleNamespace(model="logistic_regression"),
            prepare=lambda frame: frame,
        )

    @staticmethod
    def grouping(rare):
        encoder = sklearn.preprocessing.OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=5
        )
        frame = pandas.DataFrame(
            {"g": ["a"] * 10 + ["b"] * 10 + rare, "n": range(20 + len(rare))}
        )
        transformer = compose.ColumnTransformer(
            [("g", encoder, ["g"]), ("n", "passthrough", ["n"])]
        )
        model = pipeline.Pipeline(
            [("prep", transformer), ("model", linear_model.LinearRegression())]
        ).fit(frame, numpy.arange(20.0 + len(rare)))
        return model, frame


class TestExport:
    """export and lowering helpers that need no converter, and refusals."""

    def test_helpers(self, golden):
        bundle = Exports.bundle()
        graph = lowering.Graph.unwrap(bundle.pipeline)
        fitted = graph.model
        found = graph.masks()
        cast = sklearn.preprocessing.FunctionTransformer(
            columns.Quantitative.floating
        )
        odd = sklearn.preprocessing.FunctionTransformer(numpy.log1p)
        imputer = impute.SimpleImputer(strategy="constant", fill_value="?")
        clone = graph.uncast()
        golden.check(
            {
                "constants": {
                    "rows": export.ROWS,
                    "tolerance": export.DEFAULT_TOLERANCE,
                    "unit": export.UNIT,
                    "sentinel": lowering.SENTINEL,
                },
                "unwrap": type(fitted).__name__,
                "unwrap_bad": golden.attempt(lowering.Graph.unwrap, object()),
                "imputes": [
                    lowering.Node.wrap(imputer).prepared(),
                    lowering.Node.wrap(impute.SimpleImputer()).prepared(),
                    lowering.Node.wrap("x").prepared(),
                ],
                "casts": [
                    lowering.Node.wrap(cast).prepared(),
                    lowering.Node.wrap(
                        sklearn.preprocessing.FunctionTransformer()
                    ).prepared(),
                    lowering.Node.wrap(imputer).prepared(),
                    lowering.Node.wrap(
                        sklearn.preprocessing.StandardScaler()
                    ).prepared(),
                    golden.attempt(lowering.Node.wrap(odd).prepared),
                ],
                "passthrough": lowering.Node.identity()
                .transform(numpy.array([[1.5], [2.0]]))
                .tolist(),
                "masks": [
                    (type(mask).__name__, names) for mask, names in found
                ],
                "hidden": [mask.hidden for mask, ignored in found],
                "agree": golden.attempt(lowering.Graph.agree, found),
                "grouping": graph.grouping(),
                "leading": [
                    lowering.Node.wrap("drop").leading(),
                    lowering.Node.wrap(
                        sklearn.preprocessing.StandardScaler()
                    ).leading(),
                ],
                "named": [
                    lowering.Node.named(["a", "b"]),
                    golden.attempt(lowering.Node.named, [0, 1]),
                ],
                "uncast_steps": [name for name, ignored in clone.steps],
                "uncast_same": clone is fitted,
                "feed": export.Exporter(bundle).feed(
                    Exports.frame(rows=8, seed=5)
                ),
                "enough": [
                    golden.attempt(export.Gate.enough, None),
                    golden.attempt(
                        export.Gate.enough, pandas.DataFrame({"a": [1] * 10})
                    ),
                    len(
                        export.Gate.enough(
                            pandas.DataFrame({"a": [0] * export.ROWS})
                        )
                    ),
                ],
            }
        )

    def test_grouping(self, golden):
        model = Exports.grouping(["c"])[0]
        several = Exports.grouping(["c", "d"])[0]
        clone = lowering.Graph(model).uncast()
        encoder = clone.named_steps["prep"].transformers_[0][1]
        bundle = types.SimpleNamespace(
            pipeline=model,
            schema=types.SimpleNamespace(numeric=("n",), categorical=("g",)),
            prepare=lambda rows: rows,
        )
        probe = pandas.DataFrame(
            {"g": ["a", "c", "zz", None], "n": [1, 2, 3, 4]}
        )
        golden.check(
            {
                "grouping": lowering.Graph(model).grouping(),
                "replaced": [list(map(str, c)) for c in encoder.categories_],
                "replaced_unknown": encoder.handle_unknown,
                "grouper": type(
                    lowering.Node.wrap(
                        model.named_steps["prep"].transformers_[0][1]
                    ).grouper()
                ).__name__,
                "grouper_plain": lowering.Node.wrap(
                    sklearn.preprocessing.StandardScaler()
                ).grouper(),
                "feed": export.Exporter(bundle).feed(probe),
                "several_rare": golden.attempt(
                    lowering.Graph(several).grouping
                ),
            }
        )

    def test_decode(self, golden, tmp_path):
        bundle = types.SimpleNamespace(
            classes=("no", "yes"),
            info=types.SimpleNamespace(model="logistic_regression"),
        )

        def session(marker):
            meta = types.SimpleNamespace(
                custom_metadata_map={}
                if marker is None
                else {"label_codes": marker}
            )
            return types.SimpleNamespace(get_modelmeta=lambda: meta)

        graph = tmp_path / "model.onnx"
        graph.write_bytes(b"graph-bytes")
        gate = export.Gate(bundle)
        verified = gate.record(
            graph,
            {"rows": 299.0, "max_difference": 1e-6, "label_agreement": 1.0},
            1e-4,
        )
        skipped_path = tmp_path / "other.onnx"
        skipped_path.write_bytes(b"other")
        skipped = gate.record(skipped_path, None, 2e-4)
        golden.check(
            {
                "decoded": gate.decode(session("1"), [1, 0, 1]),
                "raw": gate.decode(session(None), [1, 0]),
                "other_marker": gate.decode(session("0"), [1]),
                "verified_path": verified,
                "verified": json.loads(verified.read_text(encoding="utf-8")),
                "skipped": json.loads(skipped.read_text(encoding="utf-8")),
            }
        )

    def test_missing(self, golden, tmp_path, monkeypatch):
        extras.Extras.hide(monkeypatch)
        bundle = Exports.bundle()
        held = pandas.DataFrame(
            {"num": [0.0] * 300, "cat": ["a"] * 300, "kind": ["x"] * 300}
        )
        golden.check(
            {
                "load": golden.attempt(export.Runtime.load),
                "export": golden.attempt(
                    export.Exporter(bundle).export, tmp_path / "m.onnx"
                ),
                "verify_small": golden.attempt(
                    export.Gate(bundle).verify, tmp_path / "m.onnx", None
                ),
                "verify": golden.attempt(
                    export.Gate(bundle).verify, tmp_path / "m.onnx", held
                ),
                "enrol": export.Runtime.enrol(),
            }
        )

    def test_extra(self, golden, tmp_path, monkeypatch):
        extras.Extras.need("onnx")
        extras.Extras.hide(monkeypatch, keep=("onnx",))
        bundle = Exports.bundle()
        held = Exports.frame(rows=300, seed=1)
        path = export.Exporter(bundle).export(tmp_path / "m.onnx")
        checked = export.Gate(bundle).verify(path, held)
        runtime = export.Runtime.load()
        golden.check(
            {
                "load": [
                    type(runtime.convert).__name__,
                    type(runtime.runtime).__name__,
                ],
                "export": [path.name, path.stat().st_size > 0],
                "verify": {
                    "rows": checked["rows"],
                    "agreement": checked["label_agreement"],
                    "close": checked["max_difference"] < 1e-4,
                },
                "small": golden.attempt(
                    export.Gate(bundle).verify, path, held.head(10)
                ),
            }
        )
