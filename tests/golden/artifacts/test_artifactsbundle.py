"""Golden outputs of the bundle parts, the store and the record readers.

The bundle is built from a small fitted pipeline (`Bundle.create`), not a
run, so these goldens are fast. `bundle.core`, `bundle.outputs` and the
conformal `bundle.intervals` are deferred (see test_artifactsdeferred.py).
"""

import dataclasses
import datetime
import json

import joblib
import numpy
import pandas

from scmle.artifacts import explanation_report
from scmle.artifacts import reproducibility
from scmle.artifacts import results
from scmle.artifacts import store
from scmle.artifacts.bundle import archive
from scmle.artifacts.bundle import environment
from scmle.artifacts.bundle import explanation
from scmle.artifacts.bundle import layout
from scmle.artifacts.bundle import model
from scmle.artifacts.bundle import provenance
from scmle.artifacts.bundle import seal
from scmle.artifacts.bundle import tombstone
from scmle.contracts import explanations

KEY = b"0123456789abcdef0123456789abcdef"
OTHER = b"fedcba9876543210fedcba9876543210"
# Manifest fields that name the machine, the checkout or library builds.
MACHINE = (
    "python",
    "sklearn",
    "pandas",
    "scmle",
    "libraries",
    "environment",
    "platform",
    "commit",
    "tree",
    "threads",
    "blas",
    "signature",
    "pipeline.joblib",
    "model_manifest.json",
)


class TestModel:
    def test_model(self, golden, fitted):
        bundle, features, target = fitted.binary()
        regressor = fitted.regressor()[0]
        info = provenance.Manifest.stamp(
            "lr",
            "v2",
            "auc",
            params={},
            strategy="s",
            threshold=0.4,
            seed=7,
            configuration="cfg",
            dataset="data",
            split="split",
        )
        golden.check(
            "bundlemodel",
            {
                "brier": [
                    model.Calibration.brier(
                        numpy.array([[1.0, 0.0], [0.0, 1.0]]),
                        numpy.array([0, 1]),
                        (0, 1),
                    ),
                    model.Calibration.brier(
                        numpy.array([[0.5, 0.5], [0.2, 0.8]]),
                        numpy.array([1, 0]),
                        (0, 1),
                    ),
                ],
                "levels": model.Training(
                    plan=fitted.plan,
                    features=features,
                    target="y",
                    task="binary_classification",
                ).levels(("cat",)),
                "schema": bundle.schema,
                "regressorschema": regressor.schema,
                "describe": model.Training(
                    plan=fitted.plan,
                    features=features,
                    target="y",
                    task="ordinal",
                    labels=("low", "high"),
                    graph="g",
                    group="grp",
                    time="t",
                ).describe(bundle.pipeline),
                "stamp": info,
                "info": bundle.info,
                "calibrate": bundle.calibrate(features, target, "sigmoid"),
                "calibrated": bundle.info.calibration,
                "refused": [
                    golden.outcome(bundle.calibrate, features, target, "platt"),
                    golden.outcome(
                        bundle.calibrate, features, target, "dirichlet"
                    ),
                    golden.outcome(regressor.calibrate, features, target),
                ],
            },
            masked=MACHINE,
        )

    def test_roundtrip(self, golden, fitted, tmp_path):
        bundle, features = fitted.binary()[:2]
        bundle.save(tmp_path / "b")
        golden.check(
            "bundleroundtrip",
            {
                "roundtrip": bundle.roundtrip(tmp_path / "b", features.head(5)),
                "tolerance": model.PARITY_TOLERANCE,
            },
        )


class TestArchive:
    def test_save(self, golden, fitted, tmp_path):
        bundle = fitted.binary()[0]
        root = bundle.save(tmp_path / "b", signing_key=KEY)
        manifest = json.loads((root / layout.MANIFEST_FILE).read_text("utf-8"))
        signed = json.loads((root / seal.SIGNATURE_FILE).read_text("utf-8"))
        loaded = model.Bundle.load(root, signing_key=KEY)
        unsigned = bundle.save(tmp_path / "u")
        golden.check(
            "bundlesave",
            {
                "members": sorted(p.name for p in root.iterdir()),
                "manifest": manifest,
                "schemafile": json.loads(
                    (root / layout.SCHEMA_FILE).read_text("utf-8")
                ),
                "signaturekeys": sorted(signed),
                "algorithm": signed["algorithm"],
                "signed": signed["signature"]
                == seal.Signature(key=KEY).sign(
                    (root / layout.MANIFEST_FILE).read_bytes()
                ),
                "loaded": {
                    "info": loaded.info,
                    "schema": loaded.schema,
                    "extras": [loaded.plus, loaded.report, loaded.weights],
                },
                "unsigned": golden.outcome(model.Bundle.load, unsigned),
                "trusted": model.Bundle.load(unsigned, trusted=True).info.model,
                "wrongkey": golden.outcome(
                    model.Bundle.load, root, signing_key=OTHER
                ),
                "resaved": [
                    p.name for p in sorted(bundle.save(root).iterdir())
                ],
            },
            masked=MACHINE,
        )

    def test_members(self, golden, fitted, tmp_path):
        bundle = fitted.regressor()[0]
        bundle.report = {"b": 2, "a": 1}
        bundle.quantile = {"q": 1}
        bundle.plus = {"c": 1}
        bundle.weights = {"w": 1}
        bundle.novelty = {"n": 1}
        bundle.calibrator = {"k": 1}
        bundle.history = pandas.DataFrame({"num": [1.0]})
        root = bundle.save(tmp_path / "b")
        files = json.loads((root / layout.MANIFEST_FILE).read_text("utf-8"))
        loaded = model.Bundle.load(root, trusted=True)
        found = {
            "files": list(files["files"]),
            "coverage": (root / layout.COVERAGE_FILE).read_text("utf-8"),
            "loaded": [
                loaded.quantile,
                loaded.plus,
                loaded.weights,
                loaded.novelty,
                loaded.calibrator,
                loaded.report,
                loaded.history,
            ],
        }
        (root / layout.COVERAGE_FILE).write_text("{}", encoding="utf-8")
        found["modified"] = golden.outcome(
            model.Bundle.load, root, trusted=True
        )
        golden.check("bundlemembers", found)

    def test_parts(self, golden, fitted, tmp_path):
        bundle = fitted.binary()[0]
        root = bundle.save(tmp_path / "b")
        document = json.loads((root / layout.MANIFEST_FILE).read_text("utf-8"))
        snapshot = archive.Snapshot.read(root)
        info = provenance.Manifest.admit(document)
        members = archive.Members(root=root, info=info)
        joblib.dump({"a": 1}, root / "m.joblib")
        pickled = archive.Members(
            root=root,
            info=dataclasses.replace(
                info,
                files={
                    "m.joblib": provenance.Manifest.checksum(root / "m.joblib")
                },
            ),
        )
        found = {
            "snapshot": {
                "manifest": snapshot.manifest,
                "schema": snapshot.schema,
                "text": snapshot.text
                == (root / layout.MANIFEST_FILE).read_bytes(),
                "layout": snapshot.layout
                == (root / layout.SCHEMA_FILE).read_bytes(),
            },
            "admit": info,
            "formats": [
                golden.outcome(
                    provenance.Manifest.admit, {**document, "format": value}
                )
                for value in (9, 11, None)
            ],
            "noschema": golden.outcome(
                provenance.Manifest.admit,
                {
                    **document,
                    "files": {
                        k: v
                        for k, v in document["files"].items()
                        if k != layout.SCHEMA_FILE
                    },
                },
            ),
            "authenticate": golden.outcome(
                snapshot.authenticate, info, True, None
            ),
            "authenticateuntrusted": golden.outcome(
                snapshot.authenticate, info, False, None
            ),
            "resolve": [
                members.resolve(layout.NOVELTY_FILE, "x"),
                members.resolve(layout.MODEL_FILE, "x")
                == (root / layout.MODEL_FILE).read_bytes(),
            ],
            "unpickle": pickled.unpickle("m.joblib", "x"),
            "pipeline": type(members.pipeline()),
            "hydrate": [type(item) for item in members.hydrate()],
            "restore": [type(item) for item in members.restore()],
        }
        (root / layout.MODEL_FILE).write_bytes(b"0")
        found["changed"] = golden.outcome(
            members.resolve, layout.MODEL_FILE, "gone"
        )
        (tmp_path / "empty").mkdir()
        found["missing"] = golden.outcome(
            archive.Snapshot.read, tmp_path / "empty"
        )
        (tmp_path / "empty" / layout.MANIFEST_FILE).write_text("{")
        (tmp_path / "empty" / layout.SCHEMA_FILE).write_text("{}")
        found["broken"] = golden.outcome(
            archive.Snapshot.read, tmp_path / "empty"
        )
        golden.check("bundlearchive", found, masked=MACHINE)

    def test_rotate(self, golden, fitted, tmp_path):
        bundle = fitted.binary()[0]
        root = bundle.save(tmp_path / "b", signing_key=KEY)
        rotated = archive.Archive.rotate(root, KEY, OTHER)
        unsigned = bundle.save(tmp_path / "u")
        golden.check(
            "bundlerotate",
            {
                "rotated": rotated == root,
                "verify": [
                    seal.Signature.verify(root, OTHER),
                    golden.outcome(seal.Signature.verify, root, KEY),
                    seal.Signature.verify(unsigned, KEY),
                    seal.Signature.verify(root, None),
                ],
                "refused": [
                    golden.outcome(archive.Archive.rotate, root, "", KEY),
                    golden.outcome(archive.Archive.rotate, unsigned, KEY, KEY),
                    golden.outcome(
                        archive.Archive.rotate, tmp_path / "none", KEY, KEY
                    ),
                ],
                "leftovers": sorted(
                    p.name
                    for p in root.iterdir()
                    if p.name.startswith(".signature")
                ),
                "sign": seal.Signature(key=KEY).sign(b"manifest"),
            },
        )


class TestSmall:
    def test_layout(self, golden, tmp_path):
        (tmp_path / "f.bin").write_bytes(b"abc" * 1000)
        golden.check(
            "bundlelayout",
            {
                "shasum": provenance.Manifest.checksum(tmp_path / "f.bin"),
                "names": {
                    name: getattr(layout, name)
                    for name in dir(layout)
                    if name.isupper()
                },
            },
        )

    def test_provenance(self, golden):
        clean = {"commit": "a" * 40, "tree": environment.CLEAN}
        manifest = provenance.Manifest(
            model="lr", version="v1", metric="auc", seed=3
        )
        golden.check(
            "bundleprovenance",
            {
                "truncate": [
                    provenance.Manifest.truncate(v)
                    for v in ("1.9.1", "2.0", "3.0.6rc1", "x")
                ],
                "obstacles": [
                    provenance.Manifest.obstacles(clean),
                    provenance.Manifest.obstacles({}),
                    provenance.Manifest.obstacles(
                        {"commit": "abc", "tree": environment.DIRTY}
                    ),
                ],
                "manifest": manifest.encode(),
                "read": provenance.Manifest.read(manifest.encode()),
                "incompatible": manifest.incompatibilities(),
                "aged": provenance.Manifest.read(
                    {**manifest.encode(), "sklearn": "0.1", "scmle": "0.0.1"}
                ).incompatibilities(),
                "lock": len(manifest.lock()),
            },
            masked=MACHINE[:-2],
        )

    def test_environment(self, golden, tmp_path):
        threads, blas = environment.Environment.pools()
        current = environment.Environment.current()
        golden.check(
            "bundleenvironment",
            {
                "inventorytype": type(environment.Environment.inventory()),
                "revision": len(current.revision()) in (0, 40),
                "source": current.root.is_dir(),
                "state": current.state()
                in (environment.CLEAN, environment.DIRTY, environment.UNKNOWN),
                "stateoutside": environment.Environment(root=tmp_path).state(),
                "pools": [type(threads), type(blas)],
                "detect": sorted(environment.Environment.detect())
                == sorted(environment.Environment.detect()),
                "constants": [
                    environment.CLEAN,
                    environment.DIRTY,
                    environment.UNKNOWN,
                    environment.COMMIT_LENGTH,
                ],
            },
        )

    def test_tombstone(self, golden, tmp_path):
        mark = tombstone.Tombstone(directory=tmp_path)
        before = mark.read()
        clear = golden.outcome(mark.enforce)
        mark.mark({"reason": "erasure", "order": "o-1"})
        golden.check(
            "bundletombstone",
            {
                "before": before,
                "clear": clear,
                "read": mark.read(),
                "text": (tmp_path / tombstone.FILE).read_text("utf-8"),
                "enforce": golden.outcome(mark.enforce),
            },
        )

    def test_store(self, golden, tmp_path):
        first = store.Workspace.create(tmp_path / "runs")
        second = store.Workspace.create(tmp_path / "runs")
        first.write("a/b.json", {"x": 1, "when": datetime.date(2026, 1, 2)})
        first.save("notes.txt", "hello")
        opened = store.Workspace.open(first.directory)
        golden.check(
            "artifactsstore",
            {
                "pattern": [
                    first.run[:4],
                    len(first.run),
                    first.run[-3:],
                    second.run[-3:],
                ],
                "path": first.path("x/y.txt"),
                "json": (first.directory / "a/b.json").read_text("utf-8"),
                "text": (first.directory / "notes.txt").read_text("utf-8"),
                "opened": [opened.run == first.run, opened.directory],
                "missing": golden.outcome(
                    store.Workspace.open, tmp_path / "absent"
                ),
            },
        )


class TestResults:
    def test_evaluation(self, golden):
        old = {
            "run_id": "r1",
            "metric_greater_is_better": True,
            "selection_policy": "best",
            "test_metrics": {"auc": 0.9},
            "test_set_opened": True,
            "elapsed_seconds": 3.5,
        }
        current = results.Evaluation.write(old)
        golden.check(
            "artifactsresults",
            {
                "evaluation": current,
                "again": results.Evaluation.read(current),
                "newer": golden.outcome(
                    results.Evaluation.read, {"schema_version": 99}
                ),
                "bad": golden.outcome(
                    results.Evaluation.read, {"schema_version": "x"}
                ),
            },
        )


class TestReproducibility:
    @staticmethod
    def trial(name="t1", scores=(0.8, 0.9, 1.0), status="ok", std=0.1):
        return {
            "identifier": name,
            "model": "ridge",
            "strategy": "single",
            "params": {"alpha": 1.0},
            "status": status,
            "folds": list(scores),
            "score": sum(scores) / len(scores) if scores else 0.0,
            "deviation": std,
        }

    def facts(self, **changes):
        base = {
            "config": {"seed": 1},
            "dataset": {"digests": {"data": "abc"}},
            "split": "split-1",
            "trials": [self.trial("t1"), self.trial("t2", (0.5, 0.6, 0.7))],
            "selected": ("ridge", "single", '{"alpha": 1.0}'),
            "environment": "numpy==2.0",
            "parameter_estimation": None,
        }
        base.update(changes)
        return reproducibility.Facts.decode(base)

    def test_judge(self, golden, tmp_path):
        drift = self.facts(
            trials=[
                self.trial("t1", (0.81, 0.91, 1.01)),
                self.trial("t2", (0.5, 0.6, 0.7)),
            ]
        )
        large = self.facts(
            trials=[
                self.trial("t1", (0.3, 0.4, 0.5)),
                self.trial("t2", (0.5, 0.6, 0.7)),
            ]
        )
        run = tmp_path / "run"
        (run / "trials").mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"seed": 1}))
        (run / "dataset.json").write_text(
            json.dumps({"digests": {"data": "abc"}})
        )
        for item in self.facts().trials:
            (run / "trials" / f"{item['identifier']}.json").write_text(
                json.dumps(item)
            )
        golden.check(
            "artifactsreproducibility",
            {
                "exact": reproducibility.Comparison.judge(
                    self.facts(), self.facts()
                ),
                "environment": reproducibility.Comparison.judge(
                    self.facts(), self.facts(environment="numpy==2.1")
                ),
                "drift": reproducibility.Comparison.judge(self.facts(), drift),
                "large": reproducibility.Comparison.judge(self.facts(), large),
                "tolerant": reproducibility.Comparison.judge(
                    self.facts(), large, tolerance=100.0
                ),
                "status": reproducibility.Comparison.judge(
                    self.facts(),
                    self.facts(
                        trials=[
                            self.trial("t1", status="failed"),
                            self.trial("t2", (0.5, 0.6, 0.7)),
                        ]
                    ),
                ),
                "selection": reproducibility.Comparison.judge(
                    self.facts(),
                    self.facts(selected=("lasso", "single", "{}")),
                ),
                "structure": reproducibility.Comparison.judge(
                    self.facts(), self.facts(split="split-2")
                ),
                "compare": self.facts().compare(self.facts(config={"seed": 2})),
                "admit": reproducibility.Facts.admit(
                    {"identifier": "t", "folds": [1.0], "status": "ok"}
                ),
                "identify": reproducibility.Facts.identify(self.trial()),
                "reread": golden.outcome(reproducibility.Facts.read, run),
            },
        )


class TestExplanationReport:
    @staticmethod
    def evidence(decision="allowed", output=None):
        return explanations.Evidence(
            model_fingerprint="model-123",
            bundle_digest="sha256:bundle-123",
            input_fingerprint="input-123",
            snapshot=explanations.Snapshot(
                identifier="demo", version="v1", digest="sha256:data-123"
            ),
            lineage=explanations.Lineage(version=1, fingerprint="graph-123"),
            method=explanations.Method(
                name="permutation_importance", parameters={"repeats": 5}
            ),
            output=output,
            timestamp=datetime.datetime(2026, 10, 21, tzinfo=datetime.UTC),
            software="0.1.0b1",
            uncertainty={"status": "not_estimated"},
            stability={"status": "not_estimated"},
            limitations=("Associational evidence is not causal evidence.",),
            caveat="This explanation is associational.",
            clearance=explanations.Clearance(
                decision=decision,
                reason="The output was reviewed for disclosure.",
            ),
            links=(
                explanations.Link(
                    relation="diagnostic-report",
                    uri="diagnostics/permutation_importance.json",
                ),
            ),
        )

    def test_render(self, golden):
        renderer = explanation_report.Renderer()
        output = {"features": ["<b>age</b>", "income"], "scores": [0.5, 0.25]}
        golden.check(
            "artifactsexplanationreport",
            {
                "pretty": [
                    renderer.pretty(v)
                    for v in ({"b": 1, "a": [1, 2]}, "x", 1.5, None)
                ],
                "allowed": renderer.render(self.evidence(output=output)),
                "titled": renderer.render(
                    self.evidence(output=output), title="Custom <title>"
                ),
                "denied": renderer.render(
                    self.evidence(decision="denied", output=output)
                ),
                "document": renderer.document(
                    title="T",
                    method="m",
                    parameters={"k": 1},
                    output=[1, 2],
                    limitations=["limit"],
                    privacy={"decision": "allowed", "reason": "reviewed"},
                    links=[{"relation": "r", "uri": "u"}],
                    record={"id": 1},
                ),
            },
        )


class TestExplanation:
    def test_explanation(self, golden, fitted):
        bundle, frame = fitted.people()
        predictions = bundle.predict(frame)
        row = frame[predictions == "no"].iloc[0].to_dict()
        counterfactual = bundle.counterfactual(
            row, "yes", ["income", "city"], frame.head(100)
        )
        golden.check(
            "bundleexplanation",
            {
                "explain": bundle.explain(frame.head(4), frame.head(40)),
                "counterfactual": counterfactual,
                "unknown": golden.outcome(
                    bundle.counterfactual, row, "yes", ["nope"], frame
                ),
                "undesired": golden.outcome(
                    bundle.counterfactual, row, "maybe", ["income"], frame
                ),
                "prioritize": golden.outcome(
                    bundle.prioritize, frame.head(20), count=5
                ),
            },
        )

    def test_targets(self, golden, fitted):
        bundle, frame = fitted.people()
        label = explanation.Label(bundle, "yes")
        regressor, features, ignored = fitted.regressor()
        span = explanation.Range(regressor, (0.0, 2.0))
        golden.check(
            "bundletargets",
            {
                "labelprogress": label.progress(frame.head(6)),
                "labelreached": label.reached(frame.head(6)),
                "rangeprogress": span.progress(features.head(6)),
                "rangereached": span.reached(features.head(6)),
            },
        )
