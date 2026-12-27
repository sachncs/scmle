"""Golden outputs of the remaining public API (`scmle.api`).

Erasure, parameter estimation, sequential estimation, clustering, curation
and the non-tabular capability checks.
"""

import json
import shutil
import types

import numpy
import pandas

from scmle.api import clustering
from scmle.api import curator
from scmle.api import erasure
from scmle.api import estimation
from scmle.api import sequential
from scmle.api.erasure import erasures
from scmle.api.erasure import holdings
from scmle.api.erasure import receipts
from scmle.api.erasure import steps
import scmle.api.non_tabular
import scmle.api.predict
from scmle.contracts import errors
from scmle.evaluation import parameter_estimation
from scmle.governance import registry
import tests.unit.test_non_tabular_project
import tests.unit.test_sequential_project
import tests.unit.test_unit_curator
import tests.unit.test_unit_estimation

KEY = "erasure-test-key"
# Fields of receipts and marks stamped with the wall clock or signed.
CLOCK = (
    "started",
    "finished",
    "retired",
    "signature",
    "observed",
    "at",
    "timestamp",
    "created",
    "sha256",
    "elapsed",
    "time",
    # Sizes and digests of run files that hold the clock or a temporary path.
    "bytes",
    "content",
    "snapshot",
)


class Holding:
    """A private copy of the trained project for a destructive test."""

    @staticmethod
    def copy(trained, tmp_path):
        shutil.copytree(trained.base, tmp_path / "world")
        base = tmp_path / "world"
        project = base / "project"
        run = next(p for p in project.iterdir() if p.name.startswith("run_"))
        return types.SimpleNamespace(base=base, project=project, run=run)

    @staticmethod
    def tree(folder):
        return sorted(
            str(path.relative_to(folder))
            for path in folder.rglob("*")
            if path.is_file()
        )


class TestErasure:
    def test_forgetting(self, golden, trained, tmp_path):
        world = Holding.copy(trained, tmp_path)
        job = erasure.Forgetting(
            [world.project],
            erasure.Dataset.of(world.base / "people.csv"),
            world.base / "receipts",
            "ticket 118",
        )
        preview = job.preview()
        receipt = job.execute(KEY)
        golden.check(
            "apiforgetting",
            {
                "request": job.request(),
                "preview": [step.encode() for step in preview],
                "receipt": receipt,
                "verify": [receipt.verify(KEY), receipt.verify("other")],
                "tally": receipt.tally(),
                "again": job.execute(KEY) == receipt,
                "kept": sorted(p.name for p in world.run.iterdir()),
                "retired": golden.outcome(
                    scmle.api.predict.load,
                    world.run / "model",
                    trusted=True,
                ),
            },
            masked=CLOCK,
        )

    def test_subject(self, golden, trained, tmp_path):
        world = Holding.copy(trained, tmp_path)
        source = world.base / "people.csv"
        subject = erasure.Subject(source, "id", ["P-0003", "P-0150"])
        receipt = erasure.Forgetting(
            [world.project],
            subject,
            world.base / "receipts",
            "request 118",
        ).execute(KEY)
        golden.check(
            "apisubject",
            {
                "describe": subject.describe(),
                "hashes": subject.hashes,
                "receipt": receipt,
                "rows": len(pandas.read_csv(source)),
                "refusals": [
                    golden.outcome(
                        erasure.Subject(source, "name", ["P-1"]).identities
                    ),
                    golden.outcome(erasure.Subject, source, "id", []),
                    golden.outcome(erasure.Dataset, []),
                    golden.outcome(
                        erasure.Forgetting(
                            [world.project],
                            erasure.Subject(source, "id", ["nobody"]),
                            world.base / "receipts",
                            "x",
                        ).execute,
                        KEY,
                    ),
                ],
            },
            masked=CLOCK,
        )

    def test_deletion(self, golden, trained, tmp_path):
        world = Holding.copy(trained, tmp_path)
        (world.project / "notes.txt").write_text("mine\n", encoding="utf-8")
        job = erasure.Deletion([world.project], world.base / "receipts", "x")
        receipt = job.execute(KEY)
        golden.check(
            "apideletion",
            {
                "request": job.request(),
                "receipt": receipt,
                "tally": receipt.tally(),
                "left": Holding.tree(world.project),
                "nokey": golden.outcome(
                    erasure.Deletion(
                        [world.base / "people.csv"], world.base / "r2", "y"
                    ).execute
                ),
                "blank": golden.outcome(
                    erasure.Deletion, [world.project], world.base, " "
                ),
                "self": golden.outcome(
                    erasure.Deletion(
                        [world.base], world.base / "receipts", "x"
                    ).execute,
                    KEY,
                ),
            },
            masked=CLOCK,
        )

    def test_retirement(self, golden, trained, tmp_path):
        world = Holding.copy(trained, tmp_path)
        store = registry.Registry(world.base / "registry")
        release = store.register("churn", world.base / "saved", trusted=True)
        job = erasure.Retirement(
            world.base / "registry",
            world.base / "receipts",
            "drift",
            "churn",
            release.version,
        )
        receipt = job.execute(KEY)
        copy = world.base / "registry" / release.path
        golden.check(
            "apiretirement",
            {
                "request": job.request(),
                "receipt": receipt,
                "mark": json.loads((copy / "retired.json").read_text()),
                "registration": holdings.registration(copy),
                "unversioned": golden.outcome(
                    erasure.Retirement,
                    world.base,
                    world.base,
                    "x",
                    model="churn",
                ),
            },
            masked=(*CLOCK, "operation", "content", "registered"),
        )

    def test_parts(self, golden, trained, tmp_path):
        world = Holding.copy(trained, tmp_path)
        wanted = erasure.Dataset.of(world.base / "people.csv").identities()
        survey = holdings.scan([world.project], wanted, world.base / "receipts")
        frame = pandas.DataFrame(
            {"id": ["a1", "b2", "a1", "c3"], "x": ["1", "2", "3", "4"]}
        )
        found = {
            "text": [
                erasures.text("ok", "reason"),
                golden.outcome(erasures.text, " ", "reason"),
                golden.outcome(erasures.text, 3, "reason"),
            ],
            "survey": {
                "runs": survey.runs,
                "plan": [step.encode() for step in survey.plan],
                "bundles": len(survey.bundles),
                "logs": survey.logs,
            },
            "read": golden.outcome(
                holdings.read, world.run / "dataset_manifest.json"
            ),
            "identities": len(
                holdings.identities(world.run / "dataset_manifest.json")
            ),
            "model": [s.encode() for s in holdings.model(world.run / "model")],
            "dossier": [s.encode() for s in holdings.dossier(world.run)],
            "fingerprint": [steps.fingerprint("a1"), steps.fingerprint(3)],
            "inventory": steps.inventory(world.base / "people.csv"),
            "matches": steps.matches(frame, "id", [steps.fingerprint("a1")]),
            "load": [
                steps.Step.load(
                    steps.Mark(
                        "/b", {"content": "c"}, "/r", "churn", 3
                    ).encode()
                ),
                golden.outcome(
                    steps.Step.load, {"action": "shred", "target": "/x"}
                ),
            ],
            "custody": sorted(erasure.CUSTODY),
        }
        for suffix in (".csv", ".tsv", ".parquet", ".jsonl"):
            path = tmp_path / f"data{suffix}"
            path.write_bytes(steps.Table.find(path).write(frame))
            purge = steps.Purge(
                str(path),
                {},
                "id",
                (steps.fingerprint("a1"), steps.fingerprint("z")),
            )
            order = steps.Order("forget-x", "ticket", KEY.encode())
            found[suffix] = [
                purge.perform(order),
                purge.perform(order),
                steps.Table.find(path).read(path).astype(str),
            ]
        golden.check("apierasureparts", found, masked=CLOCK)

    def test_receipts(self, golden, tmp_path):
        fields = {
            "identifier": "forget-0123456789abcdef",
            "kind": "forget",
            "reason": "ticket",
            "request": {"subject": {"digests": ["abc"]}},
            "steps": ({"action": "remove", "target": "/x", "result": {}},),
            "started": "2026-11-19T00:00:00+00:00",
            "finished": "2026-11-19T00:00:01+00:00",
        }
        signed = receipts.Receipt(**fields).sign(KEY)
        signed.write(tmp_path / "r.json")
        journal = receipts.Journal(tmp_path / "job")
        journal.record({"steps": []})
        journal.finish(0, {"removed": True})
        with (tmp_path / "job" / receipts.JOURNAL).open("a") as handle:
            handle.write('{"step": 1, "res')
        journal.finish(1, {"removed": False})
        (tmp_path / "bad.json").write_text("[1]", encoding="utf-8")
        golden.check(
            "apireceipts",
            {
                "signed": signed,
                "preimage": signed.preimage(),
                "read": receipts.Receipt.read(tmp_path / "r.json") == signed,
                "verify": [
                    signed.verify(KEY),
                    signed.verify("another"),
                    receipts.Receipt(**fields).verify(KEY),
                    receipts.Receipt.load(
                        {**signed.encode(), "reason": "changed"}
                    ).verify(KEY),
                ],
                "tally": signed.tally(),
                "format": golden.outcome(
                    receipts.Receipt.load, {**signed.encode(), "format": 2}
                ),
                "bad": golden.outcome(
                    receipts.Receipt.read, tmp_path / "bad.json"
                ),
                "journal": [journal.done(), journal.plan()],
            },
        )


class TestEstimation:
    def test_declarations(self, golden, tmp_path):
        enabled = estimation.declare(
            tests.unit.test_unit_estimation.estimand(),
            tests.unit.test_unit_estimation.policy(),
        )
        path = tmp_path / "declaration.json"
        path.write_text(json.dumps(enabled))
        (tmp_path / "s").mkdir()
        (tmp_path / "d").mkdir()
        stored = tests.unit.test_unit_estimation.store(tmp_path / "s", enabled)
        disabled = tests.unit.test_unit_estimation.store(
            tmp_path / "d", tests.unit.test_unit_estimation.disabled()
        )
        golden.check(
            "apiestimation",
            {
                "none": estimation.declare(None, None),
                "half": golden.outcome(
                    estimation.declare,
                    tests.unit.test_unit_estimation.estimand(),
                    None,
                ),
                "enabled": enabled,
                "fingerprint": estimation.fingerprint(enabled),
                "unwrap": estimation.unwrap(disabled, "c"),
                "wrongconfig": golden.outcome(
                    estimation.unwrap, disabled, "other"
                ),
                "restore": [
                    estimation.restore(disabled, "c"),
                    golden.outcome(estimation.restore, stored, "c"),
                ],
                "rebuild": estimation.rebuild(json.loads(json.dumps(enabled))),
                "causal": estimation.rebuild(
                    json.loads(
                        json.dumps(
                            estimation.declare(
                                tests.unit.test_unit_estimation.estimand(),
                                tests.unit.test_unit_estimation.ate("aipw_ate"),
                            )
                        )
                    )
                ),
                "decode": golden.outcome(
                    estimation.decode,
                    {"bad": 1},
                    errors.ArtifactError,
                    {"path": "p"},
                ),
                "load": estimation.load(path),
                "unreadable": golden.outcome(
                    estimation.load, tmp_path / "absent.json"
                ),
                "trace": estimation.trace(
                    "memory://frame", pandas.DataFrame({"x": [1.0, 2.0]})
                ),
            },
        )

    def test_estimate(self, golden, trainer, tmp_path):
        rng = numpy.random.default_rng(21)
        signal = rng.normal(size=80)
        frame = pandas.DataFrame(
            {
                "id": [f"S-{n}" for n in range(80)],
                "signal": signal,
                "outcome": 1.25 + 2.0 * signal + rng.normal(scale=0.1, size=80),
            }
        )
        estimand = parameter_estimation.Estimand(
            name="signal_slope",
            outcome="outcome",
            population="the declared project dataset",
            likelihood="gaussian",
            features=("signal",),
            assumptions=("the conditional mean is linear",),
        )
        policy = parameter_estimation.Config(estimator="linear")
        project = trainer.project(
            frame,
            tmp_path / "p",
            target="outcome",
            task="regression",
            estimand=estimand,
            policy=policy,
        )
        result = project.estimate(tmp_path / "artifact")
        refused = estimation.refuse(
            tmp_path / "refused",
            estimand,
            policy,
            errors.InputError("too few rows"),
        )
        golden.check(
            "apiestimate",
            {
                "estimate": result,
                "files": sorted(
                    p.name for p in (tmp_path / "artifact").iterdir()
                ),
                "refuse": json.loads(refused.read_text())
                if refused.is_file()
                else sorted(p.name for p in refused.iterdir()),
            },
            masked=(
                "created",
                "timestamp",
                "elapsed",
                "started",
                "finished",
                "time",
                "uri",
                "snapshot",
                "path",
            ),
        )


class TestSequential:
    def test_sequential(self, golden, tmp_path):
        frame = tests.unit.test_sequential_project.make_frame()
        project = sequential.Estimation(
            frame,
            tests.unit.test_sequential_project.make_estimand(),
            tests.unit.test_sequential_project.make_policy(),
            directory=tmp_path,
        )
        result = project.run()
        restored = sequential.Estimation(
            frame,
            tests.unit.test_sequential_project.make_estimand(),
            tests.unit.test_sequential_project.make_policy(),
            directory=tmp_path,
        ).recall()
        frame.to_csv(tmp_path / "panel.csv", index=False)
        golden.check(
            "apisequential",
            {
                "result": result,
                "digest": result.digest() == restored.digest(),
                "verify": project.verify(),
                "tabulate": list(
                    sequential.tabulate(tmp_path / "panel.csv").shape
                ),
                "refused": [
                    golden.outcome(
                        sequential.Estimation,
                        frame,
                        object(),
                        tests.unit.test_sequential_project.make_policy(),
                    ),
                    golden.outcome(
                        sequential.Estimation,
                        object(),
                        tests.unit.test_sequential_project.make_estimand(),
                        tests.unit.test_sequential_project.make_policy(),
                    ),
                ],
            },
            masked=(
                "created",
                "timestamp",
                "elapsed",
                "started",
                "finished",
                "time",
            ),
        )


class TestClustering:
    def test_clustering(self, golden, tmp_path):
        rng = numpy.random.default_rng(4)
        centres = numpy.repeat([[0.0, 0.0], [4.0, 4.0], [0.0, 5.0]], 40, 0)
        frame = pandas.DataFrame(
            centres + rng.normal(scale=0.6, size=centres.shape),
            columns=["u", "v"],
        )
        frame["id"] = [f"k{n}" for n in range(120)]
        frame["truth"] = numpy.repeat(["a", "b", "c"], 40)
        segmentation = clustering.cluster(
            frame,
            counts=(2, 3, 4),
            methods=("kmeans", "agglomerative"),
            rounds=3,
            seed=0,
            exclude=("id",),
            truth="truth",
        )
        saved = segmentation.save(tmp_path / "seg")
        golden.check(
            "apiclustering",
            {
                "metrics": segmentation.metrics,
                "describe": segmentation.describe(),
                "labels": segmentation.labels[:30],
                "agreement": segmentation.agreement,
                "evaluate": clustering.evaluate(
                    saved, frame, truth="truth", trusted=True
                ),
                "finite": clustering.finite(
                    {"a": float("nan"), "b": [1.0, float("inf")], "c": 2}
                ),
                "read": list(clustering.read(frame).columns),
                "check": golden.outcome(clustering.check, frame, ["absent"]),
                "agree": clustering.agree(frame, "truth", segmentation.labels),
                "unknown": golden.outcome(
                    clustering.cluster, frame, methods=("nope",)
                ),
            },
        )


class TestCuration:
    def test_curator(self, golden, tmp_path):
        source = tests.unit.test_unit_curator.adapter()
        made = curator.Curator(
            source, tests.unit.test_unit_curator.KEY, directory=tmp_path
        )
        result = made.run()
        path = tmp_path / "once.json"
        curator.emplace(path, b"first")
        golden.check(
            "apicurator",
            {
                "examine": made.examine(
                    "document", source.digest, len(source.dataset.samples)
                ),
                "run": result,
                "again": golden.outcome(made.run),
                "verify": curator.verify(
                    tmp_path / "modality_curation.json",
                    tests.unit.test_unit_curator.KEY,
                    result,
                ),
                "emplace": golden.outcome(curator.emplace, path, b"second"),
                "conform": [
                    curator.conform(
                        tests.unit.test_unit_curator.passport(),
                        "document",
                        "h",
                        3,
                    ),
                    golden.outcome(
                        curator.conform,
                        tests.unit.test_unit_curator.passport(modality="image"),
                        "document",
                        "h",
                        3,
                    ),
                    golden.outcome(
                        curator.conform,
                        tests.unit.test_unit_curator.passport(samples=4),
                        "document",
                        "h",
                        3,
                    ),
                ],
                "refusals": [
                    golden.outcome(
                        curator.Curator,
                        object(),
                        tests.unit.test_unit_curator.KEY,
                    ),
                    golden.outcome(curator.Curator, source, ""),
                ],
            },
            masked=("created", "timestamp", "signature", "time"),
        )

    def test_capabilities(self, golden, tmp_path):
        tabulated = {}
        for name in (
            # image_adapter is left out: it needs Pillow, an optional extra.
            "text_adapter",
            "metadata_video_adapter",
            "audio_adapter",
            "graph_adapter",
            "geospatial_adapter",
            "raster_adapter",
        ):
            adapter = getattr(tests.unit.test_non_tabular_project, name)()
            tabulated[name] = {
                "entitle": scmle.api.non_tabular.entitle(adapter),
                "invariant": scmle.api.non_tabular.invariant(adapter),
            }
        golden.check(
            "apicapabilities",
            {
                "adapters": tabulated,
                "qualify": scmle.api.non_tabular.qualify(
                    tests.unit.test_non_tabular_project.metadata_video_adapter()
                ),
                "delimit": scmle.api.non_tabular.delimit(
                    tests.unit.test_non_tabular_project.raster_adapter()
                ),
                "conform": golden.outcome(
                    scmle.api.non_tabular.conform,
                    tests.unit.test_non_tabular_project.text_adapter(),
                    tests.unit.test_non_tabular_project.metadata_video_adapter(),
                    scmle.api.non_tabular.entitle(
                        tests.unit.test_non_tabular_project.text_adapter()
                    ),
                ),
                "object": golden.outcome(
                    scmle.api.non_tabular.entitle, object()
                ),
                "optin": golden.outcome(
                    scmle.api.non_tabular.Modeler,
                    tests.unit.test_non_tabular_project.text_adapter(),
                    "k",
                    directory=tmp_path,
                ),
                "mismatch": golden.outcome(
                    scmle.api.non_tabular.Modeler,
                    tests.unit.test_non_tabular_project.text_adapter(),
                    "k",
                    experimental_opt_in=True,
                    directory=tmp_path,
                    observed=tests.unit.test_non_tabular_project.metadata_video_adapter(),
                ),
                "family": scmle.api.non_tabular.NON_TABULAR_MODEL_FAMILY,
            },
        )
