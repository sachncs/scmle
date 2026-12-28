"""Golden behaviour of custody: carving, manifests, Merkle roots, sealing."""

from unittest import mock

import numpy
import pandas

from scmle.assurance.custody import carve
from scmle.assurance.custody import manifest
from scmle.assurance.custody import merkle
from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
from scmle.assurance.custody import vault
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from scmle.data.splitting.splitters import lockbox
from tests.golden.assurance.worlds import Worlds

DIGEST = "9" * 64
CHARTER = "8" * 64


class World:
    """A small binary table and its development split."""

    @staticmethod
    def frame(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "x": rng.normal(size=rows),
                "z": rng.normal(size=rows),
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )

    @staticmethod
    def spec(**data):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data),
            validation=tasks.Validation(strategy="stratified", seed=5),
        )

    @staticmethod
    def tokenless(entries):
        """Journal entries with one-time tokens replaced."""
        out = []
        for entry in entries:
            detail = dict(entry.get("detail") or {})
            for key in ("token", "binding"):
                if key in detail:
                    detail[key] = "<token>"
            out.append({**entry, "detail": detail})
        return out


class TestCarve:
    def test_parts(self, golden):
        rng = numpy.random.default_rng(3)
        size = 60
        labels = rng.integers(0, 2, size)
        groups = numpy.arange(size) // 3
        dupes = numpy.where(numpy.arange(size) % 10 == 0, 1, -1)
        times = numpy.arange(size, dtype=float)
        units = carve.Units.label(size, groups, None).labels
        dev = numpy.arange(size)
        folds = [(dev[dev % 3 != k], dev[dev % 3 == k]) for k in range(3)]
        forest = carve.Forest.of(6)
        with mock.patch.object(carve.Forest, "union", autospec=True) as union:
            forest.link(numpy.array([0, 0, 1, 2, 2, 2]))
        pairs = [tuple(call.args[1:]) for call in union.call_args_list]
        walk = numpy.cumsum(rng.normal(size=200))
        golden.check(
            "custody_carve",
            {
                "derive": carve.Carve.derive(CHARTER, DIGEST, 4),
                "link": pairs,
                "unitize": [
                    units,
                    carve.Units.label(size, None, dupes).labels,
                    carve.Units.label(6, None, None).labels,
                ],
                "pick": carve.Units(labels=units).pick(
                    labels, 0.25, numpy.random.default_rng(0)
                ),
                "choose": carve.Times(values=times).choose(
                    0.25, 2, numpy.random.default_rng(0)
                ),
                "enclose": carve.Units(labels=units).enclose(
                    numpy.isin(units, [0, 1])
                ),
                "quarantine": carve.Times.quarantine(
                    numpy.arange(size) >= 45, numpy.arange(size), size
                ),
                "autocorrelation": carve.Dependence(
                    values=walk
                ).autocorrelation(5),
                "acf": [
                    carve.Dependence(values=walk).embargo(),
                    carve.Dependence(values=rng.normal(size=200)).embargo(10),
                ],
                "restrict": carve.Carve.restrict(folds, dev, dev[:40]),
                "validate": [
                    golden.outcome(
                        carve.Carve.validate, size, 0.25, labels=labels
                    ),
                    golden.outcome(carve.Carve.validate, size, 0.0),
                    golden.outcome(
                        carve.Carve.validate, size, 0.25, labels=labels[:5]
                    ),
                ],
                "block": carve.Times(values=times).block(
                    carve.Units(labels=units),
                    0.25,
                    2,
                    numpy.random.default_rng(1),
                ),
                "stratify": [
                    carve.Units(labels=units).stratify(
                        labels, 0.25, numpy.random.default_rng(2)
                    ),
                    carve.Units(labels=units).stratify(
                        None, 0.25, numpy.random.default_rng(2)
                    ),
                ],
                "divide": carve.Carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter=CHARTER,
                    data=DIGEST,
                    labels=labels,
                ),
                "divide_grouped": carve.Carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter=CHARTER,
                    data=DIGEST,
                    groups=groups,
                    duplicates=dupes,
                ),
                "divide_timed": carve.Carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter=CHARTER,
                    data=DIGEST,
                    times=times,
                    embargo=3,
                ),
            },
        )


class TestMerkle:
    def test_digests(self, golden):
        frame = pandas.DataFrame(
            {
                "a": [1.0, numpy.nan, 3.5],
                "b": ["x", None, "z"],
                "c": pandas.to_datetime(["2026-01-01", "2026-01-02", None]),
            }
        )
        leaves = merkle.Tree(frame=frame).leaves([0, 1, 2])
        golden.check(
            "custody_merkle",
            {
                "canonical": [
                    merkle.Cell(value=v).render()
                    for v in (
                        1,
                        1.5,
                        "s",
                        None,
                        True,
                        numpy.nan,
                        numpy.int64(3),
                        pandas.Timestamp("2026-01-01"),
                    )
                ],
                "tagged": [
                    merkle.Cell(value=v).tag() for v in (1, 1.0, "1", None)
                ],
                "digest": merkle.Tree.leaf(3, [("a", 1.0), ("b", "x")]),
                "fingerprints": leaves,
                "combine": merkle.Tree.combine(leaves[0], leaves[1]),
                "fold": [
                    merkle.Tree.fold(leaves),
                    merkle.Tree.fold(leaves[:1]),
                    merkle.Tree.fold([]),
                ],
                "merkleize": merkle.Tree(frame=frame).root([0, 1, 2]),
            },
        )


class TestManifest:
    def test_records(self, golden):
        frame = World.frame(rows=20)
        record = manifest.Manifest(
            strategy="stratified",
            seed=1,
            embargo=0,
            digests=manifest.Digests(charter=CHARTER, data=DIGEST),
            sets=manifest.Sets(
                exploration=(0, 1, 2, 3, 4, 5, 6, 7),
                confirmation=(8, 9, 10),
                embargo=(11,),
                final=tuple(range(12, 20)),
            ),
            folds=(((0, 1, 2, 3), (4, 5, 6, 7)), ((4, 5, 6, 7), (0, 1, 2, 3))),
            isolation=(("C", "vault process"),),
            scope="confirmatory",
            notes=("note",),
            roots=(
                ("confirmation", merkle.Tree(frame=frame).root([8, 9, 10])),
            ),
        )
        golden.check(
            "custody_manifest",
            {
                "ids": [
                    manifest.Sets.integers((3, 1, 2), "x"),
                    golden.outcome(manifest.Sets.integers, (1, 1), "x"),
                    golden.outcome(manifest.Sets.integers, ("a",), "x"),
                    golden.outcome(manifest.Sets.integers, [1], "x"),
                ],
                "body": record.body(),
                "sha256": record.sha256,
                "to_dict": record.encode(),
                "rowids": record.rowids(),
                "verify": golden.outcome(record.verify, frame),
                "verify_changed": golden.outcome(
                    record.verify, frame.assign(x=frame["x"] + 1)
                ),
                "restore": manifest.Manifest.decode(record.encode()) == record,
                "from_dict": manifest.Manifest.decode(record.encode()),
            },
        )


class TestSealed:
    def test_seal(self, golden, tmp_path):
        path = tmp_path / "custody_log.jsonl"
        log = sealed.Journal(path, key="k")
        first = log.append("C", "sealed", "orchestrator", {"rows": 3})
        log.append("C", "open", "confirmation")
        log.verify()
        held = lockbox.Resident(
            pandas.DataFrame({"a": [1.0, 2.0, 3.0]}),
            pandas.Series([0, 1, 0]),
            (10, 11, 12),
        )
        memory = sealed.Journal()
        box = sealed.Vault(memory, process=False)
        locker = box.adopt("C", held)
        before = locker.committed
        commitment = locker.commit("c" * 64, "l" * 64)
        token = locker.mint()
        rows = locker.open(token, claims="c" * 64, ledger="l" * 64)
        again = golden.outcome(locker.open, token)
        box.close()
        golden.check(
            "custody_sealed",
            {
                "digest": sealed.Locker.digest("c" * 64, "l" * 64),
                "hashed": sealed.Journal.hashed({"a": 1, "b": [1, 2]}),
                "authenticate": sealed.Journal(key=b"key").authenticate(
                    "e" * 64
                ),
                "first": first,
                "entries": log.entries,
                "head": log.head,
                "reload": sealed.Journal(path, key="k").entries,
                "file": path.read_text(encoding="utf-8").splitlines(),
                "locker_ids": locker.ids,
                "committed": [before, locker.committed],
                "commitment": commitment,
                "opened": [locker.opened, rows],
                "again": again,
                "level": box.level if hasattr(box, "level") else None,
                "memory": World.tokenless(memory.entries),
            },
        )


class TestVault:
    def test_open(self, golden):
        features = pandas.DataFrame({"a": [1.0, 2.0]})
        target = pandas.Series([0, 1])
        held = vault.Vault(features, target, (5, 6))
        try:
            unbound = golden.outcome(held.open, held.mint())
            held.bind("b")
            rows = held.open(held.mint(), "b")
            again = golden.outcome(held.open, held.mint(), "b")
            wrong = golden.outcome(held.open, "nope")
        finally:
            held.close()
        golden.check(
            "custody_vault",
            {"rows": rows, "wrong": wrong, "unbound": unbound, "again": again},
        )


class TestPipeline:
    def rows(self, ids, labels):
        return pipeline.Development(
            ids=ids,
            folds=[],
            labels=labels,
            groups=None,
            times=None,
            copies=ids,
        )

    def test_sequester(self, golden):
        frame = World.frame()
        spec = World.spec()
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(frame)
        box = sealed.Vault(sealed.Journal(), process=False)
        charter = Worlds.charter(effect=0.3, quota=5)
        outcome = pipeline.Sealing(
            charter=charter,
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            digest=DIGEST,
            vault=box,
        ).sequester()
        labels = frame["y"].to_numpy()
        dev = numpy.asarray(split.manifest.training)
        folds = [
            (numpy.asarray(a), numpy.asarray(b))
            for a, b in split.manifest.folds
        ]
        carved = carve.Carve.forgo(dev, folds, "too small")
        sealing = pipeline.Sealing(
            charter=charter,
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            digest=DIGEST,
            vault=sealed.Vault(sealed.Journal(), process=False),
        )

        try:
            golden.check(
                "custody_pipeline",
                {
                    "manifest": outcome.manifest.encode(),
                    "feasibility": outcome.feasibility,
                    "view": outcome.view,
                    "split": outcome.split.manifest,
                    "scarce": [
                        self.rows(dev, labels).scarce(0.25),
                        self.rows(dev, None).scarce(0.25),
                        self.rows(dev, labels[:12]).scarce(0.25),
                    ],
                    "assess": [
                        sealing.assess(400, 30),
                        sealing.assess(40, None),
                    ],
                    "forgo": carved,
                    "complete": self.rows(dev, labels).complete(carved),
                    "seal": sealing.lock((1, 2, 3)),
                    "sets": sorted(box.sets),
                },
            )
        finally:
            box.close()
