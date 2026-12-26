"""Golden behaviour of custody: carving, manifests, Merkle roots, sealing."""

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
        units = carve.unitize(size, groups, None)
        dev = numpy.arange(size)
        folds = [(dev[dev % 3 != k], dev[dev % 3 == k]) for k in range(3)]
        pairs = []
        carve.link(
            numpy.array([0, 0, 1, 2, 2, 2]), lambda a, b: pairs.append((a, b))
        )
        walk = numpy.cumsum(rng.normal(size=200))
        golden.check(
            "custody_carve",
            {
                "derive": carve.derive(CHARTER, DIGEST, 4),
                "link": pairs,
                "unitize": [
                    units,
                    carve.unitize(size, None, dupes),
                    carve.unitize(6, None, None),
                ],
                "pick": carve.pick(
                    units, labels, 0.25, numpy.random.default_rng(0)
                ),
                "choose": carve.choose(
                    times, 0.25, 2, numpy.random.default_rng(0)
                ),
                "enclose": carve.enclose(numpy.isin(units, [0, 1]), units),
                "quarantine": carve.quarantine(
                    numpy.arange(size) >= 45, numpy.arange(size), size
                ),
                "autocorrelation": carve.autocorrelation(walk, 5),
                "acf": [carve.acf(walk), carve.acf(rng.normal(size=200), 10)],
                "restrict": carve.restrict(folds, dev, dev[:40]),
                "validate": [
                    golden.outcome(carve.validate, size, 0.25, labels=labels),
                    golden.outcome(carve.validate, size, 0.0),
                    golden.outcome(
                        carve.validate, size, 0.25, labels=labels[:5]
                    ),
                ],
                "block": carve.block(
                    times, units, 0.25, 2, numpy.random.default_rng(1)
                ),
                "stratify": [
                    carve.stratify(
                        units, labels, 0.25, numpy.random.default_rng(2)
                    ),
                    carve.stratify(
                        units, None, 0.25, numpy.random.default_rng(2)
                    ),
                ],
                "divide": carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter_hash=CHARTER,
                    data_hash=DIGEST,
                    labels=labels,
                ),
                "divide_grouped": carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter_hash=CHARTER,
                    data_hash=DIGEST,
                    groups=groups,
                    duplicates=dupes,
                ),
                "divide_timed": carve.divide(
                    dev,
                    folds,
                    fraction=0.25,
                    seed=1,
                    charter_hash=CHARTER,
                    data_hash=DIGEST,
                    times=times,
                    embargo_rows=3,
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
        leaves = merkle.fingerprints(frame, [0, 1, 2])
        golden.check(
            "custody_merkle",
            {
                "canonical": [
                    merkle.canonical(v)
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
                "tagged": [merkle.tagged(v) for v in (1, 1.0, "1", None)],
                "digest": merkle.digest(3, [("a", 1.0), ("b", "x")]),
                "fingerprints": leaves,
                "combine": merkle.combine(leaves[0], leaves[1]),
                "fold": [
                    merkle.fold(leaves),
                    merkle.fold(leaves[:1]),
                    merkle.fold([]),
                ],
                "merkleize": merkle.merkleize(frame, [0, 1, 2]),
            },
        )


class TestManifest:
    def test_records(self, golden):
        frame = World.frame(rows=20)
        record = manifest.Manifest(
            strategy="stratified",
            seed=1,
            embargo=0,
            digests=manifest.Digests(CHARTER, DIGEST),
            sets=manifest.Sets(
                (0, 1, 2, 3, 4, 5, 6, 7),
                (8, 9, 10),
                (11,),
                tuple(range(12, 20)),
            ),
            folds=(((0, 1, 2, 3), (4, 5, 6, 7)), ((4, 5, 6, 7), (0, 1, 2, 3))),
            isolation=(("C", "vault process"),),
            scope="confirmatory",
            notes=("note",),
            roots=(("confirmation", merkle.merkleize(frame, [8, 9, 10])),),
        )
        golden.check(
            "custody_manifest",
            {
                "ids": [
                    manifest.ids((3, 1, 2), "x"),
                    golden.outcome(manifest.ids, (1, 1), "x"),
                    golden.outcome(manifest.ids, ("a",), "x"),
                    golden.outcome(manifest.ids, [1], "x"),
                ],
                "body": record.body(),
                "anchor": record.anchor(),
                "sha256": record.sha256,
                "to_dict": record.to_dict(),
                "rowids": record.rowids(),
                "verify": golden.outcome(record.verify, frame),
                "verify_changed": golden.outcome(
                    record.verify, frame.assign(x=frame["x"] + 1)
                ),
                "restore": manifest.restore(record.to_dict()) == record,
                "from_dict": manifest.Manifest.from_dict(record.to_dict()),
            },
        )


class TestSealed:
    def test_seal(self, golden, tmp_path):
        path = tmp_path / "custody_log.jsonl"
        log = sealed.Journal(path, signing_key="k")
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
        rows = locker.open(token, claims_hash="c" * 64, ledger_hash="l" * 64)
        again = golden.outcome(locker.open, token)
        box.close()
        golden.check(
            "custody_sealed",
            {
                "digest": sealed.digest("c" * 64, "l" * 64),
                "hashed": sealed.hashed({"a": 1, "b": [1, 2]}),
                "authenticate": sealed.authenticate("e" * 64, b"key"),
                "first": first,
                "entries": log.entries,
                "head": log.head,
                "reload": sealed.Journal(path, signing_key="k").entries,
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
    def test_sequester(self, golden):
        frame = World.frame()
        spec = World.spec()
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(frame)
        box = sealed.Vault(sealed.Journal(), process=False)
        charter = Worlds.charter(effect=0.3, quota=5)
        outcome = pipeline.sequester(
            charter=charter,
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            data_hash=DIGEST,
            vault=box,
        )
        labels = frame["y"].to_numpy()
        dev = numpy.asarray(split.manifest.training)
        folds = [
            (numpy.asarray(a), numpy.asarray(b))
            for a, b in split.manifest.folds
        ]
        carved = pipeline.forgo(dev, folds, "too small")
        try:
            golden.check(
                "custody_pipeline",
                {
                    "manifest": outcome.manifest.to_dict(),
                    "feasibility": outcome.feasibility,
                    "view": outcome.view,
                    "split": outcome.split.manifest,
                    "scarce": [
                        pipeline.scarce(labels, 0.25),
                        pipeline.scarce(None, 0.25),
                        pipeline.scarce(labels[:12], 0.25),
                    ],
                    "assess": [
                        pipeline.assess(charter, 400, 30),
                        pipeline.assess(charter, 40, None),
                    ],
                    "forgo": carved,
                    "complete": pipeline.complete(labels, carved, dev),
                    "seal": pipeline.seal(
                        sealed.Vault(sealed.Journal(), process=False),
                        frame,
                        "y",
                        (1, 2, 3),
                    ),
                    "sets": sorted(box.sets),
                },
            )
        finally:
            box.close()
