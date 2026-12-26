"""Golden tests of `scmle.data.catalog`: canon, identity, inspection, manifest."""

import datetime
import decimal
import json

import numpy
import pandas

from scmle.data.catalog import canon
from scmle.data.catalog import evidence
from scmle.data.catalog import identity
from scmle.data.catalog import inspection
from scmle.data.catalog import manifest

DIGEST = "sha256:" + "ab" * 32


class Samples:
    """Small deterministic inputs shared by the catalog tests."""

    @staticmethod
    def frame():
        """A frame with gaps, a duplicate row and a label."""
        return pandas.DataFrame(
            {
                "x": [1.0, 2.0, None, 2.0, 5.0],
                "kind": ["a", "b", "b", "b", None],
                "y": [0, 1, 1, 1, 0],
            }
        )

    @staticmethod
    def inputs():
        """Values of every supported shape, keyed by a stable name."""
        return {
            "frame": Samples.frame(),
            "series": pandas.Series([1, 2, 2, None], name="s"),
            "matrix": numpy.arange(12.0).reshape(3, 4),
            "vector": numpy.array([3, 1, 2]),
            "cube": numpy.zeros((2, 2, 2)),
            "mapping": {"a": [1, 2, 3], "b": ["x", "y", "x"]},
            "ragged": {"a": [1, 2], "b": [1]},
            "records": [{"a": 1, "b": "x"}, {"a": 1, "b": "x"}, {"a": 2}],
            "values": [1, 2, 3, 3],
            "bytes": b"payload-bytes",
            "scalar": 42,
            "text": "hello",
            "empty": [],
        }


class TestCanon:
    """`canon`: canonical JSON and digests."""

    def testcanon(self, golden):
        values = {
            "nested": {"b": [1, 2.5, None], "a": {"z": True}},
            "tuple": (1, "two"),
            "set": {3, 1, 2},
            "frozen": frozenset({"q", "p"}),
            "date": datetime.date(2024, 1, 2),
            "moment": datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc),
            "naive": datetime.datetime(2024, 1, 2, 3, 4, 5),
            "numpy": numpy.int64(7),
            "float": numpy.float32(0.5),
            "bool": numpy.bool_(True),
            "bytes": b"\x00\x01",
            "nan": float("nan"),
            "inf": float("inf"),
            "decimal": decimal.Decimal("1.25"),
            "array": numpy.array([1, 2]),
            "object": object(),
        }
        observed = {}
        for name, value in values.items():
            observed[name] = {
                "canonicalize": golden.capture(canon.canonicalize, value),
                "normalise": golden.capture(canon.normalise, value),
                "canonize": golden.capture(canon.canonize, value),
                "fingerprint": golden.capture(canon.fingerprint, value),
            }
        observed["convert"] = [
            golden.capture(canon.convert, value)
            for value in ({"b": 1, "a": 2}, [3, 1], (1,), {2, 1}, frozenset({"x"}), {1: "int-key"})
        ]
        golden.check("canon", observed)


class TestIdentity:
    """`identity`: URIs, digests and `Source`."""

    def testidentity(self, golden):
        uris = ["S3://Bucket/Key.csv", "  https://host/a?b=1#c  ", "memory://", "C:\\data\\x.csv"]
        observed = {
            "normalize": {uri: golden.capture(identity.normalize, uri) for uri in uris[:3]},
            "assay": [
                golden.capture(identity.assay, value, "digest")
                for value in (DIGEST, "AB" * 32, "ab" * 31, "zz" * 32, "sha256:" + "CD" * 32)
            ],
        }
        source = identity.Source("s3://bucket/data.csv", " v1 ", "team", "export", "internal")
        observed["source"] = {
            "dict": source.to_dict(),
            "identity": source.identity,
            "roundtrip": identity.Source.from_dict(source.to_dict()) == source,
            "legacy": golden.capture(
                identity.Source.from_dict,
                {"uri": "s3://b/k", "acquisition_method": "m", "privacy_classification": "p"},
            ),
            "empty": golden.capture(identity.Source, "  "),
            "badversion": golden.capture(identity.Source, "memory://", 3),
            "default": identity.Source().to_dict(),
        }
        golden.check("identity", observed)


class TestEvidence:
    """`evidence`: field, missingness, duplication and label records."""

    def testevidence(self, golden):
        frame = Samples.frame()
        missing = inspection.tally(frame)
        duplicated = inspection.dedupe(frame)
        labeling, limits, blocks = inspection.summarize(frame, "y")
        observed = {
            "field": evidence.Field(" x ", " float64 ").to_dict(),
            "fieldlegacy": evidence.Field.from_dict({"name": "a", "kind": "int"}).to_dict(),
            "fieldempty": golden.capture(evidence.Field, "", "int"),
            "missingness": missing.to_dict(),
            "fraction": missing.fraction,
            "missingroundtrip": evidence.Missingness.from_dict(missing.to_dict()) == missing,
            "duplication": duplicated.to_dict(),
            "duplicationroundtrip": evidence.Duplication.from_dict(duplicated.to_dict()) == duplicated,
            "labeling": labeling.to_dict(),
            "labelroundtrip": evidence.Labeling.from_dict(labeling.to_dict()) == labeling,
            "limits": limits,
            "blocks": blocks,
        }
        golden.check("evidence", observed)


class TestInspection:
    """`inspection`: the observers of caller data."""

    def testcoerce(self, golden):
        observed = {}
        for name, value in Samples.inputs().items():
            observed[name] = golden.capture(inspection.coerce, value)
        observed["sequential"] = {
            name: inspection.sequential(value) for name, value in Samples.inputs().items()
        }
        observed["measure"] = inspection.measure(Samples.frame())
        observed["adopt"] = [
            inspection.adopt(Samples.frame()),
            inspection.adopt(pandas.Series([1, 2], name="n")),
        ]
        observed["tabulate"] = [
            golden.capture(inspection.tabulate, value)
            for value in (numpy.arange(4), numpy.ones((2, 2)), numpy.zeros((1, 1, 1)), numpy.array(5))
        ]
        observed["assemble"] = [
            golden.capture(inspection.assemble, value)
            for value in ({"a": [1, 2]}, {"a": 1, "b": 2}, {"a": [1], "b": [1, 2]})
        ]
        observed["fallback"] = [
            golden.capture(inspection.fallback, value) for value in (b"abc", 3.5, None, object())
        ]
        golden.check("coerce", observed)

    def testframe(self, golden):
        frame = Samples.frame()
        twin = pandas.DataFrame([[1, 2], [1, 2]], columns=["a", "a"])
        unhashable = pandas.DataFrame({"a": [[1], [1]]})
        observed = {
            "describe": inspection.describe(frame),
            "describetwin": inspection.describe(twin),
            "tally": inspection.tally(frame).to_dict(),
            "dedupe": inspection.dedupe(frame).to_dict(),
            "dedupetwin": inspection.dedupe(twin).to_dict(),
            "dedupeunhashable": inspection.dedupe(unhashable).to_dict(),
            "summarize": [
                golden.capture(inspection.summarize, frame, column)
                for column in ("y", "kind", None, "absent")
            ],
            "summarizenone": golden.capture(inspection.summarize, None, "y"),
            "extract": inspection.extract(frame, "dataframe", (5, 3)),
        }
        golden.check("frame", observed)

    def testexamine(self, golden):
        observed = {}
        for name, value in Samples.inputs().items():
            observed[name] = golden.capture(inspection.examine, value, None, None)
        observed["labelled"] = inspection.examine(Samples.frame(), "y", None)
        observed["supplied"] = inspection.examine(Samples.frame(), None, DIGEST)
        observed["opaque"] = golden.capture(inspection.examine, object(), None, None)
        observed["opaquesupplied"] = golden.capture(inspection.examine, object(), None, DIGEST)
        observed["scrutinize"] = inspection.scrutinize(Samples.frame(), "dataframe", (5, 3), "y", None)
        observed["weigh"] = inspection.weigh(b"raw", "bytes", (3,), None, None)
        observed["weighlabel"] = golden.capture(inspection.weigh, b"raw", "bytes", (3,), "y", DIGEST)
        golden.check("examine", observed)


class TestManifest:
    """`manifest`: the `Catalog` record and its helpers."""

    def testhelpers(self, golden):
        legacy = {
            "source": {"uri": "s3://b/k", "acquisition_method": "m"},
            "columns": [{"name": "a", "data_type": "int"}],
        }
        observed = {
            "census": [
                golden.capture(manifest.census, samples, version)
                for samples, version in (
                    (1, manifest.CATALOG_SCHEMA_VERSION),
                    (True, manifest.CATALOG_SCHEMA_VERSION),
                    (-1, manifest.CATALOG_SCHEMA_VERSION),
                    (1, 99),
                    (1, "2"),
                )
            ],
            "version": manifest.CATALOG_SCHEMA_VERSION,
            "adopt": manifest.adopt("s3://bucket/a").to_dict(),
            "withhold": [
                manifest.withhold(identity.Source("memory://")),
                manifest.withhold(identity.Source("memory://", owner="o", acquisition="a", privacy="p")),
            ],
            "fingerprint": [
                golden.capture(manifest.fingerprint, value)
                for value in ({"content": DIGEST}, {"content": "AB" * 32}, {}, {"content": DIGEST, "x": DIGEST})
            ],
            "lift": golden.capture(manifest.lift, json.loads(json.dumps(legacy))),
            "lower": golden.capture(manifest.lower, manifest.lift(json.loads(json.dumps(legacy)))),
        }
        golden.check("helpers", observed)

    def testcatalog(self, golden, tmp_path):
        catalog = manifest.Catalog.observe(
            Samples.frame(),
            source=identity.Source("s3://bucket/frame.csv", owner="team"),
            label_column="y",
            limitations=("extra",),
            release_blockers=("custom", "custom"),
        )
        path = tmp_path / "catalog.json"
        catalog.write(path)
        reread = manifest.Catalog.read(path)
        tampered = json.loads(path.read_text())
        tampered["samples"] = 99
        (tmp_path / "bad.json").write_text(json.dumps(tampered))
        (tmp_path / "junk.json").write_text("not json")
        gleaned = manifest.Catalog.glean(
            "memory://",
            "custom",
            (2,),
            (evidence.Field("a", "int"),),
            2,
            catalog.missingness,
            catalog.duplicates,
            catalog.label,
            DIGEST,
            ("adapter",),
            ("b", "b"),
        )
        observed = {
            "dict": catalog.to_dict(),
            "digest": catalog.digest,
            "canonize": catalog.canonize(),
            "contents": catalog.contents(),
            "reread": reread == catalog,
            "load": manifest.load(path),
            "vet": manifest.vet(catalog),
            "tampered": golden.capture(manifest.Catalog.read, tmp_path / "bad.json"),
            "junk": golden.capture(manifest.Catalog.read, tmp_path / "junk.json"),
            "missing": golden.capture(manifest.Catalog.read, tmp_path / "absent.json"),
            "gleaned": gleaned.to_dict(),
            "fromdict": manifest.Catalog.from_dict(catalog.to_dict()) == catalog,
            "inputs": {
                name: golden.capture(lambda value: manifest.Catalog.observe(value).to_dict(), value)
                for name, value in Samples.inputs().items()
            },
            "badkind": golden.capture(
                manifest.Catalog.glean, "memory://", " ", (1,), (), 1,
                catalog.missingness, catalog.duplicates, catalog.label, DIGEST, ("x",),
            ),
        }
        golden.check("catalog", observed)
