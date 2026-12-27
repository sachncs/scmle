"""Golden tests of `scmle.data.catalog`: canon, identity, inspection, manifest."""

import datetime
import decimal
import json
import types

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
            "moment": datetime.datetime(
                2024, 1, 2, 3, 4, 5, tzinfo=datetime.UTC
            ),
            # The codec's naive case is the one under test.
            "naive": datetime.datetime(2024, 1, 2, 3, 4, 5),  # noqa: DTZ001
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
                "canonicalize": golden.capture(
                    canon.Canon(value=value).canonicalize
                ),
                "normalise": golden.capture(canon.Canon(value=value).normalise),
                "canonize": golden.capture(canon.Canon(value=value).canonize),
                "fingerprint": golden.capture(
                    canon.Canon(value=value).fingerprint
                ),
            }
        observed["convert"] = [
            golden.capture(canon.Canon(value=value).convert)
            for value in (
                {"b": 1, "a": 2},
                [3, 1],
                (1,),
                {2, 1},
                frozenset({"x"}),
                {1: "int-key"},
            )
        ]
        golden.check("canon", observed)


class TestIdentity:
    """`identity`: URIs, digests and `Source`."""

    def testidentity(self, golden):
        uris = [
            "S3://Bucket/Key.csv",
            "  https://host/a?b=1#c  ",
            "memory://",
            "C:\\data\\x.csv",
        ]
        observed = {
            "normalize": {
                uri: golden.capture(identity.Source(uri=uri).normalize)
                for uri in uris[:3]
            },
            "assay": [
                golden.capture(
                    identity.Digest(value=value, name="digest").assay
                )
                for value in (
                    DIGEST,
                    "AB" * 32,
                    "ab" * 31,
                    "zz" * 32,
                    "sha256:" + "CD" * 32,
                )
            ],
        }
        source = identity.Source(
            uri="s3://bucket/data.csv",
            version=" v1 ",
            owner="team",
            acquisition="export",
            privacy="internal",
        )
        observed["source"] = {
            "dict": source.encode(),
            "identity": source.identity,
            "roundtrip": identity.Source.decode(source.encode()) == source,
            "legacy": golden.capture(
                identity.Source.decode,
                {
                    "uri": "s3://b/k",
                    "acquisition_method": "m",
                    "privacy_classification": "p",
                },
            ),
            "empty": golden.capture(identity.Source, uri="  "),
            "badversion": golden.capture(
                identity.Source, uri="memory://", version=3
            ),
            "default": identity.Source().encode(),
        }
        golden.check("identity", observed)


class TestEvidence:
    """`evidence`: field, missingness, duplication and label records."""

    def testevidence(self, golden):
        frame = Samples.frame()
        held = inspection.Frame(frame=frame)
        missing = held.tally()
        duplicated = held.dedupe()
        labeling, limits, blocks = held.summarize("y")
        observed = {
            "field": evidence.Field(name=" x ", kind=" float64 ").encode(),
            "fieldlegacy": evidence.Field.decode(
                {"name": "a", "kind": "int"}
            ).encode(),
            "fieldempty": golden.capture(evidence.Field, name="", kind="int"),
            "missingness": missing.encode(),
            "fraction": missing.fraction,
            "missingroundtrip": evidence.Missingness.decode(missing.encode())
            == missing,
            "duplication": duplicated.encode(),
            "duplicationroundtrip": evidence.Duplication.decode(
                duplicated.encode()
            )
            == duplicated,
            "labeling": labeling.encode(),
            "labelroundtrip": evidence.Labeling.decode(labeling.encode())
            == labeling,
            "limits": limits,
            "blocks": blocks,
        }
        golden.check("evidence", observed)


class TestInspection:
    """`inspection`: the observers of caller data."""

    def testcoerce(self, golden):
        observed = {}
        for name, value in Samples.inputs().items():
            observed[name] = golden.capture(
                inspection.Intake(data=value).coerce
            )
        observed["sequential"] = {
            name: inspection.Intake(data=value).sequential()
            for name, value in Samples.inputs().items()
        }
        observed["measure"] = inspection.Frame(frame=Samples.frame()).measure()
        observed["adopt"] = [
            inspection.Intake(data=Samples.frame()).adopt(),
            inspection.Intake(data=pandas.Series([1, 2], name="n")).adopt(),
        ]
        observed["tabulate"] = [
            golden.capture(inspection.Intake(data=value).tabulate)
            for value in (
                numpy.arange(4),
                numpy.ones((2, 2)),
                numpy.zeros((1, 1, 1)),
                numpy.array(5),
            )
        ]
        observed["assemble"] = [
            golden.capture(inspection.Intake(data=value).assemble)
            for value in (
                {"a": [1, 2]},
                {"a": 1, "b": 2},
                {"a": [1], "b": [1, 2]},
            )
        ]
        observed["fallback"] = [
            golden.capture(inspection.Intake(data=value).fallback)
            for value in (b"abc", 3.5, None, object())
        ]
        golden.check("coerce", observed)

    def testframe(self, golden):
        frame = Samples.frame()
        twin = pandas.DataFrame([[1, 2], [1, 2]], columns=["a", "a"])
        unhashable = pandas.DataFrame({"a": [[1], [1]]})
        observed = {
            "describe": inspection.Frame(frame=frame).describe(),
            "describetwin": inspection.Frame(frame=twin).describe(),
            "tally": inspection.Frame(frame=frame).tally().encode(),
            "dedupe": inspection.Frame(frame=frame).dedupe().encode(),
            "dedupetwin": inspection.Frame(frame=twin).dedupe().encode(),
            "dedupeunhashable": inspection.Frame(frame=unhashable)
            .dedupe()
            .encode(),
            "summarize": [
                golden.capture(inspection.Frame(frame=frame).summarize, column)
                for column in ("y", "kind", None, "absent")
            ],
            "summarizenone": golden.capture(
                inspection.Frame(frame=pandas.DataFrame()).summarize, "y"
            ),
            "extract": inspection.Frame(frame=frame).extract(
                "dataframe", (5, 3)
            ),
        }
        golden.check("frame", observed)

    def testexamine(self, golden):
        observed = {}
        for name, value in Samples.inputs().items():
            observed[name] = golden.capture(
                inspection.Observation.examine, value, None, None
            )
        observed["labelled"] = inspection.Observation.examine(
            Samples.frame(), "y", None
        )
        observed["supplied"] = inspection.Observation.examine(
            Samples.frame(), None, DIGEST
        )
        observed["opaque"] = golden.capture(
            inspection.Observation.examine, object(), None, None
        )
        observed["opaquesupplied"] = golden.capture(
            inspection.Observation.examine, object(), None, DIGEST
        )
        observed["scrutinize"] = inspection.Observation.scrutinize(
            Samples.frame(), "dataframe", (5, 3), "y", None
        )
        observed["weigh"] = inspection.Observation.weigh(
            b"raw", "bytes", (3,), None, None
        )
        observed["weighlabel"] = golden.capture(
            inspection.Observation.weigh, b"raw", "bytes", (3,), "y", DIGEST
        )
        golden.check("examine", observed)


class TestManifest:
    """`manifest`: the `Catalog` record and its helpers."""

    def testhelpers(self, golden):
        observed = {
            "census": [
                golden.capture(
                    manifest.Catalog.census,
                    types.SimpleNamespace(
                        samples=samples, schema_version=version
                    ),
                )
                for samples, version in (
                    (1, manifest.CATALOG_SCHEMA_VERSION),
                    (True, manifest.CATALOG_SCHEMA_VERSION),
                    (-1, manifest.CATALOG_SCHEMA_VERSION),
                    (1, 99),
                    (1, "2"),
                )
            ],
            "version": manifest.CATALOG_SCHEMA_VERSION,
            "adopt": identity.Source.adopt("s3://bucket/a").encode(),
            "withhold": [
                identity.Source(uri="memory://").withhold(),
                identity.Source(
                    uri="memory://", owner="o", acquisition="a", privacy="p"
                ).withhold(),
            ],
            "fingerprint": [
                golden.capture(
                    manifest.Catalog.fingerprint,
                    types.SimpleNamespace(digests=value),
                )
                for value in (
                    {"content": DIGEST},
                    {"content": "AB" * 32},
                    {},
                    {"content": DIGEST, "x": DIGEST},
                )
            ],
        }
        golden.check("helpers", observed)

    def testcatalog(self, golden, tmp_path):
        catalog = manifest.Catalog.observe(
            Samples.frame(),
            source=identity.Source(uri="s3://bucket/frame.csv", owner="team"),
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
            (evidence.Field(name="a", kind="int"),),
            2,
            catalog.missingness,
            catalog.duplicates,
            catalog.label,
            DIGEST,
            ("adapter",),
            ("b", "b"),
        )
        observed = {
            "dict": catalog.encode(),
            "digest": catalog.digest,
            "canonize": catalog.canonize(),
            "contents": catalog.contents(),
            "reread": reread == catalog,
            "load": manifest.Catalog.load(path),
            "vet": catalog.vet(),
            "tampered": golden.capture(
                manifest.Catalog.read, tmp_path / "bad.json"
            ),
            "junk": golden.capture(
                manifest.Catalog.read, tmp_path / "junk.json"
            ),
            "missing": golden.capture(
                manifest.Catalog.read, tmp_path / "absent.json"
            ),
            "gleaned": gleaned.encode(),
            "fromdict": manifest.Catalog.decode(catalog.encode()) == catalog,
            "inputs": {
                name: golden.capture(
                    lambda value: manifest.Catalog.observe(value).encode(),
                    value,
                )
                for name, value in Samples.inputs().items()
            },
            "badkind": golden.capture(
                manifest.Catalog.glean,
                "memory://",
                " ",
                (1,),
                (),
                1,
                catalog.missingness,
                catalog.duplicates,
                catalog.label,
                DIGEST,
                ("x",),
            ),
        }
        golden.check("catalog", observed)
