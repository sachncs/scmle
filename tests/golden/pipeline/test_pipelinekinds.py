"""Golden tests: the data kinds, their roster and their reading helpers."""

import dataclasses
import hashlib
import io
import json

import numpy
import pandas
import pytest

from scmle.contracts import tasks
from scmle.pipeline import kinds
from scmle.pipeline import roster
from scmle.pipeline.kinds import document
from scmle.pipeline.kinds import dossier
from scmle.pipeline.kinds import graph
from scmle.pipeline.kinds import image
from scmle.pipeline.kinds import media
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import raster
from scmle.pipeline.kinds import rows
from scmle.pipeline.kinds import text
from tests.golden import extras

TASKS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)
SHAPES = ((100, 3, 2), (5_000, 40, 0), (200_000, 300, 12))


class Sources:
    """Run specifications of data sources."""

    @staticmethod
    def spec(uri, target="y", **data):
        """A run specification for one data source."""
        return tasks.Config(
            data=tasks.Dataset(uri=str(uri), target=target, **data)
        )


class TestRoster:
    """The registered kinds, their capability records and costs."""

    def test_registered(self, golden):
        out = {
            name: {
                "class": type(kind),
                "isakind": isinstance(kind, kinds.Kind),
                "decode": [
                    kind.decode(None),
                    kind.decode(("b", "a")),
                    kind.decode((2, 1, 3)),
                ],
                "cost": {
                    f"{r}x{c}x{k}@{b}": kind.cost(r, c, k, b)
                    for r, c, k in SHAPES
                    for b in (30.0, 600.0)
                },
                "constrain": type(
                    kind.constrain(Sources.spec("m.csv"), tasks.Task.BINARY)
                ),
            }
            for name, kind in kinds.KINDS.items()
        }
        golden.check(out)

    def test_declarations(self, golden):
        out = {
            name: [record.encode() for record in kind.declare()]
            for name, kind in kinds.KINDS.items()
        }
        golden.check(out)

    def test_pick(self, golden):
        out = {
            modality: golden.attempt(
                lambda m=modality: type(
                    kinds.KINDS.pick(
                        tasks.Dataset(uri="d", target="y", modality=m)
                    )
                )
            )
            for modality in [*kinds.KINDS, "spectrogram"]
        }
        out["default"] = type(
            kinds.KINDS.pick(tasks.Dataset(uri="m", target="y"))
        )
        golden.check(out)

    def test_enrol(self, golden):
        registry = roster.Roster().enrol()
        key = dataclasses.replace(
            kinds.TABULAR.declare()[0].key, family="custom"
        )
        golden.check(
            {
                "capabilities": len(registry.encode()["capabilities"]),
                "canonize": hashlib.sha256(
                    registry.canonize().encode()
                ).hexdigest(),
                "describe": roster.Roster.describe(key).encode(),
            }
        )

    def test_tabular(self, golden):
        out = {}
        for task in TASKS:
            fairness = kinds.Tabular.fairnesses(task)
            out[task.value] = {
                "fairnesses": fairness,
                "advertise": kinds.Tabular.advertise(
                    task, "linear", fairness[0]
                ),
                "preview": kinds.Tabular.preview(
                    task,
                    "tree",
                    fairness[-1],
                    ("drift",),
                    ("docs/x.md",),
                    ("small data",),
                ),
            }
        out["overflows"] = [
            kinds.Tabular.overflows(tasks.Dataset(uri="m", target="y")),
        ]
        golden.check(out)


class TestCohorts:
    """Rows joined into cohorts and splits purged of shared cohorts."""

    def test_unite(self, golden):
        golden.check(
            {
                "pairs": rows.Forest(6).unite([(0, 1), (1, 4)]),
                "keys": rows.Forest(5).unite([], ["k", "k", "j", None, "j"]),
                "both": rows.Forest(6).unite(
                    [(0, 5)],
                    ["a", "b", "a", "c", "d", "e"],
                    [1, 1, 2, 3, 3, 4],
                ),
                "none": rows.Forest(3).unite([]),
            }
        )

    def test_catalogue(self, golden, tmp_path):
        path = tmp_path / "listing.csv"
        path.write_text("id,y\n007,a\nNA,b\n0.10,a\n", encoding="utf-8")
        golden.check(rows.Rows.catalogue(path, "id"))


class TestHelpers:
    """The small helpers of the file kinds."""

    def test_geometry(self, golden):
        golden.check(
            {
                "span": [
                    raster.Raster.span(f) for f in (0.05, 0.1, 0.2, 0.5, 1.0)
                ],
                "steps": [image.Image.steps(n) for n in (1, 4, 10, 17)],
                "moment": [graph.Structure.moment(None)],
                "declared": [
                    raster.Raster.declared(
                        pandas.Series({"crs": "EPSG:1"}), "crs"
                    ),
                    raster.Raster.declared(pandas.Series({"crs": None}), "crs"),
                    raster.Raster.declared(pandas.Series({"a": 1}), "crs"),
                ],
            }
        )

    def test_near(self, golden):
        envelopes = numpy.array(
            [[0.0, 0.0], [0.5, 0.5], [10.0, 10.0], [10.4, 10.0]]
        )
        golden.check(
            {
                radius: golden.attempt(
                    media.Envelopes(
                        rows=envelopes, masks=numpy.ones(4, dtype=bool)
                    ).near,
                    radius,
                )
                for radius in (0.1, 1.0, 20.0)
            }
        )

    def test_files(self, golden, tmp_path):
        (tmp_path / "data.bin").write_bytes(b"scmle" * 100)
        root = tmp_path / "texts"
        for label in ("neg", "pos"):
            (root / label).mkdir(parents=True)
            for index in range(2):
                (root / label / f"{index}.txt").write_text(
                    f"{label} text {index}", encoding="utf-8"
                )
        listing = tmp_path / "listing.csv"
        listing.write_text("id,path,y\n1,texts/neg/0.txt,neg\n", "utf-8")
        nodes = tmp_path / "graph"
        nodes.mkdir()
        (nodes / "nodes.csv").write_text("node,y\n1,a\n", encoding="utf-8")
        golden.check(
            {
                "digest": media.Description.read(
                    tmp_path / "data.bin", {}
                ).digest,
                "gather": document.Document.gather(root),
                "named": text.TEXT.named(root),
                "listed": text.TEXT.named(listing),
                "missing": text.TEXT.named(tmp_path / "absent"),
                "locate": golden.attempt(
                    graph.Graph.locate, nodes, "nodes", graph.TABLES
                ),
                "unlocated": golden.attempt(
                    graph.Graph.locate, nodes, "edges", graph.LISTS
                ),
            }
        )

    def test_dossier(self, golden):
        golden.check(
            {
                "hashlike": [
                    dossier.Signature.hashlike("a" * 64),
                    dossier.Signature.hashlike("A" * 64),
                    dossier.Signature.hashlike("a" * 63),
                ],
                "unseal": [
                    golden.attempt(
                        lambda v: dossier.Signature.decode(v).value, value
                    )
                    for value in (None, "x", "a" * 64, {"value": "b" * 64})
                ],
                "normalise": [
                    golden.attempt(
                        dossier.Curation.normalise, value, "evidence"
                    )
                    for value in (
                        {"a": 1.5, "b": [1, "x"]},
                        {"a": float("nan")},
                        {"a": object()},
                    )
                ],
            }
        )


class TestPrepared:
    """Checks every modality surface shares."""

    def test_checks(self, golden):
        golden.check(
            {
                "unavailable": prepared.Preparer.unavailable(
                    "occlusion", "too small"
                ),
                "consent": [
                    golden.attempt(prepared.Preparer.consent, opted, "image")
                    for opted in (False, True)
                ],
                "vet": [
                    golden.attempt(prepared.Preparer.vet, key, seed)
                    for key, seed in (
                        ("", 0),
                        ("k" * 32, -1),
                        (b"k" * 32, 3),
                        ("k", 0),
                    )
                ],
                "resolve": [
                    golden.attempt(prepared.Preparer.resolve, modality)
                    for modality in ("image", "text", "sonar")
                ],
            }
        )

    def test_admit(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        frame = pandas.DataFrame(
            {"f0": numpy.linspace(0, 1, 40), "label": [0, 1] * 20}
        )
        golden.check(golden.attempt(prepared.Table(frame=frame).admit))


class TestReading:
    """Each file kind reads a small source into rows."""

    def test_text(self, golden, tmp_path):
        root = tmp_path / "texts"
        words = ["alpha beta", "gamma delta epsilon", "zeta", "eta theta"]
        for label in ("neg", "pos"):
            (root / label).mkdir(parents=True)
            for index, body in enumerate(words):
                (root / label / f"{index}.txt").write_text(
                    f"{label} {body} {index}", encoding="utf-8"
                )
        golden.place(root)
        frame, streamed = text.TEXT.read(
            Sources.spec(root, "y", modality="text")
        )
        golden.check({"frame": frame, "streamed": streamed})

    def test_graph(self, golden, tmp_path):
        root = tmp_path / "graph"
        root.mkdir()
        nodes = pandas.DataFrame(
            {
                "node": [f"n{i}" for i in range(8)],
                "y": [0, 1] * 4,
                "size": numpy.arange(8) * 1.5,
            }
        )
        nodes.to_csv(root / "nodes.csv", index=False)
        edges = pandas.DataFrame(
            {
                "source": [f"n{i}" for i in (0, 1, 2, 3, 4, 5, 6)],
                "target": [f"n{i}" for i in (1, 2, 3, 4, 5, 6, 7)],
                "weight": [1.0, 2.0, 0.5, 1.0, 3.0, 1.0, 2.0],
            }
        )
        edges.to_csv(root / "edges.csv", index=False)
        frame, streamed = graph.GRAPH.read(
            Sources.spec(root, "y", modality="graph")
        )
        golden.check({"frame": frame, "streamed": streamed})

    def test_raster(self, golden, tmp_path):
        rng = numpy.random.default_rng(0)
        root = tmp_path / "raster"
        (root / "tiles").mkdir(parents=True)
        entries = []
        for row in range(3):
            for column in range(3):
                label = (row + column) % 2
                values = rng.normal(size=(8, 8, 2)) + label
                name = f"tiles/{row}_{column}.npy"
                numpy.save(root / name, values)
                entries.append(
                    {
                        "path": name,
                        "label": label,
                        "west": column * 10.0,
                        "east": column * 10.0 + 10.0,
                        "south": row * 10.0,
                        "north": row * 10.0 + 10.0,
                        "crs": "EPSG:32633",
                    }
                )
        pandas.DataFrame(entries).to_csv(root / "manifest.csv", index=False)
        golden.place(root)
        frame, streamed = raster.RASTER.read(
            Sources.spec(root / "manifest.csv", "label", modality="raster")
        )
        golden.check({"frame": frame, "streamed": streamed})

    def test_image(self, golden, tmp_path):
        pillow = pytest.importorskip("PIL.Image")
        root = tmp_path / "pictures"
        for label, offset in (("cat", 0), ("dog", 100)):
            (root / label).mkdir(parents=True)
            for index in range(3):
                rng = numpy.random.default_rng(offset + index)
                pixels = numpy.kron(
                    rng.uniform(30, 220, (4, 4, 3)), numpy.ones((6, 6, 1))
                ).astype(numpy.uint8)
                output = io.BytesIO()
                pillow.fromarray(pixels).save(output, format="PNG")
                (root / label / f"{index}.png").write_bytes(output.getvalue())
        golden.place(root)
        frame, streamed = image.IMAGE.read(
            Sources.spec(root, "animal", modality="image")
        )
        golden.check(
            {
                "columns": list(frame.columns),
                "frame": json.loads(frame.round(9).to_json(orient="split")),
                "streamed": streamed,
            }
        )
