"""Golden tests of the geospatial modality."""

import dataclasses
import datetime
import hashlib
import json

import numpy

from scmle.data.modalities.geospatial import blocks
from scmle.data.modalities.geospatial import dataset
from scmle.data.modalities.geospatial import geometry
from scmle.data.modalities.geospatial import linkage
from scmle.data.modalities.geospatial import picture
from scmle.data.modalities.geospatial import raster
from scmle.data.modalities.geospatial import tables
from scmle.data.modalities.geospatial import topology

POLYGON = {
    "type": "Polygon",
    "coordinates": [[[0, 0], [4, 0], [4, 3], [0, 3], [0, 0]]],
}
LINE = {"type": "LineString", "coordinates": [[0, 0], [2, 0], [2, 2]]}
MULTI = {"type": "MultiPoint", "coordinates": [[1, 1], [2, 2, 5]]}


class Places:
    """Seeded placemarks and datasets."""

    @staticmethod
    def mark(identifier, x, y, **keywords):
        """A point placemark."""
        return geometry.Placemark(
            identifier=identifier,
            geometry={"type": "Point", "coordinates": [x, y]},
            **keywords,
        )

    @staticmethod
    def grid(count=36, crs="EPSG:3857", seed=0, categorical=False):
        """Points on a jittered grid with spatially smooth labels."""
        rng = numpy.random.default_rng(seed)
        marks = []
        for index in range(count):
            x, y = (
                float(index % 6) * 10 + rng.uniform(0, 2),
                float(index // 6) * 10 + rng.uniform(0, 2),
            )
            value = round(x / 10 + y / 20 + rng.normal(scale=0.1), 3)
            marks.append(
                Places.mark(
                    f"p{index}",
                    x,
                    y,
                    label=("ab"[int(value) % 2] if categorical else value),
                    time=f"2026-0{1 + index % 6}-01T00:00:00Z",
                    properties={"n": index},
                )
            )
        return dataset.Dataset(features=tuple(marks), crs=crs)

    @staticmethod
    def document():
        """A FeatureCollection holding every geometry kind."""
        return {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "EPSG:3857"}},
            "features": [
                {
                    "type": "Feature",
                    "id": "poly",
                    "geometry": POLYGON,
                    "properties": {"label": "a", "area": 12, "tags": [1]},
                },
                {
                    "type": "Feature",
                    "id": "line",
                    "geometry": LINE,
                    "properties": {
                        "label": "b",
                        "time": "2026-01-01T00:00:00Z",
                    },
                },
                {
                    "type": "Feature",
                    "id": "multi",
                    "geometry": MULTI,
                    "properties": {"label": None, "flag": True},
                },
            ],
        }


class TestGeometry:
    """`geometry`, `blocks`, `tables` and `linkage`: the pure helpers."""

    def testgeometry(self, golden):
        aware = datetime.datetime(
            2020, 1, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=1))
        )
        line = geometry.Placemark(
            identifier="l",
            geometry=LINE,
            properties={"k": 1},
            label=2.5,
            time="2026-01-01T00:00:00Z",
        )
        observed = {
            "verify": [
                golden.capture(geometry.Placemark.verify, "f", value)
                for value in ("a" * 64, "A" * 64, "a" * 63)
            ],
            "identify": [
                geometry.Placemark.identify(value)
                for value in (" ", "s3://x", "S3://Bucket/k")
            ],
            "timestamp": [
                golden.capture(geometry.Placemark.timestamp, value)
                for value in (
                    "2020-01-01T05:00:00+05:00",
                    "2020-01-01T00:00:00z",
                    aware,
                    "not a time",
                    12,
                    "2020-01-01T00:00:00",
                )
            ],
            "flatten": [
                golden.capture(geometry.Geometry.flatten, value)
                for value in (
                    [[1, 2], [3, 4.5]],
                    (1, 2, 3),
                    [[1, "x"]],
                    [],
                    [1, float("nan")],
                )
            ],
            "unpack": [
                golden.capture(
                    lambda mapping: geometry.Geometry.read(mapping).leaves(),
                    value,
                )
                for value in (
                    POLYGON,
                    LINE,
                    MULTI,
                    {"type": "Nope", "coordinates": []},
                    {"type": "Point"},
                )
            ],
            "autocorrelate": [
                golden.capture(topology.Topology.moran, *case)
                for case in (
                    (numpy.array([1.0, 1.0, 3.0]), [(0, 1)]),
                    (numpy.array([1.0, 3.0, 1.0]), [(0, 1)]),
                    (
                        numpy.array([1.0, 2.0, 3.0, 4.0]),
                        [(0, 1), (1, 2), (2, 3)],
                    ),
                    (numpy.ones(3), [(0, 1)]),
                    (numpy.array([1.0, 2.0]), [(0, 1)]),
                )
            ],
            "substitute": geometry.Geometry.read(POLYGON).substitute(1, 9.0),
            "placemark": line,
            "kind": line.kind,
            "bounds": [
                line.bounds,
                geometry.Placemark(identifier="p", geometry=POLYGON).bounds,
            ],
            "centroid": line.centroid,
            "substituted": line.substituted(0, 0.0),
            "placemarks": golden.capture(
                geometry.Placemark.parse, Places.document()
            ),
            "badplacemarks": golden.capture(
                geometry.Placemark.parse, {"type": "Feature"}
            ),
            "badmark": [
                golden.capture(
                    geometry.Placemark, identifier="", geometry=LINE
                ),
                golden.capture(
                    geometry.Placemark,
                    identifier="x",
                    geometry={"type": "Point", "coordinates": [1]},
                ),
            ],
        }
        golden.check("geometry", observed)

    def testblocks(self, golden):
        rng = numpy.random.default_rng(1)
        points = rng.uniform(0, 100, size=(80, 2))
        values = (points[:, 0] / 25).reshape(-1, 1) + rng.normal(
            scale=0.1, size=(80, 1)
        )
        gram = blocks.Variogram.estimate(points, values, 0)
        observed = {
            "variogram": gram,
            "reach": [
                blocks.Variogram.level(
                    numpy.array([0.0, 1.0, 2.0, 3.0]),
                    numpy.array([0.1, 0.5, 0.9, 1.0]),
                    1.0,
                ),
                blocks.Variogram.level(
                    numpy.array([0.0, 1.0]), numpy.array([0.1, 0.2]), 1.0
                ),
            ],
            "snap": [
                blocks.Blocks.snap(value)
                for value in (0.3, 1.0, 1.5, 3.0, 7.0, 12.0, 260.0)
            ],
            "shrink": [
                blocks.Blocks.shrink(value)
                for value in (1.0, 2.0, 5.0, 10.0, 0.5)
            ],
            "label": blocks.Blocks(points=points[:6]).label(25.0),
            "design": blocks.Blocks(points=points).design(gram, 5),
            "encode": [
                blocks.Variogram.columns([1.0, 2.0, None], False),
                blocks.Variogram.columns(["a", "b", None, "a"], True),
                blocks.Variogram.columns(["x", "y"], False),
            ],
        }
        golden.check("blocks", observed)

    def testtables(self, golden, tmp_path):
        document = Places.document()
        path = tmp_path / "places.geojson"
        path.write_text(json.dumps(document))
        (tmp_path / "places.shp").write_bytes(b"\x00")
        (tmp_path / "bad.geojson").write_text("{")
        item = geometry.Placemark.parse(document)[0]
        observed = {
            "load": golden.capture(
                lambda: dataclasses.astuple(tables.Layer.load(path))
            ),
            "loadbad": golden.capture(
                tables.Layer.load, tmp_path / "bad.geojson"
            ),
            "loadmissing": golden.capture(
                tables.Layer.load, tmp_path / "none.geojson"
            ),
            "foreign": golden.capture(
                lambda: dataclasses.astuple(
                    tables.Layer.foreign(tmp_path / "places.shp")
                )
            ),
            "declared": [
                tables.Layer.declared(document),
                tables.Layer.declared({"type": "FeatureCollection"}),
                golden.capture(
                    tables.Layer.declared, {"crs": {"type": "link"}}
                ),
            ],
            "tabulate": tables.Layer(document=document).tabulate(),
            "dtype": {
                name: golden.capture(tables.Layer.dtype, name)
                for name in tables.COLUMNS + ("nope",)
            }
            if hasattr(tables, "COLUMNS")
            else None,
            "scalar": [
                tables.Layer.scalar(value)
                for value in (1, "x", None, [1, 2], {"a": 1}, True)
            ],
            "measure": item.measure(),
            "members": [
                list(geometry.Geometry.read(value).members())
                for value in (POLYGON, LINE, MULTI)
            ],
            "planar": geometry.Geometry.planar([[0, 0, 5], [1, 2, 6]]),
            "shoelace": [
                geometry.Geometry.shoelace(
                    numpy.array(
                        [[0, 0], [4, 0], [4, 3], [0, 3], [0, 0]], dtype=float
                    )
                ),
                geometry.Geometry.shoelace(
                    numpy.array(
                        [[0, 0], [0, 3], [4, 3], [4, 0], [0, 0]], dtype=float
                    )
                ),
            ],
        }
        golden.check("tables", observed)

    def testlinkage(self, golden):
        first, second = Places.mark("a", 0, 0), Places.mark("b", 1, 1)
        left, right = (
            [first, second],
            [Places.mark("c", 0, 0), Places.mark("d", 5, 5)],
        )

        def shift(feature, source, target):
            return dataclasses.replace(
                feature,
                geometry=geometry.Geometry.read(feature.geometry).substitute(
                    0, 7.0
                ),
            )

        observed = {
            "probe": [
                golden.capture(
                    linkage.Matcher(predicate=predicate, name="p").probe,
                    first,
                    second,
                )
                for predicate in (
                    lambda a, b: True,
                    lambda a, b: numpy.bool_(False),
                    lambda a, b: 1,
                    lambda a, b: 1 / 0,
                )
            ],
            "pairs": [
                golden.capture(
                    linkage.Matcher(
                        predicate=lambda a, b: a.bounds == b.bounds, name="p"
                    ).pairs,
                    left,
                    right,
                    4,
                ),
                golden.capture(
                    linkage.Matcher(
                        predicate=lambda a, b: True, name="p"
                    ).pairs,
                    left,
                    right,
                    2,
                ),
                golden.capture(
                    linkage.Matcher(
                        predicate=lambda a, b: True, name="p"
                    ).pairs,
                    left,
                    right,
                    1,
                ),
            ],
            "transform": [
                golden.capture(
                    linkage.Projection(
                        transformer=shift, source="A", target="B", name="t"
                    ).transform,
                    left,
                ),
                golden.capture(
                    linkage.Projection(
                        transformer=lambda f, s, t: dataclasses.replace(
                            f, label="moved"
                        ),
                        source="A",
                        target="B",
                        name="t",
                    ).transform,
                    left,
                ),
            ],
        }
        golden.check("linkage", observed)


class TestSpatial:
    """`dataset`, `splits`, `survey`, `topology` and `raster`."""

    def testdataset(self, golden):
        data = Places.grid()
        other = dataset.Dataset(
            features=(
                Places.mark(
                    "p0", data.features[0].bounds[0], data.features[0].bounds[1]
                ),
                Places.mark("q", 999, 999),
            ),
            crs="EPSG:3857",
        )
        line = geometry.Placemark(identifier="l", geometry=LINE)
        wide = dataset.Dataset(features=(line, Places.mark("p", 1, 0)), crs="X")
        values = [feature.label for feature in data.features]
        observed = {
            "digest": data.digest,
            "parse": dataset.Dataset.parse(Places.document(), crs="EPSG:3857"),
            "join": data.join(
                other, lambda a, b: a.bounds == b.bounds, " near/v1 "
            ).encode(),
            "joinlimit": golden.capture(
                data.join, other, lambda a, b: False, "p", limit=3
            ),
            "vet": [
                golden.capture(data.vet, other, lambda a, b: True, "p", 1, 1),
                golden.capture(
                    data.vet,
                    dataset.Dataset(features=other.features, crs=""),
                    lambda a, b: True,
                    "p",
                    1,
                    1,
                ),
                golden.capture(
                    data.vet,
                    dataset.Dataset(features=other.features, crs="EPSG:4326"),
                    lambda a, b: True,
                    "p",
                    1,
                    1,
                ),
            ],
            "reproject": data.reproject(
                "EPSG:4326", lambda f, s, t: f, "identity/v1"
            ).encode(),
            "reprojectsame": golden.capture(
                data.reproject, "EPSG:3857", lambda f, s, t: f, "t"
            ),
            "envelop": wide.envelop(1.0),
            "straddle": wide.straddle(1.0, max_blocks_per_feature=2).encode(),
            "tile": data.tile(20.0, 0.2, 0.2, seed=0),
            "tiles": data.tile(20.0, 0.2, 0.2, seed=0).tiles(),
            "cutover": data.cutover("2026-04-01T00:00:00Z"),
            "connect": data.connect(2)[:10],
            "collect": data.collect(None)[:5],
            "autocorrelate": data.autocorrelate(
                values, neighbor_count=4, permutations=19, seed=3
            ).encode(),
            "permute": topology.Topology.permute(
                numpy.array(values, dtype=float), data.connect(4), 0.5, 19, 0
            ),
            "prepare": [data.prepare().shape, data.prepare().materialize()[:3]],
            "profile": data.profile().encode(),
            "curate": data.curate().encode(),
            "curatecategorical": Places.grid(categorical=True, crs="")
            .curate()
            .encode(),
            "timeline": data.timeline(),
            "findings": data.findings(data.curate().profile),
            "duplicate": golden.capture(
                dataset.Dataset,
                features=(Places.mark("a", 0, 0), Places.mark("a", 1, 1)),
            ),
        }
        golden.check("dataset", observed)

    def testraster(self, golden, tmp_path):
        rng = numpy.random.default_rng(2)
        values = rng.uniform(0, 100, size=(20, 30)).astype("float32")
        values[0, 0] = -9999
        path = tmp_path / "tile.npy"
        numpy.save(path, values)
        cube = tmp_path / "cube.npy"
        numpy.save(cube, rng.integers(0, 255, size=(8, 8, 3)).astype("uint8"))
        (tmp_path / "bad.npy").write_bytes(b"junk")
        payload = numpy.arange(6, dtype="uint8").tobytes()
        tile = raster.Tile(
            source="memory://raster",
            encoded=payload,
            digest=hashlib.sha256(payload).hexdigest(),
            width=2,
            height=3,
            bands=1,
            dtype="uint8",
            crs="EPSG:3857",
            transform=(1, 0, 0, 0, -1, 0),
            sentinel=0,
        )

        def decoder(encoded):
            return numpy.frombuffer(encoded, dtype="uint8").reshape(3, 2)

        project = raster.Projector.read(
            (10.0, 0.0, 100.0, 0.0, -10.0, 200.0)
        ).project
        observed = {
            "projector": [project(0, 0), project(3, 2)],
            "opener": [
                type(raster.Raster.open(path)).__name__,
                golden.capture(raster.Raster.open, tmp_path / "bad.npy"),
                golden.capture(raster.Raster.open, tmp_path / "x.tif"),
            ],
            "shape": raster.Raster.open(path).shape(),
            "describe": picture.Picture.describe(
                path,
                nodata=-9999,
                bounds=(0.0, 0.0, 30.0, 20.0),
                crs="EPSG:3857",
            ),
            "describecube": picture.Picture.describe(cube),
            "tile": tile,
            "status": tile.status,
            "extent": [
                golden.capture(tile.extent, 0, 2, 0, 1),
                golden.capture(tile.extent, 0, 9, 0, 1),
            ],
            "decode": tile.decode(decoder),
            "measure": tile.measure(decoder),
            "conform": [
                golden.capture(tile.conform, decoder(payload), 100),
                golden.capture(tile.conform, decoder(payload), 2),
                golden.capture(tile.conform, numpy.zeros((2, 2)), 100),
            ],
            "badtile": golden.capture(
                raster.Tile,
                source="m",
                encoded=b"x",
                digest="0" * 64,
                width=0,
                height=1,
                bands=1,
                dtype="uint8",
                crs="X",
                transform=(1, 0, 0, 0, -1, 0),
            ),
        }
        scan = picture.Scan(raster.Raster.open(path).shape())
        for strip in raster.Raster.open(path).strips(7):
            scan.add(strip)
        observed["thumbnail"] = scan.thumbnail()
        observed["finish"] = scan.finish()
        golden.check("raster", observed)
