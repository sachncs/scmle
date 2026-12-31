"""Behavioural tests for the geospatial modality."""

import dataclasses
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from datetime import UTC
import hashlib
import json
import pathlib

import numpy
import pytest

from scmle.contracts import errors
from scmle.data.modalities.geospatial import dataset
from scmle.data.modalities.geospatial import geometry
from scmle.data.modalities.geospatial import identity
from scmle.data.modalities.geospatial import linkage
from scmle.data.modalities.geospatial import raster
from scmle.data.modalities.geospatial import splits
from scmle.data.modalities.geospatial import topology


class TestUnitGeospatial:
    """The unit geospatial tests."""

    @staticmethod
    def point(x, y):
        return {"type": "Point", "coordinates": [x, y]}

    @staticmethod
    def mark(identifier, x, y, **kwargs):
        return geometry.Placemark(
            identifier=identifier,
            geometry=TestUnitGeospatial.point(x, y),
            **kwargs,
        )

    @staticmethod
    def grid(crs="EPSG:3857", labels=None):
        features = tuple(
            TestUnitGeospatial.mark(
                str(i),
                float(i),
                float(i % 2),
                label=None if labels is None else labels[i],
            )
            for i in range(4)
        )
        return dataset.Dataset(features=features, crs=crs)

    def test_verify_accepts_only_lowercase_digests(self):
        geometry.Placemark.verify("f", "a" * 64)
        with pytest.raises(errors.InputError, match="f must be a SHA-256"):
            geometry.Placemark.verify("f", "A" * 64)
        with pytest.raises(errors.InputError, match="SHA-256"):
            geometry.Placemark.verify("f", "a" * 63)

    def test_canonical_source_normalises_paths(self):
        assert geometry.Placemark.identify(" ") == "memory://"
        assert geometry.Placemark.identify("s3://x") == "s3://x"
        assert geometry.Placemark.identify("f.json") == (
            pathlib.Path("f.json").resolve().as_uri()
        )

    def test_observation_times_are_normalised_to_utc(self):
        parsed = geometry.Placemark.timestamp("2020-01-01T05:00:00+05:00")
        assert parsed == datetime(2020, 1, 1, tzinfo=UTC)
        assert parsed.tzinfo is not None
        assert geometry.Placemark.timestamp("2020-01-01T00:00:00z") == parsed
        aware = datetime(2020, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        assert geometry.Placemark.timestamp(aware) == parsed

    @pytest.mark.parametrize(
        ("value", "code"),
        [
            ("not a time", "invalid_observation_time"),
            (12, "invalid_observation_time"),
            ("2020-01-01T00:00:00", "timezone_required"),
            (datetime.fromisoformat("2020-01-01"), "timezone_required"),
        ],
    )
    def test_bad_observation_times_are_rejected(self, value, code):
        with pytest.raises(identity.TemporalError) as raised:
            geometry.Placemark.timestamp(value)
        assert raised.value.details["code"] == code

    def test_flatten_reads_nested_positions(self):
        assert geometry.Geometry.flatten([[1, 2], [3, 4.5]]) == (
            1.0,
            2.0,
            3.0,
            4.5,
        )
        assert geometry.Geometry.flatten((1, 2, 3)) == (1.0, 2.0, 3.0)

    @pytest.mark.parametrize(
        ("value", "code"),
        [
            ([], "empty_coordinates"),
            ([1], "invalid_coordinates"),
            ([1, float("inf")], "invalid_coordinates"),
            ([True, 1], "invalid_coordinates"),
            ("1,2", "invalid_coordinates"),
            ([[1, 2], []], "empty_coordinates"),
        ],
    )
    def test_flatten_rejects_bad_coordinates(self, value, code):
        with pytest.raises(identity.GeometryError) as raised:
            geometry.Geometry.flatten(value)
        assert raised.value.details["code"] == code

    def test_unpack_handles_collections_and_rejects_bad_types(self):
        collection = {
            "type": "GeometryCollection",
            "geometries": [self.point(1, 2), self.point(3, 4)],
        }
        assert geometry.Geometry.read(collection).leaves() == (
            1.0,
            2.0,
            3.0,
            4.0,
        )
        for bad, code in (
            ({"type": "Circle"}, "unsupported_geometry"),
            (
                {"type": "GeometryCollection", "geometries": []},
                "empty_geometry_collection",
            ),
            ({"type": "GeometryCollection"}, "empty_geometry_collection"),
            (
                {"type": "GeometryCollection", "geometries": [1]},
                "invalid_geometry_collection",
            ),
        ):
            with pytest.raises(identity.GeometryError) as raised:
                geometry.Geometry.read(bad).leaves()
            assert raised.value.details["code"] == code
        assert len(geometry.GEOMETRY_TYPES) == 7

    def test_autocorrelate_computes_morans_i(self):
        # Exact in real arithmetic; the platform's dot product may round the
        # last bit (0.5000000000000001 on Windows).
        clustered = topology.Topology.moran(
            numpy.array([1.0, 1.0, 3.0]), [(0, 1)]
        )
        assert clustered == pytest.approx(0.5)
        line = topology.Topology.moran(
            numpy.array([1.0, 2.0, 3.0]), [(0, 1), (1, 2)]
        )
        assert line == pytest.approx(0.0, abs=1e-12)
        negative = topology.Topology.moran(
            numpy.array([1.0, 3.0, 1.0]), [(0, 1)]
        )
        assert negative == pytest.approx(-1.0)

    def test_autocorrelate_rejects_unusable_inputs(self):
        with pytest.raises(errors.InputError, match="at least three"):
            topology.Topology.moran(numpy.array([1.0, 2.0]), [(0, 1)])
        with pytest.raises(errors.InputError, match="at least three"):
            topology.Topology.moran(numpy.zeros((3, 1)), [(0, 1)])
        with pytest.raises(errors.InputError, match="finite"):
            topology.Topology.moran(
                numpy.array([1.0, 2.0, numpy.nan]), [(0, 1)]
            )
        with pytest.raises(errors.InputError, match="more than one unique"):
            topology.Topology.moran(numpy.ones(3), [(0, 1)])
        with pytest.raises(errors.InputError, match="neighbor pair"):
            topology.Topology.moran(numpy.array([1.0, 2.0, 3.0]), [])

    def test_substitute_replaces_one_axis_and_keeps_structure(self):
        line = {"type": "LineString", "coordinates": [[1, 2, 9], [3, 4, 9]]}
        assert geometry.Geometry.read(line).substitute(1, 0) == {
            "type": "LineString",
            "coordinates": [[1.0, 0.0, 9.0], [3.0, 0.0, 9.0]],
        }
        collection = {
            "type": "GeometryCollection",
            "geometries": [self.point(1, 2)],
        }
        masked = geometry.Geometry.read(collection).substitute(0, 5)
        assert masked["geometries"][0]["coordinates"] == [5.0, 2.0]
        with pytest.raises(errors.InputError, match="axis"):
            geometry.Geometry.read(line).substitute(2, 0)
        with pytest.raises(errors.InputError, match="baseline"):
            geometry.Geometry.read(line).substitute(0, float("nan"))
        with pytest.raises(identity.GeometryError, match="non-empty"):
            geometry.Geometry.read(
                {"type": "Point", "coordinates": []}
            ).substitute(0, 0)
        with pytest.raises(identity.GeometryError, match="must contain"):
            geometry.Geometry.read({"type": "GeometryCollection"}).substitute(
                0, 0
            )

    def test_a_placemark_hashes_its_canonical_geometry(self):
        feature = self.mark("a", 1, 2, properties={"k": 1}, label=3)
        payload = json.dumps(
            self.point(1, 2), sort_keys=True, separators=(",", ":")
        ).encode()
        assert feature.geometry_hash == hashlib.sha256(payload).hexdigest()
        assert feature.kind == "Point"
        assert feature.bounds == (1.0, 2.0, 1.0, 2.0)
        assert feature.centroid == (1.0, 2.0)
        assert dict(feature.properties) == {"k": 1}
        with pytest.raises(TypeError):
            feature.properties["k"] = 2
        assert self.mark("a", 1, 2, label=4).digest != feature.digest
        timed = self.mark("a", 1, 2, time="2020-01-01T00:00:00Z")
        assert timed.time == datetime(2020, 1, 1, tzinfo=UTC)

    def test_a_placemark_bounds_a_polygon(self):
        square = {
            "type": "Polygon",
            "coordinates": [[[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]]],
        }
        feature = geometry.Placemark(identifier="p", geometry=square)
        assert feature.bounds == (0.0, 0.0, 4.0, 2.0)
        assert feature.centroid == (2.0, 1.0)
        moved = feature.substituted(0, 7)
        assert moved.bounds == (7.0, 0.0, 7.0, 2.0)
        assert moved.identifier == "p"

    def test_a_placemark_with_elevation_bounds_only_x_and_y(self):
        feature = geometry.Placemark(
            identifier="p",
            geometry={
                "type": "LineString",
                "coordinates": [[0, 0, 100], [1, 1, 100]],
            },
        )
        assert feature.bounds == (0.0, 0.0, 1.0, 1.0)
        point = geometry.Placemark(
            identifier="q",
            geometry={"type": "Point", "coordinates": [3, 4, 9, 7]},
        )
        assert point.bounds == (3.0, 4.0, 3.0, 4.0)

    def test_a_collection_of_mixed_dimensions_bounds_only_x_and_y(self):
        collection = {
            "type": "GeometryCollection",
            "geometries": [
                {"type": "Point", "coordinates": [5, -2]},
                {
                    "type": "LineString",
                    "coordinates": [[0, 1, 50], [2, 3, -50]],
                },
            ],
        }
        assert geometry.Placemark(
            identifier="c", geometry=collection
        ).bounds == (
            0.0,
            -2.0,
            5.0,
            3.0,
        )

    def test_a_placemark_rejects_bad_metadata(self):
        with pytest.raises(errors.InputError, match="feature_id"):
            self.mark(" ", 0, 0)
        with pytest.raises(identity.GeometryError, match="must be an object"):
            geometry.Placemark(identifier="a", geometry=[0, 0])
        with pytest.raises(identity.GeometryError, match="property names"):
            self.mark("a", 0, 0, properties={1: 2})
        with pytest.raises(identity.GeometryError, match="JSON-native"):
            self.mark("a", 0, 0, properties={"k": object()})
        with pytest.raises(identity.GeometryError, match="JSON-native"):
            self.mark("a", 0, 0, label=float("nan"))

    def test_placemarks_read_a_feature_collection(self):
        document = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": 7, "geometry": self.point(0, 0)},
                {
                    "type": "Feature",
                    "geometry": self.point(1, 1),
                    "properties": {"a": 1},
                },
            ],
        }
        features = geometry.Placemark.parse(document)
        assert [f.identifier for f in features] == ["7", "1"]
        assert dict(features[1].properties) == {"a": 1}

    @pytest.mark.parametrize(
        ("document", "code"),
        [
            ({"type": "Feature"}, "unsupported_geojson_root"),
            ({"type": "FeatureCollection", "features": {}}, "invalid_features"),
            (
                {"type": "FeatureCollection", "features": [{"type": "X"}]},
                "invalid_feature",
            ),
            (
                {
                    "type": "FeatureCollection",
                    "features": [{"type": "Feature", "geometry": None}],
                },
                "invalid_feature",
            ),
        ],
    )
    def test_placemarks_reject_malformed_documents(self, document, code):
        with pytest.raises(identity.GeometryError) as raised:
            geometry.Placemark.parse(document)
        assert raised.value.details["code"] == code

    def test_probe_checks_the_predicate_result(self):
        first, second = self.mark("a", 0, 0), self.mark("b", 1, 1)
        assert (
            linkage.Matcher(predicate=lambda a, b: True, name="p").probe(
                first, second
            )
            is True
        )
        falsy = linkage.Matcher(
            predicate=lambda a, b: numpy.bool_(False), name="p"
        ).probe(first, second)
        assert isinstance(falsy, numpy.bool_)
        assert not falsy
        with pytest.raises(identity.GeometryError) as raised:
            linkage.Matcher(predicate=lambda a, b: 1, name="p").probe(
                first, second
            )
        assert raised.value.details["result_type"] == "int"
        with pytest.raises(identity.GeometryError) as raised:
            linkage.Matcher(predicate=lambda a, b: 1 / 0, name="p").probe(
                first, second
            )
        assert raised.value.details["exception"] == "ZeroDivisionError"

    def test_pairs_enforces_the_match_limit(self):
        left = [self.mark("a", 0, 0), self.mark("b", 1, 1)]
        right = [self.mark("c", 0, 0)]
        matches = linkage.Matcher(predicate=lambda a, b: True, name="p").pairs(
            left, right, 2
        )
        assert [(m.left, m.right) for m in matches] == [
            ("a", "c"),
            ("b", "c"),
        ]
        with pytest.raises(identity.GeometryError, match="match limit"):
            linkage.Matcher(predicate=lambda a, b: True, name="p").pairs(
                left, right, 1
            )
        assert (
            linkage.Matcher(predicate=lambda a, b: False, name="p").pairs(
                left, right, 1
            )
            == []
        )

    def test_transform_guards_feature_metadata(self):
        # Enforces website/src/pages/docs/api.astro:528.
        features = [self.mark("a", 1, 2, properties={"k": 1})]

        def shift(feature, source, target):
            return feature.substituted(0, 9)

        moved = linkage.Projection(
            transformer=shift, source="A", target="B", name="t"
        ).transform(features)
        assert moved[0].bounds[0] == 9.0

        def rename(feature, source, target):
            return dataclasses.replace(feature, identifier="z")

        def relabel(feature, source, target):
            return dataclasses.replace(feature, label=1)

        def failing(feature, source, target):
            raise KeyError

        for bad, code in (
            (rename, "transformer_metadata_changed"),
            (relabel, "transformer_metadata_changed"),
            (failing, "transformer_failure"),
            (lambda f, s, t: "x", "invalid_transformer_result"),
        ):
            with pytest.raises(identity.GeometryError) as raised:
                linkage.Projection(
                    transformer=bad, source="A", target="B", name="t"
                ).transform(features)
            assert raised.value.details["code"] == code

    def test_a_dataset_hash_binds_crs_and_ignores_order(self):
        # Enforces website/src/pages/docs/api.astro:529.
        first, second = self.mark("a", 0, 0), self.mark("b", 1, 1)
        forward = dataset.Dataset(features=(first, second), crs=" EPSG:4326 ")
        assert forward.crs == "EPSG:4326"
        assert dataset.Dataset(
            features=(second, first), crs="EPSG:4326"
        ).digest == (forward.digest)
        assert (
            dataset.Dataset(features=(first, second)).digest != forward.digest
        )
        with pytest.raises(identity.GeometryError, match="at least one"):
            dataset.Dataset(features=())
        with pytest.raises(identity.GeometryError, match="duplicate"):
            dataset.Dataset(features=(first, first))
        with pytest.raises(errors.KindError, match="crs"):
            dataset.Dataset(features=(first,), crs=None)

    def test_from_geojson_builds_a_dataset(self):
        built = dataset.Dataset.parse(
            {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": self.point(0, 0)}],
            },
            source="s3://x",
            crs="EPSG:4326",
        )
        assert built.source == "s3://x"
        assert built.features[0].identifier == "0"

    def test_spatial_join_reports_matches_and_unmatched_counts(self):
        left = self.grid()
        right = dataset.Dataset(
            features=(self.mark("r", 0, 0),), crs="EPSG:3857"
        )
        report = left.join(
            right, lambda a, b: a.bounds == b.bounds, " near/v1 "
        )
        assert report.predicate == "near/v1"
        assert report.comparisons == 4
        assert report.matched == 1
        assert report.unmatched_left_count == 3
        assert report.unmatched_right_count == 0
        assert report.matches[0].left == "0"
        left.join(right, lambda a, b: False, "p", limit=4)
        with pytest.raises(identity.GeometryError, match="comparison limit"):
            left.join(right, lambda a, b: False, "p", limit=3)

    def test_vet_rejects_bad_join_arguments(self):
        left = self.grid()
        with pytest.raises(errors.KindError, match="other"):
            left.vet("x", lambda a, b: True, "p", 1, 1)
        with pytest.raises(errors.KindError, match="callable"):
            left.vet(left, None, "p", 1, 1)
        with pytest.raises(errors.InputError, match="predicate_name"):
            left.vet(left, lambda a, b: True, " ", 1, 1)
        with pytest.raises(errors.InputError, match="join limits"):
            left.vet(left, lambda a, b: True, "p", 0, 1)
        with pytest.raises(errors.InputError, match="join limits"):
            left.vet(left, lambda a, b: True, "p", 1, 0)
        with pytest.raises(identity.GeometryError, match="declared CRS"):
            left.vet(self.grid(crs=""), lambda a, b: True, "p", 1, 1)
        with pytest.raises(identity.GeometryError, match="matching CRS"):
            left.vet(self.grid(crs="EPSG:4326"), lambda a, b: True, "p", 1, 1)

    def test_reproject_binds_source_and_target(self):
        source = self.grid()
        result = source.reproject(
            "EPSG:4326", lambda f, s, t: f.substituted(1, 0), "flat/v1"
        )
        assert result.dataset.crs == "EPSG:4326"
        assert result.report.source_dataset_hash == source.digest
        assert result.report.features == 4
        assert result.encode()["dataset_hash"] == result.dataset.digest
        assert result.encode()["crs"] == "EPSG:4326"
        with pytest.raises(errors.InputError, match="differ"):
            source.reproject("EPSG:3857", lambda f, s, t: f, "t")
        with pytest.raises(errors.InputError, match="target_crs"):
            source.reproject(" ", lambda f, s, t: f, "t")
        with pytest.raises(errors.KindError, match="callable"):
            source.reproject("X", None, "t")
        with pytest.raises(errors.InputError, match="transformer_name"):
            source.reproject("X", lambda f, s, t: f, " ")
        with pytest.raises(identity.GeometryError, match="source CRS"):
            self.grid(crs="").reproject("X", lambda f, s, t: f, "t")

    def test_a_reprojection_must_match_its_report(self):
        result = self.grid().reproject("B", lambda f, s, t: f, "t")
        other = self.grid(crs="C")
        with pytest.raises(
            errors.InputError, match="must match the transformed"
        ):
            dataset.Reprojection(dataset=other, report=result.report)
        renamed = dataclasses.replace(
            result.report, target_dataset_hash=other.digest
        )
        with pytest.raises(errors.InputError, match="CRS must match"):
            dataset.Reprojection(dataset=other, report=renamed)

    def test_profile_spans_every_feature(self):
        profile = self.grid().profile()
        assert profile.features == 4
        assert profile.bounds == (0.0, 0.0, 3.0, 1.0)
        assert profile.geometries == ("Point",)

    def test_timeline_reports_temporal_completeness(self):
        first = self.mark("a", 0, 0, time="2020-01-02T00:00:00Z")
        second = self.mark("b", 0, 0, time="2020-01-01T00:00:00Z")
        assert dataset.Dataset(features=(first, second)).timeline() == {
            "status": "complete",
            "observation_time_min": "2020-01-01T00:00:00+00:00",
            "observation_time_max": "2020-01-02T00:00:00+00:00",
        }
        assert dataset.Dataset(
            features=(first, self.mark("c", 0, 0))
        ).timeline() == {
            "status": "mixed",
            "timed_feature_count": 1,
            "untimed_feature_count": 1,
        }
        assert dataset.Dataset(features=(self.mark("c", 0, 0),)).timeline() == {
            "status": "absent"
        }

    def test_curate_without_crs_blocks_and_skips_autocorrelation(self):
        report = self.grid(crs="", labels=[1, None, 2, 3]).curate()
        assert report.profile["spatial_autocorrelation"] == {
            "status": "blocked_missing_crs"
        }
        assert [f.identifier for f in report.findings] == [
            "quality.geospatial-missing-crs"
        ]
        assert report.findings[0].blocking
        assert [f.identifier for f in report.risk_findings] == [
            "risk.geospatial-mixed-label-state"
        ]

    def test_curate_measures_autocorrelation_for_numeric_labels(self):
        report = self.grid(labels=[1.0, 2.0, 3.0, 5.0]).curate()
        measured = report.profile["spatial_autocorrelation"]
        assert measured["features"] == 4
        assert measured["neighbors"] == 3
        assert measured["permutations"] == 99
        assert report.findings == ()
        text = self.grid(labels=["a", "b", "c", "d"]).curate()
        assert (
            text.profile["spatial_autocorrelation"]["status"]
            == "not_applicable"
        )
        few = dataset.Dataset(
            features=(self.mark("a", 0, 0), self.mark("b", 1, 1)), crs="X"
        ).curate()
        assert (
            few.profile["spatial_autocorrelation"]["status"] == "not_estimable"
        )

    def test_findings_flag_mixed_geometry_and_temporal_state(self):
        line = geometry.Placemark(
            identifier="l",
            geometry={"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
            time="2020-01-01T00:00:00Z",
        )
        data = dataset.Dataset(features=(self.mark("a", 0, 0), line), crs="X")
        names = [f.identifier for f in data.curate().findings]
        assert names == [
            "quality.geospatial-mixed-temporal-state",
            "quality.geospatial-mixed-geometry",
        ]

    def test_connect_builds_symmetric_nearest_neighbour_edges(self):
        data = dataset.Dataset(
            features=(
                self.mark("a", 0, 0),
                self.mark("b", 1, 0),
                self.mark("c", 5, 0),
            ),
            crs="X",
        )
        assert data.connect(1) == ((0, 1), (1, 2))
        assert data.connect(2) == ((0, 1), (0, 2), (1, 2))
        with pytest.raises(errors.InputError, match="neighbor_count"):
            data.connect(3)
        with pytest.raises(errors.InputError, match="neighbor_count"):
            data.connect(0)
        with pytest.raises(identity.GeometryError, match="CRS"):
            dataset.Dataset(features=data.features).connect(1)

    def test_collect_checks_value_count_and_type(self):
        data = self.grid(labels=[1, 2, 3, 4])
        assert data.collect(None).tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.collect([4, 3, 2, 1]).tolist() == [4.0, 3.0, 2.0, 1.0]
        with pytest.raises(identity.GeometryError) as raised:
            data.collect([1])
        assert raised.value.details["value_count"] == 1
        with pytest.raises(identity.GeometryError, match="numeric"):
            data.collect([1, 2, 3, True])

    def test_spatial_autocorrelation_validates_and_is_seeded(self):
        data = self.grid()
        values = [1.0, 2.0, 3.0, 5.0]
        first = data.autocorrelate(values, neighbor_count=9, seed=3)
        assert first.neighbors == 3
        assert first == data.autocorrelate(values, 9, 99, 3)
        assert 0.0 < first.p_value <= 1.0
        skipped = data.autocorrelate(values, permutations=0)
        assert skipped.p_value is None
        data.autocorrelate(values, permutations=10_000 // 1000)
        with pytest.raises(errors.InputError, match="permutations"):
            data.autocorrelate(values, permutations=-1)
        with pytest.raises(errors.InputError, match="permutations"):
            data.autocorrelate(values, permutations=10_001)
        with pytest.raises(errors.InputError, match="neighbor_count"):
            data.autocorrelate(values, neighbor_count=0)
        with pytest.raises(identity.GeometryError) as raised:
            data.autocorrelate([1, 1, 1, 1])
        assert raised.value.details["code"] == "statistic_not_estimable"
        two = dataset.Dataset(
            features=(self.mark("a", 0, 0), self.mark("b", 1, 1)), crs="X"
        )
        with pytest.raises(identity.GeometryError, match="three features"):
            two.autocorrelate([1, 2])
        assert topology.MAX_PERMUTATIONS == 10_000

    def test_permutation_p_value_counts_exceedances(self):
        values = numpy.array([1.0, 2.0, 3.0, 4.0])
        edges = [(0, 1), (2, 3)]
        assert topology.Topology.permute(values, edges, 0.0, 0, 0) is None
        assert topology.Topology.permute(values, edges, 0.0, 9, 0) == 1.0
        assert topology.Topology.permute(values, edges, 99.0, 9, 0) == 0.1

    def test_prepare_features_lists_bounds_and_centroids(self):
        line = geometry.Placemark(
            identifier="l",
            geometry={"type": "LineString", "coordinates": [[0, 0], [2, 4]]},
        )
        prepared = dataset.Dataset(features=(line,), crs="X").prepare()
        assert prepared.values == (
            (0.0, 0.0, 2.0, 4.0, 2.0, 4.0, 1.0, 2.0, 4.0),
        )
        assert prepared.names[-1] == "coordinate_value_count"
        assert prepared.crs == "X"
        with pytest.raises(identity.GeometryError, match="CRS"):
            dataset.Dataset(features=(line,)).prepare()

    def test_envelop_and_straddle_count_blocks(self):
        # Enforces website/src/pages/docs/api.astro:452.
        line = geometry.Placemark(
            identifier="l",
            geometry={
                "type": "LineString",
                "coordinates": [[0, 0], [2.5, 0.5]],
            },
        )
        data = dataset.Dataset(features=(line, self.mark("p", 1, 0)), crs="X")
        assert data.envelop(1.0) == {"l": (0, 0, 2, 0), "p": (1, 0, 1, 0)}
        leakage = data.straddle(1.0, max_blocks_per_feature=2)
        assert leakage.blocks == (("l", 3), ("p", 1))
        assert leakage.crossing == ("l",)
        assert leakage.truncated == ("l",)
        assert data.straddle(1.0, max_blocks_per_feature=3).truncated == ()
        with pytest.raises(errors.InputError, match="max_blocks_per_feature"):
            data.straddle(1.0, max_blocks_per_feature=0)
        with pytest.raises(errors.InputError, match="block_size"):
            data.envelop(0.0)
        with pytest.raises(errors.InputError, match="block_size"):
            data.envelop(float("inf"))
        with pytest.raises(identity.GeometryError, match="CRS"):
            dataset.Dataset(features=(line,)).envelop(1.0)

    def test_tile_keeps_each_block_in_one_partition(self):
        # Enforces website/src/pages/docs/api.astro:452.
        # Enforces website/src/pages/docs/data.astro:355.
        features = tuple(self.mark(str(i), float(i), 0.0) for i in range(10))
        data = dataset.Dataset(features=features, crs="X")
        partition = data.tile(2.0, 0.2, 0.2, seed=0)
        assert len(partition.blocks["validation"]) == 1
        assert len(partition.blocks["test"]) == 1
        assert len(partition.blocks["train"]) == 3
        assert len(partition.train) == 6
        assert partition.block_size == 2.0
        assert data.tile(2.0, 0.2, 0.2, seed=0) == partition
        assert set(data.tile(100.0).blocks["train"]) == {"0:0"}
        with pytest.raises(errors.InputError, match="block_size"):
            data.tile(-1.0)
        with pytest.raises(errors.InputError, match="validation_fraction"):
            data.tile(1.0, validation_fraction=1.0)

    def test_cutover_puts_the_cutoff_in_training(self):
        early = self.mark("a", 0, 0, time="2020-01-01T00:00:00Z")
        late = self.mark("b", 0, 0, time="2020-01-02T00:00:00Z")
        data = dataset.Dataset(features=(early, late))
        chronology = data.cutover("2020-01-01T00:00:00+00:00")
        assert [f.identifier for f in chronology.train] == ["a"]
        assert [f.identifier for f in chronology.future] == ["b"]
        assert chronology.cutoff == datetime(2020, 1, 1, tzinfo=UTC)
        with pytest.raises(identity.TemporalError, match="every feature"):
            dataset.Dataset(features=(early, self.mark("c", 0, 0))).cutover(
                "2020-01-01T00:00Z"
            )
        assert isinstance(data, splits.Splits)

    @staticmethod
    def payload_tile(**kwargs):
        raw = b"raster"
        arguments = {
            "source": "s",
            "encoded": raw,
            "digest": hashlib.sha256(raw).hexdigest(),
            "width": 2,
            "height": 3,
            "bands": 1,
            "dtype": "uint8",
            "crs": "X",
            "transform": (1.0, 0.0, 10.0, 0.0, -1.0, 20.0),
        } | kwargs
        return raster.Tile(**arguments)

    def test_a_tile_validates_its_metadata(self):
        # Enforces website/src/pages/docs/data.astro:355.
        tile = self.payload_tile(sentinel=0)
        assert tile.size == 6
        assert tile.sentinel == 0.0
        assert isinstance(tile.sentinel, float)
        assert tile.status == "declared"
        assert self.payload_tile().status == "unknown"
        assert self.payload_tile(nodata=0.0).status == "measured"
        assert self.payload_tile(nodata=1.0).nodata == 1.0

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"source": " "}, "must not be empty"),
            ({"crs": ""}, "must not be empty"),
            ({"dtype": ""}, "must not be empty"),
            ({"width": 0}, "must be positive"),
            ({"bands": 0}, "must be positive"),
            ({"transform": (1.0,)}, "transform must be empty"),
            ({"sentinel": True}, "must be numeric"),
            ({"sentinel": "0"}, "must be numeric"),
            ({"sentinel": float("inf")}, "must be finite"),
            ({"nodata": 1.5}, r"in \[0, 1\]"),
            ({"nodata": -0.1}, r"in \[0, 1\]"),
            ({"digest": "0" * 64}, "does not match"),
        ],
    )
    def test_a_tile_rejects_invalid_metadata(self, kwargs, message):
        with pytest.raises(errors.InputError, match=message):
            self.payload_tile(**kwargs)

    def test_an_empty_tile_payload_is_rejected(self):
        with pytest.raises(identity.GeometryError, match="empty"):
            self.payload_tile(encoded=b"", digest="0" * 64)

    def test_extent_projects_the_window_boundaries(self):
        tile = self.payload_tile()
        assert tile.extent(0, 3, 0, 2) == (10.0, 17.0, 12.0, 20.0)
        assert tile.extent(1, 2, 1, 2) == (11.0, 18.0, 12.0, 19.0)
        assert self.payload_tile(transform=()).extent(0, 1, 0, 1) is None
        for window in ((0, 0, 0, 1), (0, 4, 0, 1), (-1, 1, 0, 1), (0, 1, 0, 3)):
            with pytest.raises(errors.InputError, match="pixel window"):
                tile.extent(*window)

    def test_a_homogeneous_projector_divides_and_detects_singularity(self):
        project = raster.Projector.read((2, 0, 0, 0, 2, 0, 0, 0, 2))
        assert project.project(3, 4) == (3.0, 4.0)
        singular = raster.Projector.read((1, 0, 0, 0, 1, 0, 1, 0, 0))
        assert singular.project(1, 0) == (1.0, 0.0)
        with pytest.raises(identity.GeometryError, match="singular"):
            singular.project(0, 5)
        tile = self.payload_tile(transform=(1, 0, 0, 0, 1, 0, 0, 0, 1))
        assert tile.extent(0, 1, 0, 1) == (0.0, 0.0, 1.0, 1.0)

    def test_decode_returns_read_only_float_pixels(self):
        tile = self.payload_tile()
        pixels = tile.decode(lambda raw: numpy.ones((3, 2), dtype=numpy.uint8))
        assert pixels.dtype == numpy.float64
        assert not pixels.flags.writeable
        banded = self.payload_tile(bands=2).decode(
            lambda raw: numpy.zeros((3, 2, 2))
        )
        assert banded.shape == (3, 2, 2)
        assert (
            tile.decode(lambda raw: numpy.zeros((3, 2)), max_pixels=6).size == 6
        )

    @pytest.mark.parametrize(
        ("pixels", "code"),
        [
            (numpy.zeros(6), "invalid_pixel_shape"),
            (numpy.zeros((3, 2), dtype=complex), "invalid_pixel_type"),
            (numpy.array([["a", "b"]] * 3), "invalid_pixel_type"),
            (numpy.full((3, 2), numpy.nan), "non_finite_pixels"),
            (numpy.zeros((2, 3)), "pixel_dimension_mismatch"),
            (numpy.zeros((3, 2, 2)), "pixel_dimension_mismatch"),
            (numpy.zeros((0, 2)), "pixel_limit"),
        ],
    )
    def test_decode_rejects_bad_pixels(self, pixels, code):
        with pytest.raises(identity.GeometryError) as raised:
            self.payload_tile().decode(lambda raw: pixels)
        assert raised.value.details["code"] == code

    def test_decode_enforces_its_arguments(self):
        tile = self.payload_tile()
        with pytest.raises(identity.GeometryError) as raised:
            tile.decode(lambda raw: numpy.zeros((3, 2)), max_pixels=5)
        assert raised.value.details["code"] == "pixel_limit"
        with pytest.raises(errors.KindError, match="callable"):
            tile.decode(None)
        with pytest.raises(errors.InputError, match="max_pixels"):
            tile.decode(lambda raw: numpy.zeros((3, 2)), max_pixels=0)
        with pytest.raises(identity.GeometryError, match="decoding failed"):
            tile.decode(lambda raw: 1 / 0)

    def test_measured_nodata_fraction_counts_the_sentinel(self):
        pixels = numpy.array([[0, 1], [0, 0], [2, 3]])
        assert self.payload_tile(sentinel=0).measure(lambda raw: pixels) == 0.5
        assert self.payload_tile().measure(lambda raw: pixels) is None
