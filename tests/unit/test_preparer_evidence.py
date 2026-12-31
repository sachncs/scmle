"""Evidence of the in-memory preparers on the kinds path.

Each built-in preparer (`kinds.preparers`) curates its samples, splits them,
builds bounded features and explains one sample with modality-specific
evidence (`elucidate`, here against a linear model fitted on the preparer's
own features). A preparer whose curation blocks, or that has no feature
policy, is refused by `project.Modality` before the engine runs or a
package is written. The bounded lifecycle that used to run these preparers
was deleted (plan item 1.J).
"""

import dataclasses
import hashlib
import io
from pathlib import Path
import wave

import numpy
import pytest
from sklearn.linear_model import LogisticRegression

from scmle.api import project
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import audio
from scmle.data.modalities import document
from scmle.data.modalities import geospatial
from scmle.data.modalities import graph
from scmle.data.modalities import image
from scmle.data.modalities import video
import scmle.pipeline.kinds.preparers.audio
import scmle.pipeline.kinds.preparers.document
import scmle.pipeline.kinds.preparers.geospatial
import scmle.pipeline.kinds.preparers.graph
import scmle.pipeline.kinds.preparers.image
import scmle.pipeline.kinds.preparers.raster
import scmle.pipeline.kinds.preparers.video


class PreparerEvidence:
    """Fixtures and helpers the preparer evidence tests share."""

    @staticmethod
    def explained(adapter) -> dict[str, object]:
        """Explains the first sample against a linear model fitted on all rows.

        The model is fitted on the preparer's own bounded features, and the
        explanation uses the coefficients of the first class, as a binary
        model has one row of them.
        """
        batch = adapter.features(adapter.samples)
        model = LogisticRegression(max_iter=500).fit(
            batch.values, adapter.labels(adapter.samples)
        )
        return adapter.elucidate(
            adapter.samples[0],
            model,
            batch.feature_names,
            numpy.asarray(model.coef_[0]),
        )

    @staticmethod
    def document_adapter() -> scmle.pipeline.kinds.preparers.document.Document:
        """Build a labelled document fixture with independent document IDs."""
        samples = tuple(
            document.Sample(
                identifier=f"document-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * (index + 2),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.document.Document(
            document.Dataset(samples=samples)
        )

    @staticmethod
    def image_bytes(value: int) -> bytes:
        """Encode one deterministic RGB image."""
        pillow_image = pytest.importorskip("PIL.Image")
        canvas = pillow_image.new(
            "RGB", (4, 4), (value, 255 - value, value // 2)
        )
        output = io.BytesIO()
        canvas.save(output, format="PNG")
        return output.getvalue()

    @staticmethod
    def image_adapter() -> scmle.pipeline.kinds.preparers.image.Image:
        """Build a labelled image fixture with distinct pixel values."""
        samples = tuple(
            image.Sample.parse(
                PreparerEvidence.image_bytes(20 + index * 15),
                source=f"image-{index}.png",
                label="alpha" if index % 2 else "beta",
                group_id=f"group-{index}",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.image.Image(
            image.Dataset(samples=samples)
        )

    @staticmethod
    def raster_adapter() -> scmle.pipeline.kinds.preparers.raster.Imagery:
        """Build a labelled raster metadata fixture with a sidecar."""
        samples = []
        labels = {}
        for index in range(12):
            source = f"memory://raster-{index}"
            payload = bytes([index + 1]) * 32
            samples.append(
                geospatial.Tile(
                    source=source,
                    encoded=payload,
                    digest=hashlib.sha256(payload).hexdigest(),
                    width=32,
                    height=32,
                    bands=3,
                    dtype="uint8",
                    crs="EPSG:3857",
                    transform=(1.0, 0.0, float(index), 0.0, -1.0, 0.0),
                )
            )
            labels[source] = "alpha" if index % 2 else "beta"
        return scmle.pipeline.kinds.preparers.raster.Imagery(samples, labels)


class TestPreparerEvidence:
    """The preparer evidence tests."""

    @staticmethod
    def text_adapter() -> scmle.pipeline.kinds.preparers.document.Plaintext:
        """Build a labelled text fixture with an explicit text modality."""
        samples = tuple(
            document.Sample(
                identifier=f"text-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * (index + 2),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=samples)
        )

    @staticmethod
    def wav_bytes(amplitude: int) -> bytes:
        """Encode a short mono PCM fixture."""
        samples = numpy.asarray([amplitude, -amplitude] * 40, dtype="<i2")
        output = io.BytesIO()
        with wave.open(output, "wb") as opened:
            opened.setnchannels(1)
            opened.setsampwidth(2)
            opened.setframerate(8_000)
            opened.writeframes(samples.tobytes())
        return output.getvalue()

    @staticmethod
    def audio_adapter() -> scmle.pipeline.kinds.preparers.audio.Audio:
        """Build a labelled WAV fixture with varying signal statistics."""
        samples = tuple(
            audio.Sample.decode(
                TestPreparerEvidence.wav_bytes(500 + index * 300),
                source=f"audio-{index}.wav",
                label="alpha" if index % 2 else "beta",
                group_id=f"speaker-{index}",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.audio.Audio(
            audio.Dataset(samples=samples)
        )

    @staticmethod
    def video_adapter() -> scmle.pipeline.kinds.preparers.video.Footage:
        """Build a labelled probed-video fixture."""
        samples = tuple(
            video.Sample.decode(
                bytes([index + 1]) * 16,
                video.Metadata(
                    format="fixture",
                    width=16 + index,
                    height=16,
                    frames=8 + index,
                    rate=8.0,
                    codec="fixture-codec",
                ),
                source=f"video-{index}.fixture",
                label="alpha" if index % 2 else "beta",
                group_id=f"camera-{index}",
            )
            for index in range(12)
        )
        return scmle.pipeline.kinds.preparers.video.Footage(
            video.Dataset(samples=samples)
        )

    @staticmethod
    def decoded_video_adapter() -> scmle.pipeline.kinds.preparers.video.Footage:
        """Build a video baseline with an explicit bounded frame decoder."""
        samples = tuple(
            video.Sample.decode(
                bytes([index + 1]) * 16,
                video.Metadata(
                    format="fixture",
                    width=16 + index,
                    height=16,
                    frames=8 + index,
                    rate=8.0,
                    codec="fixture-codec",
                ),
                source=f"decoded-video-{index}.fixture",
                label="alpha" if index % 2 else "beta",
                group_id=f"camera-{index}",
            )
            for index in range(12)
        )

        def decoder(payload: bytes, frame_index: int) -> numpy.ndarray:
            return numpy.full(
                (2, 2, 3), payload[0] + frame_index, dtype=numpy.uint8
            )

        return scmle.pipeline.kinds.preparers.video.Footage(
            video.Dataset(samples=samples), decoder=decoder, frames=4
        )

    @staticmethod
    def graph_adapter() -> scmle.pipeline.kinds.preparers.graph.Graph:
        """Build an inductive labelled graph fixture."""
        nodes = tuple(
            graph.Node(
                identifier=f"node-{index}",
                features=(float(index), float(index % 3)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        edges = tuple(
            graph.Edge(source=f"node-{index}", target=f"node-{index + 1}")
            for index in range(11)
        )
        dataset = graph.Dataset(
            nodes=nodes,
            edges=edges,
            features=("position", "remainder"),
        )
        return scmle.pipeline.kinds.preparers.graph.Graph(dataset)

    @staticmethod
    def geospatial_adapter() -> (
        scmle.pipeline.kinds.preparers.geospatial.Geospatial
    ):
        """Build spatially separated labelled point features."""
        features = tuple(
            geospatial.Placemark(
                identifier=f"feature-{index}",
                geometry={"type": "Point", "coordinates": [float(index), 0.0]},
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        dataset = geospatial.Dataset(
            features=features,
            crs="EPSG:4326",
            source="memory://fixture.geojson",
        )
        return scmle.pipeline.kinds.preparers.geospatial.Geospatial(
            dataset, block_size=1.0
        )

    def test_raster_curation_records_declared_and_unknown_nodata_state(self):
        """Raster curation distinguishes measured metadata from unknown pixels."""
        baseline = PreparerEvidence.raster_adapter()
        unknown_report = baseline.curate()
        measured_sample = dataclasses.replace(
            baseline.samples[0], sentinel=-9999, nodata=0.25
        )
        measured_adapter = scmle.pipeline.kinds.preparers.raster.Imagery(
            (measured_sample,),
            {measured_sample.source: "beta"},
        )
        measured_report = measured_adapter.curate()

        assert unknown_report.profile["nodata"]["statuses"] == ["unknown"]
        assert [finding.identifier for finding in unknown_report.findings] == [
            "quality.raster-nodata-unknown",
        ]
        assert measured_report.profile["nodata"] == {
            "statuses": ["measured"],
            "declared_values": [-9999.0],
            "fraction_min": 0.25,
            "fraction_max": 0.25,
        }
        assert measured_report.findings == ()

    def test_raster_adapter_has_a_distinct_capability_identity(self):
        """Raster packages do not masquerade as vector geospatial packages."""
        assert (
            scmle.pipeline.kinds.preparers.raster.Imagery.modality
            is modalities.Modality.RASTER
        )

    def test_raster_adapter_accepts_a_named_bounded_decoder(self):
        """Raster curation and features can use explicit decoded pixel evidence."""
        baseline = PreparerEvidence.raster_adapter()
        decoded = scmle.pipeline.kinds.preparers.raster.Imagery(
            baseline.samples,
            {
                sample.source: baseline.label(sample)
                for sample in baseline.samples
            },
            decoder=lambda payload: numpy.full(
                (32, 32, 3), payload[0], dtype=numpy.uint8
            ),
            codec="fixture-raster-v1",
            pixels=32 * 32 * 3,
        )

        report = decoded.curate()
        features = decoded.features(decoded.samples[:2])

        assert report.profile["pixels"] == {
            "status": "decoded",
            "decoder": "fixture-raster-v1",
            "max_pixels": 32 * 32 * 3,
            "shapes": [[32, 32, 3]],
            "minimum": 1.0,
            "maximum": 12.0,
            "measured_nodata_fraction": [],
        }
        assert features.feature_names == (
            "pixel_band_0_mean",
            "pixel_band_0_std",
            "pixel_band_0_min",
            "pixel_band_0_max",
            "pixel_band_1_mean",
            "pixel_band_1_std",
            "pixel_band_1_min",
            "pixel_band_1_max",
            "pixel_band_2_mean",
            "pixel_band_2_std",
            "pixel_band_2_min",
            "pixel_band_2_max",
        )
        assert features.values[:, 0].tolist() == [1.0, 2.0]

    def test_raster_pixel_windows_preserve_affine_crs_bounds(self):
        """Raster windows expose reviewable source-CRS envelopes."""
        sample = PreparerEvidence.raster_adapter().samples[0]

        assert sample.extent(0, 8, 0, 8) == (0.0, -8.0, 8.0, 0.0)
        assert (
            dataclasses.replace(sample, transform=()).extent(0, 8, 0, 8) is None
        )
        with pytest.raises(ValueError, match="pixel window"):
            sample.extent(0, 33, 0, 8)

    def test_decoded_raster_explanation_emits_pixel_occlusion_evidence(self):
        """A named decoder enables bounded decoded-pixel explanations."""
        baseline = PreparerEvidence.raster_adapter()
        decoded = scmle.pipeline.kinds.preparers.raster.Imagery(
            baseline.samples,
            {
                sample.source: baseline.label(sample)
                for sample in baseline.samples
            },
            decoder=lambda payload: numpy.full(
                (32, 32, 3), payload[0], dtype=numpy.uint8
            ),
            codec="fixture-raster-v1",
            pixels=32 * 32 * 3,
        )
        local = PreparerEvidence.explained(decoded)
        assert local["status"] == "available"
        assert local["method"] == "decoded_pixel_region_occlusion"
        assert local["source"] in {sample.source for sample in decoded.samples}
        assert local["decoder"] == "fixture-raster-v1"
        assert local["decoded_dimensions"] == [32, 32, 3]
        assert local["crs"] == "EPSG:3857"
        assert local["window_count"] == 16
        assert len(local["terms"]) == 10
        assert local["windows"][0]["pixel_window"] == [0, 8, 0, 8]
        spatial_bounds = local["windows"][0]["spatial_bounds"]
        assert spatial_bounds[2] - spatial_bounds[0] == 8.0
        assert spatial_bounds[3] - spatial_bounds[1] == 8.0
        assert isinstance(local["windows"][0]["score_delta"], float)
        assert local["baseline"] == "zero-valued decoded raster pixels"
        assert local["feature_space_only"] is False

    def test_metadata_only_raster_explanation_is_explicitly_unavailable(self):
        """Metadata-only raster packages never imply pixel evidence.

        Also enforces website/src/pages/docs/extensions.astro:40.
        """
        adapter = PreparerEvidence.raster_adapter()
        result = adapter.elucidate(
            adapter.samples[0],
            object(),
            (),
            numpy.asarray([], dtype=float),
        )

        assert result["status"] == "not_available"
        assert (
            result["reason"] == "an explicit named raster decoder is required"
        )

    def test_image_explanation_emits_region_occlusion_evidence(self):
        """The image adapter exposes bounded transformed-pixel occlusion."""
        local = PreparerEvidence.explained(PreparerEvidence.image_adapter())
        assert local["status"] == "available"
        assert local["method"] == "transformed_pixel_region_occlusion"
        assert local["baseline"] == "zero-valued transformed RGB pixels"
        assert len(local["terms"]) == 10
        assert local["feature_space_only"] is True
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_pixel_region_occlusion"
        assert raw["source_dimensions"] == [4, 4]
        assert len(raw["terms"]) == 10
        assert raw["feature_space_only"] is False

    def test_image_adapter_curation_hash_matches_declared_identity(self):
        """Image curation remains attached to source-and-content identity."""
        fixture = PreparerEvidence.image_adapter()
        adapter = scmle.pipeline.kinds.preparers.image.Image(
            image.Dataset(samples=tuple(reversed(fixture.samples)))
        )

        assert adapter.curate().dataset_hash == adapter.digest

    def test_document_explanation_emits_span_provenance_evidence(self):
        """The document adapter preserves page and section source context."""
        local = PreparerEvidence.explained(PreparerEvidence.document_adapter())
        assert local["status"] == "available"
        assert local["method"] == "document_span_provenance"
        assert local["content_hash"]
        assert local["spans"]
        assert {span["kind"] for span in local["spans"]} == {"page"}
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_document_span_occlusion"
        assert len(raw["spans"]) == len(local["spans"])
        assert raw["spans"][0]["masked_content_hash"]
        assert raw["feature_space_only"] is False

    def test_graph_explanation_emits_one_hop_context_evidence(self):
        """The graph adapter exposes bounded topology context explicitly."""
        nodes = tuple(
            graph.Node(
                identifier=f"node-{index}",
                features=(float(index), float(index + 1)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        edges = tuple(
            graph.Edge(
                source=f"node-{index}",
                target=f"node-{index + 1}",
                relation="next",
            )
            for index in range(11)
        )
        adapter = scmle.pipeline.kinds.preparers.graph.Graph(
            graph.Dataset(
                nodes=nodes,
                edges=edges,
                features=("first", "second"),
            )
        )
        local = PreparerEvidence.explained(adapter)
        assert local["status"] == "available"
        assert (
            local["method"]
            == "one_hop_graph_context_and_node_feature_contribution"
        )
        assert local["neighbors"]
        assert local["edges"]
        assert local["subgraph"]["center_node_id"] == local["node_id"]
        assert local["subgraph"]["truncated"] == {
            "nodes": False,
            "edges": False,
        }
        assert local["model_uses_topology"] is False
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_graph_node_feature_occlusion"
        assert len(raw["features"]) == 2
        assert raw["features"][0]["feature"] in {"first", "second"}
        assert raw["feature_space_only"] is False

    def test_graph_subgraph_context_is_bounded_and_deterministic(self):
        """Topology evidence has explicit node and edge limits.

        Also enforces website/src/pages/docs/capabilities.astro:22.
        """
        nodes = tuple(
            graph.Node(identifier=f"node-{index}") for index in range(5)
        )
        edges = tuple(
            graph.Edge(source="center", target=f"node-{index}")
            for index in range(5)
        )
        adapter = scmle.pipeline.kinds.preparers.graph.Graph(
            graph.Dataset(
                nodes=(*nodes, graph.Node(identifier="center")), edges=edges
            )
        )

        evidence = scmle.pipeline.kinds.preparers.graph.Neighbourhood.around(
            adapter.dataset, "center", limit=3, bound=1
        ).encode()

        assert evidence["node_ids"] == ["center", "node-0", "node-1"]
        assert len(evidence["edges"]) == 1
        assert evidence["limits"] == {"max_nodes": 3, "max_edges": 1}
        assert evidence["truncated"] == {"nodes": True, "edges": True}
        assert evidence["observed_counts"] == {
            "incident_edges": 5,
            "neighbors": 5,
        }

    def test_geospatial_explanation_is_crs_bound(self):
        """The geospatial adapter preserves CRS and geometry evidence."""
        features = tuple(
            geospatial.Placemark(
                identifier=f"feature-{index}",
                geometry={
                    "type": "Point",
                    "coordinates": [float(index), float(index % 3)],
                },
                label="alpha" if index % 2 else "beta",
            )
            for index in range(12)
        )
        adapter = scmle.pipeline.kinds.preparers.geospatial.Geospatial(
            geospatial.Dataset(features=features, crs="EPSG:4326"),
            block_size=1.0,
        )
        local = PreparerEvidence.explained(adapter)
        assert local["status"] == "available"
        assert local["method"] == "crs_bound_geometry_and_feature_contribution"
        assert local["crs"] == "EPSG:4326"
        assert local["spatial_units_preserved"] is True
        assert local["feature_terms"]
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_geospatial_coordinate_axis_occlusion"
        assert raw["crs"] == "EPSG:4326"
        assert {item["axis"] for item in raw["axes"]} == {"x", "y"}
        assert all(item["masked_geometry_hash"] for item in raw["axes"])
        assert raw["feature_space_only"] is False

    def test_geospatial_curation_records_boundary_leakage_warning(self):
        """The adapter carries envelope-crossing evidence into curation.

        Also enforces website/src/pages/docs/api.astro:452.
        Also enforces website/src/pages/docs/data.astro:284.
        """
        adapter = scmle.pipeline.kinds.preparers.geospatial.Geospatial(
            geospatial.Dataset(
                features=(
                    geospatial.Placemark(
                        identifier="line",
                        geometry={
                            "type": "LineString",
                            "coordinates": [[0, 0], [2.2, 0]],
                        },
                        label="alpha",
                    ),
                    geospatial.Placemark(
                        identifier="point",
                        geometry={"type": "Point", "coordinates": [0, 0]},
                        label="beta",
                    ),
                ),
                crs="EPSG:3857",
            ),
            block_size=1.0,
        )

        report = adapter.curate()

        assert report.profile["spatial_boundary_leakage"]["status"] == (
            "potential_leakage"
        )
        assert "quality.geospatial-boundary-leakage" in {
            finding.identifier for finding in report.findings
        }

    def test_audio_explanation_is_time_local(self):
        """The audio adapter exposes bounded frame-window score evidence."""
        local = PreparerEvidence.explained(self.audio_adapter())
        assert local["status"] == "available"
        assert local["method"] == "time_local_wav_window_score"
        assert local["window_count"] == len(local["windows"])
        assert local["window_count"] > 1
        assert local["feature_space_only"] is True
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_wav_waveform_window_occlusion"
        assert raw["frame_count"] == 80
        assert len(raw["windows"]) == local["window_count"]
        assert raw["feature_space_only"] is False
        noise = local["background_noise_robustness"]
        assert noise["status"] == "available"
        assert noise["method"] == "deterministic_additive_background_noise"
        assert noise["seed"] == 0
        assert [item["requested_snr_db"] for item in noise["scenarios"]] == [
            20.0,
            10.0,
            0.0,
        ]
        assert all(
            item["observed_snr_db"]
            == pytest.approx(item["requested_snr_db"], abs=1)
            for item in noise["scenarios"]
        )
        assert noise["feature_space_only"] is False

    def test_video_explanation_emits_temporal_frame_evidence(self):
        """A supplied decoder enables bounded frame-local score evidence."""
        local = PreparerEvidence.explained(self.decoded_video_adapter())
        assert local["status"] == "available"
        assert local["method"] == "temporal_frame_statistics_occlusion"
        assert local["feature_space_only"] is True
        assert len(local["terms"]) == 4
        assert len(local["sampled_frame_indices"]) == 4
        raw = local["raw_input_occlusion"]
        assert raw["method"] == "raw_video_frame_occlusion"
        assert len(raw["windows"]) == 4
        assert raw["feature_space_only"] is False

    def test_video_adapter_uses_explicit_temporal_cutoff_for_its_split(self):
        """The lifecycle uses future clips only when a cutoff is declared."""
        metadata = video.Metadata(
            format="fixture",
            width=2,
            height=2,
            frames=1,
            rate=1.0,
            codec="codec",
        )
        samples = tuple(
            video.Sample.decode(
                f"temporal-{index}".encode(),
                metadata,
                source=f"temporal-{index}.fixture",
                label="alpha" if index % 2 else "beta",
                observation_time=f"2026-01-0{index + 1}T00:00:00Z",
            )
            for index in range(4)
        )
        adapter = scmle.pipeline.kinds.preparers.video.Footage(
            video.Dataset(samples=samples),
            cutoff="2026-01-02T00:00:00Z",
        )

        partitions = adapter.split(seed=99)

        assert len(partitions.train) == 2
        assert partitions.validation == ()
        assert len(partitions.test) == 2
        assert not (
            {sample.source for sample in partitions.train}
            & {sample.source for sample in partitions.test}
        )

    def test_blocking_geospatial_curation_stops_before_packaging(
        self, tmp_path: Path
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:177-182.
        """Missing CRS evidence blocks before a model or package is created.

        Also enforces website/src/learn/when-things-go-wrong.html:93.
        Also enforces website/src/pages/docs/cards.astro:32.
        Also enforces website/src/pages/docs/data.astro:187.
        Also enforces website/src/pages/docs/modalities.astro:128.
        Also enforces website/src/pages/docs/operations.astro:178.
        Also enforces website/src/pages/docs/modeling.astro:19.
        Also enforces website/src/pages/docs/operating-loop.astro:18.
        """
        features = tuple(
            geospatial.Placemark(
                identifier=f"feature-{index}",
                geometry={"type": "Point", "coordinates": [float(index), 0.0]},
                label="alpha" if index % 2 else "beta",
            )
            for index in range(8)
        )
        adapter = scmle.pipeline.kinds.preparers.geospatial.Geospatial(
            geospatial.Dataset(features=features, crs=""),
            block_size=1.0,
        )

        modality = project.Modality(
            adapter,
            "test-signing-key",
            experimental_opt_in=True,
            directory=tmp_path,
        )
        with pytest.raises(errors.InputError, match="blocking curation"):
            modality.run()
        assert not modality.destination.exists()
        assert not (tmp_path / "engine").exists()

    def test_graph_without_declared_features_stops_before_modelling(
        self, tmp_path: Path
    ):
        """A topology-only graph cannot silently inherit a feature policy."""
        nodes = tuple(
            graph.Node(
                identifier=f"node-{index}",
                label="alpha" if index % 2 else "beta",
            )
            for index in range(8)
        )
        adapter = scmle.pipeline.kinds.preparers.graph.Graph(
            graph.Dataset(nodes=nodes)
        )

        modality = project.Modality(
            adapter,
            "test-signing-key",
            experimental_opt_in=True,
            directory=tmp_path,
        )
        with pytest.raises(errors.InputError, match="declared node features"):
            modality.run()
        assert not modality.destination.exists()
        assert not (tmp_path / "engine").exists()
