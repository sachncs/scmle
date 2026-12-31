"""Focused tests for the bounded non-tabular modelling project.

`Modeler` admits only the exact built-in preparers of `kinds.preparers`,
states the bounded claim of each (`Scope`) and runs `project.Modality`:
the shared engine trains the rows and a signed `kinds.package` is sealed.
"""

import hashlib
import io
from pathlib import Path
import wave

import numpy
import pytest

import scmle.api.non_tabular
from scmle.contracts import capabilities
from scmle.contracts import errors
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

BUDGET = 300
"""Engine seconds of a test run: preparation alone took 64 to 90 s on a
shared, loaded machine, and the engine refuses a budget that leaves no trial
window, so the run gets room for that load rather than the 60 s default."""


class NonTabularProject:
    """Fixtures and helpers the non tabular project tests share."""

    @staticmethod
    def text_adapter(
        size: int = 12,
    ) -> scmle.pipeline.kinds.preparers.document.Plaintext:
        """Build a deterministic labelled text dataset, classes apart by length."""
        samples = tuple(
            document.Sample(
                identifier=f"document-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * ((index % 5) + (12 if index % 2 else 2)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(size)
        )
        return scmle.pipeline.kinds.preparers.document.Plaintext(
            document.Dataset(samples=samples)
        )

    @staticmethod
    def metadata_video_adapter() -> (
        scmle.pipeline.kinds.preparers.video.Footage
    ):
        """Build a video adapter that uses its declared metadata representation."""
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
    def raster_adapter() -> scmle.pipeline.kinds.preparers.raster.Imagery:
        """Build one metadata-only raster representation."""
        payload = b"raster"
        sample = geospatial.Tile(
            source="memory://raster-1",
            encoded=payload,
            digest=hashlib.sha256(payload).hexdigest(),
            width=2,
            height=2,
            bands=1,
            dtype="uint8",
            crs="EPSG:3857",
            transform=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        )
        return scmle.pipeline.kinds.preparers.raster.Imagery(
            (sample,), {sample.source: "alpha"}
        )

    @staticmethod
    def image_adapter() -> scmle.pipeline.kinds.preparers.image.Image:
        """Build one decoded image representation."""
        image_library = pytest.importorskip("PIL.Image")
        output = io.BytesIO()
        image_library.new("RGB", (4, 4), (32, 64, 96)).save(
            output, format="PNG"
        )
        sample = image.Sample.parse(
            output.getvalue(), source="image.png", label="alpha", group_id="one"
        )
        return scmle.pipeline.kinds.preparers.image.Image(
            image.Dataset(samples=(sample,))
        )

    @staticmethod
    def audio_adapter() -> scmle.pipeline.kinds.preparers.audio.Audio:
        """Build one WAV signal representation."""
        output = io.BytesIO()
        with wave.open(output, "wb") as opened:
            opened.setnchannels(1)
            opened.setsampwidth(2)
            opened.setframerate(8_000)
            opened.writeframes(
                numpy.asarray([200, -200] * 8, dtype="<i2").tobytes()
            )
        sample = audio.Sample.decode(
            output.getvalue(), source="audio.wav", label="alpha", group_id="one"
        )
        return scmle.pipeline.kinds.preparers.audio.Audio(
            audio.Dataset(samples=(sample,))
        )

    @staticmethod
    def graph_adapter() -> scmle.pipeline.kinds.preparers.graph.Graph:
        """Build one declared node-feature representation."""
        dataset = graph.Dataset(
            nodes=(
                graph.Node(
                    identifier="node-1", features=(1.0, 2.0), label="alpha"
                ),
            ),
            edges=(),
            features=("x", "y"),
        )
        return scmle.pipeline.kinds.preparers.graph.Graph(dataset)

    @staticmethod
    def geospatial_adapter() -> (
        scmle.pipeline.kinds.preparers.geospatial.Geospatial
    ):
        """Build one CRS-bound geometry representation."""
        dataset = geospatial.Dataset(
            features=(
                geospatial.Placemark(
                    identifier="feature-1",
                    geometry={"type": "Point", "coordinates": [1.0, 2.0]},
                    label="alpha",
                ),
            ),
            crs="EPSG:4326",
            source="memory://fixture.geojson",
        )
        return scmle.pipeline.kinds.preparers.geospatial.Geospatial(dataset)


class TestNonTabularProject:
    """The non tabular project tests."""

    def test_project_requires_explicit_experimental_opt_in(
        self, tmp_path: Path
    ):
        """Experimental non-tabular paths never become an implicit default."""
        with pytest.raises(
            capabilities.UnsupportedError,
            match="experimental_opt_in=True",
        ):
            scmle.api.non_tabular.Modeler(
                NonTabularProject.text_adapter(), "test-key", directory=tmp_path
            )

    def test_project_runs_and_reloads_verified_bounded_result(
        self, tmp_path: Path
    ):
        """A run returns a verified package tied to its representation contract."""
        adapter = NonTabularProject.text_adapter(80)
        project = scmle.api.non_tabular.Modeler(
            adapter,
            "test-key",
            experimental_opt_in=True,
            directory=tmp_path / "run",
            observed=NonTabularProject.text_adapter(40),
        )

        result = project.run(BUDGET)

        assert result.capability.representation == (
            "bounded_character_and_token_counts"
        )
        health = result.health()
        assert health["package_verified"] is True
        assert health["support_status"] == "experimental"
        assert health["training_dataset_hash"] == adapter.digest
        assert health["drift"] == adapter.monitor(
            NonTabularProject.text_adapter(40)
        )
        assert result.dataset == adapter.digest
        assert result.digest == result.model.digest
        assert result.predict(list(adapter.samples[:2])).shape == (2,)
        assert result.predict_proba(list(adapter.samples[:2])).shape == (2, 2)

        loaded = project.recall()
        assert loaded.model.package == result.model.package
        assert loaded.health() == health
        with pytest.raises(errors.InputError, match="exists"):
            project.run(BUDGET)

    def test_project_rejects_custom_adapter_subclasses(self, tmp_path: Path):
        """Caller-defined model semantics remain on the broader extension path."""

        class CustomTextAdapter(
            scmle.pipeline.kinds.preparers.document.Plaintext
        ):
            """Adapter subclass intentionally outside the exact allowlist."""

        adapter = CustomTextAdapter(NonTabularProject.text_adapter().dataset)
        with pytest.raises(
            capabilities.UnsupportedError,
            match="exact built-in Preparer types",
        ):
            scmle.api.non_tabular.Modeler(
                adapter,
                "test-key",
                experimental_opt_in=True,
                directory=tmp_path,
            )

    def test_capability_reports_existing_metadata_representation(self):
        """Metadata-only video is explicit and does not imply visual modelling."""
        capability = scmle.api.non_tabular.Boundary.of(
            NonTabularProject.metadata_video_adapter()
        ).scope()

        assert capability.modality == "video"
        assert capability.representation == "bounded_container_metadata"
        assert "does not claim visual modelling" in capability.limitations[0]

    @pytest.mark.parametrize(
        ("factory", "representation"),
        [
            (NonTabularProject.image_adapter, "decoded_resized_rgb_pixels"),
            (
                NonTabularProject.audio_adapter,
                "bounded_decoded_wav_signal_statistics",
            ),
            (
                NonTabularProject.graph_adapter,
                "declared_inductive_node_features",
            ),
            (
                NonTabularProject.geospatial_adapter,
                "declared_crs_geometry_features",
            ),
            (NonTabularProject.raster_adapter, "bounded_raster_metadata"),
        ],
    )
    def test_capability_allowlist_uses_existing_feature_representations(
        self, factory, representation: str
    ):
        """Every admitted built-in branch names the representation it consumes."""
        capability = scmle.api.non_tabular.Boundary.of(factory()).scope()

        assert capability.representation == representation
        assert capability.status == "experimental"

    def test_capability_rejects_non_modelling_curation_adapter(self):
        """Curation-only extension adapters cannot cross the modelling boundary."""
        with pytest.raises(errors.KindError, match="Preparer"):
            scmle.api.non_tabular.Boundary.of(object())

    def test_observed_video_adapter_must_share_the_frame_decoder(self) -> None:
        """A decoded video reference refuses an observed adapter's own decoder."""

        def decoder(payload: bytes, index: int) -> numpy.ndarray:
            return numpy.full((2, 2, 3), payload[0] + index, dtype=numpy.uint8)

        def other(payload: bytes, index: int) -> numpy.ndarray:
            return numpy.full((2, 2, 3), payload[0] + index, dtype=numpy.uint8)

        dataset = NonTabularProject.metadata_video_adapter().dataset
        reference = scmle.pipeline.kinds.preparers.video.Footage(
            dataset, decoder=decoder, frames=4
        )
        boundary = scmle.api.non_tabular.Boundary.of(reference)
        boundary.conform(
            scmle.pipeline.kinds.preparers.video.Footage(
                dataset, decoder=decoder, frames=4
            )
        )
        with pytest.raises(
            capabilities.UnsupportedError, match="same frame decoder object"
        ):
            boundary.conform(
                scmle.pipeline.kinds.preparers.video.Footage(
                    dataset, decoder=other, frames=4
                )
            )

    def test_project_rejects_mismatched_observed_representation(
        self, tmp_path: Path
    ):
        """Monitoring cannot silently compare incompatible feature contracts."""
        with pytest.raises(
            capabilities.UnsupportedError,
            match="same bounded capability",
        ):
            scmle.api.non_tabular.Modeler(
                NonTabularProject.text_adapter(),
                "test-key",
                experimental_opt_in=True,
                directory=tmp_path,
                observed=NonTabularProject.metadata_video_adapter(),
            )

    def test_public_capability_record_is_json_native(self):
        """The representation claim can travel with release evidence."""
        record = (
            scmle.api.non_tabular.Boundary.of(NonTabularProject.text_adapter())
            .scope()
            .encode()
        )

        assert record["status"] == "experimental"
        assert (
            record["family"] == scmle.api.non_tabular.NON_TABULAR_MODEL_FAMILY
        )
        assert isinstance(record["limitations"], list)
