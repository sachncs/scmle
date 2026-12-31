"""The in-memory modality preparers and their decision scores.

Each preparer is driven directly: its identity, partitions, features,
monitoring and the explanation evidence of a classifier fitted on its own
features. The fixtures are small, labelled and deterministic.
"""

import hashlib
import io
import pathlib
import wave

import numpy
import pytest
from sklearn.linear_model import LogisticRegression

from scmle.contracts import errors
from scmle.data import modalities
from scmle.pipeline.kinds import dossier
from scmle.pipeline.kinds.preparers import audio
from scmle.pipeline.kinds.preparers import document
from scmle.pipeline.kinds.preparers import geospatial
from scmle.pipeline.kinds.preparers import graph
from scmle.pipeline.kinds.preparers import image
from scmle.pipeline.kinds.preparers import raster
from scmle.pipeline.kinds.preparers import scoring
from scmle.pipeline.kinds.preparers import video
import scmle.pipeline.kinds.preparers.tiles


class UnitPreparers:
    """Fixtures and helpers the unit preparers tests share."""

    @staticmethod
    def label(index):
        return "alpha" if index % 2 else "beta"

    @staticmethod
    def documents(kind=document.Document):
        samples = tuple(
            modalities.document.Sample(
                identifier=f"document-{index}",
                content=("alpha signal " if index % 2 else "beta signal ")
                * (index + 2),
                label=UnitPreparers.label(index),
            )
            for index in range(12)
        )
        return kind(modalities.document.Dataset(samples=samples))

    @staticmethod
    def png(value):
        pillow = pytest.importorskip("PIL.Image")
        canvas = pillow.new("RGB", (4, 4), (value, 255 - value, value // 2))
        output = io.BytesIO()
        canvas.save(output, format="PNG")
        return output.getvalue()

    @staticmethod
    def images():
        samples = tuple(
            modalities.image.Sample.parse(
                UnitPreparers.png(20 + index * 15),
                source=f"image-{index}.png",
                label=UnitPreparers.label(index),
                group_id=f"group-{index}",
            )
            for index in range(12)
        )
        return image.Image(modalities.image.Dataset(samples=samples))

    @staticmethod
    def wav(amplitude, frames=40):
        values = numpy.asarray([amplitude, -amplitude] * frames, dtype="<i2")
        output = io.BytesIO()
        with wave.open(output, "wb") as opened:
            opened.setnchannels(1)
            opened.setsampwidth(2)
            opened.setframerate(8_000)
            opened.writeframes(values.tobytes())
        return output.getvalue()

    @staticmethod
    def sounds():
        samples = tuple(
            modalities.audio.Sample.decode(
                UnitPreparers.wav(500 + index * 300),
                source=f"audio-{index}.wav",
                label=UnitPreparers.label(index),
                group_id=f"speaker-{index}",
            )
            for index in range(12)
        )
        return audio.Audio(modalities.audio.Dataset(samples=samples))

    @staticmethod
    def clips(decoded=False):
        samples = tuple(
            modalities.video.Sample.decode(
                bytes([index + 1]) * 16,
                modalities.video.Metadata(
                    format="fixture",
                    width=16 + index,
                    height=16,
                    frames=8 + index,
                    rate=8.0,
                    codec="fixture-codec",
                ),
                source=f"video-{index}.fixture",
                label=UnitPreparers.label(index),
                group_id=f"camera-{index}",
            )
            for index in range(12)
        )
        if not decoded:
            return video.Footage(modalities.video.Dataset(samples=samples))

        def decoder(payload, frame_index):
            return numpy.full(
                (2, 2, 3), payload[0] + frame_index, dtype=numpy.uint8
            )

        return video.Footage(
            modalities.video.Dataset(samples=samples), decoder=decoder, frames=4
        )

    @staticmethod
    def nodes():
        made = tuple(
            modalities.graph.Node(
                identifier=f"node-{index}",
                features=(float(index), float(index % 3)),
                label=UnitPreparers.label(index),
            )
            for index in range(12)
        )
        edges = tuple(
            modalities.graph.Edge(
                source=f"node-{index}", target=f"node-{index + 1}"
            )
            for index in range(11)
        )
        return graph.Graph(
            modalities.graph.Dataset(
                nodes=made, edges=edges, features=("position", "remainder")
            )
        )

    @staticmethod
    def placemarks():
        features = tuple(
            modalities.geospatial.Placemark(
                identifier=f"feature-{index}",
                geometry={"type": "Point", "coordinates": [float(index), 0.0]},
                label=UnitPreparers.label(index),
            )
            for index in range(12)
        )
        dataset = modalities.geospatial.Dataset(
            features=features,
            crs="EPSG:4326",
            source="memory://fixture.geojson",
        )
        return geospatial.Geospatial(dataset, block_size=1.0)

    @staticmethod
    def tiles():
        samples = []
        labels = {}
        for index in range(12):
            source = f"memory://raster-{index}"
            payload = bytes([index + 1]) * 32
            samples.append(
                modalities.geospatial.Tile(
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
            labels[source] = UnitPreparers.label(index)
        return raster.Imagery(samples, labels)


BUILDERS = {
    "document": UnitPreparers.documents,
    "text": lambda: UnitPreparers.documents(document.Plaintext),
    "image": UnitPreparers.images,
    "audio": UnitPreparers.sounds,
    "video": UnitPreparers.clips,
    "graph": UnitPreparers.nodes,
    "geospatial": UnitPreparers.placemarks,
    "raster": UnitPreparers.tiles,
}


class Binary:
    classes_ = numpy.array(["a", "b"])

    def decision_function(self, features):
        return numpy.asarray(features)[:, 0] * 2.0

    def predict(self, features):
        return numpy.where(self.decision_function(features) > 0, "b", "a")


class Three:
    classes_ = numpy.array(["a", "b", "c"])

    def decision_function(self, features):
        row = numpy.asarray(features)
        return numpy.column_stack([row[:, 0], row[:, 1], row[:, 2]])

    def predict(self, features):
        return self.classes_[numpy.argmax(self.decision_function(features), 1)]


class TestUnitPreparers:
    """The unit preparers tests."""

    @staticmethod
    def fitted(preparer):
        batch = preparer.features(preparer.samples)
        labels = [preparer.label(sample) for sample in preparer.samples]
        model = LogisticRegression(max_iter=500).fit(batch.values, labels)
        return model, batch

    @pytest.mark.parametrize("name", sorted(BUILDERS))
    def test_a_preparer_names_one_row_per_sample(self, name):
        preparer = BUILDERS[name]()
        batch = preparer.features(preparer.samples)
        assert batch.values.shape == (
            len(preparer.samples),
            len(batch.feature_names),
        )
        assert batch.sample_ids == tuple(
            preparer.sample(sample) for sample in preparer.samples
        )
        assert len(set(batch.sample_ids)) == len(preparer.samples)
        assert [preparer.label(s) for s in preparer.samples] == [
            UnitPreparers.label(index) for index in range(12)
        ]
        assert numpy.isfinite(batch.values).all()

    @pytest.mark.parametrize("name", sorted(BUILDERS))
    def test_a_preparer_splits_every_sample_once(self, name):
        preparer = BUILDERS[name]()
        parts = preparer.split(7)
        together = [*parts.train, *parts.validation, *parts.test]
        ids = sorted(preparer.sample(sample) for sample in together)
        assert ids == sorted(preparer.sample(s) for s in preparer.samples)
        assert parts.train
        assert parts.test
        again = preparer.split(7)
        assert [preparer.sample(s) for s in again.train] == [
            preparer.sample(s) for s in parts.train
        ]

    @pytest.mark.parametrize("name", sorted(BUILDERS))
    def test_a_preparer_has_a_stable_identity_and_states_its_limits(self, name):
        preparer = BUILDERS[name]()
        assert preparer.digest == BUILDERS[name]().digest
        assert self.containers_hashlike(preparer.digest)
        remarks = preparer.remarks()
        assert remarks
        assert all(isinstance(line, str) and line for line in remarks)
        assert isinstance(preparer.monitor(BUILDERS[name]()), dict)

    @staticmethod
    def containers_hashlike(value):
        return len(value) == dossier.SHA256 and all(
            c in "0123456789abcdef" for c in value
        )

    @pytest.mark.parametrize(
        "name", ["document", "image", "audio", "graph", "geospatial", "raster"]
    )
    def test_a_preparer_refuses_to_monitor_another_modality(self, name):
        other = "video" if name != "video" else "image"
        with pytest.raises(errors.KindError, match="observed adapter must be"):
            BUILDERS[name]().monitor(BUILDERS[other]())

    @pytest.mark.parametrize("name", sorted(BUILDERS))
    def test_a_preparer_explains_one_sample_with_bounded_terms(self, name):
        preparer = BUILDERS[name]()
        model, batch = self.fitted(preparer)
        coefficients = numpy.asarray(model.coef_[0])
        evidence = preparer.elucidate(
            preparer.samples[1], model, batch.feature_names, coefficients
        )
        assert isinstance(evidence, dict)
        assert evidence["status"] in {"available", "not_available"}
        assert isinstance(evidence.get("limitations", []), list)
        terms = evidence.get("terms", [])
        assert len(terms) <= 10
        magnitudes = [abs(term[1]) for term in terms]
        assert magnitudes == sorted(magnitudes, reverse=True)

    def test_image_explanations_occlude_sixteen_regions(self):
        preparer = UnitPreparers.images()
        model, batch = self.fitted(preparer)
        evidence = preparer.elucidate(preparer.samples[1], model, (), None)
        assert evidence["method"] == "transformed_pixel_region_occlusion"
        assert evidence["feature_space_only"] is True
        assert len(evidence["terms"]) == 10
        assert all(
            name.startswith("region[") for name, weight in evidence["terms"]
        )
        assert len(batch.feature_names) == 768
        assert batch.feature_names[:2] == ("pixel[0,0,0]", "pixel[0,0,1]")
        with pytest.raises(errors.KindError, match="sample must be an Sample"):
            preparer.elucidate("not an image", model, (), None)

    def test_the_image_sample_id_joins_source_and_hash(self):
        preparer = UnitPreparers.images()
        sample = preparer.samples[0]
        # A bare file name is a local path, so its source is its file URI.
        source = pathlib.Path("image-0.png").resolve().as_uri()
        assert preparer.sample(sample) == f"{source}:{sample.content_hash}"

    def test_the_raster_headers_name_four_statistics_per_band(self):
        assert scmle.pipeline.kinds.preparers.tiles.Bands(count=2).names() == (
            "pixel_band_0_mean",
            "pixel_band_0_std",
            "pixel_band_0_min",
            "pixel_band_0_max",
            "pixel_band_1_mean",
            "pixel_band_1_std",
            "pixel_band_1_min",
            "pixel_band_1_max",
        )
        with pytest.raises(
            errors.InputError, match="band_count must be positive"
        ):
            scmle.pipeline.kinds.preparers.tiles.Bands(count=0).names()

    def test_the_raster_summary_is_mean_std_min_max_per_band(self):
        pixels = numpy.array([[[0, 10], [2, 10]], [[4, 10], [6, 10]]], float)
        assert scmle.pipeline.kinds.preparers.tiles.Bands(count=2).summarise(
            pixels
        ) == (
            3.0,
            numpy.sqrt(5.0),
            0.0,
            6.0,
            10.0,
            0.0,
            10.0,
            10.0,
        )
        single = numpy.array([[1.0, 3.0]])
        assert scmle.pipeline.kinds.preparers.tiles.Bands(count=1).summarise(
            single
        ) == (2.0, 1.0, 1.0, 3.0)
        with pytest.raises(
            modalities.geospatial.GeometryError, match="must declare one band"
        ):
            scmle.pipeline.kinds.preparers.tiles.Bands(count=2).summarise(
                single
            )
        with pytest.raises(
            modalities.geospatial.GeometryError, match="do not match"
        ):
            scmle.pipeline.kinds.preparers.tiles.Bands(count=3).summarise(
                pixels
            )

    def test_video_groups_fall_back_to_the_source(self):
        samples = UnitPreparers.clips().samples[:2]
        assert video.Footage.groups(samples) == ("camera-0", "camera-1")
        loose = modalities.video.Sample.decode(
            b"\x01" * 16,
            modalities.video.Metadata(
                format="fixture",
                width=16,
                height=16,
                frames=8,
                rate=8.0,
                codec="fixture-codec",
            ),
            source="z.fixture",
        )
        assert video.Footage.groups((loose, samples[0])) == (
            "camera-0",
            loose.source,
        )
        assert loose.group is None

    def test_video_occlusion_zeroes_five_statistics_per_frame(self):
        sample = UnitPreparers.clips().samples[0]
        model = LogisticRegression().fit(
            numpy.array([[0.0] * 10, [1.0] * 10]), [0, 1]
        )
        values = numpy.arange(10, dtype=float)
        occlusion = video.Occlusion(
            footage=UnitPreparers.clips(), sample=sample, model=model
        )
        full, terms = occlusion.slots(values, [0, 4])
        assert full == pytest.approx(
            float(model.decision_function(values[None])[0])
        )
        first = values.copy()
        first[:5] = 0.0
        second = values.copy()
        second[5:] = 0.0
        deltas = {
            0: float(model.decision_function(first[None])[0]) - full,
            4: float(model.decision_function(second[None])[0]) - full,
        }
        expected = sorted(deltas, key=lambda key: (-abs(deltas[key]), key))
        assert [t["frame_index"] for t in terms] == expected
        assert {t["frame_index"]: t["score_delta"] for t in terms} == (
            pytest.approx(deltas)
        )
        assert {t["frame_index"]: t["time_seconds"] for t in terms} == {
            0: 0.0,
            4: 0.5,
        }

    def test_video_frames_need_a_decoder(self):
        # Enforces website/src/pages/docs/data.astro:283.
        preparer = UnitPreparers.clips()
        with pytest.raises(errors.OrderError, match="explicit frame decoder"):
            video.Occlusion(
                footage=preparer, sample=preparer.samples[0], model=None
            ).darken([0], 0.0)

    def test_decoded_video_frames_report_each_blanked_frame(self):
        preparer = UnitPreparers.clips(decoded=True)
        model = self.fitted(preparer)[0]
        windows = video.Occlusion(
            footage=preparer, sample=preparer.samples[0], model=model
        ).darken([0, 2], 0.0)
        assert [w["frame_index"] for w in windows] == [0, 2]
        assert [w["time_seconds"] for w in windows] == [0.0, 0.25]

    def test_graph_knockouts_zero_each_feature_in_turn(self):
        preparer = UnitPreparers.nodes()
        model = self.fitted(preparer)[0]
        sample = preparer.samples[5]
        scorer = scoring.Scorer(model)
        anchored = scorer.anchor(preparer.features((sample,)).values)
        found = preparer.knockouts(
            sample, scorer, ("position", "remainder"), anchored
        )
        assert [f["feature"] for f in found] == ["position", "remainder"]
        assert [f["feature_index"] for f in found] == [0, 1]
        masked = modalities.graph.Node(
            identifier=sample.identifier,
            features=(0.0, *sample.features[1:]),
            label=sample.label,
        )
        expected = anchored[1] - scorer.score(
            preparer.features((masked,)).values, anchored[0]
        )
        assert found[0]["score_delta_from_full"] == pytest.approx(expected)
        assert found[1]["score_delta_from_full"] == pytest.approx(
            anchored[1]
            - scorer.score(
                numpy.array([[sample.features[0], 0.0]]),
                anchored[0],
            )
        )
        only = preparer.knockouts(sample, scorer, ("position",), anchored)
        assert len(only) == 1

    def test_geospatial_axes_mask_x_then_y_at_the_midpoint(self):
        preparer = UnitPreparers.placemarks()
        model = self.fitted(preparer)[0]
        sample = preparer.samples[3]
        anchored = scoring.Scorer(model).anchor(
            preparer.features((sample,)).values
        )
        found = preparer.axes(sample, model, anchored)
        assert [a["axis"] for a in found] == ["x", "y"]
        assert [a["baseline_value"] for a in found] == [3.0, 0.0]

    def test_audio_mute_silences_only_the_window(self):
        sample = UnitPreparers.sounds().samples[0]
        with wave.open(io.BytesIO(sample.encoded), "rb") as reader:
            parameters = reader.getparams()
            frames = bytearray(reader.readframes(reader.getnframes()))
        probe = audio.Probe(
            preparer=UnitPreparers.sounds(), sample=sample, model=None
        )
        masked = probe.mute(parameters, frames, (2, 5))
        with wave.open(io.BytesIO(masked.encoded), "rb") as reader:
            values = numpy.frombuffer(reader.readframes(80), dtype="<i2")
        original = numpy.frombuffer(bytes(frames), dtype="<i2")
        assert values[2:5].tolist() == [0, 0, 0]
        assert values[:2].tolist() == original[:2].tolist()
        assert values[5:].tolist() == original[5:].tolist()
        assert (masked.source, masked.label, masked.group) == (
            sample.source,
            sample.label,
            sample.group,
        )
        assert frames == bytearray(original.tobytes())

    def test_audio_timeline_scores_at_most_eight_windows(self):
        preparer = UnitPreparers.sounds()
        model = self.fitted(preparer)[0]
        sample = preparer.samples[1]
        row = preparer.features((sample,)).values[0]
        probe = audio.Probe(preparer=preparer, sample=sample, model=model)
        width, full, windows = probe.timeline(row)
        assert width == 10
        assert len(windows) == 8
        assert windows[0]["start_frame"] == 0
        assert windows[1]["start_frame"] == 10
        assert windows[1]["start_seconds"] == 10 / 8000
        for window in windows:
            assert window["score_delta_from_full"] == pytest.approx(
                window["score"] - full
            )

    def test_anchor_tracks_the_predicted_class(self):
        binary = scoring.Scorer(Binary())
        three = scoring.Scorer(Three())
        assert binary.anchor(numpy.array([[1.5]])) == (0, 3.0)
        assert three.anchor(numpy.array([[0.1, 0.9, 0.2]])) == (1, 0.9)
        held = numpy.array([[7.0, 1.0, 0.0]])
        assert three.anchor(numpy.array([[0.0, 1.0, 0.0]]), held) == (
            1,
            1.0,
        )
        assert binary.anchor(numpy.array([[1.0]]), numpy.array([5.0])) == (
            0,
            5.0,
        )

    def test_score_reads_the_tracked_class(self):
        assert scoring.Scorer(Binary()).score(numpy.array([[2.0]]), 4) == 4.0
        assert (
            scoring.Scorer(Three()).score(numpy.array([[1.0, 2.0, 3.0]]), 2)
            == 3.0
        )

    def test_rank_keeps_the_ten_largest_changes_ties_by_name(self):
        terms = [(f"t{i:02d}", float(i % 7) - 3) for i in range(14)]
        ranked = scoring.Scorer.rank(terms)
        assert len(ranked) == 10
        assert ranked[:4] == [
            ("t00", -3.0),
            ("t06", 3.0),
            ("t07", -3.0),
            ("t13", 3.0),
        ]
        assert scoring.Scorer.rank([("b", 1.0), ("a", -1.0)]) == [
            ("a", -1.0),
            ("b", 1.0),
        ]
