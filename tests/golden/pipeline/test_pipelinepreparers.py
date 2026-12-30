"""Golden tests: the in-memory modality preparers and their scoring."""

import hashlib
import io
import wave

import numpy
import pytest
from sklearn.linear_model import LogisticRegression

from scmle.data import modalities
from scmle.pipeline.kinds.preparers import audio
from scmle.pipeline.kinds.preparers import document
from scmle.pipeline.kinds.preparers import geospatial
from scmle.pipeline.kinds.preparers import graph
from scmle.pipeline.kinds.preparers import image
from scmle.pipeline.kinds.preparers import raster
from scmle.pipeline.kinds.preparers import scoring
from scmle.pipeline.kinds.preparers import tiles
from scmle.pipeline.kinds.preparers import video

COUNT = 12
# Modalities whose identity digests the resolved sample paths.
LOCATED = ("audio", "video")
# The keys holding those digests.
DIGESTS = ("digest", "observed_hash", "reference_hash")


class Fixtures:
    """Twelve labelled samples of each modality, as preparers."""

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
                label=Fixtures.label(index),
            )
            for index in range(COUNT)
        )
        return kind(modalities.document.Dataset(samples=samples))

    @staticmethod
    def plaintext():
        return Fixtures.documents(document.Plaintext)

    @staticmethod
    def images():
        pillow = pytest.importorskip("PIL.Image")
        samples = []
        for index in range(COUNT):
            value = 20 + index * 15
            canvas = pillow.new("RGB", (4, 4), (value, 255 - value, value // 2))
            output = io.BytesIO()
            canvas.save(output, format="PNG")
            samples.append(
                modalities.image.Sample.parse(
                    output.getvalue(),
                    source=f"image-{index}.png",
                    label=Fixtures.label(index),
                    group_id=f"group-{index}",
                )
            )
        return image.Image(modalities.image.Dataset(samples=tuple(samples)))

    @staticmethod
    def sounds():
        samples = []
        for index in range(COUNT):
            amplitude = 500 + index * 300
            values = numpy.asarray([amplitude, -amplitude] * 40, dtype="<i2")
            output = io.BytesIO()
            with wave.open(output, "wb") as opened:
                opened.setnchannels(1)
                opened.setsampwidth(2)
                opened.setframerate(8_000)
                opened.writeframes(values.tobytes())
            samples.append(
                modalities.audio.Sample.decode(
                    output.getvalue(),
                    source=f"audio-{index}.wav",
                    label=Fixtures.label(index),
                    group_id=f"speaker-{index}",
                )
            )
        return audio.Audio(modalities.audio.Dataset(samples=tuple(samples)))

    @staticmethod
    def samples():
        return tuple(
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
                label=Fixtures.label(index),
                group_id=f"camera-{index}",
            )
            for index in range(COUNT)
        )

    @staticmethod
    def clips():
        def decoder(payload, position):
            return numpy.full(
                (2, 2, 3), payload[0] + position, dtype=numpy.uint8
            )

        return video.Footage(
            modalities.video.Dataset(samples=Fixtures.samples()),
            decoder=decoder,
            frames=4,
        )

    @staticmethod
    def nodes():
        made = tuple(
            modalities.graph.Node(
                identifier=f"node-{index}",
                features=(float(index), float(index % 3)),
                label=Fixtures.label(index),
            )
            for index in range(COUNT)
        )
        edges = tuple(
            modalities.graph.Edge(
                source=f"node-{index}", target=f"node-{index + 1}"
            )
            for index in range(COUNT - 1)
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
                label=Fixtures.label(index),
            )
            for index in range(COUNT)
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
        for index in range(COUNT):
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
            labels[source] = Fixtures.label(index)
        return raster.Imagery(samples, labels)


BUILDERS = {
    "audio": Fixtures.sounds,
    "document": Fixtures.documents,
    "geospatial": Fixtures.placemarks,
    "graph": Fixtures.nodes,
    "image": Fixtures.images,
    "raster": Fixtures.tiles,
    "text": Fixtures.plaintext,
    "video": Fixtures.clips,
}


class Views:
    """What preparers compute."""

    @staticmethod
    def describe(preparer):
        """What a preparer computes from its own samples."""
        batch = preparer.features(preparer.samples)
        labels = [preparer.label(sample) for sample in preparer.samples]
        model = LogisticRegression(max_iter=500).fit(batch.values, labels)
        parts = preparer.split(7)
        return {
            "features": {
                "names": batch.feature_names,
                "ids": batch.sample_ids,
                "values": batch.values,
            },
            "labels": labels,
            "split": {
                part: [preparer.sample(s) for s in getattr(parts, part)]
                for part in ("train", "validation", "test")
            },
            "digest": preparer.digest,
            "remarks": preparer.remarks(),
            "elucidate": preparer.elucidate(
                preparer.samples[1],
                model,
                batch.feature_names,
                numpy.asarray(model.coef_[0]),
            ),
        }


class TestPreparers:
    """Each preparer's features, split, identity and explanation."""

    @pytest.mark.parametrize("name", sorted(BUILDERS))
    def test_preparer(self, golden, name):
        preparer = BUILDERS[name]()
        out = Views.describe(preparer)
        out["monitor"] = golden.attempt(preparer.monitor, BUILDERS[name]())
        # An audio or video sample's source is a path read against the
        # working directory, so the preparer digest changes with it.
        located = name in LOCATED
        golden.check(out, name, masked=DIGESTS if located else ())


class TestScoring:
    """The decision scores shared by the preparers' explanations."""

    def test_scores(self, golden):
        rng = numpy.random.default_rng(5)
        features = rng.normal(size=(30, 3))
        labels = (features[:, 0] + features[:, 1] > 0).astype(int)
        model = LogisticRegression().fit(features, labels)
        scorer = scoring.Scorer(model)
        golden.check(
            {
                "anchor": [
                    golden.attempt(scorer.anchor, features[0:1]),
                    golden.attempt(
                        scorer.anchor,
                        features[1:2],
                        model.decision_function(features[1:2]),
                    ),
                ],
                "score": [
                    golden.attempt(scorer.score, features[0:1], 0),
                    golden.attempt(scorer.score, features[3:4], 1),
                ],
                "rank": scoring.Scorer.rank(
                    [(f"t{i}", (-1) ** i * i / 3) for i in range(14)]
                ),
            }
        )

    def test_raster(self, golden):
        rng = numpy.random.default_rng(1)
        imagery = Fixtures.tiles()
        golden.check(
            {
                "summary": [
                    golden.attempt(
                        tiles.Bands(count=1).summarise, rng.normal(size=(4, 4))
                    ),
                    golden.attempt(
                        tiles.Bands(count=2).summarise,
                        rng.normal(size=(4, 4, 2)),
                    ),
                    golden.attempt(
                        tiles.Bands(count=3).summarise, rng.normal(size=(4, 4))
                    ),
                ],
                "partition": imagery.split(3),
                "metadata": tiles.Tiles.metadata(imagery.samples),
                "admit": [
                    golden.attempt(
                        tiles.Tiles.admit, imagery.samples, {}, None, None, 10
                    ),
                    golden.attempt(tiles.Tiles.admit, (), {}, None, None, 10),
                    len(
                        tiles.Tiles.admit(
                            imagery.samples,
                            {s.source: "a" for s in imagery.samples},
                            None,
                            None,
                            10,
                        )
                    ),
                ],
                "survey": imagery.survey(),
                "flaws": imagery.flaws(imagery.survey()),
                "decoding": imagery.decoding(),
            }
        )

    def test_video(self, golden):
        golden.check({"groups": video.Footage.groups(Fixtures.samples())})
