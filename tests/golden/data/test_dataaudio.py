"""Golden tests of the audio modality, `cohorts` and `curation`."""

import io
import random
import wave

import numpy

from scmle.contracts import data
from scmle.data.modalities import cohorts
from scmle.data.modalities import curation
from scmle.data.modalities.audio import dataset
from scmle.data.modalities.audio import evidence
from scmle.data.modalities.audio import sample
from scmle.data.modalities.audio import spectrum
from scmle.data.modalities.audio import survey
from scmle.data.modalities.audio import wav
from scmle.data.modalities.audio.metadata import Segment
from scmle.data.modalities.audio.metadata import Transcript


class Clips:
    """Synthetic WAV clips."""

    @staticmethod
    def encode(frames, width=2, channels=1, rate=8):
        """A WAV payload holding raw frames."""
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setnchannels(channels)
            writer.setsampwidth(width)
            writer.setframerate(rate)
            writer.writeframes(frames)
        return payload.getvalue()

    @staticmethod
    def tone(values, rate=8):
        """A 16-bit mono clip."""
        return Clips.encode(
            numpy.asarray(values, dtype="<i2").tobytes(), rate=rate
        )

    @staticmethod
    def sample(values, source, label=None, group=None, transcript=None):
        """A decoded sample."""
        return sample.Sample.decode(
            Clips.tone(values),
            source=source,
            label=label,
            group_id=group,
            transcript=transcript,
        )

    @staticmethod
    def transcript(confidence=None, segments=()):
        """A transcript."""
        return Transcript(
            text="hi there",
            source="s",
            provider="p",
            version="1",
            language="en",
            segments=segments,
            confidence=confidence,
        )

    @staticmethod
    def wave(rate=8000, seconds=1.0, frequency=440.0):
        """A sine clip of a whole second."""
        times = numpy.arange(int(rate * seconds)) / rate
        values = (numpy.sin(2 * numpy.pi * frequency * times) * 12000).astype(
            "<i2"
        )
        return Clips.encode(values.tobytes(), rate=rate)


class TestWav:
    """`wav`: parsing, scaling, statistics, PCM and encoding."""

    def testwav(self, golden):
        clip = Clips.tone([0, 16384, -16384, 8000, -8000, 0, 100, -100])
        stereo = Clips.encode(
            numpy.array([1, 2, 3, 4], dtype="<i2").tobytes(), channels=2
        )
        parameters, values = wav.Wav(payload=clip).pcm()
        samples, scale = wav.Width.of(2).decode(
            numpy.array([16384, -32768], "<i2").tobytes()
        )
        observed = {
            "parse": [
                golden.capture(wav.Wav(payload=payload).parse)
                for payload in (clip, stereo, b"nonsense")
            ],
            "scaled": [
                wav.Width.of(1).decode(bytes([0, 128, 255])),
                (samples, scale),
                wav.Width.of(4).decode(numpy.array([2**30], "<i4").tobytes()),
                golden.capture(lambda: wav.Width.of(3).decode(b"\x00\x00\x00")),
                golden.capture(lambda: wav.Width.of(5).decode(b"\x00")),
            ],
            "statistics": wav.Wav.statistics(samples, 1, 8, 2, scale),
            "extract": [
                wav.Wav(payload=clip).extract(4),
                wav.Wav(payload=clip).extract(100),
                wav.Wav(payload=clip).extract(3, 2),
                wav.Wav(payload=stereo).extract(10),
                golden.capture(wav.Wav(payload=clip).extract, 0),
            ],
            "pcm": [parameters, values, wav.Wav(payload=clip).pcm(3)],
            "encode": wav.Wav.encode(parameters, values).payload,
            "roundtrip": wav.Wav.encode(parameters, values).pcm()[1],
        }
        golden.check("wav", observed)


class TestAudio:
    """`sample`, `metadata`, `dataset`, `survey` and `spectrum`."""

    def testdataset(self, golden):
        clips = tuple(
            Clips.sample(
                [index, 2000 * index, -1000, 0],
                f"mem://clip{index}",
                label="ab"[index % 2],
                group=f"g{index % 4}",
            )
            for index in range(12)
        )
        copy = Clips.sample([1, 2000, -1000, 0], "mem://copy", label="b")
        conflict = Clips.sample(
            [1, 2000, -1000, 0], "mem://conflict", label="a"
        )
        collection = dataset.Dataset(samples=clips)
        features = collection.prepare(max_frames=2)
        split = collection.split(0.25, 0.25, seed=3)
        observed = {
            "identify": [
                sample.Sample.identify(value)
                for value in ("mem://x", "S3://Bucket/a.wav")
            ],
            "sample": clips[0],
            "profile": clips[0].profile(),
            "transcribed": Clips.sample(
                [0, 1],
                "mem://t",
                transcript=Clips.transcript(
                    0.9,
                    (
                        Segment(
                            start_seconds=0.0,
                            end_seconds=0.1,
                            text="hi",
                            confidence=0.8,
                        ),
                    ),
                ),
            ),
            "segment": [
                golden.capture(
                    Segment, start_seconds=1.0, end_seconds=0.5, text="x"
                ),
                golden.capture(
                    Segment, start_seconds=0.0, end_seconds=1.0, text=" "
                ),
            ],
            "transcript": Clips.transcript(0.5).encode(),
            "badtranscript": golden.capture(
                Transcript,
                text="",
                source="s",
                provider="p",
                version="1",
                language="en",
            ),
            "seconds": clips[0].metadata.seconds,
            "digest": collection.digest,
            "features": [features.shape, features.materialize(), features],
            "full": collection.prepare().materialize(),
            "badprepare": [
                golden.capture(collection.prepare, max_frames=0),
                golden.capture(collection.prepare, start_frame=-1),
            ],
            "split": [split, split.cohorts()],
            "badsplit": golden.capture(collection.split, 1.0, 0.0),
            "empty": golden.capture(dataset.Dataset, samples=()),
            "duplicate": golden.capture(
                dataset.Dataset, samples=(clips[0], clips[0])
            ),
            "profiles": collection.profiles(),
            "curate": collection.curate().encode(),
            "conflict": dataset.Dataset(samples=(copy, conflict, clips[2]))
            .curate()
            .encode(),
            "decodebad": golden.capture(
                sample.Sample.decode, b"nonsense", "mem://bad"
            ),
            "evidence": evidence.Split(
                train=clips[:2], validation=(), test=()
            ).cohorts(),
        }
        golden.check("dataset", observed)

    def testsurvey(self, golden):
        first = Clips.sample([0, 1, 2, 3], "mem://a")
        second = Clips.sample([0, 1, 2, 3], "mem://b", label="x")
        single = dataset.Dataset(samples=(first,))
        pair = dataset.Dataset(samples=(first, second))
        observed = {
            "confidence": [
                single.confidence([Clips.transcript(confidence=0.5)]),
                single.confidence([Clips.transcript(), Clips.transcript()]),
                pair.confidence(
                    [
                        Clips.transcript(
                            0.2,
                            (
                                Segment(
                                    start_seconds=0.0,
                                    end_seconds=0.1,
                                    text="x",
                                    confidence=0.1,
                                ),
                            ),
                        )
                    ]
                ),
            ],
            "drift": [
                pair.drift(["wav"], [8], [1]),
                pair.drift(["a", "b"], [8], [1, 2]),
                pair.drift(["wav"], [8, 16], [1]),
            ],
            "risks": [
                survey.Survey.risks("h", {"unlabeled": 2}, ()),
                survey.Survey.risks("h", {"str:a": 1, "unlabeled": 1}, ()),
                survey.Survey.risks(
                    "h",
                    {"str:a": 1},
                    ({"identity": "x", "labels": ["a", "b"]},),
                ),
            ],
            "transcription": [
                survey.Survey.transcription(
                    [Clips.transcript(0.4), Clips.transcript()], 4
                ),
                survey.Survey.transcription([], 2),
            ],
        }
        golden.check("survey", observed)

    def testspectrum(self, golden, tmp_path):
        path = tmp_path / "tone.wav"
        path.write_bytes(Clips.wave())
        quiet = tmp_path / "quiet.wav"
        quiet.write_bytes(Clips.encode(b"", rate=8000))
        (tmp_path / "clip.mp3").write_bytes(b"ID3")
        reader = spectrum.Container.open(path)
        observed = {
            "reader": type(reader).__name__,
            "header": reader.header(),
            "masks": spectrum.Tally.masks(8000, (0.0, 500.0, 2000.0, 4000.0)),
            "describe": spectrum.Trace.describe(path),
            "empty": golden.capture(spectrum.Trace.describe, quiet),
            "codec": golden.capture(
                lambda: (
                    type(
                        spectrum.Container.open(tmp_path / "clip.mp3")
                    ).__name__
                )
            ),
            "codecdescribe": golden.capture(
                spectrum.Trace.describe, tmp_path / "clip.mp3"
            ),
        }
        tally = spectrum.Tally(reader.header())
        for raw, values in reader.blocks():
            tally.add(raw, values)
        observed["envelope"] = tally.envelope()
        observed["finish"] = tally.finish()
        golden.check("spectrum", observed)


class TestCuration:
    """`cohorts` and `curation`: group splits, cards and findings."""

    def testcohorts(self, golden):
        items = [f"s{index}" for index in range(20)]
        keys = [f"g{index % 7}" for index in range(20)]
        labels = ["a" if index % 3 else "b" for index in range(20)]
        observed = {
            "bucket": [
                curation.Curation.bucket(value)
                for value in ("a", 1, 1.5, True, None, float("nan"))
            ],
            "consensus": cohorts.Cohorts(keys=keys, labels=labels).consensus(),
            "divide": cohorts.Cohorts(keys=keys, labels=labels).divide(
                items, curation.Holdout(validation=0.2, test=0.2, seed=1)
            ),
            "divideplain": cohorts.Cohorts(keys=keys).divide(
                items, curation.Holdout(validation=0.3, test=0.3, seed=2)
            ),
            "baddivide": golden.capture(
                lambda: cohorts.Cohorts(keys=keys).divide(
                    items, curation.Holdout(validation=0.6, test=0.6, seed=0)
                )
            ),
        }
        golden.check("cohorts", observed)

    def testcuration(self, golden):
        clips = tuple(
            Clips.sample(
                [index, 1, 2], f"mem://c{index}", label="ab"[index % 2]
            )
            for index in range(6)
        )
        report = dataset.Dataset(samples=clips).curate()
        record = report.encode()
        sheet = curation.Datasheet.draft(
            "audio", record, ["small synthetic set"]
        )
        finding = curation.Curation.flaw(
            "f1",
            data.Severity.WARNING
            if hasattr(data.Severity, "WARNING")
            else next(iter(data.Severity)),
            {"column": "x"},
            {"count": 1},
            "fix it",
            False,
        )
        passport = sheet.manifest
        observed = {
            "identify": curation.Datasheet.identify(record),
            "findings": curation.Datasheet.findings(record),
            "release": report.release,
            "blockers": report.blockers,
            "roundtrip": curation.Datasheet.roundtrip(record),
            "sheet": sheet.encode(),
            "disclose": curation.Datasheet.disclose(passport),
            "audit": [
                golden.capture(
                    curation.Datasheet.audit,
                    passport,
                    report.dataset_hash,
                    6,
                    "audio",
                ),
                golden.capture(
                    curation.Datasheet.audit, passport, "0" * 64, 6, "audio"
                ),
                golden.capture(
                    curation.Datasheet.audit,
                    passport,
                    report.dataset_hash,
                    5,
                    "image",
                ),
            ],
            "proofread": [
                golden.capture(
                    curation.Datasheet.proofread, "audio", "h", 1, "use", ("x",)
                ),
                golden.capture(
                    curation.Datasheet.proofread, " ", "h", 1, "use", ("x",)
                ),
                golden.capture(
                    curation.Datasheet.proofread,
                    "audio",
                    "h",
                    -1,
                    "use",
                    ("x",),
                ),
                golden.capture(
                    curation.Datasheet.proofread, "audio", "h", 1, "use", ()
                ),
            ],
            "govern": [
                golden.capture(
                    curation.Datasheet.govern, "privacy", {"a": "b"}
                ),
                golden.capture(
                    curation.Datasheet.govern, "privacy", {"a": " "}
                ),
            ],
            "proportions": [
                golden.capture(
                    lambda: curation.Holdout(validation=0.2, test=0.2) and None
                ),
                golden.capture(
                    lambda: curation.Holdout(validation=0.6, test=0.5) and None
                ),
                golden.capture(
                    lambda: curation.Holdout(validation=-0.1, test=0.2) and None
                ),
            ],
            "allocate": [
                curation.Holdout(validation=0.2, test=0.2, seed=3).allocate(
                    [f"g{i}" for i in range(10)]
                ),
                curation.Holdout(validation=0.2, test=0.2, seed=3).allocate(
                    [f"g{i}" for i in range(10)],
                    {f"g{i}": "ab"[i % 2] for i in range(10)},
                ),
            ],
            "stratify": curation.Holdout.stratify(
                [f"g{i}" for i in range(8)],
                {f"g{i}": "ab"[i % 2] for i in range(8)},
                (2, 2),
                random.Random(0),
            ),
            "digest": [
                curation.Curation.digest(["b", "a"]),
                curation.Curation.digest(["a", "b"]),
            ],
            "tally": curation.Curation.tally(["a", "a", 1, None, True, 2.5]),
            "conflict": curation.Curation.conflict(
                [
                    ("s1", "h", "a"),
                    ("s2", "h", "b"),
                    ("s3", "k", "a"),
                    ("s4", "k", None),
                ]
            ),
            "flaw": finding,
            "severity": [item.value for item in data.Severity],
        }
        golden.check("curation", observed)
