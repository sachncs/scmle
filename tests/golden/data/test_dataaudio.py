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
        return Clips.encode(numpy.asarray(values, dtype="<i2").tobytes(), rate=rate)

    @staticmethod
    def sample(values, source, label=None, group=None, transcript=None):
        """A decoded sample."""
        return sample.Sample.decode(Clips.tone(values), source=source, label=label, group_id=group, transcript=transcript)

    @staticmethod
    def transcript(confidence=None, segments=()):
        """A transcript."""
        return Transcript("hi there", "s", "p", "1", "en", segments, confidence)

    @staticmethod
    def wave(rate=8000, seconds=1.0, frequency=440.0):
        """A sine clip of a whole second."""
        times = numpy.arange(int(rate * seconds)) / rate
        values = (numpy.sin(2 * numpy.pi * frequency * times) * 12000).astype("<i2")
        return Clips.encode(values.tobytes(), rate=rate)


class TestWav:
    """`wav`: parsing, scaling, statistics, PCM and encoding."""

    def testwav(self, golden):
        clip = Clips.tone([0, 16384, -16384, 8000, -8000, 0, 100, -100])
        stereo = Clips.encode(numpy.array([1, 2, 3, 4], dtype="<i2").tobytes(), channels=2)
        parameters, values = wav.pcm(clip)
        samples, scale = wav.scaled(numpy.array([16384, -32768], "<i2").tobytes(), 2)
        observed = {
            "parse": [golden.capture(wav.parse, payload) for payload in (clip, stereo, b"nonsense")],
            "scaled": [wav.scaled(bytes([0, 128, 255]), 1), (samples, scale),
                       wav.scaled(numpy.array([2**30], "<i4").tobytes(), 4),
                       golden.capture(wav.scaled, b"\x00\x00\x00", 3), golden.capture(wav.scaled, b"\x00", 5)],
            "statistics": wav.statistics(samples, 1, 8, 2, scale),
            "extract": [wav.extract(clip, 4), wav.extract(clip, 100), wav.extract(clip, 3, 2), wav.extract(stereo, 10),
                        golden.capture(wav.extract, clip, 0)],
            "pcm": [parameters, values, wav.pcm(clip, 3)],
            "encode": wav.encode(parameters, values),
            "roundtrip": wav.pcm(wav.encode(parameters, values))[1],
        }
        golden.check("wav", observed)


class TestAudio:
    """`sample`, `metadata`, `dataset`, `survey` and `spectrum`."""

    def testdataset(self, golden):
        clips = tuple(
            Clips.sample([index, 2000 * index, -1000, 0], f"mem://clip{index}", label="ab"[index % 2], group=f"g{index % 4}")
            for index in range(12)
        )
        copy = Clips.sample([1, 2000, -1000, 0], "mem://copy", label="b")
        conflict = Clips.sample([1, 2000, -1000, 0], "mem://conflict", label="a")
        collection = dataset.Dataset(clips)
        features = collection.prepare(max_frames=2)
        split = collection.split(0.25, 0.25, seed=3)
        observed = {
            "identify": [sample.identify(value) for value in ("mem://x", "S3://Bucket/a.wav")],
            "sample": clips[0],
            "profile": clips[0].profile(),
            "transcribed": Clips.sample([0, 1], "mem://t", transcript=Clips.transcript(0.9, (Segment(0.0, 0.1, "hi", 0.8),))),
            "segment": [golden.capture(Segment, 1.0, 0.5, "x"), golden.capture(Segment, 0.0, 1.0, " ")],
            "transcript": Clips.transcript(0.5).to_dict(),
            "badtranscript": golden.capture(Transcript, "", "s", "p", "1", "en"),
            "seconds": clips[0].metadata.seconds,
            "digest": collection.digest,
            "features": [features.shape, features.materialize(), features],
            "full": collection.prepare().materialize(),
            "badprepare": [golden.capture(collection.prepare, max_frames=0), golden.capture(collection.prepare, start_frame=-1)],
            "split": [split, split.cohorts()],
            "badsplit": golden.capture(collection.split, 1.0, 0.0),
            "empty": golden.capture(dataset.Dataset, ()),
            "duplicate": golden.capture(dataset.Dataset, (clips[0], clips[0])),
            "profiles": collection.profiles(),
            "curate": collection.curate().to_dict(),
            "conflict": dataset.Dataset((copy, conflict, clips[2])).curate().to_dict(),
            "decodebad": golden.capture(sample.Sample.decode, b"nonsense", "mem://bad"),
            "evidence": evidence.Split(train=clips[:2], validation=(), test=()).cohorts(),
        }
        golden.check("dataset", observed)

    def testsurvey(self, golden):
        first = Clips.sample([0, 1, 2, 3], "mem://a")
        second = Clips.sample([0, 1, 2, 3], "mem://b", label="x")
        profiles = [first.profile(), second.profile()]
        observed = {
            "confidence": [survey.confidence([first], [Clips.transcript(confidence=0.5)]),
                           survey.confidence([first], [Clips.transcript(), Clips.transcript()]),
                           survey.confidence([first, second], [Clips.transcript(0.2, (Segment(0.0, 0.1, "x", 0.1),))])],
            "drift": [survey.drift(profiles, ["wav"], [8], [1]), survey.drift(profiles, ["a", "b"], [8], [1, 2]),
                      survey.drift(profiles, ["wav"], [8, 16], [1])],
            "risks": [survey.risks("h", {"unlabeled": 2}, ()), survey.risks("h", {"str:a": 1, "unlabeled": 1}, ()),
                      survey.risks("h", {"str:a": 1}, ({"identity": "x", "labels": ["a", "b"]},))],
            "transcription": [survey.transcription([Clips.transcript(0.4), Clips.transcript()], 4), survey.transcription([], 2)],
        }
        golden.check("survey", observed)

    def testspectrum(self, golden, tmp_path):
        path = tmp_path / "tone.wav"
        path.write_bytes(Clips.wave())
        quiet = tmp_path / "quiet.wav"
        quiet.write_bytes(Clips.encode(b"", rate=8000))
        (tmp_path / "clip.mp3").write_bytes(b"ID3")
        reader = spectrum.reader(path)
        observed = {
            "reader": type(reader).__name__,
            "header": reader.header(),
            "masks": spectrum.masks(8000, (0.0, 500.0, 2000.0, 4000.0)),
            "describe": spectrum.describe(path),
            "empty": golden.capture(spectrum.describe, quiet),
            "codec": golden.capture(lambda: type(spectrum.reader(tmp_path / "clip.mp3")).__name__),
            "codecdescribe": golden.capture(spectrum.describe, tmp_path / "clip.mp3"),
        }
        tally = spectrum.Tally(reader.header())
        for raw, values in reader.blocks():
            tally.add(raw, values)
        observed["envelope"] = spectrum.envelope(tally)
        observed["finish"] = tally.finish()
        golden.check("spectrum", observed)


class TestCuration:
    """`cohorts` and `curation`: group splits, cards and findings."""

    def testcohorts(self, golden):
        items = [f"s{index}" for index in range(20)]
        keys = [f"g{index % 7}" for index in range(20)]
        labels = ["a" if index % 3 else "b" for index in range(20)]
        observed = {
            "bucket": [cohorts.bucket(value) for value in ("a", 1, 1.5, True, None, float("nan"))],
            "consensus": cohorts.consensus(keys, labels),
            "divide": cohorts.divide(items, keys, labels, 0.2, 0.2, 1),
            "divideplain": cohorts.divide(items, keys, None, 0.3, 0.3, 2),
            "baddivide": golden.capture(cohorts.divide, items, keys, None, 0.6, 0.6, 0),
        }
        golden.check("cohorts", observed)

    def testcuration(self, golden):
        clips = tuple(Clips.sample([index, 1, 2], f"mem://c{index}", label="ab"[index % 2]) for index in range(6))
        report = dataset.Dataset(clips).curate()
        record = report.to_dict()
        sheet = curation.Datasheet.draft("audio", record, ["small synthetic set"])
        finding = curation.flaw("f1", data.Severity.WARNING if hasattr(data.Severity, "WARNING") else list(data.Severity)[0],
                                {"column": "x"}, {"count": 1}, "fix it", False)
        passport = sheet.manifest
        observed = {
            "identify": curation.identify(record),
            "findings": curation.findings(record),
            "release": report.release,
            "blockers": report.blockers,
            "roundtrip": curation.roundtrip(record),
            "sheet": sheet.to_dict(),
            "disclose": curation.disclose(passport),
            "audit": [golden.capture(curation.audit, passport, report.dataset_hash, 6, "audio"),
                      golden.capture(curation.audit, passport, "0" * 64, 6, "audio"),
                      golden.capture(curation.audit, passport, report.dataset_hash, 5, "image")],
            "proofread": [golden.capture(curation.proofread, "audio", "h", 1, "use", ("x",)),
                          golden.capture(curation.proofread, " ", "h", 1, "use", ("x",)),
                          golden.capture(curation.proofread, "audio", "h", -1, "use", ("x",)),
                          golden.capture(curation.proofread, "audio", "h", 1, "use", ())],
            "govern": [golden.capture(curation.govern, "privacy", {"a": "b"}), golden.capture(curation.govern, "privacy", {"a": " "})],
            "proportions": [golden.capture(curation.proportions, 0.2, 0.2), golden.capture(curation.proportions, 0.6, 0.5),
                            golden.capture(curation.proportions, -0.1, 0.2)],
            "allocate": [curation.allocate([f"g{i}" for i in range(10)], 0.2, 0.2, 3),
                         curation.allocate([f"g{i}" for i in range(10)], 0.2, 0.2, 3, {f"g{i}": "ab"[i % 2] for i in range(10)})],
            "stratify": curation.stratify([f"g{i}" for i in range(8)], {f"g{i}": "ab"[i % 2] for i in range(8)}, (2, 2), random.Random(0)),
            "digest": [curation.digest(["b", "a"]), curation.digest(["a", "b"])],
            "tally": curation.tally(["a", "a", 1, None, True, 2.5]),
            "conflict": curation.conflict([("s1", "h", "a"), ("s2", "h", "b"), ("s3", "k", "a"), ("s4", "k", None)]),
            "flaw": finding,
            "severity": [item.value for item in data.Severity],
        }
        golden.check("curation", observed)
