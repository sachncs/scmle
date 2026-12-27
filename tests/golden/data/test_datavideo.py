"""Golden tests of the video modality."""

import datetime
import shutil
import subprocess

import numpy
import pytest

from scmle.data.modalities.video import dataset
from scmle.data.modalities.video import sample
from scmle.data.modalities.video import stream
from scmle.data.modalities.video import survey

FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class Clips:
    """Probe-described clips with synthetic payloads."""

    @staticmethod
    def meta(**keywords):
        """Container metadata."""
        return sample.Metadata(
            **(
                {
                    "format": "mp4",
                    "width": 4,
                    "height": 2,
                    "frames": 10,
                    "rate": 5.0,
                    "codec": "h264",
                }
                | keywords
            )
        )

    @staticmethod
    def clip(source, payload=None, metadata=None, **keywords):
        """A sample decoded from its probe output."""
        return sample.Sample.decode(
            payload or source.encode(),
            metadata or Clips.meta(),
            source=source,
            **keywords,
        )

    @staticmethod
    def decoder(raw, index):
        """A deterministic frame for every index."""
        return numpy.full(
            (2, 4, 3), float(index * 10 + len(raw) % 7), dtype="float32"
        )

    @staticmethod
    def collection():
        """Twelve labelled, grouped and timed clips."""
        return dataset.Dataset(
            samples=tuple(
                Clips.clip(
                    f"mem://v{index}",
                    f"payload-{index}".encode(),
                    Clips.meta(frames=5 + index),
                    label="ab"[index % 2],
                    group_id=f"g{index % 4}",
                    observation_time=f"2020-01-{1 + index:02d}T00:00:00Z",
                )
                for index in range(12)
            )
        )


class TestVideo:
    """`sample`, `frames`, `splits`, `survey` and `dataset`."""

    def testsample(self, golden):
        bad = [
            {"format": " "},
            {"codec": ""},
            {"width": 0},
            {"frames": 0},
            {"rate": 0.0},
            {"tracks": -1},
            {"offset": 0.0},
            {"tracks": 1, "audio_duration_seconds": 0.0},
        ]
        observed = {
            "seconds": Clips.meta().seconds,
            "synchrony": [
                Clips.meta().synchrony,
                Clips.meta(tracks=1).synchrony,
                Clips.meta(
                    tracks=1,
                    audio_duration_seconds=2.0,
                    offset=-0.1,
                    tolerance=0.1,
                ).synchrony,
                Clips.meta(
                    tracks=1,
                    audio_duration_seconds=2.0,
                    offset=0.2,
                    tolerance=0.1,
                ).synchrony,
            ],
            "badmeta": [
                golden.capture(Clips.meta, **keywords) for keywords in bad
            ],
            "identify": [
                sample.Sample.identify(value)
                for value in (" ", "mem://x", "S3://Bucket/v.mp4")
            ],
            "timestamp": [
                golden.capture(sample.Sample.timestamp, value)
                for value in (
                    "2020-01-01T05:00:00+05:00",
                    datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
                    "2020-01-01T00:00:00",
                    "bad",
                    3,
                )
            ],
            "clip": Clips.clip(
                "mem://a",
                label="x",
                group_id="g",
                observation_time="2020-01-01T00:00:00Z",
            ),
            "profile": Clips.clip("mem://a").profile(),
            "badclip": [
                golden.capture(Clips.clip, "mem://e", b""),
                golden.capture(
                    sample.Sample.decode, b"abc", Clips.meta(), max_bytes=2
                ),
            ],
            "measure": [
                golden.capture(
                    Clips.clip("mem://a").measure, Clips.decoder, 3, 100
                ),
                golden.capture(
                    Clips.clip("mem://a").measure, Clips.decoder, 3, 4
                ),
                golden.capture(
                    Clips.clip("mem://a").measure,
                    lambda raw, index: numpy.zeros((1, 1)),
                    0,
                    100,
                ),
                golden.capture(
                    Clips.clip("mem://a").measure,
                    lambda raw, index: 1 / 0,
                    0,
                    100,
                ),
            ],
            "stride": [
                Clips.clip("mem://a", metadata=Clips.meta(frames=count)).stride(
                    4
                )
                for count in (1, 3, 10)
            ],
        }
        golden.check("sample", observed)

    def testdataset(self, golden):
        data = Clips.collection()
        first, second = (
            Clips.clip("mem://a", b"same"),
            Clips.clip("mem://b", b"same", label="y"),
        )
        observed = {
            "digest": data.digest,
            "numerize": [
                data.numerize().shape,
                data.numerize().materialize()[:3],
                data.numerize(),
            ],
            "summarize": [
                data.summarize(Clips.decoder, max_frames=3).materialize()[:2]
            ],
            "badsummarize": [
                golden.capture(data.summarize, None),
                golden.capture(data.summarize, Clips.decoder, max_frames=0),
            ],
            "split": data.split(0.25, 0.25, seed=1),
            "cohorts": data.split(0.25, 0.25, seed=1).cohorts(),
            "badsplit": golden.capture(data.split, 0.9, 0.5),
            "cutover": data.cutover("2020-01-07T00:00:00Z"),
            "lookahead": data.cutover("2020-01-07T00:00:00Z").lookahead,
            "profiles": data.profiles(),
            "curate": data.curate().encode(),
            "conflict": dataset.Dataset(
                samples=(first, second, Clips.clip("mem://c"))
            )
            .curate()
            .encode(),
            "empty": golden.capture(dataset.Dataset, samples=()),
            "duplicate": golden.capture(
                dataset.Dataset, samples=(first, first)
            ),
            "synchronization": dataset.Dataset(
                samples=(
                    Clips.clip(
                        "mem://s",
                        metadata=Clips.meta(
                            tracks=1,
                            audio_duration_seconds=2.0,
                            offset=0.5,
                            tolerance=0.1,
                        ),
                    ),
                    Clips.clip("mem://t", metadata=Clips.meta(tracks=1)),
                )
            ).synchronization(),
            "drift": [
                data.drift(["mp4"], ["h264"], [(4, 2)]),
                data.drift(["mp4", "mkv"], ["h264", "vp9"], [(4, 2), (8, 8)]),
            ],
            "timeline": [
                data.timeline(),
                dataset.Dataset(samples=(first,)).timeline(),
            ],
            "risks": [
                survey.Survey.risks("h", {"unlabeled": 2}, ()),
                survey.Survey.risks("h", {"str:a": 1, "unlabeled": 1}, ()),
            ],
        }
        golden.check("dataset", observed)


class TestStream:
    """`stream`: the optional ffmpeg reader."""

    def testhelpers(self, golden):
        observed = {
            "fraction": [
                golden.capture(stream.Video.fraction, text)
                for text in ("2.5", "30000/1001", "0/0", "x", "")
            ],
            "names": stream.Video.names(),
            "tool": golden.capture(
                stream.Program(name="scmle-no-such-program").locate
            ),
            "execute": golden.capture(
                stream.Program(name="python3").run,
                ["-c", "print('ok')"],
                30.0,
                "mem://x",
            ),
            "executefail": golden.capture(
                stream.Program(name="python3").run,
                ["-c", "import sys; sys.exit(3)"],
                30.0,
                "mem://x",
            ),
        }
        golden.check("helpers", observed)

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg and ffprobe are optional")
    def testprobe(self, golden, tmp_path):
        path = tmp_path / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=32x24:rate=5:duration=2",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "mpeg4",
                str(path),
            ],
            check=True,
        )
        metadata = stream.Video(path=path).probe()
        observed = {
            "probe": [
                metadata.width,
                metadata.height,
                metadata.frames,
                metadata.rate,
                metadata.codec,
                metadata.tracks,
            ],
            "frames": list(stream.Video(path=path).frames(metadata).shape),
            "describe": list(stream.Video(path=path).describe().shape),
            "missing": golden.capture(
                stream.Video(path=tmp_path / "none.mp4").probe
            ),
        }
        golden.check("probe", observed)
