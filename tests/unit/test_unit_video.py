"""Behavioural tests for the video modality."""

from datetime import datetime
from datetime import UTC
import hashlib
import pathlib

import numpy
import pytest

from scmle.contracts import errors
from scmle.data.modalities.video import dataset
from scmle.data.modalities.video import evidence
from scmle.data.modalities.video import sample
from scmle.data.modalities.video import splits
from scmle.data.modalities.video import survey


class TestUnitVideo:
    """The unit video tests."""

    @staticmethod
    def meta(**kwargs):
        arguments = {
            "format": "mp4",
            "width": 4,
            "height": 2,
            "frames": 10,
            "rate": 5.0,
            "codec": "h264",
        } | kwargs
        return sample.Metadata(**arguments)

    @staticmethod
    def clip(source, payload=None, metadata=None, **kwargs):
        return sample.Sample.decode(
            payload or source.encode(),
            metadata or TestUnitVideo.meta(),
            source=source,
            **kwargs,
        )

    @staticmethod
    def at(day):
        return datetime(2020, 1, day, tzinfo=UTC)

    def test_metadata_reports_duration_and_synchrony(self):
        assert self.meta().seconds == 2.0
        assert self.meta().synchrony == "not_applicable"
        assert self.meta(tracks=1).synchrony == "unknown"
        synced = self.meta(
            tracks=1,
            audio_duration_seconds=2.0,
            offset=-0.1,
            tolerance=0.1,
        )
        assert synced.synchrony == "within_tolerance"
        drifted = self.meta(
            tracks=1,
            audio_duration_seconds=2.0,
            offset=0.2,
            tolerance=0.1,
        )
        assert drifted.synchrony == "out_of_tolerance"
        partial = self.meta(tracks=1, audio_duration_seconds=2.0, offset=0.0)
        assert partial.synchrony == "unknown"

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"format": " "}, "format and codec"),
            ({"codec": ""}, "format and codec"),
            ({"width": 0}, "dimensions"),
            ({"height": 0}, "dimensions"),
            ({"frames": 0}, "frame timing"),
            ({"rate": 0.0}, "frame timing"),
            ({"tracks": -1}, "audio_tracks"),
            ({"offset": 0.0}, "requires at least one audio track"),
            (
                {"tracks": 1, "audio_duration_seconds": 0.0},
                "audio_duration_seconds",
            ),
            (
                {"tracks": 1, "audio_duration_seconds": float("inf")},
                "audio_duration_seconds",
            ),
            (
                {"tracks": 1, "offset": float("nan")},
                "sync_offset_seconds",
            ),
            (
                {"tracks": 1, "tolerance": -0.1},
                "sync_tolerance_seconds",
            ),
        ],
    )
    def test_metadata_rejects_invalid_values(self, kwargs, message):
        with pytest.raises(errors.InputError, match=message):
            self.meta(**kwargs)

    def test_a_zero_tolerance_is_allowed(self):
        exact = self.meta(
            tracks=1,
            audio_duration_seconds=1.0,
            offset=0.0,
            tolerance=0.0,
        )
        assert exact.synchrony == "within_tolerance"

    def test_canonical_source_and_time(self):
        assert sample.Sample.identify(" ") == "memory://"
        assert sample.Sample.identify("s3://v") == "s3://v"
        assert sample.Sample.identify("v.mp4") == (
            pathlib.Path("v.mp4").resolve().as_uri()
        )
        assert sample.Sample.timestamp("2020-01-01T00:00:00Z") == self.at(1)
        with pytest.raises(sample.TemporalError) as raised:
            sample.Sample.timestamp("2020-01-01T00:00:00")
        assert raised.value.details["code"] == "timezone_required"
        with pytest.raises(sample.TemporalError) as raised:
            sample.Sample.timestamp("x")
        assert raised.value.details["code"] == "invalid_observation_time"
        with pytest.raises(sample.TemporalError, match="datetime or text"):
            sample.Sample.timestamp(1)

    def test_from_bytes_builds_a_sample_and_enforces_limits(self):
        built = self.clip(
            "mem://a", b"abc", observation_time="2020-01-01T00:00:00Z"
        )
        assert built.size == 3
        assert built.file_hash == hashlib.sha256(b"abc").hexdigest()
        assert built.time == self.at(1)
        assert self.clip("mem://a", b"abc", max_bytes=3).size == 3
        with pytest.raises(sample.VideoError, match="byte limit"):
            self.clip("mem://a", b"abc", max_bytes=2)
        with pytest.raises(sample.VideoError, match="byte limit"):
            self.clip("mem://a", b"abc", max_bytes=0)
        with pytest.raises(sample.VideoError, match="empty"):
            sample.Sample.decode(b"", self.meta())

    def test_a_sample_validates_identity(self):
        digest = hashlib.sha256(b"x").hexdigest()
        with pytest.raises(errors.InputError, match="source"):
            sample.Sample(
                source=" ", encoded=b"x", file_hash=digest, metadata=self.meta()
            )
        with pytest.raises(errors.InputError, match="group_id"):
            sample.Sample(
                source="s",
                encoded=b"x",
                file_hash=digest,
                metadata=self.meta(),
                group=" ",
            )
        with pytest.raises(errors.InputError, match="SHA-256 hex"):
            sample.Sample(
                source="s",
                encoded=b"x",
                file_hash=digest.upper(),
                metadata=self.meta(),
            )
        with pytest.raises(errors.InputError, match="does not match"):
            sample.Sample(
                source="s",
                encoded=b"x",
                file_hash="0" * 64,
                metadata=self.meta(),
            )
        with pytest.raises(sample.VideoError, match="empty"):
            sample.Sample(
                source="s", encoded=b"", file_hash=digest, metadata=self.meta()
            )
        timed = sample.Sample(
            source="s",
            encoded=b"x",
            file_hash=digest,
            metadata=self.meta(),
            time=self.at(1),
        )
        assert timed.time == self.at(1)

    def test_profile_copies_metadata(self):
        built = self.clip("mem://a", b"abcd", label=1)
        profile = built.profile()
        assert (profile.width, profile.height, profile.size) == (4, 2, 4)
        assert profile.duration == 2.0
        assert profile.synchrony == "not_applicable"
        assert profile.codec == "h264"

    def test_a_dataset_rejects_empty_and_duplicate_sources(self):
        with pytest.raises(sample.VideoError, match="at least one"):
            dataset.Dataset(samples=())
        one = self.clip("mem://a")
        with pytest.raises(sample.VideoError, match="duplicate"):
            dataset.Dataset(samples=(one, one))

    def test_a_dataset_hash_binds_time_and_order(self):
        first = self.clip("mem://a", observation_time=self.at(1))
        second = self.clip("mem://b")
        data = dataset.Dataset(samples=(first, second))
        expected = hashlib.sha256(
            (
                f"mem://a\0{first.file_hash}\0{self.at(1).isoformat()}\n"
                f"mem://b\0{second.file_hash}"
            ).encode()
        ).hexdigest()
        assert data.digest == expected
        assert dataset.Dataset(samples=(second, first)).digest != expected

    def test_numerize_lists_metadata_features(self):
        # Enforces website/src/pages/docs/data.astro:361.
        data = dataset.Dataset(samples=(self.clip("mem://a", b"x" * 20),))
        features = data.numerize()
        assert features.values == (
            (2.0, 4.0, 2.0, 8.0, 2.0, 10.0, 5.0, 0.0, 20.0, 2.0),
        )
        assert features.names[-1] == "bytes_per_frame"
        assert features.shape == (1, 10)
        infinite = dataset.Dataset(
            samples=(
                self.clip("mem://b", metadata=self.meta(rate=float("inf"))),
            )
        )
        with pytest.raises(sample.VideoError, match="finite"):
            infinite.numerize()

    @pytest.mark.parametrize(
        ("count", "limit", "expected"),
        [(10, 4, (0, 3, 6, 9)), (3, 8, (0, 1, 2)), (5, 1, (0,)), (1, 2, (0,))],
    )
    def test_stride_spaces_frame_indices_evenly(self, count, limit, expected):
        # Enforces website/src/pages/docs/api.astro:398.
        built = self.clip("mem://a", metadata=self.meta(frames=count))
        assert built.stride(limit) == expected

    def test_stride_needs_a_positive_limit(self):
        with pytest.raises(errors.InputError, match="max_frames"):
            self.clip("mem://a").stride(0)

    def test_summarize_records_frame_statistics_and_indices(self):
        # Enforces website/src/pages/docs/api.astro:398.
        data = dataset.Dataset(
            samples=(self.clip("mem://a", metadata=self.meta(frames=3)),)
        )
        calls = []

        def decoder(raw, index):
            calls.append(index)
            return numpy.array([[index, index + 2.0]])

        features = data.summarize(decoder, max_frames=4)
        assert calls == [0, 1, 2]
        assert features.frames == ((0, 1, 2),)
        assert features.names[:5] == (
            "frame[0].mean",
            "frame[0].std",
            "frame[0].min",
            "frame[0].max",
            "frame[0].observed",
        )
        assert len(features.names) == 20
        row = features.values[0]
        assert row[:5] == (1.0, 1.0, 0.0, 2.0, 1.0)
        assert row[5:10] == (2.0, 1.0, 1.0, 3.0, 1.0)
        assert row[15:] == (0.0, 0.0, 0.0, 0.0, 0.0)

    def test_summarize_validates_its_arguments(self):
        data = dataset.Dataset(samples=(self.clip("mem://a"),))
        with pytest.raises(errors.KindError, match="callable"):
            data.summarize(None)
        with pytest.raises(errors.InputError, match="frame bounds"):
            data.summarize(lambda raw, index: numpy.zeros((1, 1)), max_frames=0)
        with pytest.raises(errors.InputError, match="frame bounds"):
            data.summarize(
                lambda raw, index: numpy.zeros((1, 1)), max_frame_pixels=0
            )

    @pytest.mark.parametrize(
        ("frame", "code"),
        [
            (numpy.zeros(3), "invalid_frame_shape"),
            (numpy.zeros((1, 1, 1, 1)), "invalid_frame_shape"),
            (numpy.zeros((0, 2)), "frame_pixel_limit"),
            (numpy.zeros((2, 4, 2)), "frame_pixel_limit"),
            (numpy.zeros((3, 1)), "frame_dimension_mismatch"),
            (numpy.zeros((1, 5)), "frame_dimension_mismatch"),
            (numpy.full((1, 1), numpy.nan), "non_finite_frame"),
        ],
    )
    def test_measure_rejects_bad_frames(self, frame, code):
        # Enforces website/src/pages/docs/api.astro:398.
        with pytest.raises(sample.VideoError) as raised:
            self.clip("mem://a").measure(lambda raw, index: frame, 7, 8)
        assert raised.value.details["code"] == code
        assert raised.value.details["frame_index"] == 7

    def test_measure_accepts_frames_at_the_limits(self):
        full = self.clip("mem://a").measure(
            lambda raw, index: numpy.ones((2, 4)), 0, 8
        )
        assert full.dtype == numpy.float64
        assert full.shape == (2, 4)

        def failing(raw, index):
            raise RuntimeError

        with pytest.raises(sample.VideoError) as raised:
            self.clip("mem://a").measure(failing, 0, 8)
        assert raised.value.details["code"] == "frame_decode_failed"

    def test_features_validate_their_shape(self):
        with pytest.raises(errors.InputError, match="rows must match"):
            evidence.Features(sources=("a",), names=("x",), values=())
        with pytest.raises(errors.InputError, match="columns must match"):
            evidence.Features(
                sources=("a",), names=("x",), values=((1.0, 2.0),)
            )
        with pytest.raises(errors.InputError, match="finite"):
            evidence.Features(
                sources=("a",), names=("x",), values=((numpy.nan,),)
            )
        with pytest.raises(errors.InputError, match="sampled frame metadata"):
            evidence.Features(
                sources=("a",),
                names=("x",),
                values=((1.0,),),
                frames=((0,), (1,)),
            )
        with pytest.raises(errors.InputError, match="not be negative"):
            evidence.Features(
                sources=("a",), names=("x",), values=((1.0,),), frames=((-1,),)
            )
        built = evidence.Features(
            sources=["a"], names=["x"], values=[[1]], frames=[[2.0]]
        )
        assert built.values == ((1.0,),)
        assert built.frames == ((2,),)
        assert built.sources == ("a",)
        matrix = built.materialize()
        matrix[0, 0] = 5.0
        assert built.values == ((1.0,),)

    def test_a_chronology_validates_and_detects_lookahead(self):
        early = self.clip("mem://a", observation_time=self.at(1))
        late = self.clip("mem://b", observation_time=self.at(3))
        assert not evidence.Chronology(
            cutoff=self.at(2), train=(early,), future=(late,)
        ).lookahead
        assert evidence.Chronology(
            cutoff=self.at(2), train=(late,), future=()
        ).lookahead
        with pytest.raises(errors.InputError, match="cutoff"):
            evidence.Chronology(
                cutoff=datetime.fromisoformat("2020-01-01"), train=(), future=()
            )
        with pytest.raises(errors.InputError, match="train videos"):
            evidence.Chronology(
                cutoff=self.at(1), train=(self.clip("mem://c"),), future=()
            )
        with pytest.raises(errors.InputError, match="future videos"):
            evidence.Chronology(
                cutoff=self.at(1), train=(), future=(self.clip("mem://c"),)
            )

    def test_split_keeps_groups_whole(self):
        clips = tuple(
            self.clip(f"mem://{i}", group_id=f"g{i % 5}") for i in range(10)
        )
        data = dataset.Dataset(samples=clips)
        split = data.split(0.2, 0.2, seed=2)
        cohorts = split.cohorts()
        assert [len(cohorts[k]) for k in ("train", "validation", "test")] == [
            3,
            1,
            1,
        ]
        assert len(split.train) == 6
        assert isinstance(data, splits.Splits)
        with pytest.raises(errors.InputError, match="test_fraction"):
            data.split(0.0, -0.1)

    def test_cutover_puts_the_cutoff_in_training(self):
        data = dataset.Dataset(
            samples=(
                self.clip("mem://a", observation_time=self.at(1)),
                self.clip("mem://b", observation_time=self.at(2)),
            )
        )
        chronology = data.cutover(self.at(1))
        assert [s.source for s in chronology.train] == ["mem://a"]
        assert [s.source for s in chronology.future] == ["mem://b"]
        mixed = dataset.Dataset(
            samples=(
                self.clip("mem://a", observation_time=self.at(1)),
                self.clip("mem://c"),
            )
        )
        with pytest.raises(sample.TemporalError, match="every video"):
            mixed.cutover(self.at(1))

    def test_synchronization_findings_are_ordered(self):
        drifted = self.clip(
            "mem://a",
            metadata=self.meta(
                tracks=1,
                audio_duration_seconds=1.0,
                offset=1.0,
                tolerance=0.0,
            ),
        )
        unknown = self.clip("mem://b", metadata=self.meta(tracks=1))
        findings = dataset.Dataset(
            samples=(drifted, unknown, self.clip("mem://c"))
        ).synchronization()
        assert [f.identifier for f in findings] == [
            "quality.video-audio-sync-out-of-tolerance",
            "quality.video-audio-sync-unknown",
        ]
        assert findings[0].blocking
        assert findings[0].scope == {"sources": ["mem://a"]}
        assert findings[1].evidence == {"count": 1}
        assert (
            dataset.Dataset(samples=(self.clip("mem://c"),)).synchronization()
            == []
        )

    def test_drift_flags_encoding_and_dimensions(self):
        data = dataset.Dataset(samples=(self.clip("mem://a"),))
        assert data.drift(["mp4"], ["h264"], [(4, 2)]) == []
        codec = data.drift(["mp4"], ["a", "b"], [(4, 2)])
        assert [f.identifier for f in codec] == ["quality.video-encoding-drift"]
        sizes = data.drift(["mp4"], ["h264"], [(1, 1), (2, 2)])
        assert sizes[0].evidence == {"dimensions": [[1, 1], [2, 2]]}

    def test_timeline_reports_temporal_completeness(self):
        # Enforces website/src/pages/docs/api.astro:400.
        # Enforces website/src/pages/docs/data.astro:362.
        first = self.clip("mem://a", observation_time=self.at(2))
        second = self.clip("mem://b", observation_time=self.at(1))
        assert dataset.Dataset(samples=(first, second)).timeline() == {
            "status": "complete",
            "observation_time_min": self.at(1).isoformat(),
            "observation_time_max": self.at(2).isoformat(),
        }
        assert dataset.Dataset(
            samples=(first, self.clip("mem://c"))
        ).timeline() == {
            "status": "mixed",
            "timed_video_count": 1,
            "untimed_video_count": 1,
        }
        assert dataset.Dataset(samples=(self.clip("mem://c"),)).timeline() == {
            "status": "absent"
        }

    def test_risks_flag_mixed_and_conflicting_labels(self):
        assert survey.Survey.risks("h", {"str:a": 1}, ()) == []
        assert survey.Survey.risks("h", {"unlabeled": 1}, ()) == []
        names = [
            f.identifier
            for f in survey.Survey.risks(
                "h", {"str:a": 1, "unlabeled": 1}, [{"x": 1}]
            )
        ]
        assert names == [
            "risk.video-mixed-label-state",
            "risk.video-conflicting-duplicate-labels",
        ]

    def test_curate_summarises_the_collection(self):
        data = dataset.Dataset(
            samples=(
                self.clip(
                    "mem://a", b"same", label="x", observation_time=self.at(1)
                ),
                self.clip(
                    "mem://b",
                    b"same",
                    label="y",
                    metadata=self.meta(frames=20, width=8),
                ),
            )
        )
        report = data.curate()
        assert report.modality == "video"
        assert report.samples == 2
        assert report.profile["dimensions"] == [[4, 2], [8, 2]]
        assert report.profile["duration_min_seconds"] == 2.0
        assert report.profile["duration_max_seconds"] == 4.0
        assert report.profile["duration_mean_seconds"] == 3.0
        assert report.profile["total_bytes"] == 8
        assert report.profile["synchronization_statuses"] == ["not_applicable"]
        assert [f.identifier for f in report.findings] == [
            "quality.video-dimension-drift",
            "quality.video-mixed-temporal-state",
        ]
        assert [f.identifier for f in report.risk_findings] == [
            "risk.video-conflicting-duplicate-labels"
        ]
        assert len(data.profiles()) == 2
