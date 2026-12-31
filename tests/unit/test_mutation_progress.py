"""Exact errors and timezone handling of streaming progress."""

import pandas
import pytest

from scmle.contracts import errors
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import progress

DIGEST = "a" * 64


class TestMutationProgress:
    """The mutation progress tests."""

    @staticmethod
    def checkpoint(offset=2, **changes):
        fields = {
            "source": "src",
            "digests": {"snapshot": DIGEST},
            "offset": offset,
        }
        fields.update(changes)
        return progress.Checkpoint(**fields)

    def test_advance_compares_timestamps_with_different_offsets_in_utc(self):
        frame = pandas.DataFrame(
            {"at": ["2024-01-01T10:00:00+01:00", "2024-01-01T10:30:00+02:00"]}
        )

        latest = self.checkpoint().advance(frame, "at")

        assert latest == "2024-01-01T09:00:00+00:00"

    def test_advance_reports_a_missing_column_with_its_source(self):
        with pytest.raises(failure.StreamingError) as caught:
            self.checkpoint().advance(pandas.DataFrame({"x": [1]}), "at")

        assert caught.value.identity == "src"
        assert caught.value.details == {
            "code": "watermark_column_missing",
            "source_identity": "src",
            "column": "at",
        }

    def test_advance_reports_invalid_timestamps_exactly(self):
        frame = pandas.DataFrame({"at": ["not a time"]})

        with pytest.raises(failure.StreamingError) as caught:
            self.checkpoint().advance(frame, "at")

        assert caught.value.args[0] == (
            "watermark column 'at' contains invalid timestamps"
        )
        assert caught.value.identity == "src"
        assert caught.value.details == {
            "code": "invalid_watermark",
            "source_identity": "src",
            "column": "at",
        }

    def test_checkpoint_names_a_malformed_watermark(self):
        with pytest.raises(errors.InputError) as caught:
            self.checkpoint(watermark="yesterday")

        assert str(caught.value) == "watermark must be ISO-8601"

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            (
                {"snapshot": "b" * 64},
                "batch and checkpoint snapshots differ",
            ),
            ({"offset": -1}, "start_offset must be non-negative"),
        ],
    )
    def test_batch_errors_are_exact(self, changes, message):
        fields = {
            "identity": "src",
            "snapshot": DIGEST,
            "offset": 0,
            "frame": pandas.DataFrame({"x": [1, 2]}),
            "checkpoint": self.checkpoint(),
        }
        fields.update(changes)

        with pytest.raises(errors.InputError) as caught:
            progress.Batch(**fields)

        assert str(caught.value) == message
