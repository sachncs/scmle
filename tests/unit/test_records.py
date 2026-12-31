"""Properties of the versioned record layer (`scmle.contracts.records`).

A record kind reads exactly one schema version, the one it writes; a stored
record at any other version is refused with an error naming both versions.
"""

from typing import ClassVar

import hypothesis
from hypothesis import strategies
import pydantic
import pytest

from scmle.contracts import errors
from scmle.contracts import records

TEXT = strategies.text(max_size=20)
NUMBER = strategies.integers(-(10**9), 10**9)


class Point(records.Record):
    """A kind at version 1."""

    label: str
    count: int


class Tally(records.Record):
    """A kind at version 3."""

    current: ClassVar[int] = 3

    name: str
    total: int


SPELLING = records.Spelling(
    renames={"label_text": "label"},
    groups={"digests": {"data_hash": "data", "schema_hash": "schema"}},
    parts={"inner": records.Spelling(renames={"row_count": "rows"})},
)


class TestRecords:
    """The records tests."""

    @hypothesis.given(label=TEXT, count=NUMBER)
    def test_a_record_survives_a_json_round_trip(self, label, count):
        record = Point(label=label, count=count)
        stored = record.model_dump(mode="json")
        assert stored == {"schema_version": 1, "label": label, "count": count}
        assert Point.model_validate(stored) == record
        assert Point.model_validate_json(record.model_dump_json()) == record

    @hypothesis.given(label=TEXT, count=NUMBER)
    def test_a_record_without_a_version_key_is_read_at_the_current_one(
        self, label, count
    ):
        loaded = Tally.model_validate({"name": label, "total": count})
        assert loaded.schema_version == Tally.current == 3

    def test_a_record_built_in_code_is_at_the_current_version(self):
        assert Tally(name="a", total=2).schema_version == Tally.current

    @pytest.mark.parametrize("version", [1, 2, 4])
    def test_a_record_at_another_version_is_refused(self, version):
        with pytest.raises(
            ValueError,
            match=rf"Tally record has schema version {version}; this build "
            r"reads only version 3",
        ):
            Tally.model_validate(
                {"schema_version": version, "name": "a", "total": 1}
            )

    @pytest.mark.parametrize("version", [True, "1", 1.0, None])
    def test_a_malformed_version_is_refused(self, version):
        with pytest.raises(ValueError, match="schema version must be"):
            Point.model_validate(
                {"schema_version": version, "label": "a", "count": 1}
            )

    def test_an_unknown_key_is_refused(self):
        with pytest.raises(pydantic.ValidationError, match="extra_forbidden"):
            Point.model_validate({"label": "a", "count": 1, "colour": "red"})

    def test_a_record_is_frozen(self):
        record = Point(label="a", count=1)
        with pytest.raises(pydantic.ValidationError, match="frozen"):
            record.count = 2

    def test_a_version_checks_stamps_and_strips(self):
        version = records.Version(2, "kind")
        assert version.load({"a": 1}) == {"a": 1, "schema_version": 2}
        assert version.strip({"schema_version": 2, "a": 1}) == {"a": 1}
        assert list(version.stamp({"a": 1})) == ["schema_version", "a"]
        with pytest.raises(errors.InputError, match="kind record has schema"):
            version.load({"schema_version": 1, "a": 1})

    @hypothesis.given(label=TEXT, count=NUMBER)
    def test_a_spelling_writes_and_reads_back(self, label, count):
        fields = {
            "label_text": label,
            "data_hash": "d",
            "schema_hash": "s",
            "inner": {"row_count": count},
        }
        stored = SPELLING.write(dict(fields))
        assert stored == {
            "label": label,
            "inner": {"rows": count},
            "digests": {"data": "d", "schema": "s"},
        }
        assert SPELLING.read(stored) == fields

    def test_a_spelling_that_would_overwrite_a_key_is_refused(self):
        with pytest.raises(errors.InputError, match="overwrite"):
            SPELLING.write({"label_text": "a", "label": "b"})

    def test_a_spelling_whose_renames_collide_is_refused(self):
        with pytest.raises(errors.InputError, match="injective"):
            records.Spelling(renames={"a": "c", "b": "c"})

    def test_a_part_carries_no_version(self):
        class Part(records.Schema):
            value: int

        assert Part(value=1).model_dump() == {"value": 1}
        with pytest.raises(pydantic.ValidationError, match="extra_forbidden"):
            Part.model_validate({"value": 1, "schema_version": 1})
