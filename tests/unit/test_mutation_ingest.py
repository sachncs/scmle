"""The charter ingest block's refusals, word for word, and its fold."""

import pytest

from scmle.assurance.charter import ingest
from scmle.contracts import errors

CHECKSUM = "a" * 64


class TestMutationIngest:
    """The mutation ingest tests."""

    def test_a_blank_attribute_name_is_refused_by_name(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^name must not be empty$"
        ):
            ingest.Attribute(name=" ")

    def test_a_repeated_entity_field_and_a_blank_column_are_refused(
        self,
    ) -> None:
        passes = (ingest.Pass(field="name"),)
        with pytest.raises(
            errors.InputError, match=r"^duplicate entity field$"
        ):
            ingest.Entity(
                fields=(ingest.Attribute(name="a"), ingest.Attribute(name="a")),
                passes=passes,
            )
        with pytest.raises(
            errors.InputError, match=r"^column must not be empty$"
        ):
            ingest.Entity(
                fields=(ingest.Attribute(name="a"),), passes=passes, column=" "
            )

    def test_an_empty_reconcile_block_is_refused_word_for_word(self) -> None:
        with pytest.raises(
            errors.InputError,
            match=r"^a reconcile block needs at least one table$",
        ):
            ingest.Expectation(tables=())

    def test_a_wall_time_is_kept_and_windows_must_be_a_tuple(self) -> None:
        assert ingest.Ingestion(seconds=5.0).seconds == 5.0
        with pytest.raises(
            errors.InputError, match=r"^windows must be a tuple$"
        ):
            ingest.Ingestion(windows=[7.0])

    def test_table_totals_refuse_by_lower_case_name_word_for_word(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^view must not be empty$"
        ):
            ingest.Totals(view=" ", rows=1)
        with pytest.raises(
            errors.InputError, match=r"^rows must be non-negative$"
        ):
            ingest.Totals(view="v", rows=-1)
        with pytest.raises(
            errors.InputError,
            match=r"^checksum must be 64 lower-case hex digits$",
        ):
            ingest.Totals(view="v", column="id", checksum="A" * 64)
        assert ingest.Totals(view="v", column="id", checksum=CHECKSUM).checksum
