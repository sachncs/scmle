"""The resolved entity becomes the split's group column."""

import pandas
import pytest

from scmle.assurance.charter import ingest
from scmle.contracts import errors
from scmle.pipeline import grouping


class TestIngestEntityGroup:
    """The ingest entity group tests."""

    @staticmethod
    def spec():
        return ingest.Entity(
            fields=(
                ingest.Attribute(name="name"),
                ingest.Attribute(name="email", fuzzy=False),
            ),
            passes=(
                ingest.Pass(field="email"),
                ingest.Pass(field="name", kind="prefix"),
            ),
            column="entity_group",
        )

    @staticmethod
    def duplicated_table():
        people = [
            ("Maria Gonzalez", "maria.g@example.com"),
            ("Jonathan Smith", "jon.smith@example.com"),
            ("Priya Natarajan", "priya.n@example.com"),
            ("Wei Zhang", "wei.zhang@example.com"),
            ("Fatima Okafor", "fatima.o@example.com"),
            ("Lars Eriksson", "lars.e@example.com"),
        ]
        rows = []
        for index, (name, email) in enumerate(people):
            rows.append((index * 2, name, email))
            rows.append((index * 2 + 1, name.replace("a", "A", 1), email))
        return pandas.DataFrame(rows, columns=["customer_id", "name", "email"])

    def test_duplicates_under_different_keys_share_a_group(self):
        frame = self.duplicated_table()
        groups, document = grouping.Grouping(entity=self.spec()).resolve(frame)
        assert len(groups) == len(frame)
        for first in range(0, len(frame), 2):
            assert groups.iloc[first] == groups.iloc[first + 1]
        assert groups.nunique() == 6
        assert document["tier"] == "unverified"

    def test_distinct_people_are_not_merged(self):
        frame = self.duplicated_table()
        groups, ignored = grouping.Grouping(entity=self.spec()).resolve(frame)
        assert not groups.eq(groups.iloc[0]).all()

    def test_a_missing_entity_field_is_a_config_error(self):
        frame = self.duplicated_table().drop(columns=["email"])
        with pytest.raises(errors.ConfigError, match="email"):
            grouping.Grouping(entity=self.spec()).resolve(frame)
