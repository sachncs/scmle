"""The custody record agrees with the catalogs it seals (C14, C7)."""

from benchmarks.evidence import custody
from benchmarks.evidence.refusal import roster

# Real C14 tables the stored record once lacked a split for.
UNSPLIT = (
    "irish",
    "japanesevowels",
    "profb",
    "scene",
    "soybean",
    "synthetic_control",
    "waveform_5000",
)


class TestEvidenceCustodyCatalog:
    """The evidence custody catalog tests."""

    @staticmethod
    def stored(name):
        document = custody.read(None)
        assert document is not None
        return next(s for s in document["sets"] if s["name"] == name)["items"]

    def test_the_stored_refusal_split_names_exactly_the_catalog_tasks(self):
        expected = {
            name
            for name, task in roster.catalog().items()
            if task.group in ("real", "simulated")
        }
        items = self.stored("refusal")
        assert sorted(items.keys() - expected) == []
        assert sorted(expected - items.keys()) == []

    def test_every_real_catalog_table_has_a_split(self):
        items = self.stored("refusal")
        for name in UNSPLIT:
            assert items.get(name) in custody.SPLITS, name

    def test_the_sealed_sources_are_those_the_assignment_puts_in_acceptance(
        self,
    ):
        items = tuple(
            custody.Item(f"t{i}", "a", f"src:{i % 6}", lambda: None)
            for i in range(12)
        )
        sets = [
            custody.Set("toy", "C0", custody.ACCEPTANCE, {"a": 2}, "t", items)
        ]
        placed = custody.assign(sets)["toy"]
        expected = {
            i.source for i in items if placed[i.name] == custody.ACCEPTANCE
        }
        assert custody.sources(sets) == frozenset(expected)
        assert expected
        development = custody.sources(sets, split=custody.DEVELOPMENT)
        assert not development & expected

    def test_the_sealed_sources_come_from_the_catalog(self):
        assert custody.sealed() == custody.sources(custody.catalog())
        assert custody.locate(363612) == next(
            i.source
            for s in custody.catalog()
            if s.name == "quality"
            for i in s.items
            if i.name == "363612"
        )
