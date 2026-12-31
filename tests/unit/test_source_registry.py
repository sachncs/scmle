"""Tests for source snapshot identity and schema evolution."""

import dataclasses
import json

import pandas
import pytest

from scmle.contracts import data
from scmle.data.readers import registry


class SourceRegistry:
    """Fixtures and helpers the source registry tests share."""

    @staticmethod
    def make_manifest(snapshot_id: str, data_hash: str) -> data.Manifest:
        """Build a small manifest for registry tests."""
        return data.Manifest(
            identifier=f"dataset-{data_hash}",
            digests={"schema": "schema-hash", "data": data_hash},
            rows=2,
            columns=2,
            target="label",
            uri="file:///tmp/events.csv",
            snapshot=snapshot_id,
        )

    @staticmethod
    def make_snapshot(
        snapshot_id: str = "snapshot-1",
        data_hash: str = "data-1",
        schema: dict[str, str] | None = None,
    ) -> registry.Observation:
        """Build a deterministic source snapshot."""
        frame_schema = schema or {"value": "int64", "label": "int64"}
        return registry.Observation.restore(
            SourceRegistry.make_manifest(snapshot_id, data_hash),
            frame_schema,
            "2026-10-20T10:00:00+00:00",
        )


class TestSourceRegistry:
    """The source registry tests."""

    def test_registry_round_trips_and_repeats_are_idempotent(self):
        source = SourceRegistry.make_snapshot()
        observed_again = dataclasses.replace(
            source, captured="2026-10-20T10:01:00+00:00"
        )
        registry_value = registry.Sources()
        registry_value.register(source)
        registry_value.register(observed_again)

        serialized = registry_value.canonical()
        restored = registry.Sources.parse(serialized)

        assert len(restored.snapshots[source.source]) == 1
        assert json.loads(serialized) == json.loads(restored.canonical())

    def test_schema_compatibility_allows_additive_and_rejects_breaking_changes(
        self,
    ):
        first = SourceRegistry.make_snapshot()
        additive = SourceRegistry.make_snapshot(
            "snapshot-2",
            "data-2",
            {"value": "int64", "label": "int64", "region": "string"},
        )
        breaking = SourceRegistry.make_snapshot(
            "snapshot-3",
            "data-3",
            {"value": "float64", "label": "int64"},
        )

        additive_result = registry.Compatibility.diff(first, additive)
        breaking_result = registry.Compatibility.diff(first, breaking)

        assert additive_result.compatible
        assert additive_result.status == "additive"
        assert additive_result.added == ("region",)
        assert not breaking_result.compatible
        assert breaking_result.status == "breaking"
        assert breaking_result.changed == ("value",)

    def test_snapshot_from_frame_preserves_ordered_source_types(self):
        frame = pandas.DataFrame({"value": [1, 2], "label": [0, 1]})
        manifest = SourceRegistry.make_manifest("snapshot-1", "data-1")

        source = registry.Observation.restore(
            manifest,
            {str(name): str(dtype) for name, dtype in frame.dtypes.items()},
            "2026-10-20T10:00:00+00:00",
        )

        assert list(source.layout) == ["value", "label"]
        assert source.source.startswith("src_")

    def test_registry_rejects_conflicting_repeated_snapshot(self):
        first = SourceRegistry.make_snapshot()
        conflict = SourceRegistry.make_snapshot(data_hash="different")
        registry_value = registry.Sources()
        registry_value.register(first)

        with pytest.raises(ValueError, match="different evidence"):
            registry_value.register(conflict)

    def test_durable_registry_store_compares_snapshots_across_process_runs(
        self,
        tmp_path,
    ):
        store = registry.Registry(path=tmp_path / "sources.json")
        first = SourceRegistry.make_snapshot()
        additive = SourceRegistry.make_snapshot(
            "snapshot-2",
            "data-2",
            {"value": "int64", "label": "int64", "region": "string"},
        )

        assert store.load().snapshots == {}
        assert store.register(first).status == "initial"
        assert store.register(additive).status == "additive"

        restored = registry.Registry(path=store.path).load()
        assert [item.snapshot for item in restored.snapshots[first.source]] == [
            "snapshot-1",
            "snapshot-2",
        ]
        assert store.path.read_text(encoding="utf-8").endswith("\n")

    def test_durable_registry_store_does_not_replace_on_conflicting_snapshot(
        self,
        tmp_path,
    ):
        store = registry.Registry(path=tmp_path / "sources.json")
        first = SourceRegistry.make_snapshot()
        store.register(first)
        original = store.path.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="different evidence"):
            store.register(SourceRegistry.make_snapshot(data_hash="different"))

        assert store.path.read_text(encoding="utf-8") == original
