"""Focused tests for the model-agnostic dataset catalog contract."""

import datetime
import hashlib
import json

import numpy
import pandas
import pytest

from scmle.data import catalog
import scmle.data.catalog
from scmle.data.catalog import canon
from scripts import check_api_compatibility


class TestCatalog:
    """The catalog tests."""

    def test_dataframe_observation_is_deterministic_and_reviewable(self):
        """Tabular evidence records quality state without fitting a model."""
        frame = pandas.DataFrame(
            {
                "id": [1, 1, 2],
                "value": [10.0, 10.0, numpy.nan],
                "label": ["keep", "keep", None],
            }
        )
        source = catalog.Source(
            uri="s3://bucket/events?version=7",
            version="7",
            owner="analytics",
            acquisition="warehouse-export",
            privacy="internal",
        )

        first = catalog.Catalog.observe(
            frame, source=source, label_column="label"
        )
        second = catalog.Catalog.observe(
            frame.copy(), source=source, label_column="label"
        )

        assert first == second
        assert first.source.identity.startswith("sha256:")
        assert first.kind == "pandas_dataframe"
        assert first.shape == (3, 3)
        assert first.samples == 3
        assert [field.name for field in first.columns] == [
            "id",
            "value",
            "label",
        ]
        assert first.missingness.missing == 2
        assert first.missingness.incomplete == 1
        assert first.duplicates.rows == 2
        assert first.label.status == "constant"
        assert first.label.missing == 1
        assert first.label.distribution['"keep"'] == 2
        assert "curation_only_no_model_fit_or_performance_claim" in (
            first.limitations
        )
        assert "missingness_policy_not_declared" in first.blockers
        assert "duplicate_policy_not_declared" in first.blockers

    @pytest.mark.parametrize(
        ("data", "expected_kind", "expected_shape"),
        [
            ({"feature": [1, 2], "target": [0, 1]}, "column_mapping", (2, 2)),
            ([{"feature": 1}, {"feature": 2}], "record_sequence", (2, 1)),
            (numpy.asarray([[1, 2], [3, 4]]), "numpy_array", (2, 2)),
            ([1, 2, 3], "sequence", (3, 1)),
        ],
    )
    def test_common_caller_owned_shapes_are_cataloged(
        self, data, expected_kind, expected_shape
    ):
        """The entry point accepts several data shapes without a model claim."""
        result = catalog.Catalog.observe(data)

        assert result.kind == expected_kind
        assert result.shape == expected_shape
        assert result.samples == expected_shape[0]
        assert result.digests["content"].startswith("sha256:")

    def test_raw_bytes_report_decoder_boundary_and_direct_identity(self):
        """Raw bytes receive identity but no invented modality understanding."""
        payload = b"opaque dataset payload"
        result = catalog.Catalog.observe(payload)

        expected = f"sha256:{hashlib.sha256(payload).hexdigest()}"
        assert result.digests["content"] == expected
        assert result.kind == "bytes"
        assert result.samples == 1
        assert result.missingness.status == "not_observed"
        assert result.duplicates.status == "not_observed"
        assert "modality_specific_decoder_not_declared" in result.blockers
        assert (
            "modality_specific_decoding_was_not_attempted" in result.limitations
        )

    def test_opaque_data_requires_explicit_content_identity(self):
        """An opaque object cannot silently receive a process-dependent hash."""
        opaque = object()
        identity = "sha256:" + "a" * 64

        with pytest.raises(TypeError, match="caller-supplied"):
            catalog.Catalog.observe(opaque)

        result = catalog.Catalog.observe(opaque, content_identity=identity)

        assert result.digests["content"] == identity
        assert result.kind == "object"
        assert "schema_adapter_not_declared" in result.blockers
        assert "content_identity_was_supplied_by_caller" in result.limitations

    def test_source_metadata_removes_governance_blockers_for_clean_data(self):
        """Declared source context is retained instead of inferred from bytes.

        Also enforces website/src/pages/docs/data.astro:72.
        """
        source = catalog.Source(
            uri="memory://customer-sample",
            version="2026-10-23",
            owner="data-platform",
            acquisition="approved-export",
            privacy="internal",
        )
        result = catalog.Catalog.observe(
            {"x": [1, 2], "label": [0, 1]},
            source=source,
            label_column="label",
        )

        assert result.blockers == ()
        assert result.label.status == "observed"
        assert result.source.encode()["uri"] == "memory://customer-sample"

    @pytest.mark.parametrize(
        ("data", "label_status"),
        [
            ({"label": [1, 1]}, "constant"),
            ({"label": [None, None]}, "missing_all"),
        ],
    )
    def test_label_state_is_explicit_and_does_not_infer_task(
        self, data, label_status
    ):
        """Label presence is described without deciding classification or regression."""
        result = catalog.Catalog.observe(data, label_column="label")

        assert result.label.status == label_status
        assert result.label.field == "label"
        assert "curation_only_no_model_fit_or_performance_claim" in (
            result.limitations
        )

    def test_catalog_persists_atomically_and_verifies_read_back(self, tmp_path):
        """Persistence verifies both nested source identity and catalog digest."""
        result = catalog.Catalog.observe(
            [{"text": "a"}, {"text": "b"}],
            source="file:///tmp/records.jsonl",
        )
        path = tmp_path / "catalog.json"

        result.write(path)
        restored = catalog.Catalog.read(path)

        assert restored == result
        assert json.loads(path.read_text(encoding="utf-8"))["digest"] == (
            result.digest
        )

        tampered = json.loads(path.read_text(encoding="utf-8"))
        tampered["samples"] = 99
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="catalog digest"):
            catalog.Catalog.read(path)

    def test_adapter_owned_observation_supports_unknown_shapes(self):
        """Adapters can publish evidence without routing through a model API."""
        result = catalog.Catalog.glean(
            source="warehouse://events",
            kind="custom_event_stream",
            shape=(12, 4),
            columns=(catalog.Field(name="event", kind="custom"),),
            samples=12,
            missingness=catalog.Missingness(
                status="not_observed",
                total=0,
                missing=0,
                incomplete=0,
                fields={},
            ),
            duplicates=catalog.Duplication(
                status="not_observed",
                rows=0,
                fraction=0.0,
                method="adapter did not expose row identity",
            ),
            label=catalog.Labeling(
                status="not_declared",
                field=None,
                observed=0,
                missing=0,
                distinct=0,
                distribution={},
            ),
            content="sha256:" + "b" * 64,
            limitations=("adapter_summary_only",),
            blockers=("adapter_schema_review_required",),
        )

        assert result.kind == "custom_event_stream"
        assert result.shape == (12, 4)
        assert result.blockers == ("adapter_schema_review_required",)

    def test_catalog_is_a_pinned_public_name_of_its_module(self):
        """The general catalog is defined and pinned in `scmle.data.catalog`."""
        assert scmle.data.catalog.Catalog is catalog.Catalog
        assert (
            "Catalog"
            in check_api_compatibility.ROOT_SURFACES["scmle.data.catalog"]
        )

    def test_invalid_mapping_lengths_and_tampered_source_fail_closed(self):
        """Invalid structural input and source identity tampering are rejected."""
        with pytest.raises(ValueError, match="equal lengths"):
            catalog.Catalog.observe({"a": [1], "b": [1, 2]})

        source = catalog.Source(uri="memory://source")
        record = source.encode()
        record["uri"] = "memory://other"
        with pytest.raises(ValueError, match="source_identity"):
            catalog.Source.decode(record)

    def test_contract_components_reject_invalid_accounting(self):
        """Nested summaries fail closed instead of publishing contradictory counts."""
        with pytest.raises(ValueError, match="uri"):
            catalog.Source(uri=" ")
        with pytest.raises(TypeError, match="version"):
            catalog.Source(version=3)
        with pytest.raises(ValueError, match="field name"):
            catalog.Field(name=" ", kind="int64")
        with pytest.raises(ValueError, match="kind"):
            catalog.Field(name="x", kind=" ")
        with pytest.raises(ValueError, match="status"):
            catalog.Missingness(
                status=" ", total=0, missing=0, incomplete=0, fields={}
            )
        with pytest.raises(TypeError, match="total"):
            catalog.Missingness(
                status="observed",
                total=True,
                missing=0,
                incomplete=0,
                fields={},
            )
        with pytest.raises(ValueError, match="missing cannot exceed"):
            catalog.Missingness(
                status="observed", total=1, missing=2, incomplete=0, fields={}
            )
        with pytest.raises(ValueError, match="fields"):
            catalog.Missingness(
                status="observed",
                total=1,
                missing=0,
                incomplete=0,
                fields={"x": -1},
            )
        with pytest.raises(ValueError, match="missing_fraction"):
            catalog.Missingness.decode(
                {
                    "status": "observed",
                    "total": 2,
                    "missing": 1,
                    "incomplete": 1,
                    "missing_fraction": 0.0,
                }
            )
        assert (
            catalog.Missingness(
                status="observed", total=0, missing=0, incomplete=0, fields={}
            ).fraction
            == 0
        )
        with pytest.raises(ValueError, match="duplicate status"):
            catalog.Duplication(
                status=" ", rows=0, fraction=0.0, method="method"
            )
        with pytest.raises(TypeError, match="rows"):
            catalog.Duplication(
                status="observed", rows=True, fraction=0.0, method="method"
            )
        with pytest.raises(ValueError, match="fraction"):
            catalog.Duplication(
                status="observed", rows=0, fraction=1.1, method="method"
            )
        with pytest.raises(ValueError, match="label status"):
            catalog.Labeling(
                status=" ",
                field=None,
                observed=0,
                missing=0,
                distinct=0,
                distribution={},
            )
        with pytest.raises(ValueError, match="label field"):
            catalog.Labeling(
                status="observed",
                field=" ",
                observed=0,
                missing=0,
                distinct=0,
                distribution={},
            )
        with pytest.raises(ValueError, match="distinct"):
            catalog.Labeling(
                status="observed",
                field="y",
                observed=0,
                missing=0,
                distinct=1,
                distribution={},
            )
        with pytest.raises(ValueError, match="distribution"):
            catalog.Labeling(
                status="observed",
                field="y",
                observed=1,
                missing=0,
                distinct=1,
                distribution={"a": -1},
            )
        with pytest.raises(ValueError, match="does not match"):
            catalog.Labeling(
                status="observed",
                field="y",
                observed=1,
                missing=0,
                distinct=1,
                distribution={},
            )

    def test_scalar_series_and_nested_value_observers_cover_type_boundaries(
        self,
    ):
        """Common scalar and nested values remain deterministic and JSON-native."""
        series = pandas.Series([1, 2], name="score")
        scalar = catalog.Catalog.observe(numpy.asarray(4))
        dated = catalog.Catalog.observe(datetime.date(2026, 10, 23))
        series_result = catalog.Catalog.observe(series)

        assert series_result.kind == "pandas_series"
        assert scalar.shape == () and scalar.samples == 1
        assert dated.kind == "scalar"
        assert canon.Canon(value=b"x").canonicalize()["bytes_length"] == 1
        assert canon.Canon(value=numpy.int64(4)).canonicalize() == 4
        assert canon.Canon(
            value=datetime.date(2026, 10, 23)
        ).canonicalize() == ("2026-10-23")
        assert canon.Canon(value={"b": 2, "a": 1}).canonicalize() == {
            "a": 1,
            "b": 2,
        }
        assert canon.Canon(value=(1, 2)).canonicalize() == [1, 2]
        assert canon.Canon(value={1, 2}).canonicalize() == [1, 2]
        assert canon.Canon(value=float("nan")).canonicalize() == {
            "non_finite": "nan"
        }
        assert canon.Canon(value=float("-inf")).canonicalize() == {
            "non_finite": "-inf"
        }
        assert canon.Canon(value=numpy.asarray([1, 2])).canonicalize() == [1, 2]
        assert canon.Canon(value=pandas.NA).canonicalize() is None
        with pytest.raises(TypeError, match="deterministically catalog"):
            canon.Canon(value=object()).canonicalize()

    def test_label_and_source_boundaries_are_explicit(self):
        """Unavailable and ambiguous labels become reviewable evidence."""
        unavailable = catalog.Catalog.observe([1, 2], label_column="label")
        duplicate_columns = pandas.DataFrame(
            [[1, 2]], columns=["label", "label"]
        )
        ambiguous = catalog.Catalog.observe(
            duplicate_columns, label_column="label"
        )
        path_source = catalog.Source(uri="relative/catalog.json")

        assert unavailable.label.status == "not_observed"
        assert "declared_label_field_is_not_available" in (unavailable.blockers)
        assert ambiguous.label.status == "not_observed"
        assert "declared_label_field_is_ambiguous" in ambiguous.blockers
        assert path_source.uri.startswith("file://")

    def test_raw_and_opaque_identity_overrides_are_validated(self):
        """Caller identity overrides are accepted only as SHA-256 values."""
        identity = "a" * 64
        raw = catalog.Catalog.observe(
            b"payload", content_identity=identity, label_column="label"
        )
        high_dimensional = catalog.Catalog.observe(
            numpy.zeros((2, 2, 2)), content_identity=identity
        )

        assert raw.digests["content"] == "sha256:" + identity
        assert raw.label.status == "not_observed"
        assert high_dimensional.shape == (2, 2, 2)
        with pytest.raises(ValueError, match="SHA-256"):
            catalog.Catalog.observe(object(), content_identity="bad")
        with pytest.raises(ValueError, match="SHA-256"):
            catalog.Catalog.glean(
                source="memory://bad",
                kind="custom",
                shape=(),
                columns=(),
                samples=1,
                missingness=catalog.Missingness(
                    status="not_observed",
                    total=0,
                    missing=0,
                    incomplete=0,
                    fields={},
                ),
                duplicates=catalog.Duplication(
                    status="not_observed", rows=0, fraction=0.0, method="none"
                ),
                label=catalog.Labeling(
                    status="not_declared",
                    field=None,
                    observed=0,
                    missing=0,
                    distinct=0,
                    distribution={},
                ),
                content="bad",
                limitations=("adapter_only",),
            )

    def test_verified_reader_rejects_malformed_envelopes(self, tmp_path):
        """Read verification distinguishes invalid JSON, shape, schema, and digest."""
        path = tmp_path / "catalog.json"
        path.write_text("not json", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            catalog.Catalog.read(path)
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            catalog.Catalog.read(path)
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="missing its digest"):
            catalog.Catalog.read(path)
        path.write_text(json.dumps({"digest": "bad"}), encoding="utf-8")
        with pytest.raises(ValueError, match="schema is invalid"):
            catalog.Catalog.read(path)
