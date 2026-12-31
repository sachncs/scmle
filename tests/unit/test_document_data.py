"""Tests for the dependency-light document data foundation."""

import dataclasses
import hashlib
import json

import pytest

from scmle.data.modalities import document


class TestDocumentData:
    """The document data tests."""

    @pytest.fixture
    def valid_markdown(self) -> bytes:
        """Returns a valid UTF-8 Markdown fixture with two sections."""
        return b"# Introduction\nHello from the document.\n\n## Method\nMeasure twice.\n"

    @pytest.fixture
    def empty_document(self) -> bytes:
        """Returns an empty-content fixture."""
        return b" \n\t"

    @pytest.fixture
    def malformed_bytes(self) -> bytes:
        """Returns bytes that cannot be decoded as UTF-8."""
        return b"valid prefix\xff\xfe"

    @pytest.fixture
    def duplicate_dataset(self) -> document.Dataset:
        """Returns a dataset containing one deterministic content duplicate."""
        return document.Dataset(
            samples=(
                document.Sample(identifier="first", content="same content"),
                document.Sample(identifier="second", content="same content"),
                document.Sample(
                    identifier="third", content="different content"
                ),
            )
        )

    @pytest.fixture
    def shifted_dataset(self) -> document.Dataset:
        """Returns chunked documents with a shifted document in the corpus."""
        return document.Dataset(
            samples=(
                document.Sample(
                    identifier="doc-a", content="alpha train chunk"
                ),
                document.Sample(
                    identifier="doc-a", content="alpha shifted chunk"
                ),
                document.Sample(identifier="doc-b", content="beta train chunk"),
                document.Sample(
                    identifier="doc-c", content="gamma shifted chunk"
                ),
                document.Sample(
                    identifier="doc-d", content="delta train chunk"
                ),
                document.Sample(
                    identifier="doc-e", content="epsilon test chunk"
                ),
            )
        )

    def test_reader_loads_utf8_markdown_and_builds_identity_and_provenance(
        self,
        valid_markdown: bytes,
    ):
        """Markdown is decoded without optional dependencies."""
        sample = document.Reader().load(
            valid_markdown,
            identifier="guide-1",
            kind=document.Format.MARKDOWN,
        )

        assert sample.format is document.Format.MARKDOWN
        assert sample.encoding == "utf-8"
        assert sample.size == len(valid_markdown)
        assert len(sample.content_hash) == 64
        assert sample.digest == hashlib.sha256(valid_markdown).hexdigest()
        assert [citation.locator for citation in sample.citations()] == [
            "page 1",
            "Introduction",
            "Method",
        ]
        assert {span.kind for span in sample.provenance} == {"page", "section"}
        assert [
            span.label for span in sample.provenance if span.kind == "section"
        ] == [
            "Introduction",
            "Method",
        ]

    def test_plain_text_reader_infers_path_format(self, tmp_path):
        """A text path is inferred and retains its canonical source URI."""
        path = tmp_path / "notes.txt"
        path.write_text("A small plain-text document.", encoding="utf-8")

        sample = document.Reader().load(path)

        assert sample.format is document.Format.TEXT
        assert sample.identifier == "notes.txt"
        assert sample.uri == path.resolve().as_uri()
        assert sample.digest == hashlib.sha256(path.read_bytes()).hexdigest()

    def test_reader_accepts_an_explicit_layout_extractor_contract(self):
        """Optional layout extraction receives raw bytes and format identity.

        Also enforces website/src/pages/docs/api.astro:246.
        """
        observed: dict[str, object] = {}

        def layout_reader(
            raw_bytes: bytes,
            document_id: str,
            document_format: document.Format,
        ) -> document.Layout:
            observed.update(
                {
                    "raw_bytes": raw_bytes,
                    "document_id": document_id,
                    "document_format": document_format,
                }
            )
            return document.Layout(
                source="layout://run-1",
                provider="fixture-layout",
                version="1",
                elements=(
                    document.Element(
                        kind="heading", start=0, end=7, page_number=1
                    ),
                ),
                source_digest=hashlib.sha256(raw_bytes).hexdigest(),
            )

        sample = document.Reader(reader=layout_reader).load(
            b"Heading", identifier="doc-1"
        )

        assert observed == {
            "raw_bytes": b"Heading",
            "document_id": "doc-1",
            "document_format": document.Format.TEXT,
        }
        assert sample.layout is not None
        assert sample.layout.source_digest == sample.digest

    @pytest.mark.parametrize(
        ("reader", "expected_error", "code"),
        [
            (
                document.Reader(
                    reader=lambda *arguments: (
                        generator for generator in ()
                    ).throw(ImportError())
                ),
                document.DependencyError,
                "missing_dependency",
            ),
            (
                document.Reader(
                    reader=lambda *arguments: "invalid"  # type: ignore[return-value]
                ),
                document.DocumentError,
                "layout_invalid_result",
            ),
        ],
    )
    def test_layout_extractor_failures_are_structured(
        self, reader, expected_error, code
    ):
        """Optional extraction failures never become silent metadata loss.

        Also enforces website/src/pages/docs/api.astro:246.
        """
        with pytest.raises(expected_error) as caught:
            reader.load(b"content", identifier="doc-1")

        assert caught.value.details["code"] == code

    def test_layout_source_digest_mismatch_fails_closed(self):
        """Layout provenance cannot be attached to a different raw source."""
        layout = document.Layout(
            source="layout://run-2",
            provider="fixture-layout",
            version="1",
            elements=(
                document.Element(kind="text", start=0, end=7, page_number=1),
            ),
            source_digest="0" * 64,
        )

        with pytest.raises(document.DocumentError, match="does not match"):
            document.Reader().load(
                b"Heading", identifier="doc-1", layout=layout
            )

    def test_curation_reports_source_traceability_without_inventing_citations(
        self,
    ):
        """Curation exposes raw-source coverage and preserves missing identity."""
        sourced = document.Reader().load(b"source-backed", identifier="sourced")
        in_memory = document.Sample(
            identifier="manual", content="manual content"
        )

        report = document.Dataset(samples=(sourced, in_memory)).curate()

        assert report.traceability == 0.5
        assert report.citations == len(sourced.citations())
        assert in_memory.citations() == ()
        assert report.encode()["traceability"] == 0.5

    def test_partial_source_identity_is_visible_as_a_quality_finding(self):
        """A URI without a raw digest cannot claim citation traceability."""
        sample = document.Sample(
            identifier="partial",
            content="content",
            uri="file:///tmp/partial.txt",
        )

        report = document.Dataset(samples=(sample,)).curate()

        assert [finding.identifier for finding in report.quality_findings] == [
            "quality.document-source-traceability-incomplete",
        ]

    def test_document_layout_records_ocr_and_table_provenance(self):
        """Curation preserves caller-owned layout extraction evidence."""
        content = "Heading\nrow one\nrow two"
        layout = document.Layout(
            source="ocr://run-4",
            provider="layout-engine",
            version="3.2",
            confidence=0.93,
            elements=(
                document.Element(
                    kind="heading",
                    start=0,
                    end=7,
                    page_number=1,
                    confidence=0.99,
                ),
                document.Element(
                    kind="table",
                    start=8,
                    end=len(content),
                    page_number=1,
                    confidence=0.88,
                    table_rows=2,
                    table_columns=1,
                ),
            ),
        )
        sample = document.Sample(
            identifier="structured", content=content, layout=layout
        )

        report = document.Dataset(samples=(sample,)).curate()

        assert sample.layout is layout
        assert layout.tables == 1
        assert layout.encode()["version"] == "3.2"
        assert report.layout_coverage == 1.0
        assert report.layout_providers == ("layout-engine",)
        assert report.layout_element_count == 2
        assert report.tables == 1
        assert report.ocr_confidence_min == 0.93
        assert report.ocr_confidence_max == 0.93
        assert report.release

    def test_document_layout_confidence_and_offsets_fail_closed(self):
        """Missing OCR confidence is visible and offsets cannot escape content."""
        content = "OCR text"
        layout = document.Layout(
            source="ocr://run-5",
            provider="layout-engine",
            version="3.2",
            elements=(
                document.Element(
                    kind="ocr", start=0, end=len(content), page_number=1
                ),
            ),
        )
        report = document.Dataset(
            samples=(
                document.Sample(
                    identifier="uncertain", content=content, layout=layout
                ),
            )
        ).curate()

        assert [finding.identifier for finding in report.quality_findings] == [
            "quality.document-ocr-confidence-missing",
        ]
        invalid_layout = document.Layout(
            source="ocr://run-6",
            provider="layout-engine",
            version="3.2",
            elements=(
                document.Element(kind="ocr", start=0, end=9, page_number=1),
            ),
        )
        with pytest.raises(document.DocumentError, match="exceeds"):
            document.Sample(
                identifier="invalid", content=content, layout=invalid_layout
            )

    def test_document_sensitive_content_is_detected_without_leaking_values(
        self,
    ):
        """Curation counts PII without leaking the values."""
        content = "Contact alice@example.com; SSN 123-45-6789."
        sample = document.Sample(identifier="sensitive", content=content)
        report = document.Dataset(samples=(sample,)).curate()

        assert document.Text(content=content).pii() == {"email": 1, "ssn": 1}
        assert report.sensitive_match_counts == {"email": 1, "ssn": 1}
        assert report.release is False
        assert [finding.identifier for finding in report.risk_findings] == [
            "risk.document-sensitive-content",
        ]
        assert "alice@example.com" not in str(report.encode())
        assert "123-45-6789" not in str(report.encode())

    def test_empty_fixture_fails_with_structured_validation(
        self, empty_document: bytes
    ):
        """Whitespace-only content cannot enter the immutable contract."""
        with pytest.raises(document.DocumentError) as caught:
            document.Reader().load(empty_document, identifier="empty")

        assert caught.value.category == "document_validation"
        assert caught.value.details == {
            "code": "empty_content",
            "document_id": "empty",
        }

    def test_malformed_bytes_fixture_reports_encoding_offset(
        self,
        malformed_bytes: bytes,
    ):
        """Malformed bytes fail closed with the decoder offset."""
        with pytest.raises(document.DocumentError) as caught:
            document.Reader().load(malformed_bytes, identifier="bad")

        assert caught.value.details["code"] == "invalid_encoding"
        assert caught.value.details["encoding"] == "utf-8"
        assert caught.value.details["start"] == 12

    def test_size_validation_is_bounded_and_structured(self):
        """Oversized input is rejected before decoding."""
        with pytest.raises(document.DocumentError) as caught:
            document.Reader(limit=4).load(b"hello", identifier="large")

        assert caught.value.details == {
            "code": "size_limit",
            "actual_bytes": 5,
            "max_bytes": 4,
        }

    def test_duplicate_fixture_is_deterministic(self, duplicate_dataset):
        """Identical content is grouped independently of sample order."""
        assert duplicate_dataset.group() == (("first", "second"),)
        reversed_dataset = document.Dataset(
            samples=tuple(reversed(duplicate_dataset.samples))
        )
        assert reversed_dataset.group() == duplicate_dataset.group()
        assert reversed_dataset.digest == duplicate_dataset.digest

    def test_profile_is_bounded_and_uses_a_conservative_language_heuristic(
        self,
    ):
        """Long content is profiled within both requested bounds."""
        sample = document.Sample(
            identifier="profiled", content="hello world " * 100
        )

        profile = sample.profile(characters=32, tokens=4)

        assert profile.character_count == 32
        assert profile.token_count == 4
        assert profile.language == "en"
        assert profile.truncated is True

    def test_shifted_fixture_splits_by_document_id_without_leakage(
        self, shifted_dataset
    ):
        """Repeated chunks of one document stay in exactly one partition."""
        first = shifted_dataset.split(
            validation=0.25,
            test=0.25,
            seed=17,
        )
        second = shifted_dataset.split(
            validation=0.25,
            test=0.25,
            seed=17,
        )

        assignments = first.index()
        all_partition_ids = [set(ids) for ids in assignments.values()]
        assert sum("doc-a" in ids for ids in all_partition_ids) == 1
        assert set().union(*all_partition_ids) == {
            "doc-a",
            "doc-b",
            "doc-c",
            "doc-d",
            "doc-e",
        }
        assert first == second

    def test_pdf_without_optional_reader_has_structured_dependency_error(self):
        """PDF support fails explicitly when the optional reader is absent.

        Also enforces website/src/pages/docs/api.astro:246.
        """
        with pytest.raises(document.DependencyError) as caught:
            document.Reader().load(b"%PDF-1.7", identifier="pdf", kind="pdf")

        assert caught.value.category == "document_dependency"
        assert caught.value.details == {
            "code": "missing_dependency",
            "dependency": "pypdf",
            "extra": "documents",
            "format": "pdf",
        }

    def test_injected_pdf_reader_provides_page_provenance(self):
        """An optional parser can be supplied without adding a core dependency."""
        reader = document.Reader(
            pdf=lambda raw_bytes: ("first page", "second page")
        )

        sample = reader.load(b"%PDF-1.7", identifier="pdf", kind="pdf")

        assert sample.content == "first page\fsecond page"
        assert [
            span.page_number
            for span in sample.provenance
            if span.kind == "page"
        ] == [
            1,
            2,
        ]

    def test_contracts_are_immutable_and_profile_is_json_native(self):
        """Frozen contracts prevent mutation and profiles remain serializable."""
        sample = document.Sample(identifier="immutable", content="content")
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample.content = "changed"  # type: ignore[misc]

        profile = sample.profile()
        assert json.loads(json.dumps(dataclasses.asdict(profile))) == {
            "document_id": "immutable",
            "character_count": 7,
            "token_count": 1,
            "language": "en",
            "truncated": False,
        }

    def test_curation_reports_composition_duplicates_and_bounded_profiles(
        self,
        duplicate_dataset,
    ):
        """Curation makes document understanding reviewable before modelling."""
        report = duplicate_dataset.curate(characters=5, tokens=1)

        assert report.dataset_hash == duplicate_dataset.digest
        assert report.samples == 3
        assert report.documents == 3
        assert report.duplicates == (("first", "second"),)
        assert report.language_counts == {"en": 3}
        assert report.format_counts == {"text": 3}
        assert report.label_counts == {"unlabeled": 3}
        assert [finding.identifier for finding in report.quality_findings] == [
            "quality.duplicate-document-content",
            "quality.profile-truncated",
        ]
        assert report.risk_findings == ()
        assert json.loads(json.dumps(report.encode())) == report.encode()

    def test_curation_blocks_identical_content_with_conflicting_labels(self):
        """Duplicate content with different labels is a supervised-data risk.

        Also enforces website/src/pages/docs/api.astro:166.
        """
        dataset = document.Dataset(
            samples=(
                document.Sample(
                    identifier="positive", content="same text", label="yes"
                ),
                document.Sample(
                    identifier="negative", content="same text", label="no"
                ),
                document.Sample(identifier="unlabeled", content="other text"),
            )
        )

        report = dataset.curate()

        assert report.release is False
        assert [finding.identifier for finding in report.risk_findings] == [
            "risk.conflicting-duplicate-labels",
            "risk.mixed-label-state",
        ]
        assert report.blockers[0].scope == {
            "document_ids": ["negative", "positive"]
        }

    def test_curation_bounds_must_be_positive(self):
        """Curation cannot silently turn off the bounded inspection contract."""
        dataset = document.Dataset(
            samples=(document.Sample(identifier="doc", content="content"),)
        )

        with pytest.raises(ValueError, match="curation bounds"):
            dataset.curate(characters=0)
