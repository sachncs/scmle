"""Behavioural tests for the document modality: text, sample, reader, review."""

import hashlib

import pytest

from scmle.contracts import data
from scmle.contracts import errors
from scmle.data.modalities import curation
from scmle.data.modalities.document import dataset
from scmle.data.modalities.document import reader
from scmle.data.modalities.document import review
from scmle.data.modalities.document import sample
from scmle.data.modalities.document import text
from scmle.data.modalities.document.elements import DependencyError
from scmle.data.modalities.document.elements import DocumentError
from scmle.data.modalities.document.elements import Element
from scmle.data.modalities.document.elements import Format
from scmle.data.modalities.document.elements import Layout
from scmle.data.modalities.document.elements import Span

DIGEST = "a" * 64


class TestUnitDocument:
    """The unit document tests."""

    @staticmethod
    def layout(confidence=None, digest=None, end=2, kind="text", provider="p"):
        element = Element(
            kind=kind,
            start=0,
            end=end,
            page_number=1,
            table_rows=1 if kind == "table" else None,
            table_columns=1 if kind == "table" else None,
        )
        return Layout(
            source="s",
            provider=provider,
            version="1",
            elements=(element,),
            confidence=confidence,
            source_digest=digest,
        )

    @staticmethod
    def doc(identifier, content="hello world", **kwargs):
        return sample.Sample(identifier=identifier, content=content, **kwargs)

    @pytest.mark.parametrize(
        ("content", "language"),
        [
            ("", "unknown"),
            ("123 !!", "unknown"),
            ("hello", "en"),
            ("नमस्ते abc", "hi"),
            ("aaaअ", "hi"),
            ("aaaaaaaअअअ", "hi"),
            ("abcéé", "en"),
            ("abéé", "unknown"),
        ],
    )
    def test_detect_classifies_by_script_share(self, content, language):
        assert text.Text(content=content).language() == language

    def test_detect_thresholds(self):
        assert text.DEVANAGARI_MIN_SHARE == 0.25
        assert text.ASCII_LETTER_MIN_SHARE == 0.60
        assert text.Text(content="abcअ").language() == "hi"
        assert text.Text(content="abcdअ").language() == "en"
        assert text.Text(content="abcéé").language() == "en"

    def test_segment_builds_pages_and_sections(self):
        content = "# One\nbody\f\n## Two\nmore"
        spans = text.Text(content=content).spans()
        assert spans == (
            Span(kind="page", start=0, end=10, label="page 1", page_number=1),
            Span(kind="page", start=11, end=23, label="page 2", page_number=2),
            Span(kind="section", start=0, end=12, label="One", page_number=1),
            Span(kind="section", start=12, end=23, label="Two", page_number=2),
        )

    def test_segment_finds_a_heading_at_the_top_of_a_page(self):
        spans = text.Text(content="# One\nbody\f## Two\nmore").spans()
        assert [s.label for s in spans if s.kind == "section"] == ["One", "Two"]
        assert spans[-1] == Span(
            kind="section", start=11, end=22, label="Two", page_number=2
        )

    def test_segment_ends_a_heading_at_a_form_feed(self):
        spans = text.Text(content="# One\f## Two").spans()
        assert [s for s in spans if s.kind == "section"] == [
            Span(kind="section", start=0, end=6, label="One", page_number=1),
            Span(kind="section", start=6, end=12, label="Two", page_number=2),
        ]
        assert [
            s.label for s in text.Text(content="#\fbody\n#\nnext").spans()
        ] == [
            "page 1",
            "page 2",
        ]

    def test_segment_skips_empty_pages_and_deep_headings(self):
        spans = text.Text(content="a\f\f####### no\n   ###### six").spans()
        assert [s.label for s in spans] == ["page 1", "page 3", "six"]
        assert spans[2].page_number == 3
        assert text.Text(content="    # indented").spans() == (
            Span(kind="page", start=0, end=14, label="page 1", page_number=1),
        )

    def test_a_sample_derives_identity_and_provenance(self):
        built = self.doc("d", "# Title\nbody")
        assert (
            built.content_hash == hashlib.sha256(b"# Title\nbody").hexdigest()
        )
        assert built.size == 12
        assert built.format is Format.TEXT
        assert [s.kind for s in built.provenance] == ["page", "section"]
        assert self.doc("d", "é").size == 2
        assert self.doc("d", format="markdown").format is Format.MARKDOWN
        given = (Span(kind="page", start=0, end=1, label="p", page_number=1),)
        assert self.doc("d", provenance=given).provenance == given

    @pytest.mark.parametrize(
        ("kwargs", "code"),
        [
            ({"identifier": " "}, "empty_document_id"),
            ({"content": " \n"}, "empty_content"),
            ({"encoding": "latin-1"}, "unsupported_encoding"),
            ({"digest": DIGEST.upper()}, "invalid_source_digest"),
            ({"layout": layout(end=99)}, "layout_out_of_range"),
            (
                {"layout": layout(digest="b" * 64), "digest": DIGEST},
                "layout_source_mismatch",
            ),
        ],
    )
    def test_a_sample_rejects_invalid_parts(self, kwargs, code):
        arguments = {"identifier": "d", "content": "hello"} | kwargs
        with pytest.raises(DocumentError) as raised:
            sample.Sample(**arguments)
        assert raised.value.details["code"] == code

    def test_a_sample_accepts_utf8_spellings_and_a_matching_layout(self):
        assert self.doc("d", encoding="UTF8").encoding == "UTF8"
        built = self.doc("d", "hello", layout=self.layout(end=5, digest=DIGEST))
        assert built.layout.elements[0].end == 5
        assert self.doc("d", layout=self.layout(digest="b" * 64)).digest is None

    def test_citations_need_both_a_uri_and_a_digest(self):
        assert self.doc("d").citations() == ()
        assert self.doc("d", uri="file:///x").citations() == ()
        assert self.doc("d", digest=DIGEST).citations() == ()
        built = self.doc("d", "ab", uri="file:///x", digest=DIGEST)
        citations = built.citations()
        assert len(citations) == 1
        assert citations[0].locator == "page 1"
        assert (citations[0].start, citations[0].end) == (0, 2)
        assert citations[0].page == 1
        unlabelled = self.doc(
            "d",
            "ab",
            uri="u",
            digest=DIGEST,
            provenance=(Span(kind="section", start=0, end=2),),
        )
        assert unlabelled.citations()[0].locator == "section:0-2"

    def test_profile_bounds_characters_and_tokens(self):
        built = self.doc("d", "one two three")
        profile = built.profile()
        assert (profile.character_count, profile.token_count) == (13, 3)
        assert profile.language == "en"
        assert not profile.truncated
        cut = built.profile(characters=7)
        assert (cut.character_count, cut.token_count, cut.truncated) == (
            7,
            2,
            True,
        )
        capped = built.profile(tokens=2)
        assert (capped.token_count, capped.truncated) == (2, True)
        exact = built.profile(characters=13, tokens=3)
        assert not exact.truncated
        with pytest.raises(errors.InputError, match="bounds must be positive"):
            built.profile(characters=0)
        with pytest.raises(errors.InputError, match="bounds must be positive"):
            built.profile(tokens=0)

    def test_bucket_names_label_types(self):
        assert curation.Curation.bucket(self.doc("d").label) == "unlabeled"
        assert curation.Curation.bucket(self.doc("d", label=1).label) == "int:1"
        assert (
            curation.Curation.bucket(self.doc("d", label="a").label) == "str:a"
        )
        assert (
            curation.Curation.bucket(self.doc("d", label=True).label)
            == "bool:True"
        )

    def test_a_split_lists_sorted_document_ids(self):
        split = sample.Split(
            train=(self.doc("b"), self.doc("a"), self.doc("a")),
            validation=(self.doc("c"),),
            test=(),
        )
        assert split.index() == {
            "train": ("a", "b"),
            "validation": ("c",),
            "test": (),
        }

    def test_a_dataset_hash_ignores_order(self):
        first, second = self.doc("a", "x"), self.doc("b", "y")
        forward = dataset.Dataset(samples=(first, second))
        assert dataset.Dataset(samples=(second, first)).digest == forward.digest
        expected = hashlib.sha256(
            "\n".join(
                sorted(
                    [f"a\0{first.content_hash}", f"b\0{second.content_hash}"]
                )
            ).encode()
        ).hexdigest()
        assert forward.digest == expected

    def test_a_dataset_rejects_empty_and_foreign_samples(self):
        with pytest.raises(DocumentError, match="at least one sample"):
            dataset.Dataset(samples=())
        with pytest.raises(errors.KindError, match="only Sample"):
            dataset.Dataset(samples=("x",))

    def test_duplicate_groups_are_sorted_and_need_two_members(self):
        data = dataset.Dataset(
            samples=(
                self.doc("c", "x"),
                self.doc("a", "x"),
                self.doc("b", "y"),
                self.doc("d", "z"),
            )
        )
        assert data.group() == (("a", "c"),)
        assert len(data.profile(tokens=1)) == 4

    def test_split_keeps_each_document_in_one_partition(self):
        samples = tuple(self.doc(f"d{i % 5}", f"c{i}") for i in range(10))
        data = dataset.Dataset(samples=samples)
        split = data.split(0.2, 0.2, seed=1)
        ids = split.index()
        assert (
            len(ids["train"]),
            len(ids["validation"]),
            len(ids["test"]),
        ) == (
            3,
            1,
            1,
        )
        assert len(split.train) == 6
        assert data.split(0.2, 0.2, seed=1) == split
        with pytest.raises(errors.InputError, match="test_fraction"):
            data.split(0.0, 1.0)

    def test_curate_counts_formats_labels_layouts_and_traceability(self):
        data = dataset.Dataset(
            samples=(
                self.doc(
                    "a",
                    "hello there",
                    label="x",
                    layout=self.layout(0.4, kind="table"),
                    uri="u",
                    digest=DIGEST,
                ),
                self.doc(
                    "b", "bonjour", format="markdown", layout=self.layout(0.8)
                ),
                self.doc("c", "plain words"),
            )
        )
        report = data.curate()
        assert report.samples == 3
        assert report.documents == 3
        assert report.format_counts == {"markdown": 1, "text": 2}
        assert report.label_counts == {"str:x": 1, "unlabeled": 2}
        assert report.language_counts == {"en": 3}
        assert report.layout_coverage == pytest.approx(2 / 3)
        assert report.layout_element_count == 2
        assert report.tables == 1
        assert report.ocr_confidence_min == 0.4
        assert report.ocr_confidence_max == 0.8
        assert report.traceability == pytest.approx(1 / 3)
        assert report.citations == 1
        assert [f.identifier for f in report.risk_findings] == [
            "risk.mixed-label-state"
        ]
        with pytest.raises(errors.InputError, match="curation bounds"):
            data.curate(characters=0)
        with pytest.raises(errors.InputError, match="curation bounds"):
            data.curate(tokens=0)

    def test_curate_blocks_sensitive_content_and_conflicting_duplicates(self):
        data = dataset.Dataset(
            samples=(
                self.doc("a", "mail me at a@b.com", label=1),
                self.doc("b", "mail me at a@b.com", label=2),
            )
        )
        report = data.curate()
        names = [f.identifier for f in report.risk_findings]
        assert names == [
            "risk.document-sensitive-content",
            "risk.conflicting-duplicate-labels",
        ]
        assert report.risk_findings[0].evidence == {
            "match_counts": {"email": 2}
        }
        assert report.risk_findings[0].scope == {"document_ids": ["a", "b"]}
        assert report.risk_findings[1].evidence == {
            "labels": ["int:1", "int:2"]
        }
        assert all(f.blocking for f in report.risk_findings)
        assert report.sensitive_match_counts == {"email": 2}
        quality = [f.identifier for f in report.quality_findings]
        assert quality == ["quality.duplicate-document-content"]

    def test_inspect_lists_quality_findings_in_order(self):
        data = dataset.Dataset(
            samples=(
                self.doc("a", "1234 5678", layout=self.layout(), uri="u"),
                self.doc("b", "one two three"),
            )
        )
        findings = data.curate(tokens=2).quality_findings
        assert [f.identifier for f in findings] == [
            "quality.document-ocr-confidence-missing",
            "quality.profile-truncated",
            "quality.unknown-language",
            "quality.document-source-traceability-incomplete",
        ]
        assert findings[1].evidence == {
            "max_characters": 100_000,
            "max_tokens": 2,
        }
        assert findings[1].scope == {"document_ids": ["b"]}
        assert findings[1].severity == self.data_severity("INFO")
        assert findings[2].evidence == {"count": 1}

    @staticmethod
    def data_severity(name):
        return getattr(data.Severity, name)

    def test_review_flaw_builds_an_open_finding(self):
        finding = review.Review.flaw(
            "x", data.Severity.ERROR, {"a": 1}, {"b": 2}, "fix", True
        )
        assert finding.rule == "document-curation.v1"
        assert finding.owner == "data-curation"
        assert finding.confidence == 1.0
        assert finding.reviewer is None
        assert finding.disposition == data.Disposition.OPEN
        assert finding.blocking

    def test_legibility_and_traceability_stay_quiet_when_complete(self):
        legible = dataset.Dataset(
            samples=(self.doc("a", layout=self.layout(0.5)),)
        )
        assert legible.legibility() == []
        assert dataset.Dataset(samples=(self.doc("a"),)).legibility() == []
        complete = self.doc("a", uri="u", digest=DIGEST)
        assert (
            dataset.Dataset(samples=(complete, self.doc("b"))).traceability()
            == []
        )
        half = self.doc("c", digest=DIGEST)
        findings = dataset.Dataset(samples=(half,)).traceability()
        assert findings[0].evidence == {"sample_count": 1}

    def test_layering_summarises_providers_and_confidence(self):
        summary = dataset.Dataset(
            samples=(
                self.doc("a", layout=self.layout(0.3, provider="z")),
                self.doc("b", layout=self.layout(provider="a")),
            )
        ).layering()
        assert summary == review.Layering(
            layout_providers=("a", "z"),
            layout_element_count=2,
            tables=0,
            ocr_confidence_min=0.3,
            ocr_confidence_max=0.3,
        )
        empty = dataset.Dataset(samples=(self.doc("a"),)).layering()
        assert empty.ocr_confidence_min is None
        assert empty.ocr_confidence_max is None

    def test_sensitivity_counts_matches_per_document(self):
        data = dataset.Dataset(
            samples=(
                self.doc("a", "call 555-123-4567 or 555-123-4568"),
                self.doc("b", "clean"),
            )
        )
        counts, documents = data.sensitivity()
        assert dict(counts) == {"phone": 2}
        assert documents == ["a"]

    def test_slurp_enforces_the_size_limit(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_bytes(b"abcd")
        assert reader.Reader(limit=4).slurp(path) == b"abcd"
        with pytest.raises(DocumentError) as raised:
            reader.Reader(limit=3).slurp(path)
        assert raised.value.details["actual_bytes"] == 4
        assert raised.value.details["code"] == "size_limit"

    def test_a_reader_needs_a_positive_limit(self):
        with pytest.raises(errors.InputError, match="limit"):
            reader.Reader(limit=0)
        assert reader.Reader(limit=1).limit == 1

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("a.md", Format.MARKDOWN),
            ("a.MARKDOWN", Format.MARKDOWN),
            ("a.pdf", Format.PDF),
            ("a.txt", Format.TEXT),
            ("a.text", Format.TEXT),
            ("a", Format.TEXT),
        ],
    )
    def test_sniff_reads_the_suffix(self, name, expected):
        assert reader.Reader().sniff(name) is expected

    def test_sniff_prefers_an_explicit_format_and_rejects_unknown_suffixes(
        self,
    ):
        assert reader.Reader().sniff("a.pdf", "markdown") is Format.MARKDOWN
        with pytest.raises(DocumentError, match="unsupported document suffix"):
            reader.Reader().sniff("a.docx")

    def test_load_reads_bytes_with_a_fingerprint_identity(self):
        built = reader.Reader().load(b"hello", label="x")
        digest = hashlib.sha256(b"hello").hexdigest()
        assert built.identifier == f"document-{digest[:16]}"
        assert built.uri == "memory://"
        assert built.digest == digest
        assert built.format is Format.TEXT
        assert built.label == "x"
        assert reader.Reader().load(b"hi", identifier="k").identifier == "k"

    def test_load_reads_a_file_and_names_it(self, tmp_path):
        path = tmp_path / "note.md"
        path.write_text("# Hi\nthere", encoding="utf-8")
        built = reader.Reader().load(path)
        assert built.identifier == "note.md"
        assert built.format is Format.MARKDOWN
        assert built.uri == path.resolve().as_uri()
        with pytest.raises(DocumentError, match="not found"):
            reader.Reader().load(tmp_path / "missing.txt")
        with pytest.raises(DocumentError, match="not found"):
            reader.Reader().load(tmp_path)

    def test_load_enforces_the_byte_limit(self):
        with pytest.raises(DocumentError) as raised:
            reader.Reader(limit=3).load(b"abcd")
        assert raised.value.details == {
            "code": "size_limit",
            "actual_bytes": 4,
            "max_bytes": 3,
        }
        assert reader.Reader(limit=4).load(b"abcd").size == 4

    def test_unicode_reports_the_malformed_range(self):
        with pytest.raises(DocumentError) as raised:
            reader.Reader().unicode(b"ab\xffcd", "d")
        assert raised.value.details == {
            "code": "invalid_encoding",
            "document_id": "d",
            "encoding": "utf-8",
            "start": 2,
            "end": 3,
        }

    def test_extract_joins_pdf_pages_with_form_feeds(self):
        pdf = reader.Reader(pdf=lambda raw: ["one", "two"])
        built = pdf.load(b"%PDF", kind="pdf")
        assert built.content == "one\ftwo"
        assert [s.page_number for s in built.provenance] == [1, 2]
        with pytest.raises(DependencyError, match="optional document parser"):
            reader.Reader().extract(b"%PDF")

    def test_extract_maps_parser_failures(self):
        def missing(raw):
            raise ImportError(raw)

        def broken(raw):
            raise RuntimeError(raw)

        with pytest.raises(DependencyError) as raised:
            reader.Reader(pdf=missing).extract(b"x")
        assert raised.value.details["dependency"] == "pypdf"
        with pytest.raises(DocumentError, match="could not decode"):
            reader.Reader(pdf=broken).extract(b"x")
        with pytest.raises(DocumentError, match="no valid page text"):
            reader.Reader(pdf=lambda raw: []).extract(b"x")
        with pytest.raises(DocumentError, match="no valid page text"):
            reader.Reader(pdf=lambda raw: ["a", 1]).extract(b"x")

    def test_overlay_runs_the_layout_callback(self):
        found = self.layout(end=2)
        calls = []

        def capture(raw, identifier, kind):
            calls.append((raw, identifier, kind))
            return found

        built = reader.Reader(reader=capture).load(b"hi", identifier="d")
        assert built.layout is found
        assert calls == [(b"hi", "d", Format.TEXT)]
        given = self.layout(end=1)
        kept = reader.Reader(reader=capture).load(b"hi", layout=given)
        assert kept.layout is given
        assert reader.Reader().overlay(b"x", "d", Format.TEXT) is None
        none = reader.Reader(reader=lambda *a: None)
        assert none.overlay(b"x", "d", Format.TEXT) is None

    def test_overlay_maps_callback_failures(self):
        def missing(*arguments):
            raise ImportError

        def broken(*arguments):
            raise RuntimeError

        with pytest.raises(DependencyError, match="layout extraction"):
            reader.Reader(reader=missing).overlay(b"x", "d", Format.TEXT)
        with pytest.raises(DocumentError, match="could not decode"):
            reader.Reader(reader=broken).overlay(b"x", "d", Format.TEXT)
        with pytest.raises(DocumentError, match="invalid contract"):
            reader.Reader(reader=lambda *a: "x").overlay(b"x", "d", Format.TEXT)

    def test_fingerprint_uses_the_file_name_or_a_digest(self, tmp_path):
        assert reader.Reader().fingerprint(b"x", tmp_path / "f.txt") == "f.txt"
        assert reader.Reader().fingerprint(b"x", None) == (
            f"document-{hashlib.sha256(b'x').hexdigest()[:16]}"
        )
