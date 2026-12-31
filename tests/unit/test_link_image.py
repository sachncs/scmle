"""Image curation blocks sensitive EXIF metadata until disposed (C12 link)."""

import dataclasses
import io

import pytest

from scmle.contracts import data
from scmle.data.modalities import curation
from scmle.data.modalities import image
from scmle.data.modalities.image import survey

FINDING = "risk.image-sensitive-metadata"
SAFE = (
    data.Disposition.RESOLVED,
    data.Disposition.WAIVED,
    data.Disposition.FALSE_POSITIVE,
)


class TestLinkImage:
    """The link image tests."""

    @staticmethod
    def reviewed(report, disposition):
        return dataclasses.replace(
            report,
            risk_findings=tuple(
                dataclasses.replace(f, disposition=disposition)
                if f.identifier == FINDING
                else f
                for f in report.risk_findings
            ),
        )

    def test_sensitive_metadata_holds_release_until_a_reviewer_disposes_of_it(
        self,
    ):
        # Enforces website/src/pages/docs/api.astro:166.
        # Needs no Pillow: the decision on fields the decoder found. Reading
        # the fields from EXIF is the next test, which needs Pillow.
        report = curation.Curation(
            modality="image",
            dataset_hash="0" * 64,
            samples=1,
            profile={},
            risk_findings=tuple(
                survey.Survey.hazards((), ["artist", "gps_info"], {"red": 1})
            ),
        )
        assert [f.identifier for f in report.blockers] == [FINDING]
        assert report.release is False
        for safe in SAFE:
            assert self.reviewed(report, safe).release is True
        assert self.reviewed(report, data.Disposition.ACCEPTED).release is False

    def test_exif_gps_and_author_fields_are_found(self):
        pillow = pytest.importorskip("PIL.Image")
        canvas = pillow.new("RGB", (4, 3), (10, 20, 30))
        exif = pillow.Exif()
        exif[34853] = {}
        exif[315] = "annotator"
        output = io.BytesIO()
        canvas.save(output, format="JPEG", exif=exif)
        sample = image.Sample.parse(
            output.getvalue(), "private.jpg", label="red"
        )
        report = image.Dataset(samples=(sample,)).curate()
        assert report.profile["sensitive_metadata"] == ["artist", "gps_info"]
        assert FINDING in {f.identifier for f in report.blockers}
