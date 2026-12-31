"""Data and modality statements of the site that no other test enforced."""

import pytest

from scmle.api import project
from scmle.contracts import data
from scmle.contracts import errors
from tests.unit.test_preparer_evidence import PreparerEvidence


class TestSiteData:
    """The site data tests."""

    @staticmethod
    def passport(adapter, **changes):
        """A manifest that matches the adapter unless a field is changed.

        Args:
            adapter: The adapter the manifest describes.
            **changes: Fields to replace (`modality`, `samples` or `digests`).

        Returns:
            The manifest.
        """
        fields = {
            "identifier": "document-dataset",
            "snapshot": "document-snapshot",
            "modality": "document",
            "task": "binary_classification",
            "samples": len(adapter.samples),
            "digests": {"content": adapter.digest},
            "source": data.Origin(
                owner="records-team", acquisition="export", license="internal"
            ),
        }
        return data.Passport(**(fields | changes))

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"modality": "image"}, "modality must match"),
            ({"digests": {"content": "0" * 64}}, "content_hash must match"),
            ({"samples": 1}, "sample_count must match"),
        ],
    )
    def test_a_modality_run_refuses_a_manifest_that_does_not_match_the_adapter(
        self, tmp_path, changes, message
    ):
        """A mismatched manifest stops the run before any package is written.

        Also enforces website/src/pages/docs/data.astro:198.
        Also enforces website/src/pages/docs/extensions.astro:155.
        """
        adapter = PreparerEvidence.document_adapter()
        run = project.Modality(
            adapter,
            "test-signing-key",
            experimental_opt_in=True,
            directory=tmp_path,
            manifest=self.passport(adapter, **changes),
        )
        with pytest.raises(errors.InputError, match=message):
            run.run()
        assert not run.destination.exists()
        assert not (tmp_path / "engine").exists()

    def test_image_evidence_says_it_is_not_saliency_or_localization(self):
        """The image baseline states that it is neither saliency nor location.

        Also enforces website/src/pages/docs/data.astro:348.
        Also enforces website/src/pages/docs/modalities.astro:143.
        Also enforces website/src/pages/docs/modalities.astro:128.
        """
        local = PreparerEvidence.explained(PreparerEvidence.image_adapter())
        limits = " ".join(local["limitations"])
        assert "not object localization or validated saliency" in limits
        assert local["feature_space_only"] is True
