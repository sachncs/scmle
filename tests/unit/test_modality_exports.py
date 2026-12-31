"""Tests for the public data-foundation import surfaces."""

import scmle.data.modalities.document
import scmle.data.modalities.video
import scmle.data.readers.connectors


class TestModalityExports:
    """The modality exports tests."""

    def test_modality_and_connector_surfaces_are_public(self):
        assert scmle.data.modalities.document.Reader is not None
        assert scmle.data.modalities.video.Dataset is not None
        assert scmle.data.modalities.video.Dataset is not None
        assert scmle.data.readers.connectors.Adapter is not None
        assert scmle.data.readers.connectors.Filesystem is not None
        assert scmle.data.readers.connectors.Database is not None
