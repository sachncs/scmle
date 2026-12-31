"""Prediction from saved bundles through `Bundle.load`."""

import numpy
import pytest
import support

import scmle.artifacts.bundle
from scmle.contracts import errors


class TestPredictApi:
    """The predict api tests."""

    def test_a_saved_bundle_predicts_without_the_project(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()
        result.bundle.save(tmp_path / "model")
        rows = binary_frame.drop(columns="y").head(10)

        labels = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "model", trusted=True
        ).predict(rows)

        numpy.testing.assert_array_equal(labels, result.bundle.predict(rows))
        model = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "model", trusted=True
        )
        assert model.info.version == result.bundle.info.version

    def test_loading_an_unsigned_bundle_needs_trust(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()
        result.bundle.save(tmp_path / "model")

        with pytest.raises(errors.ArtifactError):
            scmle.artifacts.bundle.Bundle.load(tmp_path / "model")
