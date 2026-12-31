"""CV+ fold models are stored in the bundle, served, signed and checked."""

import numpy
import pandas
import pytest
import support

from scmle.artifacts import bundle
import scmle.artifacts.bundle
from scmle.contracts import errors


class TestCvPlusBundle:
    """The cv plus bundle tests."""

    @staticmethod
    def world(rows, seed):
        rng = numpy.random.default_rng(seed)
        x = rng.uniform(0, 10, rows)
        return pandas.DataFrame({"x": x, "y": 2 * x + rng.normal(0, 1, rows)})

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return support.make_project(
            self.world(400, 0),
            "y",
            budget=300,
            directory=tmp_path_factory.mktemp("cvplus"),
        ).run()

    def test_a_small_regression_run_stores_the_fold_models(self, result):
        ensemble = result.bundle.plus
        assert ensemble is not None
        assert len(ensemble.models) >= 2
        assert len(ensemble.residuals) == len(ensemble.folds)

    def test_cv_plus_intervals_cover_new_rows(self, result):
        fresh = self.world(2000, 1)
        band = result.bundle.interval(
            fresh[["x"]], coverage=0.9, method="cv_plus"
        )
        covered = ((fresh.y >= band.lower) & (fresh.y <= band.upper)).mean()
        assert covered >= 0.86

    def test_cv_plus_survives_saving_and_loading(self, result, tmp_path):
        grid = pandas.DataFrame({"x": [1.0, 5.0, 9.0]})
        expected = result.bundle.interval(grid, method="cv_plus")
        result.bundle.save(tmp_path / "copy")
        loaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "copy", trusted=True
        )
        pandas.testing.assert_frame_equal(
            loaded.interval(grid, method="cv_plus"), expected
        )

    def test_a_changed_fold_model_file_is_refused(self, result, tmp_path):
        result.bundle.save(tmp_path / "copy")
        path = tmp_path / "copy" / bundle.CV_PLUS_FILE
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        with pytest.raises(errors.ArtifactError, match="CV\\+ fold models"):
            scmle.artifacts.bundle.Bundle.load(tmp_path / "copy", trusted=True)

    def test_a_bundle_without_the_models_says_so(self, result):
        plain = scmle.artifacts.bundle.Bundle(
            result.bundle.pipeline, result.bundle.schema, result.bundle.info
        )
        with pytest.raises(errors.ArtifactError, match="no CV\\+ fold models"):
            plain.interval(pandas.DataFrame({"x": [1.0]}), method="cv_plus")
