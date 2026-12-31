"""Shift weights attached to a bundle: weighted intervals, refusal, tamper."""

import numpy
import pandas
import pytest
import support

from scmle.artifacts import bundle
import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.evaluation import shift_weights


class TestShiftWeightsBundle:
    """The shift weights bundle tests."""

    @staticmethod
    def world(rows, seed, centre=0.0):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(centre, 1.0, rows)
        return pandas.DataFrame({"x": x, "y": 2 * x + rng.normal(0, 0.5, rows)})

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return support.make_project(
            self.world(500, 0),
            "y",
            budget=300,
            directory=tmp_path_factory.mktemp("shift"),
        ).run()

    @staticmethod
    def calibration_rows(result):
        count = len(result.bundle.conformal.scores)
        return TestShiftWeightsBundle.world(count, 5)

    def test_rows_must_match_the_stored_scores(self, result):
        with pytest.raises(errors.ArtifactError, match="conformal scores"):
            result.bundle.tilt(self.world(10, 1), self.world(100, 2))

    def test_weighted_intervals_need_attached_weights(self, result):
        plain = scmle.artifacts.bundle.Bundle(
            result.bundle.pipeline, result.bundle.schema, result.bundle.info
        )
        with pytest.raises(errors.ArtifactError, match="conformal"):
            plain.interval(self.world(5, 3)[["x"]], shift=True)
        result.bundle.weights = None
        with pytest.raises(errors.ArtifactError, match="no shift weights"):
            result.bundle.interval(self.world(5, 3)[["x"]], shift=True)

    def test_a_mild_shift_gives_weighted_intervals_that_round_trip(
        self, result, tmp_path
    ):
        rows = self.calibration_rows(result)
        stored = result.bundle.tilt(
            rows[["x"]], self.world(400, 6, centre=0.3)[["x"]]
        )
        assert stored.columns == ("x",)
        fresh = self.world(1500, 7, centre=0.3)
        band = result.bundle.interval(fresh[["x"]], coverage=0.9, shift=True)
        covered = ((fresh.y >= band.lower) & (fresh.y <= band.upper)).mean()
        assert covered >= 0.85
        result.bundle.save(tmp_path / "copy")
        loaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "copy", trusted=True
        )
        pandas.testing.assert_frame_equal(
            loaded.interval(fresh[["x"]], coverage=0.9, shift=True), band
        )

    def test_a_changed_weights_file_is_refused(self, result, tmp_path):
        rows = self.calibration_rows(result)
        result.bundle.tilt(rows[["x"]], self.world(400, 6, centre=0.3)[["x"]])
        result.bundle.save(tmp_path / "copy")
        path = tmp_path / "copy" / bundle.SHIFT_WEIGHTS_FILE
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        with pytest.raises(errors.ArtifactError, match="shift weights"):
            scmle.artifacts.bundle.Bundle.load(tmp_path / "copy", trusted=True)

    def test_an_extreme_shift_is_refused_and_nothing_is_stored(self, result):
        result.bundle.weights = None
        rows = self.calibration_rows(result)
        with pytest.raises(shift_weights.RefusedError):
            result.bundle.tilt(
                rows[["x"]], self.world(400, 8, centre=6.0)[["x"]]
            )
        assert result.bundle.weights is None

    def test_residual_is_the_only_method_with_weights(self, result):
        with pytest.raises(errors.ArtifactError, match="residual"):
            result.bundle.interval(
                self.world(5, 3)[["x"]], method="quantile", shift=True
            )
