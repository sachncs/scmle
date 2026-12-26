"""Boosted early stopping only when a stratified holdout can be drawn."""

import numpy
import pytest

from scmle.models.sklearn import classical


class TestHoldout:
    """`Boosted.admits` and the fits it guards (plan/claims/c3.md, R2)."""

    def table(
        self, counts: tuple[int, ...]
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Features and labels with `counts[k]` rows of class `k`."""
        rng = numpy.random.default_rng(0)
        labels = numpy.repeat(numpy.arange(len(counts)), counts)
        features = rng.standard_normal((labels.size, 3)) + labels[:, None]
        return features, labels

    def test_thirty_rows_of_four_classes_fit_without_stopping(self) -> None:
        # ceil(0.1 * 30) = 3 held-out rows cannot hold 4 classes; this is
        # the ValueError behind the 11 crashed null tasks.
        features, labels = self.table((12, 9, 6, 3))
        model = classical.Boosted(**classical.STOPPING, random_state=0)
        model.fit(features, labels)
        assert model.stopped_ is False
        assert model.get_params()["early_stopping"] is True
        assert model.predict_proba(features).shape == (30, 4)

    def test_eleven_classes_need_enough_rows_on_both_sides(self) -> None:
        model = classical.Boosted(**classical.STOPPING)
        small = numpy.repeat(numpy.arange(11), 9)
        large = numpy.repeat(numpy.arange(11), 10)
        assert model.admits(small) is False
        assert model.admits(large) is True

    def test_the_remainder_must_hold_every_class(self) -> None:
        model = classical.Boosted().set_params(
            early_stopping=True, validation_fraction=0.9
        )
        labels = numpy.repeat(numpy.arange(3), 4)
        # ceil(0.9 * 12) = 11 held out leaves 1 row for 3 classes.
        assert model.admits(labels) is False

    def test_an_integer_holdout_is_a_row_count(self) -> None:
        model = classical.Boosted().set_params(
            early_stopping=True, validation_fraction=2
        )
        assert model.admits(numpy.repeat(numpy.arange(3), 5)) is False
        model = classical.Boosted().set_params(
            early_stopping=True, validation_fraction=3
        )
        assert model.admits(numpy.repeat(numpy.arange(3), 5)) is True

    def test_no_holdout_checks_only_the_rarest_class(self) -> None:
        model = classical.Boosted().set_params(
            early_stopping=True, validation_fraction=None
        )
        assert model.admits(numpy.array([0, 0, 1, 1])) is True
        assert model.admits(numpy.array([0, 0, 1])) is False

    @pytest.mark.parametrize("rows", [40, 200])
    def test_a_table_that_admits_a_holdout_stops_early(self, rows: int) -> None:
        features, labels = self.table((rows // 4,) * 4)
        model = classical.Boosted(**classical.STOPPING, random_state=0)
        model.fit(features, labels)
        assert model.stopped_ is True
