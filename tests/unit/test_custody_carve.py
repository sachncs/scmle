"""Carving the confirmation set out of the development rows."""

import numpy
import pytest
from sklearn import model_selection

from scmle.assurance.custody import carve
from scmle.contracts import errors

CH, DH = "c" * 64, "d" * 64


class TestCustodyCarve:
    """The custody carve tests."""

    @staticmethod
    def folds_for(n, k=4):
        kfold = model_selection.KFold(k, shuffle=True, random_state=0)
        return [(a, b) for a, b in kfold.split(numpy.arange(n))]

    @staticmethod
    def run(n=400, fraction=0.25, seed=1, dev_ids=None, **kwargs):
        ids = numpy.arange(n) if dev_ids is None else dev_ids
        return carve.Carve.divide(
            ids,
            TestCustodyCarve.folds_for(len(ids)),
            fraction=fraction,
            seed=seed,
            charter=CH,
            data=DH,
            **kwargs,
        )

    @staticmethod
    def sets(result):
        return (
            set(result.exploration.tolist()),
            set(result.confirmation.tolist()),
            set(result.embargo.tolist()),
        )

    def test_sets_partition_the_development_rows(self):
        dev = numpy.arange(1000, 1400)
        x, c, e = self.sets(self.run(dev_ids=dev))
        assert x | c | e == set(dev.tolist())
        assert not (x & c) and not (x & e) and not (c & e)

    def test_confirmation_size_is_close_to_the_fraction(self):
        result = self.run(n=1000, fraction=0.2)
        assert abs(len(result.confirmation) - 200) <= 10

    def test_the_carve_is_a_pure_function_of_its_inputs(self):
        first, second = self.run(), self.run()
        assert numpy.array_equal(first.confirmation, second.confirmation)
        assert not numpy.array_equal(
            first.confirmation, self.run(seed=2).confirmation
        )
        other_charter = carve.Carve.divide(
            numpy.arange(400),
            self.folds_for(400),
            fraction=0.25,
            seed=1,
            charter="e" * 64,
            data=DH,
        )
        assert not numpy.array_equal(
            first.confirmation, other_charter.confirmation
        )

    def test_groups_never_straddle_exploration_and_confirmation(self):
        rng = numpy.random.default_rng(3)
        groups = rng.integers(0, 60, 600)
        result = self.run(n=600, groups=groups)
        x_groups = set(groups[result.exploration])
        c_groups = set(groups[result.confirmation])
        assert x_groups.isdisjoint(c_groups)
        assert len(result.confirmation) > 0

    def test_duplicate_rows_stay_together(self):
        n = 400
        duplicates = numpy.full(n, -1)
        for index in range(0, 200, 2):
            duplicates[index] = duplicates[index + 1] = index
        result = self.run(n=n, duplicates=duplicates)
        for index in range(0, 200, 2):
            pair = {index, index + 1}
            assert pair <= set(result.confirmation.tolist()) or pair <= set(
                result.exploration.tolist()
            )

    def test_groups_and_duplicates_merge_into_one_unit(self):
        n = 300
        groups = numpy.repeat(numpy.arange(100), 3)
        duplicates = numpy.full(n, -1)
        duplicates[0] = duplicates[100] = 0  # joins group 0 with group 33
        result = self.run(n=n, groups=groups, duplicates=duplicates)
        c = set(result.confirmation.tolist())
        assert (0 in c) == (100 in c)
        assert ({0, 1, 2} <= c) == (0 in c)

    def test_classes_are_represented_in_confirmation(self):
        rng = numpy.random.default_rng(4)
        labels = (rng.random(800) < 0.1).astype(int)
        result = self.run(n=800, labels=labels)
        c_labels = labels[result.confirmation]
        assert 0 < c_labels.mean() < 0.2
        assert abs(c_labels.mean() - labels.mean()) < 0.05

    def test_temporal_carve_uses_blocks_with_an_embargo(self):
        n = 600
        times = numpy.arange(n)
        result = self.run(n=n, times=times, embargo=6)
        c = numpy.sort(result.confirmation)
        x = result.exploration
        assert len(c) > 0
        # No exploration row lies within 6 positions of a confirmation row.
        nearest = numpy.abs(x[:, None] - c[None, :]).min(axis=1)
        assert nearest.min() > 6
        # Every row near a confirmation block is in the embargo set.
        assert len(result.embargo) > 0
        # Confirmation is contiguous blocks, not scattered rows.
        breaks = int((numpy.diff(c) > 1).sum())
        assert breaks < len(c) / 10

    def test_temporal_carve_with_groups_never_shares_a_group(self):
        n = 600
        groups = numpy.arange(n) // 6
        result = self.run(n=n, times=numpy.arange(n), embargo=2, groups=groups)
        assert set(groups[result.exploration]).isdisjoint(
            groups[result.confirmation]
        )

    def test_folds_are_restricted_to_exploration_rows(self):
        result = self.run(n=400)
        size = len(result.exploration)
        assert len(result.folds) == 4
        val = numpy.sort(numpy.concatenate([pair[1] for pair in result.folds]))
        assert numpy.array_equal(val, numpy.arange(size))
        for fit, held in result.folds:
            assert set(fit.tolist()).isdisjoint(held.tolist())
            assert fit.max() < size and held.max() < size

    def test_restricting_folds_rejects_an_empty_validation_fold(self):
        folds = [(numpy.array([0, 1]), numpy.array([2, 3]))]
        with pytest.raises(errors.ConfigError, match="validation fold"):
            carve.Carve.restrict(folds, numpy.arange(4), numpy.array([0, 1]))

    def test_zero_fraction_is_refused_and_one_row_per_unit_is_not_required(
        self,
    ):
        with pytest.raises(ValueError, match="fraction"):
            self.run(fraction=0.0)
        with pytest.raises(ValueError, match="fraction"):
            self.run(fraction=0.9)

    def test_a_single_unit_cannot_be_carved_out(self):
        result = self.run(n=50, groups=numpy.zeros(50, dtype=int))
        assert len(result.confirmation) == 0
        assert any("unit" in note for note in result.notes)

    def test_regression_small_temporal_carve_refuses_explicitly(self):
        """Found by Hypothesis: 60 rows, fraction 0.5, time blocks, embargo 5.

        Two 20-row blocks plus their embargo remove every row of one validation
        fold, so the carve must refuse instead of returning an unusable fold.
        """
        dev = numpy.arange(60) + 7
        folds = list(
            model_selection.KFold(3, shuffle=True, random_state=0).split(dev)
        )
        with pytest.raises(errors.ConfigError, match="validation fold"):
            carve.Carve.divide(
                dev,
                folds,
                fraction=0.5,
                seed=0,
                charter="a" * 64,
                data="b" * 64,
                times=numpy.arange(60),
                embargo=5,
            )

    @staticmethod
    def ar1(size, phi, seed=0):
        rng = numpy.random.default_rng(seed)
        noise = rng.normal(size=size)
        out = numpy.zeros(size)
        for i in range(1, size):
            out[i] = phi * out[i - 1] + noise[i]
        return out

    def test_the_autocorrelation_matches_a_direct_computation(self):
        values = numpy.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.0, 8.0])
        centred = values - values.mean()
        expected = [
            sum(centred[: len(centred) - k] * centred[k:]) / sum(centred**2)
            for k in (1, 2, 3)
        ]
        assert numpy.allclose(
            carve.Dependence(values=values).autocorrelation(3), expected
        )
        assert numpy.allclose(
            carve.Dependence(values=numpy.ones(10)).autocorrelation(3), 0.0
        )

    def test_white_noise_measures_no_embargo(self):
        assert (
            carve.Dependence(values=self.ar1(2000, 0.0, seed=1)).embargo() == 0
        )

    def test_a_persistent_series_needs_a_longer_embargo_than_a_weak_one(self):
        weak = carve.Dependence(values=self.ar1(4000, 0.3, seed=2)).embargo()
        strong = carve.Dependence(values=self.ar1(4000, 0.9, seed=2)).embargo()
        assert 1 <= weak < strong

    def test_an_ar1_embargo_is_near_the_lag_where_phi_k_meets_the_band(self):
        # phi**k drops inside 1.96/sqrt(n) at k = log(band)/log(phi).
        size, phi = 4000, 0.8
        band = 1.96 / numpy.sqrt(size)
        expected = numpy.log(band) / numpy.log(phi)
        measured = carve.Dependence(
            values=self.ar1(size, phi, seed=3)
        ).embargo()
        assert abs(measured - expected) <= 8

    def test_short_and_constant_series_measure_zero(self):
        assert carve.Dependence(values=numpy.arange(7.0)).embargo() == 0
        assert carve.Dependence(values=numpy.ones(100)).embargo() == 0

    def test_a_trend_never_falls_inside_the_band_and_is_capped(self):
        assert carve.Dependence(values=numpy.arange(400.0)).embargo() == 100
        assert (
            carve.Dependence(values=numpy.arange(400.0)).embargo(limit=10) == 10
        )

    def test_an_embargo_longer_than_half_the_series_still_masks_by_position(
        self,
    ):
        in_c = numpy.zeros(10, dtype=bool)
        in_c[0] = True

        mask = carve.Times.quarantine(in_c, numpy.arange(10), 7)

        assert mask.tolist() == [False] + [True] * 7 + [False] * 2

    def test_an_explicit_zero_max_lag_gives_a_zero_embargo(self):
        values = numpy.cumsum(numpy.random.default_rng(0).normal(size=400))

        assert carve.Dependence(values=values).embargo() > 0
        assert carve.Dependence(values=values).embargo(limit=0) == 0
