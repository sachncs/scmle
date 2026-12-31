"""Overidentification tests for several instruments (Sargan and Hansen J)."""

import numpy
import pytest

from scmle.causal.identification import overid


class TestIdentificationOverid:
    """The identification overid tests."""

    @staticmethod
    def world(seed, n=500, k=3, direct=0.0, controls=False, heavy=False):
        rng = numpy.random.default_rng(seed)
        z = rng.standard_normal((n, k))
        u = rng.standard_normal(n)
        d = z @ numpy.full(k, 0.5) + u + rng.standard_normal(n)
        noise = rng.standard_normal(n)
        if heavy:
            noise = noise * (0.5 + numpy.abs(z[:, 0]))
        y = 1.0 * d + 0.8 * u + direct * z[:, k - 1] + noise
        w = rng.standard_normal((n, 2)) if controls else None
        return y, d, z, w

    def test_valid_instruments_are_rejected_at_most_at_the_level(self):
        # Pre-registered before the first run: over 1000 worlds with three valid
        # instruments the false-alarm rate of each test stays within three
        # standard errors of 0.05.
        worlds = 1000
        bound = 0.05 + 3 * numpy.sqrt(0.05 * 0.95 / worlds)
        sargan = hansen = 0
        for seed in range(worlds):
            y, d, z, ignored = self.world(seed)
            sargan += (
                overid.Instruments.prepare(y, d, z).sargan()["p_value"] <= 0.05
            )
            hansen += (
                overid.Instruments.prepare(y, d, z).hansen()["p_value"] <= 0.05
            )
        assert sargan / worlds <= bound
        assert hansen / worlds <= bound

    def test_an_instrument_with_a_direct_effect_is_detected(self):
        # Pre-registered: at least 80 percent of 300 worlds in which one of three
        # instruments moves the outcome directly (0.5 per unit).
        found_s = found_h = 0
        for seed in range(300):
            y, d, z, ignored = self.world(seed, direct=0.5)
            found_s += (
                overid.Instruments.prepare(y, d, z).sargan()["p_value"] <= 0.05
            )
            found_h += (
                overid.Instruments.prepare(y, d, z).hansen()["p_value"] <= 0.05
            )
        assert found_s / 300 >= 0.80
        assert found_h / 300 >= 0.80

    def test_the_robust_test_keeps_its_size_under_heteroskedasticity(self):
        worlds = 600
        hits = sum(
            overid.Instruments.prepare(
                *self.world(seed, heavy=True)[:3]
            ).hansen()["p_value"]
            <= 0.05
            for seed in range(worlds)
        )
        assert hits / worlds <= 0.05 + 3 * numpy.sqrt(0.05 * 0.95 / worlds)

    def test_controls_are_partialled_out(self):
        y, d, z, w = self.world(3, controls=True)
        with_controls = overid.Instruments.prepare(y, d, z, w).sargan()
        assert with_controls["degrees_of_freedom"] == 2
        assert 0.0 <= with_controls["p_value"] <= 1.0

    def test_one_instrument_cannot_be_tested(self):
        y, d, z, ignored = self.world(1, k=1)
        prepared = overid.Instruments.prepare(y, d, z)
        for test in (overid.Instruments.sargan, overid.Instruments.hansen):
            found = test(prepared)
            assert (
                found["p_value"] is None and found["status"] == "not_testable"
            )

    def test_the_result_says_what_a_pass_does_not_show(self):
        y, d, z, ignored = self.world(2)
        found = overid.Instruments.prepare(y, d, z).sargan()
        assert found["status"] == "described"
        assert "does not show" in found["note"]
        assert found["degrees_of_freedom"] == 2 and found["statistic"] >= 0.0

    def test_inputs_are_checked(self):
        y, d, z, ignored = self.world(4)
        with pytest.raises(ValueError):
            overid.Instruments.prepare(y[:-1], d, z).sargan()
        with pytest.raises(ValueError):
            overid.Instruments.prepare(y, d, z[:-1]).hansen()
