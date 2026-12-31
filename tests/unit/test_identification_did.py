"""Difference in differences: hand-computed cells, coverage, sensitivity."""

import numpy
import pandas
import pytest
from scipy import stats

from benchmarks.evidence import worlds
from scmle.causal.identification import did


class IdentificationDid:
    """Fixtures and helpers the identification did tests share."""

    @staticmethod
    def panel(
        seed: int,
        n_treated: int = 150,
        n_never: int = 150,
        periods: int = 6,
        adopt: int = 3,
        tau: float = 1.5,
        drift: float = 0.0,
        second: bool = False,
    ) -> pandas.DataFrame:
        """Linear differential trend `drift` per period, effect `tau` after."""
        rng = numpy.random.default_rng(seed)
        rows = []
        groups = [(adopt, n_treated)] + (
            [(adopt + 1, n_treated)] if second else []
        )
        units = [(g, n) for g, n in groups] + [(None, n_never)]
        first = 0
        for g, n in units:
            for unit_row in range(n):
                uid = first + unit_row
                level = rng.normal()
                for t in range(periods):
                    y = level + 0.3 * t + rng.normal(scale=0.7)
                    if g is not None:
                        y += drift * t
                        if t >= g:
                            y += tau
                    rows.append((uid, t, g if g is not None else numpy.nan, y))
            first += n
        return pandas.DataFrame(rows, columns=["id", "t", "g", "y"])


class TestIdentificationDid:
    """The identification did tests."""

    def test_a_hand_computed_three_period_panel(self):
        rows = []
        # treated units 0, 1 adopt at t = 2; never-treated units 2, 3.
        outcomes = {
            0: [1.0, 2.0, 6.0],
            1: [3.0, 4.0, 8.0],
            2: [0.0, 1.0, 2.0],
            3: [2.0, 3.0, 3.0],
        }
        for unit, values in outcomes.items():
            for t, y in enumerate(values):
                rows.append((unit, t, 2.0 if unit < 2 else numpy.nan, y))
        frame = pandas.DataFrame(rows, columns=["id", "t", "g", "y"])
        out = did.Estimate.fit(frame, "id", "t", "g", "y")
        # treated change t1 -> t2: (4, 4) mean 4; control (1, 0) mean 0.5.
        assert out.estimate == pytest.approx(3.5)
        # pre-period t0 vs base t1: treated (1, 1) mean 1; control (1, 1) mean 1.
        k = out.events.index(-2)
        assert out.coefficients[k] == pytest.approx(0.0)
        assert out.groups == {"2.0": 2} and out.untreated == 2
        # variance: treated deltas (4, 4) -> 0; control deltas (1, 0) -> 0.5/2.
        assert out.se == pytest.approx(numpy.sqrt(0.5 / 2))

    def test_the_effect_is_recovered_and_the_interval_covers(self):
        hits = 0
        for seed in range(60):
            out = did.Estimate.fit(
                IdentificationDid.panel(seed), "id", "t", "g", "y"
            )
            hits += out.low <= 1.5 <= out.high
        assert hits >= 52

    def test_event_study_pre_coefficients_are_zero_under_parallel_trends(self):
        out = did.Estimate.fit(
            IdentificationDid.panel(1, n_treated=400, n_never=400),
            "id",
            "t",
            "g",
            "y",
        )
        pre = [
            c
            for e, c in zip(out.events, out.coefficients, strict=True)
            if e < 0
        ]
        post = [
            c
            for e, c in zip(out.events, out.coefficients, strict=True)
            if e >= 0
        ]
        assert max(abs(c) for c in pre) < 0.25
        assert min(post) > 1.0
        assert out.pretrend is not None and out.pretrend > 0.001

    def test_a_trend_violation_biases_the_estimate_and_sensitivity_covers_it(
        self,
    ):
        out = did.Estimate.fit(
            IdentificationDid.panel(2, n_treated=800, n_never=800, drift=0.2),
            "id",
            "t",
            "g",
            "y",
        )
        assert not out.low <= 1.5 <= out.high
        low, high = out.sensitivity(1.0)
        assert low <= 1.5 <= high
        assert out.breakdown() is not None
        assert out.sensitivity(0.0) == (out.low, out.high)

    def test_staggered_adoption_uses_only_never_treated_controls(self):
        out = did.Estimate.fit(
            IdentificationDid.panel(3, n_treated=200, n_never=300, second=True),
            "id",
            "t",
            "g",
            "y",
        )
        assert set(out.groups) == {"3.0", "4.0"}
        assert out.low < 1.5 < out.high

    def test_sensitivity_needs_two_pre_periods(self):
        out = did.Estimate.fit(
            IdentificationDid.panel(4, adopt=1, periods=4), "id", "t", "g", "y"
        )
        assert out.drift is None and out.breakdown() is None
        with pytest.raises(ValueError, match="two pre-periods"):
            out.sensitivity(1.0)

    def test_unusable_panels_are_refused(self):
        frame = IdentificationDid.panel(5)
        with pytest.raises(ValueError, match="balanced"):
            did.Estimate.fit(frame.iloc[1:], "id", "t", "g", "y")
        with pytest.raises(ValueError, match="periods"):
            did.Estimate.fit(frame[frame["t"] < 2], "id", "t", "g", "y")
        with pytest.raises(ValueError, match="never-treated"):
            did.Estimate.fit(frame.dropna(subset=["g"]), "id", "t", "g", "y")
        bad = frame.copy()
        bad.loc[bad.index[0], "g"] = 5.0
        with pytest.raises(ValueError, match="constant"):
            did.Estimate.fit(bad, "id", "t", "g", "y")


class TestJoint:
    """The small-sample joint Wald test of the event-study coefficients."""

    # Trials of the calibration panel for the size check. At 1000 trials the
    # binomial standard error of a 0.05 rate is sqrt(0.05 * 0.95 / 1000) =
    # 0.0069, so the band below is the nominal rate plus or minus three
    # standard errors (two-sided chance under 0.003 of a false alarm); the
    # chi-square reference it replaces rejected at 0.092 on this panel (plan
    # claim C3 R7), six standard errors above the top of the band.
    TRIALS = 1000
    LOW = 0.05 - 3 * (0.05 * 0.95 / 1000) ** 0.5
    HIGH = 0.05 + 3 * (0.05 * 0.95 / 1000) ** 0.5

    def test_one_coefficient_is_the_welch_t_test(self):
        rng = numpy.random.default_rng(3)
        first = rng.normal(size=8)
        second = rng.normal(scale=2.0, size=13)
        shares = [
            (len(first) - 1.0, ((first.var(ddof=1) / len(first),),)),
            (len(second) - 1.0, ((second.var(ddof=1) / len(second),),)),
        ]
        joint = did.Joint(blocks=tuple(shares))
        gap = first.mean() - second.mean()
        welch = stats.ttest_ind(first, second, equal_var=False)
        assert joint.test([gap], [0]) == pytest.approx(welch.pvalue)

    def test_large_blocks_reach_the_chi_square_reference(self):
        share = ((1.0, 0.2), (0.2, 1.0))
        joint = did.Joint(blocks=((1e9, share),))
        gap = [1.5, -0.5]
        statistic = float(
            numpy.asarray(gap) @ numpy.linalg.inv(share) @ numpy.asarray(gap)
        )
        assert joint.test(gap, [0, 1]) == pytest.approx(
            stats.chi2.sf(statistic, 2), rel=1e-6
        )

    def test_too_few_units_leave_no_test(self):
        share = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4)
        )
        assert (
            did.Joint(blocks=((2.0, share),)).test([0.1] * 4, range(4)) is None
        )

    def test_the_joint_test_holds_its_size_on_the_calibration_panel(self):
        rng = numpy.random.default_rng(20261226)
        rejected = [
            worlds.effects(rng)["joint.rejected"]
            for ignored in range(self.TRIALS)
        ]
        assert self.LOW <= numpy.mean(rejected) <= self.HIGH

    def test_the_estimate_tests_its_own_coefficients(self):
        out = did.Estimate.fit(
            IdentificationDid.panel(4, second=True), "id", "t", "g", "y"
        )
        pre = [e for e in out.events if e < -1]
        assert out.joint([0.0] * len(pre), pre) == pytest.approx(out.pretrend)
