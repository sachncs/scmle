"""The survival rule, the transformations and the curve test."""

import math

import numpy
import pytest
from scipy import stats

from scmle.assurance.charter import contracts
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import bivariate
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness import stability
from scmle.contracts import qualification

CHOICES = (
    contracts.Choice(
        name="imputation", options=("median", "complete_case"), default="median"
    ),
    contracts.Choice(
        name="outlier_rule",
        options=("none", "winsorize", "iqr_drop"),
        default="none",
    ),
    contracts.Choice(
        name="inclusion",
        options=("all", "first_half", "second_half"),
        default="all",
    ),
)


class TestRobustnessStability:
    """The robustness stability tests."""

    @staticmethod
    def grid(seed=0, size=18):
        return multiverse.Grid.universe(CHOICES, seed, size)

    @staticmethod
    def data(rows=300, beta=0.6, seed=0, missing=0.1):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        y = beta * x + rng.normal(size=rows)
        x[rng.random(rows) < missing] = numpy.nan
        return x, y

    @staticmethod
    def spec_of(**values):
        return multiverse.Specification(values=tuple(sorted(values.items())))

    def test_rank_effect_matches_scipy_spearman_and_the_ledger_statistic(self):
        x, y = self.data(seed=1, missing=0.0)
        assert stability.Pair.whole(x, y).rankcorr() == pytest.approx(
            stats.spearmanr(x, y).statistic
        )
        assert stability.Pair.whole(x, y).rankcorr() == pytest.approx(
            bivariate.Spearman().calculate(x, y).effect
        )

    def test_rank_effect_is_nan_when_undefined(self):
        pair = stability.Pair.whole(numpy.arange(5.0), numpy.arange(5.0))
        assert math.isnan(pair.rankcorr())
        pair = stability.Pair.whole(numpy.ones(20), numpy.arange(20.0))
        assert math.isnan(pair.rankcorr())

    def test_each_specification_does_what_it_says(self):
        x = numpy.array([1.0, 2.0, 3.0, 4.0, 100.0, numpy.nan, numpy.nan, 5.0])
        y = numpy.arange(8.0)

        def apply(**values):
            prepared = stability.Pair.whole(x, y).prepare(
                self.spec_of(**values)
            )
            return prepared.feature, prepared.target

        median_x = apply(imputation="median")[0]
        assert median_x[5] == numpy.median([1, 2, 3, 4, 100, 5])
        mean_x = apply(imputation="mean")[0]
        assert mean_x[5] == pytest.approx(numpy.mean([1, 2, 3, 4, 100, 5]))
        zero_x = apply(imputation="zero")[0]
        assert zero_x[5] == 0.0
        complete_x, complete_y = apply(imputation="complete_case")
        assert len(complete_x) == 6 and 5 not in complete_y
        clipped = apply(outlier_rule="winsorize", imputation="complete_case")[0]
        assert clipped.max() < 100.0
        dropped = apply(outlier_rule="iqr_drop", imputation="complete_case")[0]
        assert 100.0 not in dropped and len(dropped) == 5
        first_y = apply(inclusion="first_half")[1]
        assert set(first_y) == {0.0, 1.0, 2.0, 3.0}
        second_y = apply(inclusion="second_half")[1]
        assert set(second_y) == {4.0, 5.0, 6.0, 7.0}

    def test_inclusion_follows_the_original_positions_after_resampling(self):
        x = numpy.arange(10.0)
        y = numpy.arange(10.0)
        pick = numpy.array([9, 9, 1, 8, 0])
        pair = stability.Pair(
            feature=x[pick], target=y[pick], positions=pick, rows=10
        )
        kept = pair.prepare(self.spec_of(inclusion="first_half")).feature
        assert sorted(kept) == [0.0, 1.0]

    def test_a_missing_target_drops_the_row(self):
        x = numpy.arange(6.0)
        y = numpy.array([0.0, 1.0, numpy.nan, 3.0, 4.0, 5.0])
        kept = stability.Pair.whole(x, y).prepare(self.spec_of()).target
        assert len(kept) == 5

    def test_only_implemented_choices_and_options_are_run_and_the_rest_noted(
        self,
    ):
        declared = (
            contracts.Choice(
                name="imputation", options=("median", "mice"), default="median"
            ),
            contracts.Choice(
                name="encoding",
                options=("one_hot", "target"),
                default="one_hot",
            ),
            contracts.Choice(
                name="outlier_rule",
                options=("none", "robust_z"),
                default="robust_z",
            ),
            contracts.Choice(
                name="mnar_delta", options=("0", "1"), default="0"
            ),
        )
        kept, notes = stability.Step.actionable(declared)
        assert [(k.name, k.options) for k in kept] == [
            ("imputation", ("median",))
        ]
        text = " ".join(notes)
        assert "encoding" in text and "mice" in text and "robust_z" in text
        assert "mnar_delta" in text

    def test_a_strong_and_robust_effect_is_stable(self):
        x, y = self.data(rows=400, beta=1.0)
        result = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=0, bootstrap=60
        ).run()
        assert result.status == stability.STABLE, result.reason
        assert result.check.decision is qualification.Decision.PASS
        assert result.check.subset is qualification.Subset.EXPLORATION
        assert result.check.interval[0] > 0.0
        assert result.headline == pytest.approx(
            next(
                s.effect
                for s in result.specs
                if s.choices == self.grid().default.encode()
            )
        )

    def test_a_sign_that_flips_with_the_declared_choice_is_fragile(self):
        rng = numpy.random.default_rng(3)
        rows = 400
        x = rng.normal(size=rows)
        half = numpy.arange(rows) < rows / 2
        y = numpy.where(half, 1.0, -1.0) * x + 0.5 * rng.normal(size=rows)
        result = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=0, bootstrap=40
        ).run()
        assert result.status == stability.FRAGILE
        assert "sign" in result.reason or "interval" in result.reason
        assert result.numbers["sign_share"] < 0.8
        assert result.attribution["inclusion"]["eta_squared"] > 0.5
        assert result.check.decision is qualification.Decision.WARN

    def test_a_fragile_finding_quarantines_only_when_the_detector_is_gating(
        self,
    ):
        rng = numpy.random.default_rng(4)
        x = rng.normal(size=300)
        y = rng.normal(size=300)
        gate = certificates.Authority.GATING
        result = stability.Assessment(
            name="x",
            values=x,
            codes=y,
            grid=self.grid(),
            seed=0,
            bootstrap=30,
            gate=gate,
        ).run()
        assert result.status == stability.FRAGILE
        assert result.check.decision is qualification.Decision.QUARANTINE

    def test_a_flipped_sign_in_more_than_the_allowed_share_is_fragile_by_rule(
        self,
    ):
        def row(effect, low, high):
            return stability.Variant(
                sha256="h", choices={}, effect=effect, low=low, high=high
            )

        rule = stability.Thresholds(agreement=0.8, band=0.5, exclusion=0.8)
        good = [row(0.5, 0.3, 0.7)] * 10
        verdict = stability.Estimates(variants=good).verdict(0.5, rule)
        assert verdict[0] == stability.STABLE
        assert verdict[2]["sign_share"] == 1.0
        flipped = [row(0.5, 0.3, 0.7)] * 7 + [row(-0.4, -0.6, -0.2)] * 3
        status, reason, numbers = stability.Estimates(variants=flipped).verdict(
            0.5, rule
        )
        assert status == stability.FRAGILE and "sign" in reason
        assert numbers["sign_share"] == pytest.approx(0.7)
        edge = [row(0.5, 0.3, 0.7)] * 8 + [row(-0.4, -0.6, -0.2)] * 2
        assert stability.Estimates(variants=edge).verdict(0.5, rule)[0] == (
            stability.STABLE
        )

    def test_size_band_and_interval_share_each_fail_on_their_own(self):
        def row(effect, low, high):
            return stability.Variant(
                sha256="h", choices={}, effect=effect, low=low, high=high
            )

        rule = stability.Thresholds()
        drifted = [row(0.2, 0.1, 0.3)] * 10
        status, reason = stability.Estimates(variants=drifted).verdict(
            0.5, rule
        )[:2]
        assert status == stability.FRAGILE and "headline" in reason
        wide = [row(0.5, -0.1, 0.9)] * 10
        status, reason = stability.Estimates(variants=wide).verdict(0.5, rule)[
            :2
        ]
        assert status == stability.FRAGILE and "excludes zero" in reason

    def test_too_few_specifications_cannot_be_evaluated(self):
        row = stability.Variant(
            sha256="h", choices={}, effect=0.5, low=0.3, high=0.7
        )
        few = stability.Estimates(variants=[row] * 3)
        assert (
            few.verdict(0.5, stability.Thresholds())[0]
            == stability.NOT_EVALUABLE
        )
        many = stability.Estimates(variants=[row] * 9)
        assert many.verdict(None, stability.Thresholds())[0] == (
            stability.NOT_EVALUABLE
        )
        single = multiverse.Grid.universe((), 0)
        x, y = self.data()
        result = stability.Assessment(
            name="x", values=x, codes=y, grid=single, seed=0, bootstrap=10
        ).run()
        assert result.status == stability.NOT_EVALUABLE and result.check is None

    def test_the_rule_validates_its_thresholds(self):
        with pytest.raises(ValueError, match="s_min"):
            stability.Thresholds(agreement=0.0)
        with pytest.raises(ValueError, match="band"):
            stability.Thresholds(band=0.0)

    def test_the_same_seed_gives_the_same_verdict_and_a_cache_resumes_it(self):
        x, y = self.data(seed=5)
        cache = multiverse.Memo()
        first = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=7, bootstrap=20
        ).run(cache=cache)
        again = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=7, bootstrap=20
        ).run(cache=cache)
        plain = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=7, bootstrap=20
        ).run()
        assert first.encode() == again.encode() == plain.encode()
        assert len(cache.items) == 18

    def test_the_time_budget_records_the_specifications_it_skipped(self):
        x, y = self.data(seed=6)
        ticks = iter(range(1000))
        result = stability.Assessment(
            name="x", values=x, codes=y, grid=self.grid(), seed=0, bootstrap=10
        ).run(budget=5.5, clock=lambda: float(next(ticks)))
        assert result.skipped and len(result.specs) + len(result.skipped) == 18

    def test_cluster_bootstrap_draws_whole_groups(self):
        labels = numpy.repeat(numpy.arange(5), 4)
        rng = numpy.random.default_rng(0)
        pick = (
            stability.Pair.whole(labels, labels).resample(labels, rng).positions
        )
        counts = numpy.bincount(labels[pick], minlength=5)
        assert set(counts) <= {0, 4, 8, 12, 16, 20}
        pair = stability.Pair.whole(numpy.zeros(7), numpy.zeros(7))
        assert len(pair.resample(None, rng).positions) == 7

    def test_the_curve_test_separates_a_real_effect_from_noise(self):
        x, y = self.data(rows=300, beta=0.8, seed=7)
        real = stability.Curve.specify(
            stability.Pair.whole(x, y), self.grid(), 0, "x", permutations=49
        )
        assert real.p_median <= 0.05 and real.p_share <= 0.05
        rng = numpy.random.default_rng(8)
        noise = stability.Curve.specify(
            stability.Pair.whole(rng.normal(size=300), rng.normal(size=300)),
            self.grid(),
            0,
            "n",
            permutations=49,
        )
        assert noise.p_median > 0.05

    def test_a_finding_with_a_curve_test_reports_its_p_value_on_the_check(self):
        x, y = self.data(rows=300, beta=0.8, seed=9)
        result = stability.Assessment(
            name="x",
            values=x,
            codes=y,
            grid=self.grid(),
            seed=0,
            bootstrap=20,
            permutations=19,
        ).run()
        assert result.curve is not None
        assert result.check.p_value == result.curve.p_median

    def test_stable_findings_under_a_permuted_target_stay_under_the_floor(self):
        stable = 0
        for seed in range(20):
            x, y = self.data(rows=250, beta=0.0, seed=seed, missing=0.1)
            result = stability.Assessment(
                name="x",
                values=x,
                codes=y,
                grid=self.grid(seed),
                seed=seed,
                bootstrap=30,
            ).run()
            stable += result.status == stability.STABLE
        assert stable <= 2

    def test_attribution_names_the_choice_that_moves_the_estimate(self):
        effects = [
            stability.Variant(
                sha256=f"s{k}",
                choices={"a": a, "b": b},
                effect=v,
                low=None,
                high=None,
            )
            for k, (a, b, v) in enumerate(
                [
                    ("p", "u", 0.1),
                    ("p", "v", 0.1),
                    ("q", "u", 0.5),
                    ("q", "v", 0.5),
                ]
            )
        ]
        result = stability.Estimates(variants=effects).attribution()
        assert result["a"]["eta_squared"] == pytest.approx(1.0)
        assert result["b"]["eta_squared"] == pytest.approx(0.0)
        assert result["a"]["option_means"] == {"p": 0.1, "q": 0.5}
        assert stability.Estimates(variants=[]).attribution() == {}

    def test_gate_status_needs_every_defect_type_current_and_passing(self):
        assert (
            stability.Assessment.adjudication(None)
            is certificates.Authority.DESCRIPTIVE
        )
        assert (
            stability.Assessment.adjudication(certificates.Store())
            is certificates.Authority.DESCRIPTIVE
        )
