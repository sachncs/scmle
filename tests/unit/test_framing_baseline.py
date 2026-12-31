import numpy
import pytest
from scipy import stats

from benchmarks.qualification import framing_certify
from scmle.assurance.framing import baseline
from scmle.assurance.framing import costs
from scmle.contracts import qualification
from scmle.evaluation import coverage

pytestmark = pytest.mark.usefixtures("certified")

HUMAN = (costs.Basis.HUMAN,) * 4
MODEL = costs.Tariff(
    c_00=0.0,
    c_01=5.0,
    c_10=1.0,
    c_11=0.0,
    low=0.1,
    high=0.4,
    sources=HUMAN,
    basis=costs.Basis.HUMAN,
)
RULE = {"column": "score", "threshold": 0.4}


class TestFramingBaseline:
    """The framing baseline tests."""

    @staticmethod
    def reference_cluster_se(d, clusters):
        """Independent loop sandwich estimator."""
        ids = sorted(set(clusters))
        n, g = len(d), len(ids)
        mean = sum(d) / n
        total = 0.0
        for c in ids:
            s = sum(
                x - mean for x, k in zip(d, clusters, strict=True) if k == c
            )
            total += s * s
        return (g / (g - 1) * total) ** 0.5 / n

    def test_cluster_test_matches_reference_loop(self):
        rng = numpy.random.default_rng(3)
        d = rng.normal(0.1, 1.0, 120)
        clusters = rng.integers(0, 12, 120)
        got = baseline.Clustered.ttest(d, clusters)
        assert got.se == pytest.approx(
            self.reference_cluster_se(list(d), list(clusters)), rel=1e-12
        )
        assert got.p_value == pytest.approx(
            stats.t.sf(got.mean / got.se, got.df), rel=1e-12
        )
        assert got.df == len(set(clusters)) - 1

    def test_cluster_test_needs_two_clusters_and_aligned_inputs(self):
        with pytest.raises(ValueError):
            baseline.Clustered.ttest([1.0, 2.0], [0, 0])
        with pytest.raises(ValueError):
            baseline.Clustered.ttest([1.0, 2.0], [0, 1, 2])

    def test_delta_is_linear_in_the_weight(self):
        rng = numpy.random.default_rng(4)
        y = (rng.random(300) < 0.3).astype(float)
        a = (rng.random(300) < 0.5).astype(float)
        b = (rng.random(300) < 0.4).astype(float)

        def delta(t):
            return costs.Outcomes(y).advantage(a, b, t).mean()

        lo, mid, hi = 0.1, 0.25, 0.4
        w = [costs.Outcomes.odds(t) for t in (lo, mid, hi)]
        interpolated = delta(lo) + (delta(hi) - delta(lo)) * (w[1] - w[0]) / (
            w[2] - w[0]
        )
        assert delta(mid) == pytest.approx(interpolated, abs=1e-12)
        expected = costs.Outcomes(y).benefit(a, mid) - costs.Outcomes(
            y
        ).benefit(b, mid)
        assert delta(mid) == pytest.approx(expected, abs=1e-12)

    def test_intersection_union_size_in_dev_worlds(self):
        for kind in ("null_hi", "null_lo", "null_both"):
            se_a, fp_a = framing_certify.null_parameters(kind)
            runs = 400
            rejected = sum(
                framing_certify.claim_p(
                    framing_certify.DEV_SEED_BASE + s,
                    baseline.MIN_CLUSTERS,
                    se_a,
                    fp_a,
                )
                <= 0.05
                for s in range(runs)
            )
            # 400 dev replicates cannot certify a size; they only catch a
            # gross excess (the exact lower bound above the level)
            lower = coverage.Binomial(covered=rejected, rows=runs).interval(
                level=1 - 2 * framing_certify.RISK
            )[0]
            assert lower <= framing_certify.ALPHA

    def test_power_where_the_closed_form_allows_it(self):
        row = framing_certify.power_rows(framing_certify.DEV_SEED_BASE, 300)
        assert row["attainable"]
        assert row["empirical_power"] >= row["floor"]

    def test_selective_labels_flag_and_clean_worlds(self):
        flagged = sum(
            baseline.Selectivity.screen(
                *framing_certify.label_world(True, 10_000 + s)
            ).flagged
            for s in range(60)
        )
        clean = sum(
            baseline.Selectivity.screen(
                *framing_certify.label_world(False, 10_000 + s)
            ).flagged
            for s in range(60)
        )
        assert flagged == 60
        assert clean == 0

    def test_selective_labels_small_arm_is_not_flagged(self):
        got = baseline.Selectivity.screen([1, 0, 1, 1], [1, 0, 1, 1])
        assert not got.flagged and got.p_value == 1.0

    @staticmethod
    def rows(seed=0, g=60, se_a=0.85, fp_a=0.1):
        return framing_certify.world(seed, g, se_a, fp_a)

    @staticmethod
    def guard(alpha=0.05):
        return baseline.Evaluator(
            baseline.Registration.freeze(MODEL, RULE, alpha)
        )

    def test_claim_is_issued_with_a_real_gain_and_only_once(self):
        y, a, b, group = self.rows()
        g = self.guard()
        report = g.evaluate(y, a, b, group, rule=RULE, model=MODEL)
        assert report.issued and report.status == "issued"
        assert report.claim.tier is qualification.Tier.CONFIRMED
        assert {c.subset for c in report.checks} == {
            qualification.Subset.CONFIRMATION
        }
        assert report.encode()["digests"]["registration"] == (
            g.registration.digest
        )
        with pytest.raises(baseline.BaselineError, match="already evaluated"):
            g.evaluate(y, a, b, group, rule=RULE, model=MODEL)

    def test_changed_rule_or_costs_after_registration_raise(self):
        y, a, b, group = self.rows()
        with pytest.raises(baseline.BaselineError, match="differs"):
            self.guard().evaluate(
                y, a, b, group, rule={"column": "other"}, model=MODEL
            )
        other = costs.Tariff(
            c_00=0.0,
            c_01=4.0,
            c_10=1.0,
            c_11=0.0,
            low=0.1,
            high=0.4,
            sources=HUMAN,
            basis=costs.Basis.HUMAN,
        )
        with pytest.raises(baseline.BaselineError, match="differs"):
            self.guard().evaluate(y, a, b, group, rule=RULE, model=other)

    def test_no_gain_is_not_shown_and_stays_unverified(self):
        y, a, b, group = self.rows(se_a=0.6, fp_a=0.2)
        report = self.guard().evaluate(y, a, b, group, rule=RULE, model=MODEL)
        assert not report.issued and report.status == "not_shown"
        assert report.claim.tier is qualification.Tier.UNVERIFIED
        assert report.claim.adjusted_p_value is None

    def test_selective_labels_block_the_claim(self):
        y, a, b, group = self.rows()
        y = y.copy()
        y[b == 0] = numpy.nan
        report = self.guard().evaluate(y, a, b, group, rule=RULE, model=MODEL)
        assert report.status == "not_issued" and not report.endpoints
        assert "selective labels" in report.reasons[0]
        assert report.claim.tier is qualification.Tier.UNVERIFIED

    def test_too_few_clusters_do_not_issue_a_claim(self):
        y, a, b, group = self.rows(g=baseline.MIN_CLUSTERS - 1)
        report = self.guard().evaluate(y, a, b, group, rule=RULE, model=MODEL)
        assert report.status == "not_issued"
        assert "clusters" in report.reasons[0]

    def test_input_tier_caps_the_claim(self):
        y, a, b, group = self.rows()
        report = self.guard().evaluate(
            y,
            a,
            b,
            group,
            rule=RULE,
            model=MODEL,
            input_tier=qualification.Tier.UNVERIFIED,
        )
        assert report.issued
        assert report.claim.tier is qualification.Tier.UNVERIFIED

    def test_profile_on_x_withholds_a_biased_baseline(self):
        y, b = self.rows()[0], self.rows()[2]
        clean = baseline.Selectivity.gauge(y, b, MODEL)
        assert len(clean["net_benefit_baseline"]) == 5
        y2 = y.copy()
        y2[b == 0] = numpy.nan
        biased = baseline.Selectivity.gauge(y2, b, MODEL)
        assert biased["net_benefit_baseline"] == baseline.NOT_COMPUTED
        assert biased["selective_labels"]["flagged"]
