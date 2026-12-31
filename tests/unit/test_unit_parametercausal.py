"""IPW and AIPW treatment effects on a confounded binary treatment."""

import numpy
import pytest
from scipy import special
from scipy import stats

from benchmarks.evidence.calibration import effects
from scmle.contracts import errors
from scmle.evaluation.parameter_estimation import causal
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import crossfitting
from scmle.evaluation.parameter_estimation import declaration
from scmle.evaluation.parameter_estimation import inputs
from scmle.evaluation.parameter_estimation import weighting
from scmle.evaluation.parameter_estimation.method import Method

CAUSAL = ("consistency", "conditional_exchangeability", "positivity")


class UnitParametercausal:
    """Fixtures and helpers the unit parametercausal tests share."""

    @staticmethod
    def policy(estimator="ipw_ate", **changes):
        values = {
            "estimator": estimator,
            "covariance": "iid",
            "treatment": 0,
            "causal_assumptions": CAUSAL,
        }
        values.update(changes)
        return config.Config(**values)

    @staticmethod
    def method(estimator="ipw_ate", **changes):
        return Method.create(UnitParametercausal.policy(estimator, **changes))

    @staticmethod
    def world(rows=400, seed=3):
        rng = numpy.random.default_rng(seed)
        age = rng.normal(size=rows)
        t = (rng.random(rows) < special.expit(0.2 + 0.8 * age)).astype(float)
        y = 1.0 + 2.0 * t + 0.5 * age + rng.normal(scale=0.5, size=rows)
        return numpy.column_stack([t, age]), y


class TestUnitParametercausal:
    """The unit parametercausal tests."""

    @staticmethod
    def sample(matrix, y):
        estimand = declaration.Estimand(
            name="n",
            outcome="y",
            population="p",
            likelihood="gaussian",
            features=("t", "age"),
            assumptions=("a",),
        )
        return inputs.Sample(
            estimand=estimand,
            matrix=matrix,
            values=y,
            clusters=None,
            design=numpy.column_stack([numpy.ones(len(y)), matrix]),
            received=len(y),
            dropped=0,
            fingerprint="0" * 64,
        )

    def test_arms_count_the_binary_treatment(self):
        matrix = numpy.array([[1, 0], [1, 0], [0, 0], [0, 0], [0, 0.0]])
        position, treatment, treated, control = causal.Binary.arms(
            matrix, 0, "x"
        )
        assert (position, treated, control) == (0, 2, 3)
        assert treatment.tolist() == [1, 1, 0, 0, 0]

    @pytest.mark.parametrize(
        ("matrix", "position", "message"),
        [
            (numpy.zeros((4, 1)), None, "x requires treatment_position"),
            (
                numpy.array([[0.0], [2.0], [1.0], [1.0]]),
                0,
                "x treatment must contain only 0 and 1",
            ),
            (
                numpy.array([[0.0], [1.0], [1.0], [1.0]]),
                0,
                "x needs at least two rows per treatment arm",
            ),
        ],
    )
    def test_arms_reject_bad_treatments(self, matrix, position, message):
        with pytest.raises(errors.InputError, match=message):
            causal.Binary.arms(matrix, position, "x")

    def test_a_confounder_design_drops_the_treatment_and_adds_an_intercept(
        self,
    ):
        matrix = numpy.array([[9.0, 1.0, 2.0], [8.0, 3.0, 4.0]])
        assert causal.Binary.confound(matrix, 0).tolist() == [
            [1.0, 1.0, 2.0],
            [1.0, 3.0, 4.0],
        ]
        assert causal.Binary.confound(matrix, 2).tolist() == [
            [1.0, 9.0, 1.0],
            [1.0, 8.0, 3.0],
        ]

    def test_a_positivity_record_counts_clipped_rows(self):
        raw = numpy.array([0.001, 0.5, 0.999, 0.3])
        clipped = numpy.clip(raw, 0.01, 0.99)
        assert UnitParametercausal.method(clip=0.01).positivity(
            raw, clipped
        ) == {
            "status": "diagnosed_not_proven",
            "raw_min": 0.001,
            "raw_max": 0.999,
            "clipped_min": 0.01,
            "clipped_max": 0.99,
            "clip_threshold": 0.01,
            "fraction_clipped": 0.5,
        }

    def test_an_ipw_fit_is_the_hajek_estimate_at_the_fitted_propensity(self):
        matrix, y = UnitParametercausal.world()
        ate, variance, diagnostics, design = UnitParametercausal.method().weigh(
            matrix, y, None
        )
        assert design.tolist() == causal.Binary.confound(matrix, 0).tolist()
        propensity, raw, ignored = crossfitting.Training(
            design=design,
            treatment=matrix[:, 0],
            values=y,
            policy=UnitParametercausal.policy(),
        ).propensities(design)
        expected, expected_variance, ignored = weighting.Weighting(
            treatment=matrix[:, 0], values=y, propensity=propensity
        ).hajek((design, raw))
        assert ate.tolist() == pytest.approx([expected])
        assert variance.shape == (1, 1)
        assert variance[0, 0] == pytest.approx(expected_variance)
        assert diagnostics["method"] == "hajek_ipw"
        assert diagnostics["estimator_family"] == "causal_ipw"
        assert (
            diagnostics["uncertainty_method"]
            == "influence_function_with_estimated_propensity"
        )
        assert diagnostics["treated_rows"] + diagnostics["control_rows"] == 400
        assert diagnostics["propensity_model"]["method"] == "logistic_mle"
        assert diagnostics["propensity_estimation_uncertainty"] == "propagated"
        assert diagnostics["influence_function"]["variance"] == pytest.approx(
            expected_variance
        )
        assert 1.7 < ate[0] < 2.3

    def test_a_clustered_ipw_fit_adds_cluster_diagnostics(self):
        matrix, y = UnitParametercausal.world()
        clusters = numpy.repeat(numpy.arange(20), 20)
        ignored, ignored, diagnostics, ignored = UnitParametercausal.method(
            covariance="clustered", cluster="c"
        ).weigh(matrix, y, clusters)
        assert (
            diagnostics["uncertainty_method"]
            == "clustered_centered_influence_function"
        )
        assert diagnostics["cluster_count"] == 20
        assert diagnostics["cluster_sizes"] == [20] * 20

    def test_an_aipw_fit_averages_the_augmented_score(self):
        matrix, y = UnitParametercausal.world()
        ate, variance, diagnostics, arrays = UnitParametercausal.method(
            "aipw_ate"
        ).score(matrix, y, None)
        fitted = crossfitting.Nuisance.fit(
            crossfitting.Training(
                design=arrays["nuisance_design"],
                treatment=arrays["treatment"],
                values=y,
                policy=UnitParametercausal.policy("aipw_ate"),
            )
        )
        score = weighting.Weighting(
            treatment=arrays["treatment"],
            values=y,
            propensity=fitted.propensity,
        ).aipw(fitted.treated, fitted.control)
        assert ate[0] == pytest.approx(score.mean())
        numpy.testing.assert_allclose(arrays["outcome_treated"], fitted.treated)
        assert diagnostics["method"] == "augmented_ipw"
        assert (
            diagnostics["uncertainty_method"]
            == "influence_function_with_fitted_nuisance"
        )
        assert diagnostics["cross_fitting"]["status"] == "disabled"
        assert arrays["fold_assignments"].tolist() == [0] * 400
        assert 1.8 < ate[0] < 2.2
        assert variance[0, 0] == diagnostics["influence_function"]["variance"]

    def test_a_cross_fitted_aipw_fit_names_its_uncertainty(self):
        matrix, y = UnitParametercausal.world()
        ignored, ignored, diagnostics, arrays = UnitParametercausal.method(
            "aipw_ate", folds=2
        ).score(matrix, y, None)
        assert (
            diagnostics["uncertainty_method"]
            == "influence_function_with_cross_fitted_nuisance"
        )
        assert arrays["fold_assignments"].tolist()[:4] == [0, 1, 0, 1]

    def test_a_propensity_estimator_reports_the_ate_with_normal_p_values(self):
        matrix, y = UnitParametercausal.world()
        for estimator, reference in (
            ("ipw_ate", "scipy.optimize.minimize:BFGS_propensity"),
            ("aipw_ate", "scipy.optimize.minimize:BFGS_plus_lstsq"),
        ):
            fit = UnitParametercausal.method(estimator).fit(
                self.sample(matrix, y)
            )
            assert fit.names == ("ate",)
            assert fit.likelihood == "gaussian"
            assert fit.diagnostics["likelihood"] == "gaussian"
            assert fit.pivot == pytest.approx(stats.norm.ppf(0.975))
            se = numpy.sqrt(fit.covariance[0, 0])
            assert fit.p_values[0] == pytest.approx(
                2 * stats.norm.sf(abs(fit.coefficients[0]) / se)
            )
            assert fit.reference["method"] == reference
            assert fit.reference["passed"] is True


class TestProjection:
    """The stacked corrections for the estimated nuisance models."""

    # Size of the IPW Wald test of a true zero effect on the C3 calibration
    # world (`effects.weigh`, 500 rows). At TRIALS = 800 the binomial
    # standard error of a 0.05 rate is sqrt(0.05 * 0.95 / 800) = 0.0077, so
    # the band is the nominal rate plus or minus three standard errors (a
    # false alarm under 0.003); the known-score variance replaced here
    # rejected at 0.005 (plan claim C3 R10), six standard errors below.
    TRIALS = 800
    LOW = 0.05 - 3 * (0.05 * 0.95 / 800) ** 0.5
    HIGH = 0.05 + 3 * (0.05 * 0.95 / 800) ** 0.5
    # Central difference step for the derivative of the mean score in the
    # logistic coefficients: the score is smooth, so the error is of order
    # STEP^2 (1e-8) times its third derivative, far below the 1e-5
    # relative tolerance of the comparison.
    STEP = 1e-4

    def score(self, design, rows, means, beta):
        """The mean Hajek score at fixed arm means and coefficients `beta`."""
        t, y = rows
        mt, mc = means
        e = special.expit(design @ beta)
        return numpy.mean(t / e * (y - mt) - (1 - t) / (1 - e) * (y - mc))

    def test_the_propensity_correction_is_the_stacked_derivative(self):
        matrix, y = UnitParametercausal.world()
        t = matrix[:, 0]
        design = causal.Binary.confound(matrix, 0)
        found = numpy.linalg.lstsq(
            design, special.logit(numpy.clip(t, 0.25, 0.75)), rcond=None
        )[0]
        raw = special.expit(design @ found)
        mt = numpy.sum(t / raw * y) / numpy.sum(t / raw)
        mc = numpy.sum((1 - t) / (1 - raw) * y) / numpy.sum((1 - t) / (1 - raw))

        derivative = numpy.array(
            [
                (
                    self.score(
                        design, (t, y), (mt, mc), found + self.STEP * unit
                    )
                    - self.score(
                        design, (t, y), (mt, mc), found - self.STEP * unit
                    )
                )
                / (2 * self.STEP)
                for unit in numpy.eye(len(found))
            ]
        )
        information = design.T @ ((raw * (1 - raw))[:, None] * design) / len(t)
        expected = (design * (t - raw)[:, None]) @ numpy.linalg.solve(
            information, derivative
        )
        slope = -t * (y - mt) / raw**2 - (1 - t) * (y - mc) / (1 - raw) ** 2
        numpy.testing.assert_allclose(
            weighting.Projection(design=design).propensity(t, raw, raw, slope),
            expected,
            rtol=1e-5,
            atol=1e-9,
        )

    def test_a_clipped_row_adds_nothing(self):
        design = numpy.ones((4, 1))
        t = numpy.array([1.0, 0.0, 1.0, 0.0])
        raw = numpy.array([0.5, 0.5, 0.5, 0.995])
        clipped = numpy.minimum(raw, 0.99)
        slope = numpy.array([0.0, 0.0, 0.0, 7.0])
        assert weighting.Projection(design=design).propensity(
            t, raw, clipped, slope
        ) == pytest.approx(numpy.zeros(4))

    def test_the_outcome_corrections_vanish_at_a_known_propensity(self):
        # With e = 1/2 for everyone and arms of equal size, the slopes
        # 1 - T / e and (1 - T) / (1 - e) - 1 average to zero, so the
        # outcome models add nothing (double robustness).
        design = numpy.column_stack([numpy.ones(4), [0.0, 1.0, 0.0, 1.0]])
        t = numpy.array([1.0, 1.0, 0.0, 0.0])
        e = numpy.full(4, 0.5)
        residual = numpy.array([0.3, -0.3, 0.2, -0.2])
        found = weighting.Projection(design=design).outcome(
            t == 1.0, residual, 1.0 - t / e
        )
        assert found == pytest.approx(numpy.zeros(4))

    def augmented(self, design, rows, gamma, treated, control):
        """The mean AIPW score at propensity and outcome coefficients."""
        t, y = rows
        e = special.expit(design @ gamma)
        m1 = design @ treated
        m0 = design @ control
        return numpy.mean(
            m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
        )

    def test_the_aipw_corrections_are_the_stacked_derivatives(self):
        matrix, y = UnitParametercausal.world()
        t = matrix[:, 0]
        design = causal.Binary.confound(matrix, 0)
        arm = t == 1.0
        gamma = numpy.array([0.1, 0.6])
        treated = numpy.linalg.lstsq(design[arm], y[arm], rcond=None)[0]
        control = numpy.linalg.lstsq(design[~arm], y[~arm], rcond=None)[0]
        parts = [gamma, treated, control]
        e = special.expit(design @ gamma)
        residuals = {1: y - design @ treated, 2: y - design @ control}
        scores = [
            design * (t - e)[:, None],
            design * (arm * residuals[1])[:, None],
            design * (~arm * residuals[2])[:, None],
        ]
        hessians = [
            design.T @ ((e * (1 - e))[:, None] * design) / len(t),
            design.T @ (arm[:, None] * design) / len(t),
            design.T @ (~arm[:, None] * design) / len(t),
        ]
        expected = numpy.zeros(len(t))
        for block in range(3):
            derivative = []
            for unit in numpy.eye(len(parts[block])):
                ahead = [
                    p + self.STEP * unit * (k == block)
                    for k, p in enumerate(parts)
                ]
                behind = [
                    p - self.STEP * unit * (k == block)
                    for k, p in enumerate(parts)
                ]
                derivative.append(
                    (
                        self.augmented(design, (t, y), *ahead)
                        - self.augmented(design, (t, y), *behind)
                    )
                    / (2 * self.STEP)
                )
            expected += scores[block] @ numpy.linalg.solve(
                hessians[block], numpy.asarray(derivative)
            )
        found = weighting.Projection(design=design).augmented(
            t,
            y,
            (e, e, design @ treated, design @ control),
        )
        numpy.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-9)

    def test_an_aipw_fit_propagates_its_nuisance_models(self):
        matrix, y = UnitParametercausal.world()
        ignored, ignored, diagnostics, ignored = UnitParametercausal.method(
            "aipw_ate"
        ).score(matrix, y, None)
        assert diagnostics["propensity_estimation_uncertainty"] == "propagated"
        assert diagnostics["outcome_model_uncertainty"] == "propagated"

    def test_the_ipw_test_holds_its_size_on_the_calibration_world(self):
        rng = numpy.random.default_rng(20261226)
        rejected = [
            effects.weigh(rng, "ipw_ate", 0.0)["rejected"]
            for ignored in range(self.TRIALS)
        ]
        assert self.LOW <= numpy.mean(rejected) <= self.HIGH
