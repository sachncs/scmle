"""The conjugate Bayesian linear model and its causal variant."""

import numpy
import pytest
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation import bayesian
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import declaration
from scmle.evaluation.parameter_estimation import inputs

ATE = ("consistency", "conditional_exchangeability", "positivity", "linearity")


class TestUnitParameterbayesian:
    """The unit parameterbayesian tests."""

    @staticmethod
    def prior(size=3, precision=0.5, shape=2.0, scale=1.0):
        return declaration.Prior(
            mean=(0.0,) * size,
            precision=tuple(
                tuple(precision if i == j else 0.0 for j in range(size))
                for i in range(size)
            ),
            shape=shape,
            scale=scale,
        )

    @staticmethod
    def linear_policy(**changes):
        return config.Config(
            **{
                "estimator": "bayesian_linear",
                "covariance": "iid",
                "prior": TestUnitParameterbayesian.prior(),
                **changes,
            }
        )

    @staticmethod
    def linear(**changes):
        return bayesian.Bayesian(
            policy=TestUnitParameterbayesian.linear_policy(**changes)
        )

    @staticmethod
    def effect():
        return bayesian.Effect(policy=TestUnitParameterbayesian.ate_policy())

    @staticmethod
    def sample(matrix, design, y):
        estimand = declaration.Estimand(
            name="n",
            outcome="y",
            population="p",
            likelihood="gaussian",
            features=("t", "x"),
            assumptions=("a",),
        )
        return inputs.Sample(
            estimand=estimand,
            matrix=matrix,
            values=y,
            clusters=None,
            design=design,
            received=len(y),
            dropped=0,
            fingerprint="0" * 64,
        )

    @staticmethod
    def ate_policy():
        return config.Config(
            estimator="bayesian_ate",
            covariance="iid",
            prior=TestUnitParameterbayesian.prior(),
            treatment=0,
            causal_assumptions=ATE,
        )

    @staticmethod
    def world(rows=60, seed=2):
        rng = numpy.random.default_rng(seed)
        t = (rng.random(rows) < 0.5).astype(float)
        x = rng.normal(size=rows)
        matrix = numpy.column_stack([t, x])
        design = numpy.column_stack([numpy.ones(rows), matrix])
        y = 1.0 + 2.0 * t - 0.5 * x + rng.normal(scale=0.4, size=rows)
        return matrix, design, y

    def test_a_posterior_is_the_conjugate_update(self):
        ignored, design, y = self.world()
        mean, covariance, diagnostics = self.linear().update(design, y)
        precision = 0.5 * numpy.eye(3) + design.T @ design
        expected = numpy.linalg.solve(precision, design.T @ y)
        numpy.testing.assert_allclose(mean, expected)
        shape = 2.0 + 30.0
        scale = 1.0 + 0.5 * (y @ y - expected @ precision @ expected)
        degrees = 2 * shape
        inverse = numpy.linalg.inv(precision)
        numpy.testing.assert_allclose(
            covariance, scale / shape * degrees / (degrees - 2) * inverse
        )
        assert diagnostics["posterior_shape"] == shape
        assert diagnostics["posterior_degrees_of_freedom"] == degrees
        numpy.testing.assert_allclose(
            diagnostics["posterior_scale"], scale / shape * inverse
        )
        assert diagnostics["prior_shape"] == 2.0
        assert diagnostics["prior_scale"] == 1.0
        assert diagnostics["estimator_family"] == "bayesian_conjugate"

    def test_a_posterior_rejects_a_mismatched_prior_and_few_degrees(self):
        ignored, design, y = self.world()
        with pytest.raises(
            errors.InputError, match="prior dimension must match"
        ):
            self.linear(prior=self.prior(size=2)).update(design, y)
        with pytest.raises(
            errors.InputError, match="more than two degrees of freedom"
        ):
            self.linear(prior=self.prior(shape=0.25)).update(design[:1], y[:1])
        self.prior(size=3).conform(3)

    def test_credible_intervals_use_the_student_scale(self):
        ignored, design, y = self.world()
        mean, covariance, diagnostics = self.linear().update(design, y)
        fit = self.linear(confidence=0.9).credible(
            ("a", "b", "c"), mean, covariance, diagnostics, {}
        )
        degrees = diagnostics["posterior_degrees_of_freedom"]
        scale = numpy.asarray(diagnostics["posterior_scale"])
        assert fit.pivot == pytest.approx(stats.t.ppf(0.95, degrees))
        numpy.testing.assert_allclose(
            fit.standard_errors, numpy.sqrt(numpy.diag(covariance))
        )
        numpy.testing.assert_allclose(
            fit.interval_errors, numpy.sqrt(numpy.diag(scale))
        )
        numpy.testing.assert_allclose(
            fit.p_values,
            2
            * stats.t.sf(
                numpy.abs(mean) / numpy.sqrt(numpy.diag(scale)), degrees
            ),
        )
        assert fit.diagnostics["uncertainty"] == "posterior_credible_interval"
        assert fit.diagnostics["credible_interval"]["level"] == 0.9
        assert (
            fit.diagnostics["credible_interval"]["distribution"] == "student_t"
        )

    def test_a_dichotomous_check_counts_the_arms(self):
        matrix, ignored, ignored = self.world()
        position, treated, control = self.effect().dichotomous(matrix)
        assert position == 0
        assert treated == int(matrix[:, 0].sum())
        assert treated + control == 60
        with pytest.raises(
            errors.InputError, match="treatment must contain only 0 and 1"
        ):
            self.effect().dichotomous(matrix * 2)
        one = matrix.copy()
        one[:, 0] = 0.0
        one[0, 0] = 1.0
        with pytest.raises(
            errors.InputError, match="at least two rows per treatment arm"
        ):
            self.effect().dichotomous(one)

    def test_a_bayesian_linear_fit_passes_its_reference(self):
        matrix, design, y = self.world()
        fit = self.linear().fit(self.sample(matrix, design, y))
        assert fit.reference["method"] == "scipy.linalg.solve:positive_definite"
        assert fit.reference["passed"] is True
        assert "treatment_name" not in fit.diagnostics

    def test_a_bayesian_ate_fit_names_the_treatment(self):
        matrix, design, y = self.world()
        fit = self.effect().fit(self.sample(matrix, design, y))
        assert fit.diagnostics["treatment_name"] == "t"
        assert (
            fit.diagnostics["method"]
            == "normal_inverse_gamma_outcome_regression"
        )
        assert fit.diagnostics["estimator_family"] == "causal_bayesian_gaussian"
        assert len(fit.diagnostics["limitations"]) == 4
        assert (
            fit.reference["method"]
            == "scipy.linalg.solve:positive_definite_causal_gaussian"
        )
        assert fit.reference[
            "reference_treatment_coefficient"
        ] == pytest.approx(fit.coefficients[1])
        assert fit.reference["treatment_position"] == 0
        assert fit.reference["passed"] is True
        assert 1.6 < fit.coefficients[1] < 2.4

    def test_the_references_fail_for_off_coefficients(self):
        ignored, design, y = self.world()
        mean, ignored, ignored = self.linear().update(design, y)
        off = self.linear().verify(design, y, mean + 1e-3)
        assert off["passed"] is False
        assert off["max_absolute_difference"] == pytest.approx(1e-3)
        ate = self.effect().verify(design, y, mean + 1e-3)
        assert ate["passed"] is False
