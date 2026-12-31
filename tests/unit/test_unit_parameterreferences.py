"""Independent reference calculations for the IPW and AIPW effects."""

import numpy
import pytest
from scipy import special

from scmle.evaluation.parameter_estimation import causal
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import covariance
from scmle.evaluation.parameter_estimation import linear
from scmle.evaluation.parameter_estimation import references

CAUSAL = ("consistency", "conditional_exchangeability", "positivity")


class TestUnitParameterreferences:
    """The unit parameterreferences tests."""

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
    def world(rows=300, seed=5):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=rows)
        t = (rng.random(rows) < special.expit(0.4 * x)).astype(float)
        y = 0.5 + 1.5 * t + x + rng.normal(scale=0.4, size=rows)
        return numpy.column_stack([t, x]), y

    def test_a_bfgs_fit_matches_the_newton_logit(self):
        matrix, ignored = self.world()
        design = causal.Binary.confound(matrix, 0)
        result = references.Reference(
            values=matrix[:, 1],
            coefficients=numpy.zeros(1),
            policy=self.policy(),
        ).bfgs(design, matrix[:, 0])
        newton = linear.Logistic.solve(design, matrix[:, 0], 100, 1e-12)[0]
        assert result.success
        numpy.testing.assert_allclose(result.x, newton, atol=1e-5)

    def test_a_verdict_compares_the_mean_score_with_the_primary_ate(self):
        scores = numpy.array([1.0, 2.0, 3.0, 6.0])
        ate, variance, method, difference = references.Reference(
            values=scores, coefficients=numpy.array([2.5]), policy=self.policy()
        ).verdict(scores)
        assert ate == 3.0
        assert variance == pytest.approx(
            covariance.Covariance.named("iid").disperse(scores - 3.0, None)[0]
        )
        assert method == "iid_centered_influence_function"
        assert difference == 0.5

    def test_an_ipw_reference_agrees_with_the_primary_fit(self):
        matrix, y = self.world()
        ate, ignored, ignored, design = causal.Inverse(
            policy=self.policy()
        ).weigh(matrix, y, None)
        found = references.Reference(
            values=y, coefficients=ate, policy=self.policy()
        ).horvitz(design, matrix[:, 0])
        assert found["method"] == "scipy.optimize.minimize:BFGS_propensity"
        assert found["converged"] is True
        assert found["passed"] is True
        assert found["reference_ate"] == pytest.approx(ate[0], abs=1e-5)
        assert (
            found["variance_status"]
            == "declared_influence_calculation_not_independently_verified"
        )
        off = references.Reference(
            values=y, coefficients=ate + 1.0, policy=self.policy()
        ).horvitz(design, matrix[:, 0])
        assert off["passed"] is False
        assert off["max_absolute_difference"] == pytest.approx(1.0, abs=1e-5)

    def test_an_aipw_reference_refits_the_nuisances(self):
        matrix, y = self.world()
        ate, ignored, ignored, inputs = causal.Augmented(
            policy=self.policy("aipw_ate")
        ).score(matrix, y, None)
        found = references.Reference(
            values=y, coefficients=ate, policy=self.policy("aipw_ate")
        ).augmented(inputs)
        assert found["method"] == "scipy.optimize.minimize:BFGS_plus_lstsq"
        assert found["passed"] is True
        assert found["max_absolute_difference"] < 1e-5

    def test_a_cross_fitted_reference_records_each_fold(self):
        matrix, y = self.world()
        chosen = self.policy("aipw_ate", folds=3)
        ate, ignored, ignored, inputs = causal.Augmented(policy=chosen).score(
            matrix, y, None
        )
        found = references.Reference(
            values=y, coefficients=ate, policy=chosen
        ).augmented(inputs)
        assert (
            found["method"]
            == "scipy.optimize.minimize:BFGS_plus_lstsq_per_training_fold"
        )
        assert [f["fold"] for f in found["folds"]] == [0, 1, 2]
        assert all(f["converged"] for f in found["folds"])
        assert found["passed"] is True
        scores, record = references.Reference(
            values=y, coefficients=ate, policy=chosen
        ).refold(inputs, inputs["fold_assignments"] != 0, 0)
        assert len(scores) == 100
        assert record["fold"] == 0

    def test_a_cross_fitted_reference_rejects_misaligned_folds(self):
        matrix, y = self.world()
        chosen = self.policy("aipw_ate", folds=2)
        ate, ignored, ignored, inputs = causal.Augmented(policy=chosen).score(
            matrix, y, None
        )
        broken = {**inputs, "fold_assignments": inputs["fold_assignments"][:-1]}
        with pytest.raises(ValueError, match="fold assignments are invalid"):
            references.Reference(
                values=y, coefficients=ate, policy=chosen
            ).crossfit(broken)
