"""The doubly robust continuous-treatment dose-response slope.

The calibration class is the simulation check the module docstring of
`scmle.evaluation.parameter_estimation.robust` refers to: the parametric
second step and its stacked sandwich are not results of Kennedy et al.
(2017), so their coverage is measured here.
"""

import math

import numpy
import pytest
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation import parameter_estimation
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import continuous
from scmle.evaluation.parameter_estimation import declaration
from scmle.evaluation.parameter_estimation import robust

ASSUMPTIONS = (
    "consistency",
    "conditional_exchangeability",
    "continuous_treatment_positivity",
    "linear_dose_response",
    "normal_conditional_treatment_density",
)
SLOPE = 1.75
# The C3 calibration world (benchmarks/evidence/worlds.py `dose`): 400 rows
# and a confounder pull of 0.4, so Var(a) / Var(a | x) = 1.16 < 4 / 3.
ROWS = 400
PULL = 0.4
NOMINAL = 0.95
TRIALS = 1000
# Three binomial standard errors of a coverage rate at the nominal level
# over `TRIALS` trials: 3 * sqrt(0.95 * 0.05 / 1000) = 0.0207. A correct
# interval falls outside this band in about 0.3 percent of seeds.
BAND = 3.0 * math.sqrt(NOMINAL * (1.0 - NOMINAL) / TRIALS)
# The largest fraction of seeded worlds the estimator may refuse (variance
# ratio reaching continuous.TAIL) before a coverage or bias rate is read; the
# refused worlds are left out of the rate, so their share is bounded first.
# Measured: 6 of 1000 on the C3 world, at most 1 of 300 when misspecified.
REFUSALS = 0.01
# Trials per misspecified world in the double-robustness checks.
REPEATS = 300
# Rows of the leave-one-out check of the influence. The central difference
# of a dropped and a duplicated row cancels the second-order term of the
# expansion, so it differs from the influence only by terms of relative
# order 1 / n (the degrees-of-freedom corrections of the nuisance variance
# fits among them). GAP = 6 / n = 0.02 at 300 rows bounds the
# root-mean-square relative difference. Measured on the seeded world below:
# 0.006 with every term, at least 0.066 with any one correction removed.
JACKKNIFE = 300
GAP = 6.0 / JACKKNIFE
# A mean is called unbiased when it lies within four Monte Carlo standard
# errors of the truth (a false alarm in about 6 in 100,000 seeds).
SPREAD = 4.0


class Worlds:
    """Simulated rows with a continuous dose confounded by `x`."""

    @classmethod
    def policy(cls, estimator="continuous_aipw_ate", covariance="iid"):
        """Builds the policy of a continuous-treatment estimator."""
        return config.Config(
            estimator=estimator,
            covariance=covariance,
            cluster="site" if covariance == "clustered" else None,
            treatment=0,
            continuous_treatment_assumptions=ASSUMPTIONS,
        )

    @classmethod
    def estimand(cls):
        """Builds the dose estimand."""
        return declaration.Estimand(
            name="dose",
            outcome="y",
            population="simulated",
            likelihood="gaussian",
            features=("dose", "x"),
            assumptions=("iid",),
        )

    @classmethod
    def draw(cls, rng, kind="linear", rows=ROWS):
        """Draws one world.

        `linear` is the C3 world, where both nuisance models are right.
        `treatment` makes the dose mean quadratic in `x`, so the Gaussian
        linear treatment model is wrong and the outcome model right.
        `outcome` adds `0.3 a x^2` and `sin(2x)` to the outcome, so the
        additive outcome model is wrong and the treatment model right; its
        average dose-response slope is `SLOPE + 0.3 E[x^2] = SLOPE + 0.3`.
        """
        x = rng.standard_normal(rows)
        noise = rng.standard_normal(rows)
        dose = PULL * x + noise
        if kind == "treatment":
            dose = 0.3 * x + 0.25 * (x**2 - 1.0) + noise
        y = 0.8 + SLOPE * dose + 0.45 * x + 0.5 * rng.standard_normal(rows)
        if kind == "outcome":
            y = y + 0.3 * dose * x**2 + 0.3 * numpy.sin(2.0 * x)
        return numpy.column_stack([dose, x]), y

    @classmethod
    def fit(cls, matrix, y, estimator="continuous_aipw_ate"):
        """Fits the slope through the public entry point."""
        found = parameter_estimation.Estimator.infer(
            matrix, y, cls.estimand(), cls.policy(estimator)
        )
        return found.parameters[1], found

    @classmethod
    def repeat(cls, rng, kind, truth, trials, estimator="continuous_aipw_ate"):
        """Fits `trials` worlds, skipping the ones the estimator refuses.

        Returns:
            The slopes and whether each interval covered `truth`.
        """
        slopes = []
        covered = []
        for ignored in range(trials):
            matrix, y = cls.draw(rng, kind)
            try:
                slope = cls.fit(matrix, y, estimator)[0]
            except errors.InputError:
                continue
            slopes.append(slope.estimate)
            covered.append(slope.interval[0] <= truth <= slope.interval[1])
        return slopes, covered


class TestKernel:
    """Pair sums of the treatment density."""

    def world(self, rows=60):
        rng = numpy.random.default_rng(3)
        x = rng.standard_normal(rows)
        dose = PULL * x + rng.standard_normal(rows)
        design = numpy.column_stack([numpy.ones(rows), x])
        alpha = numpy.linalg.lstsq(design, dose, rcond=None)[0]
        variance = float(numpy.var(dose - design @ alpha, ddof=2))
        return dose, design, alpha, variance

    def dense(self, dose, design, alpha, variance):
        means = design @ alpha
        return stats.norm.pdf(
            dose[None, :], means[:, None], math.sqrt(variance)
        )

    def test_the_marginal_is_the_covariate_average_of_the_density(self):
        dose, design, alpha, variance = self.world()
        kernel = robust.Kernel(
            treatment=dose, design=design, coefficients=alpha, variance=variance
        )
        marginal, ignored = kernel.marginal()
        cells = self.dense(dose, design, alpha, variance)
        numpy.testing.assert_allclose(marginal, cells.mean(axis=0))

    def test_the_score_is_the_derivative_of_the_log_marginal(self):
        dose, design, alpha, variance = self.world()
        ignored, scores = robust.Kernel(
            treatment=dose, design=design, coefficients=alpha, variance=variance
        ).marginal()
        step = 1e-6
        parameters = numpy.append(alpha, variance)
        for index in range(len(parameters)):
            up = parameters.copy()
            down = parameters.copy()
            up[index] += step
            down[index] -= step
            numeric = (
                numpy.log(self.dense(dose, design, up[:-1], up[-1]).mean(0))
                - numpy.log(
                    self.dense(dose, design, down[:-1], down[-1]).mean(0)
                )
            ) / (2 * step)
            numpy.testing.assert_allclose(
                scores[:, index], numeric, rtol=1e-5, atol=1e-7
            )

    def test_blocks_do_not_change_the_projection(self, monkeypatch):
        dose, design, alpha, variance = self.world()
        weights = numpy.column_stack([numpy.ones(len(dose)), dose])
        kernel = robust.Kernel(
            treatment=dose, design=design, coefficients=alpha, variance=variance
        )
        whole = kernel.project(weights)
        monkeypatch.setattr(robust, "CELLS", 7 * len(dose))
        split = kernel.project(weights)
        numpy.testing.assert_allclose(whole, split)
        cells = self.dense(dose, design, alpha, variance)
        numpy.testing.assert_allclose(whole, cells @ weights / len(dose))


class TestRobust:
    """Fits through `parameter_estimation.Estimator.infer`."""

    def test_a_fit_recovers_the_slope_and_agrees_with_its_reference(self):
        matrix, y = Worlds.draw(numpy.random.default_rng(4))
        slope, found = Worlds.fit(matrix, y)
        assert slope.name == "dose_dose_response_slope"
        assert abs(slope.estimate - SLOPE) < 4 * slope.standard_error
        assert found.reference["passed"]
        assert found.diagnostics["estimator_family"] == "causal_continuous_aipw"
        assert found.diagnostics["nuisance_model_uncertainty"] == "propagated"
        assert found.diagnostics["degrees_of_freedom"] > 1

    def test_the_policy_record_keeps_the_continuous_fields(self):
        record = Worlds.policy().encode()
        assert record["estimator"] == "continuous_aipw_ate"
        assert record["treatment"] == 0
        assert record["assumptions"]["continuous"] == ASSUMPTIONS

    def test_a_clustered_fit_reports_cluster_uncertainty(self):
        matrix, y = Worlds.draw(numpy.random.default_rng(5))
        labels = numpy.repeat(numpy.arange(40), 10).tolist()
        found = parameter_estimation.Estimator.infer(
            matrix,
            y,
            Worlds.estimand(),
            Worlds.policy(covariance="clustered"),
            labels,
        )
        assert found.diagnostics["cluster_uncertainty"]["cluster_count"] == 40

    def test_heavy_tailed_weights_are_refused(self):
        rng = numpy.random.default_rng(6)
        x = rng.standard_normal(ROWS)
        dose = 0.8 * x + rng.standard_normal(ROWS)
        y = SLOPE * dose + x + rng.standard_normal(ROWS)
        with pytest.raises(errors.InputError, match="no finite fourth moment"):
            Worlds.fit(numpy.column_stack([dose, x]), y)
        assert pytest.approx(4.0 / 3.0) == continuous.TAIL

    def test_a_constant_treatment_is_refused(self):
        rng = numpy.random.default_rng(7)
        matrix = numpy.column_stack(
            [numpy.repeat([0.0, 1.0, 2.0], 20), rng.standard_normal(60)]
        )
        with pytest.raises(errors.InputError, match="four distinct"):
            robust.Nuisance.fit(
                matrix, rng.standard_normal(60), Worlds.policy()
            )


class TestInfluence:
    """The stacked-sandwich influence against leave-one-out refits."""

    def slope(self, matrix, y):
        """Fits the intercept and slope without the public wrapper."""
        state = robust.Nuisance.fit(matrix, y, Worlds.policy())
        return state.regress()

    def gaps(self, kind, seed):
        """Returns the relative gaps of the full and score-only influence.

        The pseudo-value of row `i` averages ``(n + 1)(b_(+i) - b)`` and
        ``(n - 1)(b - b_(-i))``, where `b_(+i)` refits with row `i`
        duplicated and `b_(-i)` without it. Each gap is the root mean square
        of the difference from these pseudo-values, relative to their own
        root mean square, for the intercept and the slope.
        """
        matrix, y = Worlds.draw(
            numpy.random.default_rng(seed), kind, rows=JACKKNIFE
        )
        state = robust.Nuisance.fit(matrix, y, Worlds.policy())
        point = state.regress()
        pseudo = []
        for row in range(JACKKNIFE):
            keep = numpy.arange(JACKKNIFE) != row
            minus = self.slope(matrix[keep], y[keep])
            plus = self.slope(
                numpy.vstack((matrix, matrix[row : row + 1])),
                numpy.append(y, y[row]),
            )
            pseudo.append(
                (
                    (JACKKNIFE + 1) * (plus - point)
                    + (JACKKNIFE - 1) * (point - minus)
                )
                / 2.0
            )
        pseudo = numpy.asarray(pseudo)
        dose = numpy.column_stack((numpy.ones(JACKKNIFE), state.treatment))
        bread = numpy.linalg.inv(dose.T @ dose / JACKKNIFE)
        score = dose * (state.pseudo - dose @ point)[:, None] @ bread.T
        full = state.influence(point)
        scale = numpy.sqrt(numpy.mean(pseudo**2, axis=0))
        return (
            numpy.sqrt(numpy.mean((full - pseudo) ** 2, axis=0)) / scale,
            numpy.sqrt(numpy.mean((score - pseudo) ** 2, axis=0)) / scale,
        )

    def test_the_influence_matches_the_leave_one_out_refits(self):
        full, score = self.gaps("linear", 12)
        assert numpy.all(full <= GAP)
        assert numpy.all(score > GAP)


class TestCalibration:
    """Simulation calibration of the interval and of double robustness."""

    def test_the_interval_covers_at_the_nominal_rate(self):
        covered = Worlds.repeat(
            numpy.random.default_rng(20261226), "linear", SLOPE, TRIALS
        )[1]
        assert TRIALS - len(covered) <= REFUSALS * TRIALS
        assert abs(numpy.mean(covered) - NOMINAL) <= BAND

    @pytest.mark.parametrize(
        ("kind", "truth"),
        [("treatment", SLOPE), ("outcome", SLOPE + 0.3)],
    )
    def test_one_wrong_nuisance_model_leaves_the_slope_unbiased(
        self, kind, truth
    ):
        slopes = Worlds.repeat(
            numpy.random.default_rng(11), kind, truth, REPEATS
        )[0]
        assert REPEATS - len(slopes) <= REFUSALS * REPEATS
        error = numpy.std(slopes) / math.sqrt(len(slopes))
        assert abs(numpy.mean(slopes) - truth) <= SPREAD * error

    def test_a_wrong_treatment_model_keeps_nominal_coverage(self):
        covered = Worlds.repeat(
            numpy.random.default_rng(11), "treatment", SLOPE, REPEATS
        )[1]
        assert REPEATS - len(covered) <= REFUSALS * REPEATS
        three = 3.0 * math.sqrt(NOMINAL * (1.0 - NOMINAL) / len(covered))
        assert abs(numpy.mean(covered) - NOMINAL) <= three

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "known liberal: with the outcome model wrong the pseudo-outcome "
            "carries the weights, whose moments with Gaussian confounders "
            "stop below order 3 at this overlap (continuous.TAIL), so the "
            "sandwich is noisy; measured 0.86 to 0.90"
        ),
    )
    def test_a_wrong_outcome_model_keeps_nominal_coverage(self):
        covered = Worlds.repeat(
            numpy.random.default_rng(11), "outcome", SLOPE + 0.3, REPEATS
        )[1]
        three = 3.0 * math.sqrt(NOMINAL * (1.0 - NOMINAL) / len(covered))
        assert abs(numpy.mean(covered) - NOMINAL) <= three

    def test_the_weighted_estimator_is_biased_where_this_one_is_not(self):
        slopes = Worlds.repeat(
            numpy.random.default_rng(11),
            "treatment",
            SLOPE,
            REPEATS,
            "continuous_ipw_ate",
        )[0]
        error = numpy.std(slopes) / math.sqrt(len(slopes))
        assert abs(numpy.mean(slopes) - SLOPE) > SPREAD * error


class TestSpread:
    def test_the_minimum_number_of_treatment_levels_is_accepted(self):
        levels = numpy.arange(declaration.MIN_TREATMENT_LEVELS, dtype=float)

        assert robust.Robust.spread(levels) == pytest.approx(
            numpy.var(levels, ddof=1)
        )

    def test_one_level_fewer_is_refused(self):
        levels = numpy.arange(declaration.MIN_TREATMENT_LEVELS - 1, dtype=float)

        with pytest.raises(errors.InputError, match="distinct treatment"):
            robust.Robust.spread(levels)
