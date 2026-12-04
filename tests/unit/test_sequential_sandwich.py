"""The sequential IPW sandwich variance against a simulation."""

import math

import numpy
import pytest
from scipy import stats

from benchmarks.evidence import worlds
from scmle.evaluation import sequential
from scmle.evaluation.sequential import estimator
from scmle.evaluation.sequential import sandwich

# Panels of `worlds.regimes` (400 subjects, two periods) per simulation.
TRIALS = 300
# The sample standard deviation of TRIALS contrasts has a relative standard
# error of about 1 / sqrt(2 (TRIALS - 1)) = 0.041 (normal outcomes); the
# mean reported standard error varies far less. A ratio of the two within
# three of those (0.12) of 1 passes; the influence of the weighted mean
# alone, which treats the propensities as known, gave 1.21 on the trimmed
# estimator (0.326 against 0.270 over 200 panels).
SPREAD = 3.0 / math.sqrt(2.0 * (TRIALS - 1))
# The positivity bound of the simulations: below every fitted propensity of
# the world, so the measurement is of the estimator alone and no panel is
# refused. The product's default bound, 0.01, refuses about 7% of the
# panels, trimmed (20 of these 300) or not, since trimming acts on the
# first period only and the refusals are of the second;
# `calibration` counts those against the product.
CLIP = 1e-4
# The mean of TRIALS contrasts has a standard error of about 0.27 /
# sqrt(TRIALS) = 0.016 (the contrast's spread over `worlds.regimes`
# panels); three of those (0.047) bound the bias of an unbiased estimator.
# Trimming on the second period's propensity, which depends on first-period
# treatment, averaged 0.80 against the truth 1.0.
BIAS = 3.0 * 0.27 / math.sqrt(TRIALS)


def arrays(seed: int) -> dict[str, numpy.ndarray]:
    """One `worlds.regimes` panel as `tabulate`'s arrays."""
    frame, chances = worlds.regimes(numpy.random.default_rng(seed))
    subjects, periods = chances.shape
    shape = (subjects, periods)
    return {
        "treatment": frame["a"].to_numpy().reshape(shape),
        "outcome": frame["y"].to_numpy().reshape(shape),
        "baseline": frame["b"].to_numpy().reshape(shape)[:, :1],
        "time_varying": frame["l"].to_numpy().reshape((*shape, 1)),
    }


def estimand() -> sequential.Estimand:
    """The estimand `worlds.sustain` declares."""
    return sequential.Estimand(
        name="sustained",
        subject="id",
        time="t",
        treatment="a",
        outcome="y",
        baseline_covariates=("b",),
        time_varying_covariates=("l",),
        population="simulated",
        assumptions=worlds.SEQUENTIAL,
    )


def contrast(
    matrices: dict[str, numpy.ndarray], policy: sequential.Config
) -> tuple[float, float]:
    """The contrast and its standard error, as `Estimator.fit` reports."""
    periods = matrices["treatment"].shape[1]
    if policy.trimming == "crump":
        outside, ignored = estimator.select(matrices, policy)
        matrices = {key: value[~outside] for key, value in matrices.items()}
    cumulative, ignored, ignored, fits = estimator.accumulate(
        matrices, list(range(periods)), len(matrices["treatment"]), policy
    )
    critical = float(stats.norm.ppf(0.975))
    regimes, covariance, ignored = estimator.compare(
        estimand(), policy, matrices, (cumulative, fits), critical
    )
    se = math.sqrt(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    return regimes[0].estimate - regimes[1].estimate, se


@pytest.mark.parametrize(
    "policy",
    [
        sequential.Config(trimming="crump", clip=CLIP),
        sequential.Config(clip=CLIP),
    ],
    ids=["crump", "untrimmed"],
)
def test_the_reported_error_matches_the_spread_of_the_contrast(
    policy: sequential.Config,
) -> None:
    found = numpy.array(
        [contrast(arrays(seed), policy) for seed in range(TRIALS)]
    )
    ratio = float(numpy.mean(found[:, 1]) / numpy.std(found[:, 0], ddof=1))
    assert abs(ratio - 1.0) <= SPREAD, ratio


def test_the_trimmed_contrast_is_centred_on_the_truth() -> None:
    policy = sequential.Config(trimming="crump", clip=CLIP)
    found = numpy.array(
        [contrast(arrays(seed), policy)[0] for seed in range(TRIALS)]
    )
    assert abs(float(numpy.mean(found)) - 2 * worlds.STEP) <= BIAS


def test_known_propensities_leave_the_weighted_mean_influence() -> None:
    rng = numpy.random.default_rng(0)
    outcome = rng.standard_normal(50)
    mask = numpy.arange(50) < 25
    weights = rng.uniform(1.0, 2.0, 50)
    influence = sandwich.propagate(
        [], (mask, ~mask), weights, 10.0, outcome, (0.0, 0.0)
    )
    expected = numpy.where(mask, weights * outcome, 0.0) / weights[mask].sum()
    assert influence[:, 0] == pytest.approx(expected)


def test_the_correction_is_the_derivative_of_the_mean() -> None:
    rng = numpy.random.default_rng(1)
    design = numpy.column_stack((numpy.ones(200), rng.standard_normal(200)))
    treatment = (rng.uniform(size=200) < 0.5).astype(float)
    coefficients = numpy.array([0.1, 0.4])
    outcome = rng.standard_normal(200) + treatment

    def mean(theta: numpy.ndarray) -> float:
        chance = 1.0 / (1.0 + numpy.exp(-design @ theta))
        weight = numpy.where(treatment == 1.0, 1.0 / chance, 0.0)
        return float(weight @ outcome / weight.sum())

    chance = 1.0 / (1.0 + numpy.exp(-design @ coefficients))
    fit = sandwich.Fit(design[:, 1:], treatment, chance, -1.0)
    mask = treatment == 1.0
    weights = numpy.where(mask, 1.0 / chance, 1.0)
    center = mean(coefficients)
    influence = sandwich.propagate(
        [fit], (mask, ~mask), weights, 1e9, outcome, (center, 0.0)
    )
    known = sandwich.propagate(
        [], (mask, ~mask), weights, 1e9, outcome, (center, 0.0)
    )
    step = 1e-6
    slope = numpy.array(
        [
            (
                mean(coefficients + step * axis)
                - mean(coefficients - step * axis)
            )
            / (2 * step)
            for axis in numpy.eye(2)
        ]
    )
    score = design * (treatment - chance)[:, None]
    information = design.T @ ((chance * (1 - chance))[:, None] * design)
    expected = score @ numpy.linalg.solve(information, slope)
    assert influence[:, 0] - known[:, 0] == pytest.approx(expected, rel=1e-5)


def test_the_limitations_no_longer_disclaim_propensity_uncertainty() -> None:
    stated = estimator.qualify(sequential.Config(), 0)
    assert "not propagated" not in stated["uncertainty"]
    assert "sandwich" in stated["uncertainty"]
