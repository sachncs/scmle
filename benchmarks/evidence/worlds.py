"""Simulated worlds of the C3 calibration scenarios added after the first set.

Each function is one trial of a `calibration.checks.Scenario`: it simulates
data from a known truth, calls one product surface as a user would, and
returns 0/1 records (or ranks in [0, 1)) that `calibration` judges. Nothing
here judges; the scenarios, their checks and the nominal levels live in
`calibration.scenarios`, which imports this module. The bootstrap worlds
live in `calibration.resampling`.

The worlds are pre-registered here, before any measurement:

* `effects` and `drift`: the staggered panel of `calibration.effects.adopt`,
  optionally with a linear differential trend on the treated cohorts.
* `bandwidths`: the sharp RD world of `calibration.effects.jump`.
* `nest`, `dose`, `sustain`: hierarchical, continuous-treatment and
  sequential-IPW worlds whose target parameter is known in closed form.
* `discover`: an online stream of hypotheses, a share of them non-null.
* `bet`, `mix`, `sequence`, `compare`, `bound`: anytime-valid procedures fed
  a stream whose mean sits exactly on the null boundary (the least
  favourable point for a one-sided null) or, for confidence sequences and
  bounds, at a known truth.
* `condition`, `temper`, `purity`: the leakage conditional test and the
  screen's two lower bounds; `temper`'s truth is the population skill of
  the fold fits it bootstraps (`skill`), not the oracle R^2.
"""

import dataclasses
from fractions import Fraction
import math

import numpy
import pandas
from scipy import stats

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import association
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import outcome
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.online_fdr import tester
from scmle.causal.identification import did
from scmle.causal.identification import rd
from scmle.contracts import errors
from scmle.decision import anytime
from scmle.evaluation import parameter_estimation
from scmle.evaluation import sequential
from scmle.monitoring import sequential_tests

LEVEL = 0.95
EFFECT = 1.0
# The staggered panel: two adopting cohorts and one never-treated cohort
# of COHORT units over PERIODS periods (as in `calibration.effects.adopt`),
# so the earlier cohort has two pre-periods and the later three.
COHORT = 20
PERIODS = 6
STARTS = (3.0, 4.0)
# A differential trend of 0.2 per period on the treated cohorts: about half
# the standard error of one event-time coefficient (sqrt(4 / COHORT) ~ 0.45),
# so the relative-magnitudes set is tested where its bias term matters but
# the pre-trend does not dominate the drift estimate.
DRIFT = 0.2
# The relative-magnitudes multiple at which the true violation meets the
# restriction with equality: a linear trend changes by the same amount every
# period, before and after adoption.
MULTIPLE = 1.0
RD_ROWS = 500
# Hierarchical world: 30 clusters of 10 rows. Thirty clusters gives the
# t pivot 29 degrees of freedom, inside the range the moment-GLS fit claims;
# the random intercept's standard deviation 0.8 against unit noise puts the
# intraclass correlation near 0.4, where ignoring it would visibly mislead.
CLUSTERS = 30
CLUSTER_ROWS = 10
SPREAD = 0.8
# Continuous treatment: the dose-response slope and the confounder's pull on
# the dose (as in the product's own unit world).
DOSE_ROWS = 400
SLOPE = 1.75
# The confounder's pull on the dose. The treatment variance ratio
# Var(a) / Var(a | x) is 1 + PULL^2: 1.16 here, inside the product's
# finite-fourth-moment bound `continuous.TAIL` = 4 / 3 by about two
# standard errors of its 400-row estimate (sqrt(2 / 400) * 1.16 = 0.08), so
# the world measures the interval where the product gives one. The first
# world's 0.6 (ratio 1.36) lies past the bound, where the product now
# refuses about two trials in three.
PULL = 0.4
# Sequential IPW: 400 subjects over two periods; a per-period effect STEP,
# so the always-treated minus never-treated contrast is 2 * STEP.
SUBJECTS = 400
STEP = 0.5
SEQUENTIAL = (
    "consistency",
    "positivity",
    "sequential_exchangeability",
    "no_unmeasured_time_varying_confounding",
    "time_varying_covariates_are_pre_treatment",
    "complete_follow_up",
)
# Online FDR: a stream of 100 hypotheses, a fifth of them non-null with a
# one-sided z statistic of mean 3 (power ~0.91 at 0.05 one at a time), at
# the conventional FDR level 0.05.
HYPOTHESES = 100
SIGNALS = 0.2
SIGNAL = 3.0
RATE = Fraction(1, 20)
# Anytime-valid streams: 500 observations is past the point where the
# mixture's restarts (every 25) have turned over twenty times; the level is
# the conventional 0.05.
STEPS = 500
ALPHA = 0.05
# The null mean of a Bernoulli stream: one half has the largest variance,
# the hardest case for a variance-adaptive bet.
BOUNDARY = 0.5
# The truth of the confidence sequence and bound worlds: away from one half
# so the grid and the bisection are exercised off-centre.
TRUTH = 0.3
# Looks at which the anytime bound is computed: doubling from 25 to STEPS.
LOOKS = (25, 50, 100, 200, 400, STEPS)
# Paired-loss batches for the promotion e-process: 20 cases each.
BATCH = 20
# Leakage and screen worlds (as in `calibration.intervals`).
SCREEN_ROWS = 300
PROBE_ROWS = 200
PREVALENCE = 0.4
# Screen skill: R^2 of the oracle regression of y on x with slope 0.5 and
# unit noise is 0.25 / 1.25 = 0.2, a small but real skill. The bound targets
# the lower skill of the fold fits it bootstraps (see `skill`).
TILT = 0.5
# Normal quantile nodes of the midpoint rule for `skill`. The integrand is
# the squared gap between the line and a piecewise-linear fit, smooth
# between at most `settings.KNOTS + 1` kinks, so the rule's error is of
# order 1 / GRID (a kink per cell) times the gap's scale (below 1): under
# 1e-4, far below the 0.046 trial-to-trial sd of the skill.
GRID = 20_000
# Record purity: the class-1 rows record the value with chance 0.6, the
# class-0 rows with 0.2; class 1 is then 2 / 3 of the recorded rows, well
# clear of class 0 so the bound's choice of class is stable.
RECORDED = (0.2, 0.6)


def rank(p: float) -> float:
    """The complement of a p-value, uniform on [0, 1) under the null."""
    return min(1.0 - p, math.nextafter(1.0, 0.0))


def panel(rng: numpy.random.Generator, trend: float) -> pandas.DataFrame:
    """The staggered panel, with `trend` per period on the treated cohorts."""
    starts = [s for s in STARTS for ignored in range(COHORT)] + [
        math.nan
    ] * COHORT
    level = rng.standard_normal(len(starts))
    rows = [
        {
            "unit": unit,
            "time": period,
            "adoption": start,
            "y": level[unit]
            + 0.3 * period
            + (0.0 if math.isnan(start) else trend * period)
            + EFFECT * (period >= start)
            + rng.standard_normal(),
        }
        for unit, start in enumerate(starts)
        for period in range(PERIODS)
    ]
    return pandas.DataFrame(rows)


def effects(rng: numpy.random.Generator) -> dict[str, float]:
    """Event-study coefficients under parallel trends and a constant effect.

    The coefficient at event time `e` (against `e = -1`) is EFFECT for
    `e >= 0` and 0 before. Records the Wald interval of the `e = 0`
    coefficient and the product's small-sample joint test
    (`did.Estimate.joint`) of every coefficient at its truth.
    """
    found = did.Estimate.fit(
        panel(rng, 0.0), "unit", "time", "adoption", "y", LEVEL
    )
    events = numpy.asarray(found.events)
    values = numpy.asarray(found.coefficients)
    truth = numpy.where(events >= 0, EFFECT, 0.0)
    gap = values - truth
    quantile = stats.norm.ppf(0.5 + LEVEL / 2)
    first = int(numpy.flatnonzero(events == 0)[0])
    records = {
        "event.covered": float(abs(gap[first]) <= quantile * found.ses[first])
    }
    p = found.joint(truth.tolist(), found.events)
    if p is not None:
        records["joint.rejected"] = float(p <= 1 - LEVEL)
        records["joint.rank"] = rank(p)
    return records


def drift(rng: numpy.random.Generator) -> dict[str, float]:
    """The relative-magnitudes set under a linear differential trend.

    The trend biases the ATT by `DRIFT * horizon`; the set at `MULTIPLE`
    (where the true violation meets the restriction) must still cover the
    effect, which the plain interval need not.
    """
    found = did.Estimate.fit(
        panel(rng, DRIFT), "unit", "time", "adoption", "y", LEVEL
    )
    low, high = found.sensitivity(MULTIPLE)
    return {"covered": float(low <= EFFECT <= high)}


def bandwidths(rng: numpy.random.Generator) -> dict[str, float]:
    """The RD effect refitted at each bandwidth multiple."""
    x = rng.uniform(-1, 1, RD_ROWS)
    mean = 0.5 * x - 0.3 * x**2 + EFFECT * (x >= 0)
    frame = pandas.DataFrame(
        {"x": x, "y": mean + 0.5 * rng.standard_normal(RD_ROWS)}
    )
    found = rd.Estimate.fit(frame, "x", "y", 0.0, LEVEL)
    return {
        f"{name}.covered": float(fit["low"] <= EFFECT <= fit["high"])
        for name, fit in found.sensitivity.items()
    }


def nest(rng: numpy.random.Generator) -> dict[str, float]:
    """A random-intercept model with one real slope `a` and one null `b`."""
    labels = numpy.repeat(numpy.arange(CLUSTERS), CLUSTER_ROWS)
    x = rng.standard_normal((labels.size, 2))
    shift = SPREAD * rng.standard_normal(CLUSTERS)[labels]
    y = 1.0 + x[:, 0] + shift + rng.standard_normal(labels.size)
    estimand = parameter_estimation.Estimand(
        name="slopes",
        outcome="y",
        population="simulated",
        likelihood="gaussian",
        features=("a", "b"),
        assumptions=("iid",),
    )
    policy = parameter_estimation.Config(
        estimator="hierarchical_linear",
        covariance="iid",
        cluster="site",
        hierarchical_assumptions=(
            "random_intercept",
            "cluster_independence",
            "random_effect_exogeneity",
            "constant_residual_variance",
        ),
    )
    found = {
        p.name: p
        for p in parameter_estimation.Estimator.infer(
            x, y, estimand, policy, labels.tolist()
        ).parameters
    }
    low, high = found["a"].interval
    return {
        "covered": float(low <= 1.0 <= high),
        "rejected": float(found["b"].p_value <= 1 - LEVEL),
        "rank": rank(found["b"].p_value),
    }


def dose(rng: numpy.random.Generator) -> dict[str, float]:
    """A continuous dose confounded by `x`, linear in its effect."""
    x = rng.standard_normal(DOSE_ROWS)
    amount = PULL * x + rng.standard_normal(DOSE_ROWS)
    y = 0.8 + SLOPE * amount + 0.45 * x + 0.5 * rng.standard_normal(DOSE_ROWS)
    estimand = parameter_estimation.Estimand(
        name="dose",
        outcome="y",
        population="simulated",
        likelihood="gaussian",
        features=("dose", "x"),
        assumptions=("iid",),
    )
    policy = parameter_estimation.Config(
        estimator="continuous_ipw_ate",
        covariance="iid",
        treatment=0,
        continuous_treatment_assumptions=(
            "consistency",
            "conditional_exchangeability",
            "continuous_treatment_positivity",
            "linear_dose_response",
            "normal_conditional_treatment_density",
        ),
    )
    found = parameter_estimation.Estimator.infer(
        numpy.column_stack([amount, x]), y, estimand, policy
    ).parameters[1]
    low, high = found.interval
    return {"covered": float(low <= SLOPE <= high)}


def regimes(
    rng: numpy.random.Generator,
) -> tuple[pandas.DataFrame, numpy.ndarray]:
    """The sequential-IPW panel of `sustain` and its true propensities.

    The covariate is drawn afresh each period and does not depend on past
    treatment, so the regime means differ by `2 * STEP` exactly; treatment
    depends on the covariate and on the previous treatment.

    Args:
        rng: Source of randomness.

    Returns:
        The long panel (`id`, `t`, `a`, `y`, `b`, `l`) and, subjects by
        periods, the true chance of treatment in each period.
    """
    base = rng.standard_normal(SUBJECTS)
    varying = rng.standard_normal((SUBJECTS, 2))
    chances = numpy.empty((SUBJECTS, 2))
    chances[:, 0] = 1 / (1 + numpy.exp(-varying[:, 0]))
    first = rng.uniform(size=SUBJECTS) < chances[:, 0]
    pull = varying[:, 1] + 1.0 * first - 0.5
    chances[:, 1] = 1 / (1 + numpy.exp(-pull))
    second = rng.uniform(size=SUBJECTS) < chances[:, 1]
    treated = numpy.column_stack([first, second]).astype(float)
    outcome = (
        STEP * treated.sum(axis=1)
        + varying.sum(axis=1)
        + base
        + rng.standard_normal(SUBJECTS)
    )
    frame = pandas.DataFrame(
        {
            "id": numpy.repeat(numpy.arange(SUBJECTS), 2),
            "t": numpy.tile([0, 1], SUBJECTS),
            "a": treated.ravel(),
            "y": numpy.repeat(outcome, 2),
            "b": numpy.repeat(base, 2),
            "l": varying.ravel(),
        }
    )
    return frame, chances


def sustain(
    rng: numpy.random.Generator, trimming: str = "none"
) -> dict[str, float]:
    """Two periods of treatment confounded by a time-varying covariate.

    The panel is `regimes`'. A trial the product refuses for positivity counts
    against it. The product refuses a period only beyond the propensity fit's
    sampling error (`weighting.Logit.overlap`, `SUPPORT = 0.001`). The earlier
    rule, which refused on any fitted value outside `[clip, 1 - clip]`, refused
    120 of the 1,786 trials of the pilot, 113 of them with every true propensity
    inside. The cross-fitted AIPW refuses none, and the trimmed scenario refuses
    none
    (`test_evidence_worlds.test_a_fitted_extreme_within_its_error_is_not_refused`).

    Under `trimming="crump"` the product first drops the subjects whose
    fitted chance of continuing either regime, in some period, lies
    outside that period's Crump et al. (2009) band
    (`sequential.Config.trimming`, `estimator.Crump.select`). The covariates
    here are not moved by earlier treatment, so the kept population is
    fixed before treatment, and since the effect is `STEP` per treated
    period for every subject its contrast is the same `2 * STEP`; the
    truth does not move. In the pilot of 1,786 trials the trimmed scenario
    refused none (97 before the later-period rule).
    """
    frame, ignored = regimes(rng)
    estimand = sequential.Estimand(
        name="sustained",
        subject="id",
        time="t",
        treatment="a",
        outcome="y",
        baseline_covariates=("b",),
        time_varying_covariates=("l",),
        population="simulated",
        assumptions=SEQUENTIAL,
    )
    policy = sequential.Config(trimming=trimming)
    found = sequential.Estimator(estimand, policy).fit(frame).contrast
    low, high = found.interval
    return {"covered": float(low <= 2 * STEP <= high)}


def discover(rng: numpy.random.Generator, rule: str) -> dict[str, float]:
    """One online stream; records a Bernoulli draw of its FDP.

    The false-discovery proportion `V / max(R, 1)` lies in [0, 1]; a draw
    with that chance has mean FDR exactly, so the size check of the draw
    judges the FDR against its level.
    """
    real = rng.uniform(size=HYPOTHESES) < SIGNALS
    z = rng.standard_normal(HYPOTHESES) + SIGNAL * real
    p = stats.norm.sf(z)
    steps = online_fdr.Settings(rule=rule, alpha=RATE).replay(
        [tester.Evidence(p=float(value)) for value in p]
    )
    rejected = numpy.array([s.rejected for s in steps])
    false = int((rejected & ~real).sum())
    share = false / max(int(rejected.sum()), 1)
    return {"false": float(rng.uniform() < share)}


def bet(rng: numpy.random.Generator) -> dict[str, float]:
    """The betting test fed Bernoulli draws at its null mean."""
    test = sequential_tests.Betting(BOUNDARY, anytime.GREATER, ALPHA)
    for value in rng.uniform(size=STEPS) < BOUNDARY:
        test.update(float(value))
    return {"rejected": float(bool(test.surpassed))}


def mix(rng: numpy.random.Generator) -> dict[str, float]:
    """The restarted mixture fed Bernoulli draws at its null mean."""
    test = sequential_tests.Mixture(BOUNDARY, anytime.GREATER, ALPHA)
    for value in rng.uniform(size=STEPS) < BOUNDARY:
        test.update(float(value))
    return {"rejected": float(bool(test.surpassed))}


def sequence(rng: numpy.random.Generator) -> dict[str, float]:
    """The confidence sequence: does the truth stay inside at every step?"""
    interval = sequential_tests.Confidence(ALPHA)
    held = True
    for value in rng.uniform(size=STEPS) < TRUTH:
        low, high = interval.update(float(value))
        held = held and low <= TRUTH <= high
    return {"covered": float(held)}


def compare(rng: numpy.random.Generator) -> dict[str, float]:
    """The promotion e-process when champion and challenger are equal.

    Margin zero: the null "the challenger is not better" holds with
    equality, its least favourable point.
    """
    process = sequential_tests.Comparison(0.0, ALPHA)
    crossed = False
    for ignored in range(STEPS // BATCH):
        champion = (rng.uniform(size=BATCH) < TRUTH).astype(float)
        other = (rng.uniform(size=BATCH) < TRUTH).astype(float)
        crossed = process.update(champion, other) or crossed
    return {"rejected": float(crossed)}


def bound(rng: numpy.random.Generator) -> dict[str, float]:
    """The anytime lower bound at every look of one stream."""
    values = (rng.uniform(size=STEPS) < TRUTH).astype(float)
    stream = anytime.Upper(low=0.0, high=1.0, null=BOUNDARY)
    held = all(stream.bound(values[:look], ALPHA) <= TRUTH for look in LOOKS)
    return {"covered": float(held)}


def condition(rng: numpy.random.Generator) -> dict[str, float]:
    """The conditional test on a feature that only echoes another.

    `x` is `z` plus noise and the outcome depends on `z` alone, so `x` is
    marginally predictive but carries nothing given `z`.
    """
    z = rng.standard_normal(PROBE_ROWS)
    x = z + 0.5 * rng.standard_normal(PROBE_ROWS)
    target = (rng.uniform(size=PROBE_ROWS) < 1 / (1 + numpy.exp(-z))) * 1
    cfg = dataclasses.replace(leakage.CERTIFIED, seed=int(rng.integers(2**31)))
    found = leakage.Conditional.condition(
        pandas.Series(x, name="f"),
        pandas.DataFrame({"z": z}),
        pandas.Series(target),
        "classification",
        cfg,
    )
    return {
        "rejected": float(found.p_value <= cfg.alpha),
        "rank": rank(found.p_value),
    }


def hats(x: numpy.ndarray, cuts: numpy.ndarray) -> numpy.ndarray:
    """The screen's hat basis on `cuts`, flat beyond the end knots."""
    return numpy.column_stack(
        [numpy.interp(x, cuts, unit) for unit in numpy.eye(len(cuts))]
    )


def skill(problem: outcome.Problem, x: numpy.ndarray) -> float:
    """Population skill of the fold fits whose predictions `temper` scores.

    `fitting.Bootstrap.temper` resamples fixed out-of-fold predictions, so its
    target is the skill of the fitted fold models on new rows from the world,
    not the oracle R^2. Each fold's fit is the product's `fitting.Folds.fit` on
    the same basis, scored on `GRID` normal quantile nodes appended as held-out
    rows; the fold losses are weighted by fold size, as the out-of-fold sum of
    squares weights them. With y = TILT x + e and unit noise, the loss of a fit
    f is 1 + E[(TILT x - f(x))^2] and Var(y) = 1 + TILT^2.

    Args:
        problem: The encoded outcome and folds of the trial.
        x: The trial's column.

    Returns:
        1 minus the mean fold loss over Var(y).

    Raises:
        BlockedError: When the product's basis no longer is the hat basis
            on the column's quantile knots, so the nodes cannot be encoded.
            It is not a refusal by the product (not a ValueError), so
            `calibration.run` lets it stop the measurement.
    """
    cuts = numpy.unique(
        numpy.quantile(x, numpy.linspace(0, 1, settings.KNOTS + 1))
    )
    design = fitting.Column(series=pandas.Series(x, name="x")).basis()
    if design.shape != (len(x), len(cuts)) or not numpy.allclose(
        design, hats(x, cuts)
    ):
        raise errors.BlockedError(
            "the screen basis is no longer the hat basis on quantile knots"
        )
    nodes = stats.norm.ppf((numpy.arange(GRID) + 0.5) / GRID)
    stacked = numpy.vstack([design, hats(nodes, cuts)])
    values = numpy.concatenate([problem.y, numpy.zeros(GRID)])[None, :]
    fresh = numpy.arange(len(x), len(x) + GRID)
    gap = 0.0
    for train, test in problem.splits:
        del train
        held = numpy.concatenate([test, fresh])
        fits = fitting.Folds(tests=[held]).fit(values, stacked)[0]
        share = len(test) / len(x)
        gap += share * float(numpy.mean((TILT * nodes - fits[fresh]) ** 2))
    return 1.0 - (1.0 + gap) / (1.0 + TILT**2)


def temper(rng: numpy.random.Generator) -> dict[str, float]:
    """The screen's skill bound against the skill of its fold fits."""
    x = rng.standard_normal(SCREEN_ROWS)
    y = TILT * x + rng.standard_normal(SCREEN_ROWS)
    cfg = dataclasses.replace(leakage.CERTIFIED, seed=int(rng.integers(2**31)))
    problem = outcome.Problem.form(
        pandas.Series(y), "regression", cfg, None, None
    )
    phi = fitting.Column(series=pandas.Series(x, name="x")).basis()
    low = fitting.Bootstrap(rows=len(problem.y)).temper(problem, phi, cfg, rng)
    return {"covered": float(low <= skill(problem, x))}


def purity(rng: numpy.random.Generator) -> dict[str, float]:
    """The record-purity bound with fixed class counts.

    The class counts are fixed, so the base rate the bound standardizes by
    is the population's and the truth is exact.
    """
    positives = round(PREVALENCE * SCREEN_ROWS)
    classes = numpy.repeat([0, 1], [SCREEN_ROWS - positives, positives])
    chances = numpy.asarray(RECORDED)[classes]
    recorded = rng.uniform(size=SCREEN_ROWS) < chances
    weights = numpy.array([1 - PREVALENCE, PREVALENCE]) * RECORDED
    share = weights[1] / weights.sum()
    truth = float(
        association.Recorded.purge(
            numpy.asarray(share), numpy.asarray(PREVALENCE), len(RECORDED)
        )
    )
    low = association.Recorded(flags=recorded).dominance(
        classes, leakage.CERTIFIED, None
    )
    return {"covered": float(low <= truth)}
