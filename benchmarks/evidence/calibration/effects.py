"""Causal and parameter-estimation worlds of the C3 calibration.

Each draw is one trial of a `checks.Scenario`: it simulates data whose
effect or parameter is known in closed form, calls one product estimator
or test as a user would, and returns 0/1 records (or ranks in [0, 1)).
"""

import math
from typing import Any

import numpy
import pandas

from benchmarks.evidence.calibration import checks
from scmle.assurance.charter import causal
from scmle.causal.identification import aipw
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import overid
from scmle.causal.identification import rd
from scmle.causal.identification import synth
from scmle.causal.identification.run import adjustment
from scmle.causal.identification.run import strata
from scmle.evaluation import parameter_estimation
from scmle.evaluation.parameter_estimation import declaration

RD_ROWS = 500
JUMP = 1.0
EFFECT = 1.0
COHORT = 20
PERIODS = 6
RANDOM_ROWS = 200
SUBGROUP = 120
GROUPS = ("a", "b", "c")
CAUSAL_ROWS = 500
MODEL_ROWS = 200
BAYES_ROWS = 50
AIPW_ROWS = 500
IV_ROWS = 500
# A first-stage slope of 0.5 on 500 rows gives an expected robust F near
# 1 + 500 * 0.25 = 126, far above iv.F_THRESHOLD; 0.05 gives one near 2,
# far below it, where the Anderson-Rubin set is the headline.
STRONG = 0.5
WEAK = 0.05
INSTRUMENTS = 3
# Endogeneity: the correlation of the structural and first-stage errors.
ENDOGENEITY = 0.5
# The fewest donors that can reach p <= 1 - LEVEL (synth.Estimate.quorum).
DONORS = synth.Estimate.quorum(1 - checks.LEVEL)
# More pre-periods than donors: the treated unit then lies outside the
# donors' hull with chance one, so no fit is exact and no ratio infinite.
PRE = 2 * DONORS
POST = 5


def jump(rng: numpy.random.Generator) -> dict[str, float]:
    """Sharp RD with a smooth covariate, placebo cutoffs and a flat density.

    The density rank is the randomized rank of the binomial count
    (`checks.Lattice`); the other ranks are of continuous p-values.
    """
    x = rng.uniform(-1, 1, RD_ROWS)
    mean = 0.5 * x - 0.3 * x**2 + JUMP * (x >= 0)
    frame = pandas.DataFrame(
        {
            "x": x,
            "y": mean + 0.5 * rng.standard_normal(RD_ROWS),
            "z": 0.5 * x + rng.standard_normal(RD_ROWS),
        }
    )
    found = rd.Estimate.fit(
        frame, "x", "y", 0.0, checks.LEVEL, covariates=("z",)
    )
    records = {"covered": float(found.low <= JUMP <= found.high)}
    tests = {
        "balance": found.balance.get("z", {}).get("p"),
        "left": found.placebos.get("left_median", {}).get("p"),
        "right": found.placebos.get("right_median", {}).get("p"),
    }
    for name, p in tests.items():
        if p is not None:
            records[f"{name}.rejected"] = float(p <= 1 - checks.LEVEL)
            records[f"{name}.rank"] = checks.rank(p)
    # The density test is an exact binomial count, so its p-value sits on a
    # lattice; its rank is the randomized one (`checks.Lattice`).
    records["density.rejected"] = float(found.density <= 1 - checks.LEVEL)
    mass = checks.Lattice.binomial(found.n_right, found.n_left + found.n_right)
    records["density.rank"] = checks.Lattice.rank(
        found.density, mass, float(rng.uniform())
    )
    return records


def adopt(rng: numpy.random.Generator) -> dict[str, float]:
    """Staggered adoption under parallel trends with a constant effect."""
    starts = [3.0] * COHORT + [4.0] * COHORT + [math.nan] * COHORT
    level = rng.standard_normal(len(starts))
    rows = [
        {
            "unit": unit,
            "time": period,
            "adoption": start,
            "y": level[unit]
            + 0.3 * period
            + EFFECT * (period >= start)
            + rng.standard_normal(),
        }
        for unit, start in enumerate(starts)
        for period in range(PERIODS)
    ]
    found = did.Estimate.fit(
        pandas.DataFrame(rows), "unit", "time", "adoption", "y", checks.LEVEL
    )
    records = {"covered": float(found.low <= EFFECT <= found.high)}
    if found.pretrend is not None:
        records["pretrend.rejected"] = float(found.pretrend <= 1 - checks.LEVEL)
        records["pretrend.rank"] = checks.rank(found.pretrend)
    return records


def question(**changes: Any) -> causal.Question:
    """A randomized charter question on columns `t` and `y`."""
    return causal.Question(
        treatment="t",
        outcome="y",
        estimand="ATE",
        assumptions=("randomized_assignment", "no_interference"),
        strategies=("randomized_diff",),
        **changes,
    )


def randomize(rng: numpy.random.Generator) -> dict[str, float]:
    """Difference in means of a skewed outcome under Bernoulli assignment."""
    t = rng.integers(0, 2, RANDOM_ROWS)
    frame = pandas.DataFrame(
        {"t": t, "y": rng.exponential(1.0, RANDOM_ROWS) + EFFECT * t}
    )
    adapter = adjustment.Experiment(
        question(), frame, 0, "linear", 1 - checks.LEVEL
    )
    found = adapter.estimate(frame, checks.LEVEL)
    return {"covered": float(found.low <= EFFECT <= found.high)}


def divide(rng: numpy.random.Generator) -> dict[str, float]:
    """Declared subgroups with no effect in any, adjusted by Holm."""
    rows = SUBGROUP * len(GROUPS)
    # Subgroups differ in their outcome level, never in the effect (zero).
    shift = numpy.repeat([0.0, 1.0, -1.0], SUBGROUP)
    frame = pandas.DataFrame(
        {
            "g": numpy.repeat(GROUPS, SUBGROUP),
            "t": rng.integers(0, 2, rows),
            "y": shift + rng.standard_normal(rows),
        }
    )
    spec = question(subgroups=(causal.Subgroup(column="g", values=GROUPS),))
    adapter = adjustment.Experiment(spec, frame, 0, "linear", 1 - checks.LEVEL)
    found = strata.Strata(
        adapter=adapter, rows=frame, level=checks.LEVEL
    ).stratify(spec.subgroups)
    first = found["hypotheses"][0]
    records = {"rejected": float(bool(found["rejected"]))}
    if first["skipped"] is None:
        records["covered"] = float(first["low"] <= 0 <= first["high"])
        records["rank"] = checks.rank(first["p_value"])
    return records


def weigh(
    rng: numpy.random.Generator,
    estimator: declaration.EstimatorKind,
    effect: float,
) -> dict[str, float]:
    """A propensity-weighted ATE under measured confounding."""
    x = rng.standard_normal(CAUSAL_ROWS)
    t = (rng.uniform(size=CAUSAL_ROWS) < 1 / (1 + numpy.exp(-0.5 * x))) * 1.0
    y = x + effect * t + rng.standard_normal(CAUSAL_ROWS)
    estimand = parameter_estimation.Estimand(
        name="ate",
        outcome="y",
        population="simulated",
        likelihood="gaussian",
        features=("x", "t"),
        assumptions=("iid",),
    )
    policy = parameter_estimation.Config(
        estimator=estimator,
        covariance="iid",
        treatment=1,
        causal_assumptions=(
            "consistency",
            "conditional_exchangeability",
            "positivity",
        ),
    )
    found = parameter_estimation.Estimator.infer(
        numpy.column_stack([x, t]), y, estimand, policy
    ).parameters[0]
    return {
        "covered": float(found.interval[0] <= effect <= found.interval[1]),
        "rejected": float(found.p_value <= 1 - checks.LEVEL),
        "rank": checks.rank(found.p_value),
    }


def fit(
    rng: numpy.random.Generator, estimator: declaration.EstimatorKind
) -> dict[str, float]:
    """A regression with one real slope `a` and one null slope `b`."""
    x = rng.standard_normal((MODEL_ROWS, 2))
    intercept = -0.5 if estimator == "logistic" else 1.0
    signal = intercept + x[:, 0]
    if estimator == "logistic":
        y = (rng.uniform(size=MODEL_ROWS) < 1 / (1 + numpy.exp(-signal))) * 1.0
        likelihood = "bernoulli"
    else:
        noise = (0.5 + numpy.abs(x[:, 0])) * rng.standard_normal(MODEL_ROWS)
        y = signal + noise
        likelihood = "gaussian"
    estimand = parameter_estimation.Estimand(
        name="slopes",
        outcome="y",
        population="simulated",
        likelihood=likelihood,
        features=("a", "b"),
        assumptions=("iid",),
    )
    policy = parameter_estimation.Config(estimator=estimator)
    found = {
        p.name: p
        for p in parameter_estimation.Estimator.infer(
            x, y, estimand, policy
        ).parameters
    }
    low, high = found["a"].interval
    return {
        "covered": float(low <= 1.0 <= high),
        "rejected": float(found["b"].p_value <= 1 - checks.LEVEL),
        "rank": checks.rank(found["b"].p_value),
    }


def sample(rng: numpy.random.Generator) -> dict[str, float]:
    """Coefficients drawn from the conjugate prior; the credible interval."""
    prior = parameter_estimation.Prior(
        mean=(0.0, 0.0, 0.0),
        precision=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        shape=3.0,
        scale=2.0,
    )
    variance = prior.scale / rng.gamma(prior.shape)
    beta = math.sqrt(variance) * rng.standard_normal(3)
    x = rng.standard_normal((BAYES_ROWS, 2))
    noise = math.sqrt(variance) * rng.standard_normal(BAYES_ROWS)
    y = beta[0] + x @ beta[1:] + noise
    estimand = parameter_estimation.Estimand(
        name="slopes",
        outcome="y",
        population="simulated",
        likelihood="gaussian",
        features=("a", "b"),
        assumptions=("iid",),
    )
    policy = parameter_estimation.Config(
        estimator="bayesian_linear", prior=prior, covariance="iid"
    )
    found = parameter_estimation.Estimator.infer(x, y, estimand, policy)
    low, high = found.parameters[1].interval
    return {"covered": float(low <= beta[1] <= high)}


def confound(rng: numpy.random.Generator, rows: int) -> pandas.DataFrame:
    """Rows with a measured confounder `x`, treatment `t` and outcome `y`."""
    x = rng.standard_normal(rows)
    t = (rng.uniform(size=rows) < 1 / (1 + numpy.exp(-0.5 * x))) * 1.0
    y = x + EFFECT * t + rng.standard_normal(rows)
    return pandas.DataFrame({"x": x, "t": t, "y": y})


def augment(rng: numpy.random.Generator) -> dict[str, float]:
    """AIPW with nuisances frozen on exploration rows, scored on fresh ones.

    The effect is constant, so it is both the ATE and the ATT.
    """
    nuisances = aipw.Nuisances.fit(confound(rng, AIPW_ROWS), ("x",), "t", "y")
    frame = confound(rng, AIPW_ROWS)
    records = {}
    for name, estimand in (("covered", "ATE"), ("treated.covered", "ATT")):
        found = nuisances.estimate(frame, "t", "y", estimand, checks.LEVEL)
        records[name] = float(found.low <= EFFECT <= found.high)
    return records


def instrument(
    rng: numpy.random.Generator, strength: float, count: int
) -> pandas.DataFrame:
    """Valid instruments, a control `w` and an endogenous regressor `d`.

    The structural error is heteroskedastic in the control and correlated
    `ENDOGENEITY` with the first-stage error; it is independent of every
    instrument, which is what validity means.
    """
    z = rng.standard_normal((IV_ROWS, count))
    w = rng.standard_normal(IV_ROWS)
    v = rng.standard_normal(IV_ROWS)
    own = rng.standard_normal(IV_ROWS)
    u = ENDOGENEITY * v + math.sqrt(1 - ENDOGENEITY**2) * own
    d = z.sum(axis=1) * strength + 0.3 * w + v
    frame = pandas.DataFrame({f"z{k}": z[:, k] for k in range(count)})
    frame["w"] = w
    frame["d"] = d
    frame["y"] = EFFECT * d + 0.5 * w + (0.5 + 0.5 * numpy.abs(w)) * u
    return frame


def identify(rng: numpy.random.Generator, strength: float) -> dict[str, float]:
    """The just-identified IV fit: headline, 2SLS and Anderson-Rubin sets."""
    frame = instrument(rng, strength, 1)
    found = iv.Estimate.fit(frame, "d", "y", "z0", ("w",), checks.LEVEL)
    # The weak scenario judges no 2SLS record: the product does not offer
    # that interval as the headline below its F threshold.
    return {
        "covered": float(not found.region().excludes(EFFECT)),
        "anderson.covered": float(
            not iv.Region.named(
                found.ar_kind, found.ar_low, found.ar_high
            ).excludes(EFFECT)
        ),
        "wald.covered": float(found.wald_low <= EFFECT <= found.wald_high),
    }


def overidentify(rng: numpy.random.Generator) -> dict[str, float]:
    """Sargan and Hansen J with every instrument valid.

    The structural error is homoskedastic here: Sargan is valid only then.
    """
    z = rng.standard_normal((IV_ROWS, INSTRUMENTS))
    w = rng.standard_normal(IV_ROWS)
    v = rng.standard_normal(IV_ROWS)
    own = rng.standard_normal(IV_ROWS)
    u = ENDOGENEITY * v + math.sqrt(1 - ENDOGENEITY**2) * own
    d = z.sum(axis=1) * STRONG + 0.3 * w + v
    y = EFFECT * d + 0.5 * w + u
    records = {}
    prepared = overid.Instruments.prepare(y, d, z, w)
    for name, test in (
        ("sargan", overid.Instruments.sargan),
        ("hansen", overid.Instruments.hansen),
    ):
        p = test(prepared)["p_value"]
        if p is not None:
            records[f"{name}.rejected"] = float(p <= 1 - checks.LEVEL)
            records[f"{name}.rank"] = checks.rank(p)
    return records


def donate(rng: numpy.random.Generator) -> dict[str, float]:
    """Synthetic control on exchangeable units with no effect.

    Every unit follows its own level and loading on one shared random-walk
    factor; unit 0 is called treated. Its placebo p-value is then uniform
    on the grid `k / (DONORS + 1)`.
    """
    units = DONORS + 1
    periods = PRE + POST
    factor = numpy.cumsum(rng.standard_normal(periods))
    level = rng.standard_normal(units)
    loading = 1 + 0.3 * rng.standard_normal(units)
    y = (
        level[None, :]
        + factor[:, None] * loading[None, :]
        + rng.standard_normal((periods, units))
    )
    frame = pandas.DataFrame(
        {
            "unit": numpy.tile(numpy.arange(units), periods),
            "time": numpy.repeat(numpy.arange(periods), units),
            "y": y.ravel(),
        }
    )
    found = synth.Estimate.fit(
        frame, "unit", "time", "y", 0, PRE, 1 - checks.LEVEL
    )
    return {
        "rejected": float(found.p_value <= 1 - checks.LEVEL),
        "rank": checks.rank(found.p_value),
    }
