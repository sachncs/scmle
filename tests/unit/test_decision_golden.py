"""Snapshots of the decision layer on fixed inputs (mutation pins).

See `tests/unit/golden.py` and `tests/unit/MUTANTS_decision.md`. Regenerate
with SCMLE_WRITE_GOLDEN=1 only after a reviewed change of behaviour.
"""

from fractions import Fraction
from pathlib import Path

import numpy
import pytest

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.decision import anytime
from scmle.decision import constraints
from scmle.decision import design
from scmle.decision import netbenefit
from scmle.decision import ope
from scmle.decision import rollout
from scmle.decision import threshold
from tests.unit import golden

pytestmark = pytest.mark.usefixtures("certified")

FIXTURE = Path(__file__).parents[1] / "fixtures" / "decision_golden.json"


def plan(**overrides):
    values = {
        "unit": "user",
        "primary": "conversion",
        "assignment": 0.5,
        "delta": 0.01,
        "tolerance": 0.01,
        "limit": 6000,
        "promotion": Fraction(1, 50),
        "rollback": Fraction(1, 100),
        "guardrails": (decision.Guardrail(name="bounce", margin=0.05),),
    }
    values.update(overrides)
    return decision.Experiment(**values)


def traffic(n, seed, lift=0.04, bounce_lift=0.0, base=0.10):
    rng = numpy.random.default_rng(seed)
    arm = (rng.random(n) < 0.5).astype(float)
    primary = (rng.random(n) < base + lift * arm).astype(float)
    bounce = (rng.random(n) < 0.2 + bounce_lift * arm).astype(float)
    return arm, primary, {"bounce": bounce}


def cost_model():
    return costs.Tariff(
        c_00=0.0,
        c_01=100.0,
        c_10=5.0,
        c_11=0.0,
        low=0.02,
        high=0.15,
        sources=(costs.Basis.HUMAN,) * 4,
        basis=costs.Basis.HUMAN,
    )


def score_world(n, seed):
    rng = numpy.random.default_rng(seed)
    p = rng.beta(1, 6, n)
    y = (rng.random(n) < p).astype(float)
    return p, y


def fairness(criterion="equal_opportunity", gap=0.05):
    return decision.Constraint(
        attribute="sex",
        criterion=criterion,
        gap=gap,
        mechanism="group_thresholds",
        attestation="counsel",
    )


def fair_world(n, seed, shift=0.6):
    rng = numpy.random.default_rng(seed)
    groups = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.3).astype(float)
    centre = y * 1.5 - groups * shift * y
    score = 1 / (1 + numpy.exp(-(rng.normal(centre - 0.75, 1.0))))
    return score, y, groups


def bandit(n, seed):
    rng = numpy.random.default_rng(seed)
    x = rng.normal(size=(n, 1))
    mu1 = numpy.clip(0.5 + 0.25 * numpy.tanh(x[:, 0]), 0.05, 0.95)
    behaviour = numpy.column_stack([1 - mu1, mu1])
    action = (rng.random(n) < mu1).astype(int)
    mean = numpy.column_stack([0.3 + 0 * x[:, 0], 0.3 + 0.2 * (x[:, 0] > 0)])
    reward = (rng.random(n) < mean[numpy.arange(n), action]).astype(float)
    treat = (x[:, 0] > 0).astype(float)
    target = numpy.column_stack([1 - treat, treat])
    log = ope.Bandits(action, reward, behaviour, target, mean)
    return x, log


def case_anytime():
    stream = anytime.Stream(0.0, 1.0, 0.4)
    values = numpy.random.default_rng(1).random(40) * 0.5 + 0.3
    process = anytime.Martingale(stream)
    process.update(values[:25])
    process.update(values[25:])
    arm = (numpy.arange(40) % 2).astype(float)
    return {
        "grid": anytime.bets(0.4, 5),
        "wealth": anytime.grow(values[:6], 0.4, 4),
        "paths": anytime.accumulate(values[:8], stream, 4),
        "process": process.growth,
        "max": process.peak,
        "bound": anytime.bound(values, stream, 0.05, 6, 8),
        "pseudo": anytime.transform(arm, values, 0.25),
        "pseudo_c": anytime.transform(arm, values, 0.25, values * 0.9),
        "center": anytime.centers(values),
        "positive": anytime.fractional(0.05),
        "centered": anytime.recentre(arm, values, 0.5, 0.0),
        "centered_less": anytime.recentre(arm, values, 0.5, 0.1, "less", -1.0),
        "streams": [
            anytime.deviations(0.5, 0.0),
            anytime.contrasts(0.5, 0.1, "less"),
            anytime.clamped(2.0, 0.5),
        ],
    }


def case_design():
    ids = [f"user-{i}" for i in range(500)]
    return {
        "assign": design.assign(ids, "salt", 0.3)[:60],
        "rows": design.size(0.10, 0.02, alpha=0.05, power=0.8),
        "rows_de": design.size(
            0.10, 0.02, alpha=0.05, power=0.9, design_effect=1.5
        ),
        "srm_p": [design.mismatch(k, 1000, 0.5) for k in (480, 500, 530, 560)],
        "srm_bf": design.weigh([10, 60, 130], [20, 100, 200], 0.5),
        "srm_rej": [
            design.srm(5200, 10000, 0.5, 0.001),
            design.srm(5600, 10000, 0.5, 0.001),
        ],
        "stopping": design.simulate(plan(limit=3000), 0.10, 0.05, 6, 3),
    }


def case_rollout():
    arm, primary, guards = traffic(6000, 0)
    run = rollout.Rollout(plan(), "e1", 0.02)
    decisions = [
        run.observe(
            arm[:2000], primary[:2000], {"bounce": guards["bounce"][:2000]}
        ),
        run.observe(arm, primary, guards),
    ]
    arm2, primary2, guards2 = traffic(6000, 3, bounce_lift=0.08)
    harm = rollout.Rollout(plan(), "e2", 0.02).observe(arm2, primary2, guards2)
    monitor = rollout.Watchdog(0.01, 0.05)
    rng = numpy.random.default_rng(5)
    outcomes = [
        monitor.observe(
            (rng.random(200) < 0.3).astype(float),
            (rng.random(200) < 0.45).astype(float),
        )
        for ignored in range(4)
    ]
    return {
        "decisions": decisions,
        "harm": harm,
        "monitor": outcomes,
        "hash": rollout.digest({"a": 1, "b": [1, 2]}),
        "stream": rollout.feed(plan(), None),
        "stream_guard": rollout.feed(
            plan(), decision.Guardrail(name="bounce", margin=0.05)
        ),
    }


def case_threshold():
    p, y = score_world(2000, 0)
    model = cost_model()
    return {
        "bayes": threshold.breakeven(5, 100),
        "pl": threshold.pair([0.1, 0.9], [0, 1]),
        "check": threshold.hosmer(p, y),
        "check_bins": threshold.hosmer(p, y, 0.05, 5),
        "recal": threshold.calibrator(p**0.6, y),
        "cross": threshold.crossfit(p**0.6, y, 1)[:20],
        "choice": threshold.operate(p, y, model, replicates=60),
        "choice_skew": threshold.operate(
            numpy.clip(p**0.5, 0, 1), y, model, replicates=60
        ),
    }


def case_constraints():
    score, y, groups = fair_world(3000, 0)
    acts = (score > 0.5).astype(float)
    result = {}
    for name in ("equal_opportunity", "demographic_parity"):
        constraint = fairness(name)
        result[name] = {
            "test": constraints.satisfy(y, acts, groups, constraint),
            "fit": constraints.equalize(score, y, groups, constraint, 0.05),
        }
    result["wilson"] = constraints.wilson(30, 100, 1.96)
    result["newcombe"] = constraints.newcombe(40, 100, 20, 100, 0.9)
    result["base"] = constraints.count(y, groups)
    result["feasible"] = constraints.check(
        [fairness(), fairness("demographic_parity")], y, groups
    )
    result["price"] = constraints.toll(
        y, acts, (score > 0.6).astype(float), 0.05, replicates=50, seed=2
    )
    return result


def case_ope():
    x, log = bandit(1500, 0)
    out = {}
    for name in ope.ESTIMATORS:
        out[name] = ope.evaluate(log, name)
        out[name + "_clip"] = ope.evaluate(log, name, clip=3.0)
    baseline = numpy.column_stack([numpy.ones(1500), numpy.zeros(1500)])
    out["diff"] = ope.contrast(log, baseline)
    out["weights"] = ope.weights(log, 2.0)
    out["terms"] = ope.terms(log, "dr", None)
    out["support"] = ope.unsupported(log, 0.4)
    out["mean"] = ope.wald(numpy.arange(10.0), None, 0.9)
    out["mean_c"] = ope.wald(
        numpy.arange(12.0), numpy.repeat(numpy.arange(4), 3), 0.9
    )
    out["policy"] = ope.tune(log, x[:, 0], penalty=0.01)
    model = ope.regress(x, log.actions, log.rewards, 2)
    out["model"] = repr(type(model).__name__)
    return out


def case_netbenefit():
    p, y = score_world(1500, 1)
    acts = (p > 0.1).astype(float)
    return {
        "hash": netbenefit.digest("rule", 0.1),
        "band": netbenefit.lowerband(y, acts, (0.02, 0.15), replicates=60),
        "band_inc": netbenefit.lowerband(
            y,
            acts,
            (0.02, 0.15),
            incumbent=(p > 0.2).astype(float),
            clusters=numpy.arange(1500) // 5,
            replicates=60,
        ),
        "span": netbenefit.stretch(
            numpy.array([0.1, 0.2, 0.3]), numpy.array([False, True, True])
        ),
        "factorize": netbenefit.factorize(["a", "b", "a"]),
    }


CASES = {
    "anytime": case_anytime,
    "design": case_design,
    "rollout": case_rollout,
    "threshold": case_threshold,
    "constraints": case_constraints,
    "ope": case_ope,
    "netbenefit": case_netbenefit,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_decision_layer_reproduces_its_recorded_outputs(name):
    expected, actual = golden.check(FIXTURE, name, CASES[name])
    assert actual == expected
