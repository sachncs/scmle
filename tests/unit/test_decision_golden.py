"""Snapshots of the decision layer on fixed inputs (mutation pins).

See `tests/unit/golden.py` and `tests/unit/MUTANTS_decision.md`. Regenerate
with SCMLE_WRITE_GOLDEN=1 only after a reviewed change of behaviour.
"""

import dataclasses
from fractions import Fraction
from pathlib import Path

import numpy
import pytest

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.decision import anytime
from scmle.decision import design
from scmle.decision import netbenefit
from scmle.decision import ope
from scmle.decision import rollout
from scmle.decision import threshold
from scmle.decision.constraints import cuts
from scmle.decision.constraints import rates
from scmle.decision.constraints import satisfaction
from tests.unit import golden

pytestmark = pytest.mark.usefixtures("certified")

FIXTURE = Path(__file__).parents[1] / "fixtures" / "decision_golden.json"


class DecisionGolden:
    """Fixtures and helpers the decision golden tests share."""

    @staticmethod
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

    @staticmethod
    def traffic(n, seed, lift=0.04, bounce_lift=0.0, base=0.10):
        rng = numpy.random.default_rng(seed)
        arm = (rng.random(n) < 0.5).astype(float)
        primary = (rng.random(n) < base + lift * arm).astype(float)
        bounce = (rng.random(n) < 0.2 + bounce_lift * arm).astype(float)
        return arm, primary, {"bounce": bounce}

    @staticmethod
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

    @staticmethod
    def score_world(n, seed):
        rng = numpy.random.default_rng(seed)
        p = rng.beta(1, 6, n)
        y = (rng.random(n) < p).astype(float)
        return p, y

    @staticmethod
    def fairness(criterion="equal_opportunity", gap=0.05):
        return decision.Constraint(
            attribute="sex",
            criterion=criterion,
            gap=gap,
            mechanism="group_thresholds",
            attestation="counsel",
        )

    @staticmethod
    def fair_world(n, seed, shift=0.6):
        rng = numpy.random.default_rng(seed)
        groups = rng.integers(0, 2, n)
        y = (rng.random(n) < 0.3).astype(float)
        centre = y * 1.5 - groups * shift * y
        score = 1 / (1 + numpy.exp(-(rng.normal(centre - 0.75, 1.0))))
        return score, y, groups

    @staticmethod
    def bandit(n, seed):
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=(n, 1))
        mu1 = numpy.clip(0.5 + 0.25 * numpy.tanh(x[:, 0]), 0.05, 0.95)
        behaviour = numpy.column_stack([1 - mu1, mu1])
        action = (rng.random(n) < mu1).astype(int)
        mean = numpy.column_stack(
            [0.3 + 0 * x[:, 0], 0.3 + 0.2 * (x[:, 0] > 0)]
        )
        reward = (rng.random(n) < mean[numpy.arange(n), action]).astype(float)
        treat = (x[:, 0] > 0).astype(float)
        target = numpy.column_stack([1 - treat, treat])
        log = ope.Bandits(
            actions=action,
            rewards=reward,
            behaviour=behaviour,
            target=target,
            booster=mean,
        )
        return x, log

    @staticmethod
    def case_anytime():
        stream = anytime.Upper(low=0.0, high=1.0, null=0.4)
        values = numpy.random.default_rng(1).random(40) * 0.5 + 0.3
        process = anytime.Martingale(stream=stream)
        process.update(values[:25])
        process.update(values[25:])
        arm = (numpy.arange(40) % 2).astype(float)
        quarter = design.Allocation(probability=0.25)
        half = design.Allocation(probability=0.5)
        sides = {anytime.Upper: "greater", anytime.Lower: "less"}
        streams = [
            anytime.Upper.deviations(0.5, 0.0),
            anytime.Lower.contrasts(0.5, 0.1),
            anytime.Upper.clamped(2.0, 0.5),
        ]
        return {
            "grid": anytime.Mixture(null=0.4, size=5).bets(),
            "wealth": anytime.Mixture(null=0.4, size=4).grow(values[:6]),
            "paths": stream.accumulate(values[:8], 4),
            "process": process.growth,
            "max": process.peak,
            "bound": stream.bound(values, 0.05, 6, 8),
            "pseudo": quarter.transform(arm, values),
            "pseudo_c": quarter.transform(arm, values, values * 0.9),
            "center": design.Allocation.centers(values),
            "positive": anytime.Stream.fractional(0.05),
            "centered": half.recentre(arm, values, 0.0),
            "centered_less": half.recentre(
                arm, values, 0.1, kind=anytime.Lower, sign=-1.0
            ),
            "streams": [
                {"direction": sides[type(s)], **dataclasses.asdict(s)}
                for s in streams
            ],
        }

    @staticmethod
    def case_design():
        ids = [f"user-{i}" for i in range(500)]
        half = design.Allocation(probability=0.5)
        control = design.Control(rate=0.10)
        return {
            "assign": design.Allocation(probability=0.3).assign(ids, "salt")[
                :60
            ],
            "rows": control.size(0.02, alpha=0.05, power=0.8),
            "rows_de": control.size(
                0.02, alpha=0.05, power=0.9, design_effect=1.5
            ),
            "srm_p": [half.mismatch(k, 1000) for k in (480, 500, 530, 560)],
            "srm_bf": half.weigh([10, 60, 130], [20, 100, 200]),
            "srm_rej": [
                half.srm(5200, 10000, 0.001),
                half.srm(5600, 10000, 0.001),
            ],
            "stopping": control.simulate(
                DecisionGolden.plan(limit=3000), 0.05, 6, 3
            ),
        }

    @staticmethod
    def case_rollout():
        arm, primary, guards = DecisionGolden.traffic(6000, 0)
        run = rollout.Rollout(DecisionGolden.plan(), "e1", 0.02)
        decisions = [
            run.observe(
                arm[:2000], primary[:2000], {"bounce": guards["bounce"][:2000]}
            ),
            run.observe(arm, primary, guards),
        ]
        arm2, primary2, guards2 = DecisionGolden.traffic(
            6000, 3, bounce_lift=0.08
        )
        harm = rollout.Rollout(DecisionGolden.plan(), "e2", 0.02).observe(
            arm2, primary2, guards2
        )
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
            "hash": rollout.Journal.digest({"a": 1, "b": [1, 2]}),
            "stream": {
                "direction": "greater",
                **dataclasses.asdict(
                    rollout.Primary(plan=DecisionGolden.plan()).feed()
                ),
            },
            "stream_guard": {
                "direction": "less",
                **dataclasses.asdict(
                    rollout.Guard(
                        plan=DecisionGolden.plan(),
                        guard=decision.Guardrail(name="bounce", margin=0.05),
                    ).feed()
                ),
            },
        }

    @staticmethod
    def case_threshold():
        p, y = DecisionGolden.score_world(2000, 0)
        model = DecisionGolden.cost_model()
        sample = threshold.Sample.pair([0.1, 0.9], [0, 1])
        return {
            "bayes": threshold.Threshold.breakeven(5, 100),
            "pl": (sample.risk, sample.labels),
            "check": threshold.Calibration.hosmer(p, y),
            "check_bins": threshold.Calibration.hosmer(p, y, 0.05, 5),
            "recal": threshold.Recalibrator.fit(p**0.6, y),
            "cross": threshold.Sample.pair(p**0.6, y).crossfit(1)[:20],
            "choice": threshold.Thresholding.operate(
                p, y, model, replicates=60
            ),
            "choice_skew": threshold.Thresholding.operate(
                numpy.clip(p**0.5, 0, 1), y, model, replicates=60
            ),
        }

    @staticmethod
    def case_constraints():
        score, y, groups = DecisionGolden.fair_world(3000, 0)
        acts = (score > 0.5).astype(float)
        result = {}
        for name in ("equal_opportunity", "demographic_parity"):
            constraint = DecisionGolden.fairness(name)
            result[name] = {
                "test": satisfaction.Satisfaction.satisfy(
                    y, acts, groups, constraint
                ),
                "fit": cuts.Thresholds.equalize(
                    score, y, groups, constraint, 0.05
                ),
            }
        result["wilson"] = rates.Proportion(count=30, total=100).wilson(1.96)
        result["newcombe"] = rates.Proportion(count=40, total=100).newcombe(
            rates.Proportion(count=20, total=100), 0.9
        )
        prevalence = rates.Prevalence.measure(y, groups)
        result["base"] = prevalence.count()
        result["feasible"] = prevalence.check(
            [
                DecisionGolden.fairness(),
                DecisionGolden.fairness("demographic_parity"),
            ]
        )
        result["price"] = cuts.Toll(threshold=0.05).measure(
            y, acts, (score > 0.6).astype(float), replicates=50, seed=2
        )
        return result

    @staticmethod
    def case_ope():
        x, log = DecisionGolden.bandit(1500, 0)
        out = {}
        for name in ope.ESTIMATORS:
            out[name] = log.evaluate(name)
            out[name + "_clip"] = log.evaluate(name, clip=3.0)
        baseline = numpy.column_stack([numpy.ones(1500), numpy.zeros(1500)])
        out["diff"] = log.contrast(baseline)
        out["weights"] = log.weights(2.0)
        out["terms"] = ope.Estimator.named("dr").terms(log, None)
        out["support"] = log.unsupported(0.4)
        out["mean"] = ope.Influence(values=numpy.arange(10.0)).interval(0.9)
        out["mean_c"] = ope.Influence(
            values=numpy.arange(12.0), clusters=numpy.repeat(numpy.arange(4), 3)
        ).interval(0.9)
        out["policy"] = ope.Cutoff.tune(log, x[:, 0], penalty=0.01)
        model = ope.Ridge.fit(x, log.actions, log.rewards, 2)
        out["model"] = repr(type(model).__name__)
        return out

    @staticmethod
    def case_netbenefit():
        p, y = DecisionGolden.score_world(1500, 1)
        acts = (p > 0.1).astype(float)
        return {
            "hash": netbenefit.Examiner.digest("rule", 0.1),
            "band": netbenefit.Benefit.lowerband(
                y, acts, (0.02, 0.15), replicates=60
            ),
            "band_inc": netbenefit.Benefit.lowerband(
                y,
                acts,
                (0.02, 0.15),
                incumbent=(p > 0.2).astype(float),
                clusters=numpy.arange(1500) // 5,
                replicates=60,
            ),
            "span": netbenefit.Grid(
                thresholds=numpy.array([0.1, 0.2, 0.3])
            ).stretch(numpy.array([False, True, True])),
            "factorize": netbenefit.Clusters.factorize(["a", "b", "a"]).codes,
        }


CASES = {
    "anytime": DecisionGolden.case_anytime,
    "design": DecisionGolden.case_design,
    "rollout": DecisionGolden.case_rollout,
    "threshold": DecisionGolden.case_threshold,
    "constraints": DecisionGolden.case_constraints,
    "ope": DecisionGolden.case_ope,
    "netbenefit": DecisionGolden.case_netbenefit,
}


class TestDecisionGolden:
    """The decision golden tests."""

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_decision_layer_reproduces_its_recorded_outputs(self, name):
        expected, actual = golden.Golden.check(FIXTURE, name, CASES[name])
        assert actual == expected
