"""Golden outputs of the decision layer (`scmle.decision`) on fixed inputs.

`scmle.decision.anytime` is deferred (see test_artifactsdeferred.py).
"""

import dataclasses
from fractions import Fraction

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.contracts import tasks
from scmle.decision import design
from scmle.decision import missing
from scmle.decision import netbenefit
from scmle.decision import ope
from scmle.decision import reports
from scmle.decision import rollout
from scmle.decision import threshold
from scmle.decision.constraints import cuts
from scmle.decision.constraints import rates
from scmle.decision.constraints import satisfaction
from tests.unit.test_charter_contracts import CharterContracts

pytestmark = pytest.mark.usefixtures("certified")


class World:
    """Seeded inputs shared by the decision goldens."""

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
    def traffic(n, seed, lift=0.04, bounce=0.0, base=0.10):
        rng = numpy.random.default_rng(seed)
        arm = (rng.random(n) < 0.5).astype(float)
        primary = (rng.random(n) < base + lift * arm).astype(float)
        guard = (rng.random(n) < 0.2 + bounce * arm).astype(float)
        return arm, primary, {"bounce": guard}

    @staticmethod
    def tariff():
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
    def scores(n, seed):
        rng = numpy.random.default_rng(seed)
        p = rng.beta(1, 6, n)
        y = (rng.random(n) < p).astype(float)
        return p, y

    @staticmethod
    def constraint(criterion="equal_opportunity", gap=0.05):
        return decision.Constraint(
            attribute="sex",
            criterion=criterion,
            gap=gap,
            mechanism="group_thresholds",
            attestation="counsel",
        )

    @staticmethod
    def fair(n, seed, shift=0.6):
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
        mu = numpy.clip(0.5 + 0.25 * numpy.tanh(x[:, 0]), 0.05, 0.95)
        behaviour = numpy.column_stack([1 - mu, mu])
        action = (rng.random(n) < mu).astype(int)
        mean = numpy.column_stack(
            [0.3 + 0 * x[:, 0], 0.3 + 0.2 * (x[:, 0] > 0)]
        )
        reward = (rng.random(n) < mean[numpy.arange(n), action]).astype(float)
        treat = (x[:, 0] > 0).astype(float)
        target = numpy.column_stack([1 - treat, treat])
        return x, ope.Bandits(
            actions=action,
            rewards=reward,
            behaviour=behaviour,
            target=target,
            booster=mean,
        )

    @staticmethod
    def charter(fairness=(), plan=None):
        human = (costs.Basis.HUMAN,) * 4
        model = costs.Tariff(
            c_00=0.0,
            c_01=2.0,
            c_10=1.0,
            c_11=0.0,
            low=0.1,
            high=0.5,
            sources=human,
            basis=costs.Basis.HUMAN,
        )
        layer = decision.Layer(
            model=decision.Policy(unit="EUR"), fairness=fairness, rollout=plan
        )
        return CharterContracts.make_charter(costs=model, decision=layer)


class TestDesign:
    def test_design(self, golden):
        ids = [f"user-{i}" for i in range(300)]
        half = design.Allocation(probability=0.5)
        control = design.Control(rate=0.10)
        golden.check(
            "decisiondesign",
            {
                "assign": design.Allocation(probability=0.3).assign(
                    ids, "salt"
                )[:50],
                "size": control.size(0.02, alpha=0.05, power=0.8),
                "sizeeffect": control.size(
                    0.02, alpha=0.05, power=0.9, design_effect=1.5
                ),
                "mismatch": [half.mismatch(k, 1000) for k in (480, 500, 560)],
                "weigh": half.weigh([10, 60, 130], [20, 100, 200]),
                "srm": [
                    half.srm(5200, 10000, 0.001),
                    half.srm(5600, 10000, 0.001),
                ],
                "simulate": control.simulate(
                    World.plan(limit=2000), 0.05, 4, 3
                ),
            },
        )


class TestMissing:
    def test_contrast(self, golden):
        rng = numpy.random.default_rng(4)
        arm = (rng.random(400) < 0.5).astype(float)
        observed = (rng.random(400) < 0.8 - 0.1 * arm).astype(float)
        attrition = missing.Attrition(probability=0.5, level=0.05)
        golden.check(
            "decisionmissing",
            {
                "contrast": attrition.contrast(arm, observed),
                "balanced": attrition.contrast(arm, numpy.ones(400)),
                "refused": golden.outcome(
                    attrition.contrast, arm, observed[:10]
                ),
            },
        )


class TestRollout:
    def test_rollout(self, golden, tmp_path):
        arm, primary, guards = World.traffic(4000, 0)
        run = rollout.Rollout(World.plan(), "e1", 0.02)
        first = run.observe(
            arm[:1500], primary[:1500], {"bounce": guards["bounce"][:1500]}
        )
        second = run.observe(arm, primary, guards)
        arm2, primary2, guards2 = World.traffic(4000, 3, bounce=0.08)
        harm = rollout.Rollout(World.plan(), "e2", 0.02).observe(
            arm2, primary2, guards2
        )
        watchdog = rollout.Watchdog(0.01, 0.05)
        rng = numpy.random.default_rng(5)
        watched = [
            watchdog.observe(
                (rng.random(200) < 0.3).astype(float),
                (rng.random(200) < 0.45).astype(float),
            )
            for ignored in range(3)
        ]
        journal = rollout.Journal()
        journal.append("plan", {"a": 1})
        journal.append("observe", {"b": [1, 2]})
        journal.write(tmp_path / "journal.jsonl")
        reread = rollout.Journal.read(tmp_path / "journal.jsonl")
        centred, carry = rollout.Primary(plan=World.plan()).centre(
            arm[:50], primary[:50]
        )
        golden.check(
            "decisionrollout",
            {
                "first": first,
                "second": second,
                "decision": run.decision(),
                "harm": harm,
                "watchdog": watched,
                "digest": rollout.Journal.digest({"a": 1, "b": [1, 2]}),
                "feed": {
                    "direction": "greater",
                    **dataclasses.asdict(
                        rollout.Primary(plan=World.plan()).feed()
                    ),
                },
                "feedguard": {
                    "direction": "less",
                    **dataclasses.asdict(
                        rollout.Guard(
                            plan=World.plan(),
                            guard=decision.Guardrail(
                                name="bounce", margin=0.05
                            ),
                        ).feed()
                    ),
                },
                "centre": [centred, carry],
                "journal": journal.rows,
                "verified": [journal.verify(), reread.verify()],
                "reread": reread.rows == journal.rows,
            },
            masked=("time", "at", "timestamp", "written"),
        )


class TestThreshold:
    def test_threshold(self, golden):
        p, y = World.scores(1500, 0)
        model = World.tariff()
        rule = threshold.Threshold(threshold=0.2, path="bayes")
        recal = threshold.Threshold(
            threshold=0.2,
            path="recalibrated",
            recalibrator=threshold.Recalibrator(intercept=0.1, slope=0.9),
        )
        pair = threshold.Sample.pair([0.1, 0.9], [0, 1])
        acts = (p > 0.05).astype(float)
        golden.check(
            "decisionthreshold",
            {
                "breakeven": threshold.Threshold.breakeven(5, 100),
                "pair": [pair.risk, pair.labels],
                "hosmer": threshold.Calibration.hosmer(p, y),
                "hosmerbins": threshold.Calibration.hosmer(p, y, 0.05, 5),
                "calibrator": threshold.Recalibrator.fit(p**0.6, y),
                "apply": threshold.Recalibrator(intercept=0.1, slope=0.9).apply(
                    [0.1, 0.5, 0.9]
                ),
                "crossfit": threshold.Sample.pair(p**0.6, y).crossfit(1)[:20],
                "act": [rule.act([0.1, 0.3]), recal.act([0.1, 0.3])],
                "uncalibrated": [rule.uncalibrated, recal.uncalibrated],
                "ruledigest": [rule.digest, recal.digest],
                "bound": threshold.Thresholding.bound(
                    y, acts, model, None, 40, 0
                ),
                "span": rule.span(p, y, model),
                "operate": threshold.Thresholding.operate(
                    p, y, model, replicates=40
                ),
                "skew": threshold.Thresholding.operate(
                    numpy.clip(p**0.5, 0, 1), y, model, replicates=40
                ),
                "fingerprint": sorted(threshold.Thresholding.fingerprint()),
            },
        )

    def test_freeze(self, golden):
        rng = numpy.random.default_rng(7)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=200), "b": rng.normal(size=200)}
        )
        target = pandas.Series(
            (frame.a + rng.normal(scale=0.7, size=200) > 0).astype(int)
        )
        fitted = linear_model.LogisticRegression().fit(frame, target)
        folds = [
            (list(range(100)), list(range(100, 200))),
            (list(range(100, 200)), list(range(100))),
        ]
        probabilities = fitted.predict_proba(frame)[:, 1]
        wrapped, frozen = threshold.Chooser(
            fitted=fitted, charter=World.charter(), seed=0
        ).freeze(probabilities, target.to_numpy() == 1, 200)
        found = {"freeze": frozen, "frozenclass": type(wrapped)}
        for objective in ("none", "f1", "cost"):
            settings = tasks.Threshold(objective=objective, alarm=1, miss=3)
            result = golden.outcome(
                threshold.Chooser(fitted=fitted, charter=None, seed=0).choose,
                linear_model.LogisticRegression,
                (frame, target),
                folds,
                settings,
            )
            if isinstance(result, tuple):
                chosen, description = result
                result = {
                    "description": description,
                    "labels": chosen.predict(frame.head(10)),
                }
            found[objective] = result
        found["refused"] = golden.outcome(
            threshold.Chooser(
                fitted=fitted, charter=CharterContracts.make_charter(), seed=0
            ).freeze,
            probabilities,
            target.to_numpy() == 1,
            200,
        )
        golden.check("decisionfreeze", found)


class TestConstraints:
    def test_satisfy(self, golden):
        score, y, groups = World.fair(2000, 0)
        acts = (score > 0.5).astype(float)
        found = {}
        for name in ("equal_opportunity", "demographic_parity"):
            constraint = World.constraint(name)
            found[name] = {
                "satisfy": satisfaction.Satisfaction.satisfy(
                    y, acts, groups, constraint
                ),
                "equalize": golden.outcome(
                    cuts.Thresholds.equalize, score, y, groups, constraint, 0.05
                ),
                "resample": satisfaction.Satisfaction.resample(
                    y,
                    acts,
                    groups,
                    numpy.arange(2000) // 10,
                    constraint,
                    draws=60,
                ),
                "frontier": cuts.Thresholds.frontier(
                    score, y, groups, constraint, 0.4, [0.5, 0.05, 0.001]
                ),
            }
        found["predictive"] = golden.outcome(
            cuts.Thresholds.equalize,
            score,
            y,
            groups,
            World.constraint("predictive_parity"),
            0.05,
        )
        golden.check("decisionconstraints", found)

    def test_cuts(self, golden):
        score, y, groups = World.fair(800, 1)
        labels = numpy.where(groups == 1, "b", "a")
        acts = (score > 0.5).astype(float)
        fitted = cuts.Thresholds(
            cuts={"a": 0.4, "b": 0.6},
            target=0.1,
            benefit=1.0,
            gap=0.02,
            constrained=True,
        )
        cohort = rates.Cohort(outcomes=y, actions=acts, groups=labels)
        everyone = rates.Demographic()
        positives = rates.Opportunity()
        golden.check(
            "decisioncuts",
            {
                "grid": cuts.GRID,
                "act": fitted.act([0.5, 0.5, 0.7], ["a", "b", "b"]),
                "contrast": [
                    cohort.contrast(criterion)
                    for criterion in (
                        "demographic_parity",
                        "equal_opportunity",
                        "equalized_odds",
                        "predictive_parity",
                    )
                ],
                "align": [
                    everyone.align(score, y, labels, ["a", "b"], 0.25),
                    positives.align(score, y, labels, ["a", "b"], 0.5),
                    everyone.align(score, y, labels, ["a", "c"], 0.5),
                ],
                "sweep": cuts.Thresholds.sweep(
                    (score, y, labels),
                    ["a", "b"],
                    "demographic_parity",
                    0.4,
                    0.025,
                ),
                "toll": cuts.Toll(threshold=0.05).measure(
                    y,
                    acts,
                    (score > 0.6).astype(float),
                    replicates=50,
                    seed=2,
                ),
                "tollclusters": cuts.Toll(threshold=0.05).measure(
                    y,
                    acts,
                    (score > 0.6).astype(float),
                    clusters=numpy.arange(800) // 4,
                    replicates=50,
                    seed=2,
                ),
            },
        )

    def test_rates(self, golden):
        y = numpy.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=float)
        acts = numpy.array([1, 1, 0, 1, 0, 1, 1, 0], dtype=float)
        groups = numpy.array(list("aabbaabb"))
        ys, fair = World.fair(2000, 2)[1:]
        prepared = rates.Cohort.prepare([1, 0], [0, 1], ["x", "y"])
        cohort = rates.Cohort(outcomes=y, actions=acts, groups=groups)
        prevalence = rates.Prevalence.measure(ys, fair)
        golden.check(
            "decisionrates",
            {
                "prepared": [
                    prepared.outcomes,
                    prepared.actions,
                    prepared.groups,
                ],
                "misaligned": golden.outcome(
                    rates.Cohort.prepare, [1, 0], [0, 1], ["x"]
                ),
                "wilson": [
                    rates.Proportion(count=30, total=100).wilson(1.96),
                    golden.outcome(
                        rates.Proportion(count=0, total=0).wilson, 1.96
                    ),
                ],
                "newcombe": rates.Proportion(count=40, total=100).newcombe(
                    rates.Proportion(count=20, total=100), 0.9
                ),
                "tabulate": {
                    criterion: cohort.tabulate(criterion)
                    for criterion in (
                        "demographic_parity",
                        "equal_opportunity",
                        "equalized_odds",
                        "predictive_parity",
                    )
                },
                "unknown": golden.outcome(cohort.tabulate, "calibration"),
                "count": prevalence.count(),
                "check": golden.outcome(
                    prevalence.check,
                    [World.constraint(), World.constraint("predictive_parity")],
                ),
                "feasible": prevalence.check(
                    [
                        World.constraint(),
                        World.constraint("demographic_parity"),
                    ],
                ),
                "constants": [
                    {
                        name: kind.rates
                        for name, kind in rates.Criterion.registry.items()
                    },
                    rates.INCOMPATIBLE,
                    {
                        name: kind.parts
                        for name, kind in rates.Rate.registry.items()
                    },
                    satisfaction.MIN_CLUSTERS,
                    satisfaction.MIN_GROUPS,
                ],
            },
        )

    def test_satisfaction(self, golden):
        constraint = World.constraint("demographic_parity", 0.1)
        tables = {"rate": {"a": (30.0, 100.0), "b": (45.0, 100.0)}}
        small = {"rate": {"a": (3.0, 10.0), "b": (45.0, 100.0)}}
        y = numpy.array([1, 0, 1, 1, 0, 0, 1, 0] * 10, dtype=float)
        acts = numpy.array([1, 1, 0, 1, 0, 1, 1, 0] * 10, dtype=float)
        labels = numpy.array(list("aabbaabb") * 10)
        clusters = numpy.arange(80) // 4
        names, inverse = numpy.unique(clusters, return_inverse=True)
        totals = rates.Cohort(
            outcomes=y, actions=acts, groups=labels
        ).aggregate(["a", "b"], "demographic_parity", inverse, len(names))
        tested = satisfaction.Satisfaction
        golden.check(
            "decisionsatisfaction",
            {
                "screen": tested.screen(tables, 200, constraint, 0.05),
                "screensmall": tested.screen(small, 110, constraint, 0.05),
                "screenfew": tested.screen(
                    tables, 200, constraint, 0.05, enough=False
                ),
                "conclude": [
                    tested.conclude(constraint, 0.02, 0.05, 0.05),
                    tested.conclude(constraint, 0.02, 0.2, 0.05),
                ],
                "aggregate": totals,
                "spread": satisfaction.Totals.spread(totals),
                "bound": satisfaction.Totals(matrix=totals).bound(0.05, 50, 0),
                "labels": [
                    satisfaction.SATISFIED,
                    satisfaction.NOT_SATISFIED,
                    satisfaction.NOT_ASSESSABLE,
                ],
            },
        )


class TestOpe:
    def test_ope(self, golden):
        x, log = World.bandit(1000, 0)
        found = {
            "rows": len(log.actions),
            "taken": log.taken(log.behaviour)[:10],
        }
        for name in ope.ESTIMATORS:
            found[name] = log.evaluate(name)
            found[name + "clip"] = log.evaluate(name, clip=3.0)
        baseline = numpy.column_stack([numpy.ones(1000), numpy.zeros(1000)])
        found["contrast"] = log.contrast(baseline)
        found["weights"] = log.weights(2.0)
        found["terms"] = ope.Estimator.named("dr").terms(log, None)
        found["unsupported"] = log.unsupported(0.4)
        found["screen"] = log.screen(0.4, 0.9)
        found["wald"] = ope.Influence(values=numpy.arange(10.0)).interval(0.9)
        found["waldclusters"] = ope.Influence(
            values=numpy.arange(12.0), clusters=numpy.repeat(numpy.arange(4), 3)
        ).interval(0.9)
        cutoff = ope.Cutoff.tune(log, x[:, 0], penalty=0.01)
        found["tune"] = cutoff
        found["probabilities"] = cutoff.probabilities([-1.0, 0.0, 1.0])
        model = ope.Ridge.fit(x, log.actions, log.rewards, 2)
        found["regress"] = model.predict(x[:5])
        found["unknown"] = golden.outcome(log.evaluate, "nonsense")
        golden.check("decisionope", found)


class TestNetbenefit:
    def test_netbenefit(self, golden):
        p, y = World.scores(1000, 1)
        acts = (p > 0.1).astype(float)
        incumbent = (p > 0.2).astype(float)
        stats = netbenefit.Benefit.columns(y, acts, incumbent)
        means = stats.mean(axis=0)
        rng = numpy.random.default_rng(0)
        grid = numpy.linspace(0.02, 0.15, 5)
        spaced = netbenefit.Grid(thresholds=grid)
        examiner = netbenefit.Examiner("frozen")
        golden.check(
            "decisionnetbenefit",
            {
                "digest": netbenefit.Examiner.digest("rule", 0.1),
                "columns": stats[:5],
                "columnsplain": netbenefit.Benefit.columns(y, acts, None)[:5],
                "diffs": spaced.diffs(means[None, :], True),
                "redraw": netbenefit.Clusters().redraw(stats, 5, rng),
                "factorize": [
                    netbenefit.Clusters.factorize(["a", "b", "a"]).codes,
                    netbenefit.Clusters.factorize(None).codes,
                ],
                "stretch": [
                    netbenefit.Grid(
                        thresholds=numpy.array([0.1, 0.2, 0.3])
                    ).stretch(numpy.array([False, True, True])),
                    netbenefit.Grid(thresholds=numpy.array([0.1, 0.2])).stretch(
                        numpy.array([False, False])
                    ),
                ],
                "band": spaced.band(
                    stats, netbenefit.Clusters(), True, (0.05, 40, 0)
                ),
                "curve": spaced.curve(means, 0),
                "lowerband": netbenefit.Benefit.lowerband(
                    y, acts, (0.02, 0.15), replicates=40
                ),
                "lowerbandincumbent": netbenefit.Benefit.lowerband(
                    y,
                    acts,
                    (0.02, 0.15),
                    incumbent=incumbent,
                    clusters=numpy.arange(1000) // 5,
                    replicates=40,
                ),
                "examiner": examiner.evaluate(
                    "frozen", y, acts, (0.02, 0.15), replicates=40
                ),
                "repeat": golden.outcome(
                    examiner.evaluate,
                    "frozen",
                    y,
                    acts,
                    (0.02, 0.15),
                    replicates=40,
                ),
                "otherrule": golden.outcome(
                    netbenefit.Examiner("frozen").evaluate,
                    "other",
                    y,
                    acts,
                    (0.02, 0.15),
                    replicates=40,
                ),
            },
        )


class TestReports:
    def test_reports(self, golden, tmp_path):
        rng = numpy.random.default_rng(1)
        n = 600
        frame = pandas.DataFrame({"g": rng.choice(["a", "b"], n)})
        outcome = (rng.random(n) < 0.5).astype(float)
        acts = (rng.random(n) < 0.5).astype(float)
        items = (
            decision.Constraint(
                attribute="g",
                criterion="demographic_parity",
                gap=0.3,
                mechanism="reweighing",
            ),
            decision.Constraint(
                attribute="absent",
                criterion="demographic_parity",
                gap=0.3,
                mechanism="reweighing",
            ),
        )
        layer = decision.Layer(
            model=decision.Policy(unit="EUR"), fairness=items, rollout=None
        )
        logged = (rng.random(n) < 0.5).astype(float)
        analysis = reports.Analysis(layer=layer)
        value = analysis.value(acts, outcome, logged, numpy.full(n, 0.5))
        fairness = analysis.fairness(frame, outcome, acts, 0.05)
        experiment = decision.Experiment(
            unit="user",
            primary="conv",
            assignment=0.5,
            delta=0.05,
            tolerance=0.02,
            limit=500,
            promotion=Fraction(1, 20),
            rollback=Fraction(1, 20),
        )
        charter = World.charter(plan=experiment)
        summary = reports.Summary(charter=charter)
        record, journal = summary.plan(0.4)
        folder = reports.Folder(path=tmp_path)
        (tmp_path / "a.json").write_text('{"a": 1}', encoding="utf-8")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.json").write_text("[2]", encoding="utf-8")
        (tmp_path / "c.json").write_text("not json", encoding="utf-8")
        golden.check(
            "decisionreports",
            {
                "digest": [
                    folder.digest("a.json"),
                    folder.digest("absent.json"),
                    golden.outcome(folder.digest, "c.json"),
                ],
                "hashsums": golden.outcome(folder.hashsums),
                "value": value,
                "valuenone": analysis.value(
                    numpy.ones(5), numpy.ones(5), None, None
                ),
                "valuebad": analysis.value(
                    numpy.ones(4),
                    numpy.ones(4),
                    numpy.ones(4),
                    numpy.array([0.5, 1, 0.5, 0.5]),
                ),
                "fairness": fairness,
                "plan": record,
                "journal": journal.rows,
                "noplan": reports.Summary(charter=World.charter()).plan(0.4),
                "noroom": summary.plan(0.99)[0],
                "report": summary.report(None, None, value, fairness, record),
            },
            masked=("time", "at", "timestamp", "written", "created"),
        )
