"""Golden outputs of release evaluation, report envelopes and backtests."""

import dataclasses
import json
import types

import numpy
import pandas

from scmle.contracts import evaluation
from scmle.contracts import evidence
from scmle.contracts import tasks
from scmle.evaluation import envelope
from scmle.evaluation import forecasting
from scmle.evaluation import release
from scmle.evaluation.release import assessment
from scmle.evaluation.release import finding
from scmle.evaluation.release import guard
from scmle.evaluation.release import verdict
from scmle.models.forecast import families
from scmle.models.forecast import panel


class Fixtures:
    """Policies, evidence and panels shared by the release tests."""

    @staticmethod
    def record(criterion, decision=evidence.Disposition.ACCEPTED):
        return evidence.Record(
            criterion=criterion,
            claim=f"evidence for {criterion}",
            scope={"release": "beta"},
            inputs={"run": "sha256:run"},
            command="uv run pytest",
            artifact={"path": f"{criterion}.json", "digest": "sha256:item"},
            result=evidence.Outcome.PASS,
            reviewer="release-reviewer",
            observed="2026-10-20T12:00:00+00:00",
            limitations=("Fixture evidence is local and synthetic.",),
            decision=decision,
        )

    @staticmethod
    def policy(fair=False, action=evaluation.Remedy.BLOCK):
        fairness = (
            evaluation.Fairness(
                method=evaluation.Technique.GROUP_REPORT,
                sensitive=("group",),
                metrics=("demographic_parity_difference",),
            )
            if fair
            else evaluation.Fairness(method=evaluation.Technique.NONE)
        )
        gates = (
            (
                evaluation.Equity(
                    metric="demographic_parity_difference",
                    maximum=0.10,
                    evidence=("fairness.report",),
                ),
            )
            if fair
            else ()
        )
        diagnostics = (
            evaluation.Requirement(
                name="metric_uncertainty",
                action=action,
                evidence=("diagnostic.metric",),
            ),
            evaluation.Requirement(
                name="robustness",
                action=evaluation.Remedy.BLOCK,
                evidence=("diagnostic.robustness",),
            ),
        )
        return evaluation.Criteria(
            task=tasks.Task.BINARY,
            metric="roc_auc",
            metrics=(
                evaluation.Declaration(
                    name="roc_auc", direction=evaluation.Orientation.MAXIMIZE
                ),
            ),
            uncertainty=evaluation.Uncertainty(method=evaluation.Method.NONE),
            calibration=evaluation.Calibration(
                method=evaluation.Procedure.NONE
            ),
            fairness=fairness,
            small=evaluation.Subgroups(warning=30, blocking=10),
            explanations=evaluation.Explanations(
                availability=evaluation.Explicability.NONE
            ),
            release=evaluation.Gates(
                metrics=(
                    evaluation.Hurdle(
                        metric="roc_auc",
                        direction=evaluation.Orientation.MAXIMIZE,
                        threshold=0.75,
                    ),
                ),
                diagnostics=diagnostics,
                evidence=("release.manifest",),
                fairness=gates,
            ),
        )

    @classmethod
    def index(cls, policy, decision=evidence.Disposition.ACCEPTED):
        return evidence.Index(
            [
                cls.record(r, decision)
                for r in assessment.Assessment(policy=policy).citations()
            ]
        )


GOOD = {
    "metric_uncertainty": {"estimate": 0.81},
    "robustness": {"scenarios": {}},
}


class TestAssess:
    def test_verdicts(self, golden):
        policy = Fixtures.policy()
        fair = Fixtures.policy(fair=True)
        warn = Fixtures.policy(action=evaluation.Remedy.WARN)
        index = Fixtures.index(policy)
        fairness = {
            "fairness": {
                "available": True,
                "columns": {
                    "group": {"demographic_parity_difference": 0.12},
                    "region": {"demographic_parity_difference": 0.03},
                },
            }
        }
        cases = {
            "pass": verdict.Verdict.assess(
                policy, {"roc_auc": 0.81}, GOOD, {}, index
            ),
            "metric": verdict.Verdict.assess(
                policy, {"roc_auc": 0.7}, GOOD, {}, evidence.Index()
            ),
            "warn": verdict.Verdict.assess(
                warn,
                {"roc_auc": 0.81},
                {
                    "metric_uncertainty": {"error": "failed"},
                    "robustness": {"scenarios": {}},
                },
                {},
                Fixtures.index(warn),
            ),
            "fair": verdict.Verdict.assess(
                fair, {"roc_auc": 0.81}, GOOD, fairness, Fixtures.index(fair)
            ),
            "pending": verdict.Verdict.assess(
                policy,
                {"roc_auc": 0.81},
                {"metric_uncertainty": []},
                {},
                Fixtures.index(policy, evidence.Disposition.REQUIRED),
            ),
            "noindex": verdict.Verdict.assess(
                policy, {"roc_auc": 0.81}, GOOD, {}, None
            ),
            "nopolicy": verdict.Verdict.assess("x", {}, {}, {}, None),
        }
        found = {
            name: {
                "record": outcome,
                "blocked": outcome.blocked,
                "canon": json.loads(outcome.canonize()),
                "tally": outcome.tally(),
            }
            for name, outcome in cases.items()
        }
        golden.check("releaseassess", found)

    def test_parts(self, golden):
        policy = Fixtures.policy(fair=True)
        index = Fixtures.index(policy)
        hurdle = policy.release.metrics[0]
        golden.check(
            "releaseparts",
            {
                "citations": assessment.Assessment(policy=policy).citations(),
                "disparities": [
                    assessment.Fairness.disparities(
                        {"columns": {"g": {"m": 0.2}, "h": {"m": 0.1}}}, "m"
                    ),
                    assessment.Fairness.disparities({"m": 0.3}, "m"),
                    assessment.Fairness.disparities([], "m"),
                ],
                "grade": [
                    assessment.Diagnostics.grade({"x": 0.5}, "x"),
                    assessment.Diagnostics.grade({"x": "bad"}, "x"),
                    assessment.Diagnostics.grade(None, "x"),
                ],
                "unreadable": finding.Finding.unreadable("thing", "why"),
                "judge": [
                    assessment.Assessment(
                        policy=policy, metrics={"roc_auc": 0.8}
                    ).judge(hurdle),
                    assessment.Assessment(
                        policy=policy, metrics={"roc_auc": 0.6}
                    ).judge(hurdle),
                    assessment.Assessment(
                        policy=types.SimpleNamespace(metrics=()),
                        metrics={"roc_auc": 0.8},
                    ).judge(hurdle),
                    assessment.Assessment(policy=policy, metrics={}).judge(
                        hurdle
                    ),
                ],
                "ruling": [
                    assessment.Diagnostics.ruling({"estimate": 1.0}),
                    assessment.Diagnostics.ruling({"error": "x"}),
                    assessment.Diagnostics.ruling({"available": False}),
                ],
                "adjudge": [
                    assessment.Diagnostics(reports=GOOD).adjudge(gate)
                    for gate in policy.release.diagnostics
                ],
                "explain": assessment.Diagnostics(reports=GOOD).explain(
                    policy.explanations
                ),
                "audit": [
                    assessment.Fairness(reports={"fairness": {"m": 0.0}}).audit(
                        gate
                    )
                    for gate in policy.release.fairness
                ],
                "referenced": [
                    assessment.Assessment(
                        policy=policy, index=index
                    ).referenced("release.manifest"),
                    assessment.Assessment(
                        policy=policy, index=index
                    ).referenced("absent"),
                    assessment.Assessment(policy=policy, index=None).referenced(
                        "release.manifest"
                    ),
                ],
                "attest": release.attest(policy, index)
                if hasattr(release, "attest")
                else None,
            },
        )

    def test_guards(self, golden):
        policy = Fixtures.policy()
        index = Fixtures.index(policy)
        outcome = verdict.Verdict.assess(
            policy, {"roc_auc": 0.81}, GOOD, {}, index
        )
        signed = Fixtures.index(policy)
        signed.sign("evidence-key")
        signature = {"signature": {"algorithm": "hmac-sha256", "value": "v"}}
        golden.check(
            "releaseguards",
            {
                "faults": [
                    guard.Faults(
                        plan={
                            "execution_status": "passed",
                            "release_blocked": False,
                        }
                    ).check(outcome)
                    == outcome,
                    guard.Faults(plan={"execution_status": "running"}).check(
                        outcome
                    ),
                    guard.Faults(plan=None).check(outcome),
                ],
                "certify": [
                    guard.Attestation(record=signature, verified=True).check(
                        outcome
                    )
                    == outcome,
                    guard.Attestation(record=signature, verified=False).check(
                        outcome
                    ),
                    guard.Attestation(record={}, verified=True).check(outcome),
                ],
                "countersign": [
                    guard.Countersignature(index=signed, verified=True).check(
                        outcome
                    )
                    == outcome,
                    guard.Countersignature(index=index, verified=False).check(
                        outcome
                    ),
                    guard.Countersignature(index=None, verified=True).check(
                        outcome
                    ),
                ],
                "wrongtype": golden.attempt(guard.Faults(plan=None).check, "x"),
            },
        )

    def test_findings(self, golden):
        item = finding.Finding(
            kind=finding.Kind.METRIC,
            name="roc_auc",
            passed=False,
            blocking=True,
            reason="too low",
            observed=0.6,
            expected=">= 0.75",
        )
        golden.check(
            "releasefindings",
            {
                "finding": item,
                "parse": [
                    golden.attempt(finding.Finding.parse, v)
                    for v in (1, 0.5, "0.25", "x", None, True, float("nan"))
                ],
                "quantify": [
                    golden.attempt(finding.Finding.quantify, "f", v)
                    for v in (0.5, "text", None, [1], True, float("inf"))
                ],
                "kinds": [k.value for k in finding.Kind],
                "readiness": [r.value for r in finding.Readiness],
                "tallies": golden.attempt(finding.Tally.check, {"x": 1}),
                "exhaustive": golden.attempt(verdict.Scorecard.exhaustive, {}),
            },
        )


class TestEnvelope:
    def test_functions(self, golden, tmp_path):
        golden.check(
            "envelope",
            {
                "canon": "hash:"
                + envelope.Envelope.canon({"b": 1, "a": [1, 2]}),
                "counts": envelope.Counts(received=10, used=8, dropped=2),
                "badcounts": golden.attempt(
                    envelope.Counts, received=1, used=2, dropped=0
                ),
                "lowercase": [
                    golden.attempt(envelope.Envelope.lowercase, "ab" * 32, "d"),
                    golden.attempt(envelope.Envelope.lowercase, "AB" * 32, "d"),
                    golden.attempt(envelope.Envelope.lowercase, 5, "d"),
                ],
                "require": [
                    envelope.Envelope.require(tmp_path) == tmp_path,
                    golden.attempt(envelope.Envelope.require, None),
                ],
                "version": envelope.VERSION,
            },
        )


class TestForecasting:
    @staticmethod
    def stores(entities=3, length=60, seed=0, slope=0.3):
        rng = numpy.random.default_rng(seed)
        parts = []
        for entity in range(entities):
            steps = numpy.arange(length)
            values = (
                40.0 * entity
                + slope * steps
                + 10.0 * numpy.sin(2 * numpy.pi * steps / 7)
            )
            parts.append(
                pandas.DataFrame(
                    {
                        "store": f"s{entity}",
                        "day": pandas.date_range("2024-01-01", periods=length),
                        "sales": values + rng.normal(scale=0.5, size=length),
                    }
                )
            )
        return pandas.concat(parts, ignore_index=True)

    @staticmethod
    def spec(**validation):
        return tasks.Config(
            task="forecast",
            data=tasks.Dataset(
                uri="m",
                target="sales",
                time="day",
                group="store",
                horizon=3,
                period=7,
                lags=[1, 7],
                windows=[7],
            ),
            validation=tasks.Validation(
                strategy="rolling", seed=1, **validation
            ),
        )

    def test_backtest(self, golden):
        line = panel.Panel.build(
            pandas.DataFrame({"t": range(30), "v": 2.0 * numpy.arange(30)}),
            "t",
            "v",
        )
        built = panel.Panel.build(self.stores(), "day", "sales", "store")
        report = forecasting.Backtest.roll(
            built,
            7,
            [families.Seasonal(7), families.Smoothing()],
            count=5,
            period=7,
        )
        stopped = forecasting.Backtest.roll(
            line,
            2,
            [families.Seasonal()],
            count=3,
            check=lambda seconds: "stop" if len(seconds) >= 1 else None,
        )
        golden.check(
            "forecastingbacktest",
            {
                "origins": forecasting.Rolling(panel=line, horizon=3).origins(
                    4
                ),
                "stride": forecasting.Rolling(panel=line, horizon=3).origins(
                    2, stride=1
                ),
                "short": golden.attempt(
                    forecasting.Rolling(panel=line, horizon=3).origins, 20
                ),
                "trend": forecasting.Backtest.roll(
                    line, 2, [families.Seasonal()], count=3
                ),
                "stores": report,
                "complete": [report.complete(), stopped.complete()],
                "best": report.best(),
                "serialize": json.loads(report.serialize()),
                "stopped": stopped,
                "duplicate": golden.attempt(
                    forecasting.Backtest.roll,
                    line,
                    2,
                    [families.Seasonal(), families.Seasonal()],
                ),
            },
        )

    def test_helpers(self, golden):
        golden.check(
            "forecastinghelpers",
            {
                "finite": forecasting.Backtest.finite(
                    {"a": [1.0, float("nan")], "b": float("inf"), "c": 2}
                ),
                "spread": [
                    forecasting.Rolling(panel=None, horizon=1).spread(
                        numpy.arange(10.0) ** 2
                    ),
                    forecasting.Rolling(panel=None, horizon=1, period=7).spread(
                        numpy.arange(20.0) ** 1.5
                    ),
                    forecasting.Rolling(panel=None, horizon=1).spread(
                        numpy.ones(5)
                    ),
                ],
                "pad": [
                    forecasting.Rolling(panel=None, horizon=4).pad(
                        numpy.array([1.0, 2.0])
                    ),
                    forecasting.Rolling(panel=None, horizon=2).pad(
                        numpy.array([1.0, 2.0, 3.0])
                    ),
                ],
                "compare": [
                    forecasting.Backtest.compare(
                        numpy.arange(1.0, 9.0), numpy.arange(2.0, 10.0)
                    ),
                    forecasting.Backtest.compare(numpy.ones(3), numpy.ones(3)),
                ],
                "mean": [
                    forecasting.Backtest.mean(
                        numpy.array([1.0, numpy.nan, 3.0])
                    ),
                    forecasting.Backtest.mean(numpy.array([numpy.nan])),
                ],
                "stack": forecasting.Rolling(panel=None, horizon=2).table(
                    [numpy.array([[1.0, 2.0]]), numpy.array([[3.0, 4.0]])]
                ),
                "averages": forecasting.Backtest.averages(
                    numpy.array([[1.0, numpy.nan], [3.0, 4.0]])
                ),
            },
        )

    def test_run(self, golden):
        spec = self.spec(folds=3)
        frame = self.stores()
        built = panel.Panel.build(frame, "day", "sales", "store")
        golden.check(
            "forecastingrun",
            {
                "run": forecasting.Backtest.run(spec, frame),
                "contenders": [
                    m.name for m in forecasting.Spec(config=spec).contenders()
                ],
                "spacing": [
                    forecasting.Spec(config=spec).spacing(built),
                    forecasting.Spec(
                        config=self.spec(folds=3, horizon=7)
                    ).spacing(built),
                ],
            },
        )


class TestScorecard:
    def test_scorecard(self, golden):
        policy = Fixtures.policy()
        outcome = verdict.Verdict.assess(
            policy, {"roc_auc": 0.7}, GOOD, {}, None
        )
        replaced = dataclasses.replace(outcome, reasons=outcome.reasons)
        golden.check(
            "releasescorecard",
            {
                "tally": outcome.tally(),
                "equal": replaced == outcome,
                "fields": sorted(f.name for f in dataclasses.fields(outcome)),
            },
        )
