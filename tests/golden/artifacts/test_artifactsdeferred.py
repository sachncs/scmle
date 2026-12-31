"""Goldens recorded after the first recording, once their modules settled.

Each test here pins a module that was being edited in the working tree when
the goldens were first recorded, or a module in a deferred area, or a module
whose output is a replay of one:

* `scmle.artifacts.bundle.core`, `scmle.artifacts.bundle.outputs`
  (modified in the working tree);
* `scmle.artifacts.bundle.intervals` (conformal intervals, deferred area of
  `scmle.evaluation`);
* `scmle.decision.anytime`, `scmle.monitoring.sequential_tests` (deferred);
* `scmle.artifacts.claims_audit` (its verdicts replay the ledger journal in
  `scmle.assurance.ledger`, deferred and modified);
* `scmle.monitoring.champion` and `Understudy.settle` (paired bootstrap of
  `scmle.evaluation.bootstrap`, deferred and modified);
* the rehearsal parts that launch `scmle serve` (`scmle.serving`, deferred).
"""

import dataclasses
from fractions import Fraction
import json
import pathlib
import sys

import numpy
import pandas
import pytest

from scmle.artifacts import claims_audit
from scmle.artifacts.bundle import model
from scmle.artifacts.bundle import special
from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import seal
from scmle.assurance.charter import decision
import scmle.assurance.charter.rules
from scmle.assurance.ledger import confirm
from scmle.contracts import tasks
from scmle.decision import anytime
from scmle.decision import design
from scmle.decision import rollout
import scmle.evaluation.conformal
from scmle.monitoring import champion
from scmle.monitoring import sequential_tests
from scmle.monitoring import shadow
from scmle.monitoring import spending
from scmle.rehearsal.demo import command
from scmle.rehearsal.faults import harness
from tests.unit.test_claims_audit import ClaimsAudit
from tests.unit.test_claims_audit import KEY

DATA = pathlib.Path(__file__).parent / "data"
ROOT = pathlib.Path(__file__).resolve().parents[3]


class Pending:
    """Builds the decision plans of the anytime and rollout goldens."""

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


class TestCore:
    def test_core(self, golden, fitted, tmp_path):
        bundle, features = fitted.binary()[:2]
        regressor = fitted.regressor()[0]
        shuffled = features[["cat", "num"]].assign(extra=1).head(6)
        features.to_csv(tmp_path / "rows.csv", index=False)
        golden.check(
            "deferredcore",
            {
                "features": bundle.features,
                "classes": bundle.classes,
                "read": bundle.read(tmp_path / "rows.csv").head(3),
                "validate": bundle.validate(shuffled),
                "prepare": bundle.prepare(shuffled),
                "predict": bundle.predict(shuffled),
                "labels": bundle.labels(bundle.prepare(shuffled)),
                "argmax": [bundle.argmax(), regressor.argmax()],
                "proba": bundle.predict_proba(shuffled),
                "probabilities": bundle.probabilities(bundle.prepare(shuffled)),
                "regressorproba": golden.outcome(
                    regressor.predict_proba, shuffled
                ),
                "atypical": golden.outcome(bundle.atypical, shuffled),
                "remember": bundle.remember(shuffled),
                "probable": golden.outcome(regressor.probable),
                "missing": golden.outcome(
                    bundle.predict, pandas.DataFrame({"num": [1.0]})
                ),
            },
        )


class TestOutputs:
    def test_outputs(self, golden, fitted, tmp_path):
        bundle, features = fitted.binary()[:2]
        regressor, rfeatures = fitted.regressor()[:2]
        rows = features.head(2).assign(extra=1)
        ranker = fitted.regressor()[0]
        ranker.schema = model.Training(
            plan=fitted.plan,
            features=rfeatures,
            target="y",
            task=tasks.Task.RANKING.value,
        ).describe(ranker.pipeline)
        ranked = pandas.DataFrame(
            {"num": [0.0, 2.0, 1.0, -1.0], "cat": "a", "q": [1, 1, 2, 2]}
        )
        frame = pandas.DataFrame({"e": ["a", "b", "a", "b", "a"]})
        order = numpy.array([1, 5, 3, 5, 2])
        golden.check(
            "deferredoutputs",
            {
                "newest": [
                    special.Special.newest(frame, "e", order),
                    special.Special.newest(frame, None, order),
                ],
                "score": bundle.score(rows),
                "regressorscore": regressor.score(rfeatures.head(2)),
                "pin": len(bundle.pin(tmp_path / "lock.txt")) > 0,
                "export": golden.outcome(
                    bundle.export,
                    tmp_path / "model.onnx",
                    check=features.head(5),
                ),
                "survival": golden.outcome(
                    bundle.predict_survival, features, [1]
                ),
                "forecast": golden.outcome(bundle.forecast, features),
                "rank": ranker.rank(ranked, "q"),
                "rankrefused": golden.outcome(ranker.rank, ranked, "z"),
            },
            masked=("pipeline.joblib", "model_manifest.json"),
        )


class TestIntervals:
    def test_intervals(self, golden, fitted):
        regressor, features = fitted.regressor()[:2]
        binary, bfeatures = fitted.binary()[:2]
        found = {
            "missing": golden.outcome(regressor.interval, features),
            "methods": [
                golden.outcome(regressor.interval, features, method=method)
                for method in ("quantile", "cv_plus", "box")
            ],
            "sets": golden.outcome(binary.sets, bfeatures),
            "require": golden.outcome(
                regressor.require, scmle.evaluation.conformal.Regression
            ),
        }
        regressor.conformal = scmle.evaluation.conformal.Regression.calibrate(
            numpy.zeros(99), numpy.ones(99)
        )
        found["residual"] = regressor.interval(features.head(3), coverage=0.9)
        found["shifted"] = golden.outcome(
            regressor.interval, features.head(3), shift=True
        )
        found["tilt"] = golden.outcome(
            regressor.tilt, features.head(60), features.tail(60)
        )
        golden.check("deferredintervals", found)


class TestAnytime:
    def test_anytime(self, golden):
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
        golden.check(
            "deferredanytime",
            {
                "orient": stream.orient(),
                "rescale": stream.rescale(values[:5]),
                "bets": anytime.Mixture(null=0.4, size=5).bets(),
                "grow": anytime.Mixture(null=0.4, size=4).grow(values[:6]),
                "accumulate": stream.accumulate(values[:8], 4),
                "growth": [process.growth, process.peak],
                "crossed": [process.crossed(0.05), process.surpassed(0.05)],
                "evidence": process.evidence(),
                "bound": stream.bound(values, 0.05, 6, 8),
                "transform": quarter.transform(arm, values),
                "centred": quarter.transform(arm, values, values * 0.9),
                "centers": design.Allocation.centers(values),
                "fractional": anytime.Stream.fractional(0.05),
                "recentre": half.recentre(arm, values, 0.0),
                "less": half.recentre(
                    arm, values, 0.1, kind=anytime.Lower, sign=-1.0
                ),
                "streams": [
                    {"direction": sides[type(s)], **dataclasses.asdict(s)}
                    for s in streams
                ],
            },
        )

    def test_rollout(self, golden):
        golden.check(
            "deferredrollout",
            {
                "simulate": design.Control(rate=0.10).simulate(
                    Pending.plan(limit=2000), 0.05, 4, 3
                ),
                "feed": {
                    "direction": "greater",
                    **dataclasses.asdict(
                        rollout.Primary(plan=Pending.plan()).feed()
                    ),
                },
                "observe": rollout.Rollout(Pending.plan(), "e", 0.02).observe(
                    numpy.arange(400) % 2,
                    (numpy.arange(400) % 7 == 0).astype(float),
                    {"bounce": (numpy.arange(400) % 5 == 0).astype(float)},
                ),
            },
        )


class TestSequentialTests:
    def test_sequential(self, golden):
        rng = numpy.random.default_rng(3)
        betting = sequential_tests.Betting(0.3, anytime.GREATER, 0.05)
        mixture = sequential_tests.Mixture(
            0.3, anytime.GREATER, 0.05, stride=5, terms=4
        )
        confidence = sequential_tests.Confidence(0.05, points=21)
        tripwire = sequential_tests.Tripwire(0.10, 0.05, 0.05)
        paired = sequential_tests.Comparison(0.0, 0.05)
        values = rng.random(30) * 0.6 + 0.2
        for value in values:
            betting.update(value)
            mixture.update(value)
            confidence.update(value)
            tripwire.update(float(value) * 0.5)
            paired.update(float(value), float(value) * 0.8)
        sequence = spending.Sequence("1/20")
        sequence.register("a")
        sequence.register("b")
        golden.check(
            "deferredsequentialtests",
            {
                "betting": [
                    betting.encode(),
                    betting.evidence,
                    betting.crossed,
                    betting.threshold,
                ],
                "roundtrip": sequential_tests.Betting.decode(
                    betting.encode()
                ).encode(),
                "mixture": [mixture.encode(), mixture.evidence],
                "confidence": confidence.interval,
                "tripwire": tripwire.encode(),
                "paired": [paired.encode(), paired.evidence],
                "order": golden.outcome(sequence.decide, "b", 100.0),
                "decide": sequence.decide("a", 1000.0),
                "wealth": sequence.wealth,
                "validate": [
                    sequential_tests.Betting.validate(0.5, "x"),
                    golden.outcome(sequential_tests.Betting.validate, 1.5, "x"),
                ],
                "refused": golden.outcome(
                    sequential_tests.Betting, 0.0, "greater", 0.05
                ),
            },
        )


class TestClaims:
    def test_claims(self, golden, tmp_path):
        ClaimsAudit.make_run(tmp_path)
        rows = claims_audit.Audit(tmp_path).inventory()
        document = files.Claims(tmp_path).recall()
        ledger = files.Claims(tmp_path).rehydrate()
        golden.check(
            "deferredclaims",
            {
                "inventory": rows,
                "inspect": [
                    claims_audit.Audit(tmp_path).inspect(row["claim_id"])
                    for row in rows
                ],
                "unknown": golden.outcome(
                    claims_audit.Audit(tmp_path).inspect, "h999999"
                ),
                "enrolled": claims_audit.Audit(
                    tmp_path, ledger=ledger
                ).enrolled(),
                "verify": claims_audit.Audit(tmp_path, key=KEY).verify(),
                "unkeyed": claims_audit.Audit(tmp_path).verify(),
                "steps": [
                    seal.Seal(".", document=document, ledger=ledger).anchor(),
                    seal.Seal(
                        ".", document=document, ledger=ledger
                    ).crosscheck(),
                    seal.Seal(".", document=document).rederive(),
                    seal.Seal(".", document=document, ledger=ledger).tally(),
                    seal.Charter(".", ledger=ledger).ruled(None),
                ],
            },
        )

    def test_rules(self, golden, tmp_path):
        rules = scmle.assurance.charter.rules.Procedure(
            ledger="lord++", confirmation="bh"
        )
        ClaimsAudit.make_run(tmp_path, withdraw=False, rules=rules)
        path = tmp_path / confirm.CLAIMS_FILE
        golden.check(
            "deferredclaimsrules",
            {
                "verify": claims_audit.Audit(tmp_path, key=KEY).verify(),
                "ruled": seal.Charter(
                    ".", ledger=files.Claims(tmp_path).rehydrate()
                ).ruled(rules),
                "claims": json.loads(path.read_text())["claims"],
            },
        )


class TestChampion:
    def test_champion(self, golden, fitted):
        rng = numpy.random.default_rng(0)
        frame = fitted.table(400, 3)
        target = pandas.Series(
            (frame.num + rng.normal(0, 0.5, 400) > 0).astype(int)
        )
        good = fitted.binary()[0]
        weak = fitted.build(
            tasks.Task.BINARY,
            "decision_tree",
            "roc_auc",
            lambda table: (table.num > 0.5).astype(int),
        )[0]
        referee = champion.Referee(good, weak, bootstraps=50)
        understudy = shadow.Understudy(good, weak)
        understudy.observe(frame)
        golden.check(
            "deferredchampion",
            {
                "compare": referee.compare(frame, target),
                "settle": understudy.settle(target),
            },
        )


class TestServing:
    def test_rehearse(self, golden, monkeypatch):
        monkeypatch.chdir(ROOT)
        golden.check(
            "deferredrehearse",
            {
                "none": harness.Scenario.rehearse(["no-such-fault"]),
                "interruption": harness.Scenario.rehearse(["job_interruption"]),
                "scenarios": sorted(harness.Scenario.registry),
            },
            masked=(
                "seconds",
                "elapsed",
                "started",
                "finished",
                "pid",
                "port",
                "timestamp",
                "duration",
                "latency",
                # The measured recovery time of the interrupted job.
                "rto",
            ),
        )

    def test_export(self, golden, tmp_path, monkeypatch):
        monkeypatch.chdir(ROOT)
        exported = harness.Folder.export(
            tmp_path / "service", harness.Golden().specify()
        )
        golden.check(
            "deferredexport",
            {
                "files": sorted(
                    str(p.relative_to(exported.path))
                    for p in exported.path.rglob("*")
                ),
                "digest": exported.digest(),
            },
        )

    def test_command(self, golden, capsys, monkeypatch):
        # argparse names the program after argv[0]; fix it so the usage line
        # does not depend on the launcher (pytest or python -m pytest).
        monkeypatch.setattr(sys, "argv", ["pytest", "--help"])
        with pytest.raises(SystemExit) as stopped:
            command.Action.main(sys.stdout, ["--help"])
        golden.check(
            "deferredcommand",
            {"code": stopped.value.code, "output": capsys.readouterr().out},
        )
