"""Deferred goldens: written, not yet recorded.

Each test here pins a module that was being edited in the working tree when
the goldens were recorded, or a module in a deferred area, or a module whose
output is a replay of one:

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

Every test is skipped while its expected file is missing, also when
recording. Record them once those modules are settled, with both
SCMLE_GOLDEN_DEFERRED=1 and SCMLE_GOLDEN_RECORD=1.
"""

from fractions import Fraction
import json
import os
import pathlib

import numpy
import pandas
import pytest

from scmle.artifacts import claims_audit
from scmle.artifacts.bundle import model
from scmle.artifacts.bundle import outputs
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
from scmle.rehearsal.demo import command
from scmle.rehearsal.faults import catalogue
from scmle.rehearsal.faults import harness
from tests.unit.test_claims_audit import KEY
from tests.unit.test_claims_audit import make_run

DATA = pathlib.Path(__file__).parent / "data"
ROOT = pathlib.Path(__file__).resolve().parents[3]


class Pending:
    """Skips a golden until its expected file is recorded."""

    @staticmethod
    def until(name):
        return pytest.mark.skipif(
            not (DATA / f"{name}.json").exists()
            and os.environ.get("SCMLE_GOLDEN_DEFERRED") != "1",
            reason=f"deferred golden {name}: record once its module settles",
        )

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
            "guardrails": (decision.Guardrail("bounce", margin=0.05),),
        }
        values.update(overrides)
        return decision.Experiment(**values)


class TestCore:
    @Pending.until("deferredcore")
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
    @Pending.until("deferredoutputs")
    def test_outputs(self, golden, fitted, tmp_path):
        bundle, features = fitted.binary()[:2]
        regressor, rfeatures = fitted.regressor()[:2]
        rows = features.head(2).assign(extra=1)
        ranker = fitted.regressor()[0]
        ranker.schema = model.describe(
            ranker.pipeline,
            fitted.plan,
            rfeatures,
            "y",
            tasks.Task.RANKING.value,
            None,
            "",
            None,
            None,
        )
        ranked = pandas.DataFrame(
            {"num": [0.0, 2.0, 1.0, -1.0], "cat": "a", "q": [1, 1, 2, 2]}
        )
        frame = pandas.DataFrame({"e": ["a", "b", "a", "b", "a"]})
        order = numpy.array([1, 5, 3, 5, 2])
        golden.check(
            "deferredoutputs",
            {
                "newest": [
                    outputs.newest(frame, "e", order),
                    outputs.newest(frame, None, order),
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
    @Pending.until("deferredintervals")
    def test_intervals(self, golden, fitted):
        regressor, features = fitted.regressor()[:2]
        binary, bfeatures = fitted.binary()[:2]
        found = {
            "missing": golden.outcome(regressor.predict_interval, features),
            "methods": [
                golden.outcome(
                    regressor.predict_interval, features, method=method
                )
                for method in ("quantile", "cv_plus", "box")
            ],
            "sets": golden.outcome(binary.predict_set, bfeatures),
            "require": golden.outcome(regressor.require, "regression"),
        }
        regressor.conformal = scmle.evaluation.conformal.Calibrator.calibrate(
            numpy.zeros(99), numpy.ones(99)
        )
        found["residual"] = regressor.predict_interval(
            features.head(3), coverage=0.9
        )
        found["shifted"] = golden.outcome(
            regressor.predict_interval, features.head(3), shift=True
        )
        found["tilt"] = golden.outcome(
            regressor.tilt, features.head(60), features.tail(60)
        )
        golden.check("deferredintervals", found)


class TestAnytime:
    @Pending.until("deferredanytime")
    def test_anytime(self, golden):
        stream = anytime.Stream(0.0, 1.0, 0.4)
        values = numpy.random.default_rng(1).random(40) * 0.5 + 0.3
        process = anytime.Martingale(stream)
        process.update(values[:25])
        process.update(values[25:])
        arm = (numpy.arange(40) % 2).astype(float)
        golden.check(
            "deferredanytime",
            {
                "orient": stream.orient(),
                "rescale": stream.rescale(values[:5]),
                "bets": anytime.bets(0.4, 5),
                "grow": anytime.grow(values[:6], 0.4, 4),
                "accumulate": anytime.accumulate(values[:8], stream, 4),
                "growth": [process.growth, process.peak],
                "crossed": [process.crossed(0.05), process.surpassed(0.05)],
                "evidence": process.evidence(),
                "bound": anytime.bound(values, stream, 0.05, 6, 8),
                "transform": anytime.transform(arm, values, 0.25),
                "centred": anytime.transform(arm, values, 0.25, values * 0.9),
                "centers": anytime.centers(values),
                "fractional": anytime.fractional(0.05),
                "recentre": anytime.recentre(arm, values, 0.5, 0.0),
                "less": anytime.recentre(arm, values, 0.5, 0.1, "less", -1.0),
                "streams": [
                    anytime.deviations(0.5, 0.0),
                    anytime.contrasts(0.5, 0.1, "less"),
                    anytime.clamped(2.0, 0.5),
                ],
            },
        )

    @Pending.until("deferredrollout")
    def test_rollout(self, golden):
        golden.check(
            "deferredrollout",
            {
                "simulate": design.simulate(
                    Pending.plan(limit=2000), 0.10, 0.05, 4, 3
                ),
                "feed": rollout.feed(Pending.plan(), None),
                "observe": rollout.Rollout(Pending.plan(), "e", 0.02).observe(
                    numpy.arange(400) % 2,
                    (numpy.arange(400) % 7 == 0).astype(float),
                    {"bounce": (numpy.arange(400) % 5 == 0).astype(float)},
                ),
            },
        )


class TestSequentialTests:
    @Pending.until("deferredsequentialtests")
    def test_sequential(self, golden):
        rng = numpy.random.default_rng(3)
        betting = sequential_tests.Betting(0.3, sequential_tests.GREATER, 0.05)
        mixture = sequential_tests.Mixture(
            0.3, sequential_tests.GREATER, 0.05, stride=5, terms=4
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
        sequence = sequential_tests.Sequence("1/20")
        sequence.register("a")
        sequence.register("b")
        golden.check(
            "deferredsequentialtests",
            {
                "betting": [
                    betting.to_dict(),
                    betting.e_value,
                    betting.crossed,
                    betting.threshold,
                ],
                "roundtrip": sequential_tests.Betting.from_dict(
                    betting.to_dict()
                ).to_dict(),
                "mixture": [mixture.to_dict(), mixture.e_value],
                "confidence": confidence.interval,
                "tripwire": tripwire.to_dict(),
                "paired": [paired.to_dict(), paired.e_value],
                "order": golden.outcome(sequence.decide, "b", 100.0),
                "decide": sequence.decide("a", 1000.0),
                "wealth": sequence.wealth,
                "validate": [
                    sequential_tests.validate(0.5, "x"),
                    golden.outcome(sequential_tests.validate, 1.5, "x"),
                ],
                "refused": golden.outcome(
                    sequential_tests.Betting, 0.0, "greater", 0.05
                ),
            },
        )


class TestClaims:
    @Pending.until("deferredclaims")
    def test_claims(self, golden, tmp_path):
        make_run(tmp_path)
        rows = claims_audit.inventory(tmp_path)
        document = files.recall(tmp_path)
        ledger = files.rehydrate(tmp_path)
        golden.check(
            "deferredclaims",
            {
                "inventory": rows,
                "inspect": [
                    claims_audit.inspect(tmp_path, row["claim_id"])
                    for row in rows
                ],
                "unknown": golden.outcome(
                    claims_audit.inspect, tmp_path, "h999999"
                ),
                "enrolled": claims_audit.enrolled(tmp_path, ledger),
                "verify": claims_audit.verify(tmp_path, KEY),
                "unkeyed": claims_audit.verify(tmp_path),
                "steps": [
                    seal.anchor(document, ledger),
                    seal.crosscheck(document, ledger),
                    seal.rederive(document),
                    seal.tally(document, ledger),
                    seal.ruled(None, ledger),
                ],
            },
        )

    @Pending.until("deferredclaimsrules")
    def test_rules(self, golden, tmp_path):
        rules = scmle.assurance.charter.rules.Procedure(
            ledger="lord++", confirmation="bh"
        )
        make_run(tmp_path, withdraw=False, rules=rules)
        path = tmp_path / confirm.CLAIMS_FILE
        golden.check(
            "deferredclaimsrules",
            {
                "verify": claims_audit.verify(tmp_path, KEY),
                "ruled": seal.ruled(rules, files.rehydrate(tmp_path)),
                "claims": json.loads(path.read_text())["claims"],
            },
        )


class TestChampion:
    @Pending.until("deferredchampion")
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
    @Pending.until("deferredrehearse")
    def test_rehearse(self, golden, monkeypatch):
        monkeypatch.chdir(ROOT)
        golden.check(
            "deferredrehearse",
            {
                "none": catalogue.rehearse(["no-such-fault"]),
                "interruption": catalogue.rehearse(["job_interruption"]),
                "scenarios": sorted(catalogue.SCENARIOS),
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
            ),
        )

    @Pending.until("deferredexport")
    def test_export(self, golden, tmp_path, monkeypatch):
        monkeypatch.chdir(ROOT)
        exported = harness.export(tmp_path / "service", harness.specify())
        golden.check(
            "deferredexport",
            {
                "files": sorted(
                    str(p.relative_to(exported)) for p in exported.rglob("*")
                ),
                "digest": harness.digest(exported),
            },
        )

    @Pending.until("deferredcommand")
    def test_command(self, golden, capsys):
        with pytest.raises(SystemExit) as stopped:
            command.main(["--help"])
        golden.check(
            "deferredcommand",
            {"code": stopped.value.code, "output": capsys.readouterr().out},
        )
