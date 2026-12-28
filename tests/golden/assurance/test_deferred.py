"""Golden tests of the modules recorded after the first recording.

The hypothesis ledger (`scmle.assurance.ledger`), the leakage screen
(`scmle.assurance.admissibility.screen`), the admissibility run that calls
it (`scmle.assurance.admissibility.qualify`) and the custody journal
(`scmle.assurance.custody.journal`).
"""

import datetime
from fractions import Fraction

import numpy
import pandas

from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import provenance
from scmle.assurance.admissibility import qualify
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.custody import journal
from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import ledger
from scmle.assurance.ledger import multiplicity
from scmle.assurance.ledger import online_fdr

FAST = leakage.Config(skill=0.95, ceiling=0.9, permutations=20, bootstrap=50)
SCOPE = "charter-hash-1"
TODAY = datetime.date(2026, 6, 1)


class World:
    """Small features and outcomes."""

    @staticmethod
    def data(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {
                "signal": rng.normal(size=rows),
                "other": rng.normal(size=rows),
                "noise": rng.normal(size=rows),
            }
        )
        target = pandas.Series(features["signal"] * 0.9 + rng.normal(size=rows))
        return features, target

    @staticmethod
    def book(path=None):
        return ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=Fraction(1, 10)
            ),
            alpha=Fraction(1, 20),
            seed=7,
        )

    @staticmethod
    def spec(column):
        return ledger.Test.create(
            name=f"{column}~y",
            family="bivariate",
            statistic="spearman",
            null=f"no monotone association between {column} and y",
            column=column,
        )


class TestBudget:
    def test_alpha(self, golden):
        alpha = budget.Alpha.create(0.05, 0.1)
        golden.check(
            "deferred_budget",
            {
                "alpha": alpha.encode(),
                "parse": [
                    budget.Amount(name="a").parse("1/20"),
                    golden.outcome(budget.Amount(name="a").parse, "x"),
                ],
                "exact": [
                    budget.Amount(name="a").exact(0.25),
                    golden.outcome(budget.Amount(name="a").exact, -1),
                ],
                "remaining": alpha.remaining,
                "spend": golden.outcome(alpha.spend, Fraction(1, 100)),
                "apportion": golden.outcome(alpha.apportion, {"a": 1, "b": 3}),
                "harmonic": [budget.Correction.harmonic(n) for n in (1, 2, 10)],
                "allot": {
                    c.value: alpha.allot(4, c) for c in budget.Correction
                },
                "gammas": [budget.Decision.gammas(i, None) for i in (1, 2, 3)]
                + [budget.Decision.gammas(2, 5)],
                "adjust": {
                    c.value: multiplicity.Adjustment.compute(
                        [0.001, 0.02, 0.04, 0.3], c, Fraction(1, 20)
                    )
                    for c in budget.Correction
                },
                "harmonics": multiplicity.Yekutieli().factor(4),
                "monotone": multiplicity.Hochberg.monotone([0.3, 0.1, 0.2]),
                "ratchet": multiplicity.Holm.ratchet([0.3, 0.1, 0.2]),
            },
        )


class TestLedger:
    def test_register(self, golden, tmp_path):
        features, target = World.data()
        book = World.book(tmp_path / "ledger.jsonl")
        handles = [book.register(World.spec(c)) for c in features.columns]
        results = [book.test(h, features, target) for h in handles]
        plan = explore.Plan.hypothesize(features, "continuous")
        other = World.book()
        golden.check(
            "deferred_ledger",
            {
                "results": results,
                "wealth": book.wealth,
                "rows": (tmp_path / "ledger.jsonl")
                .read_text(encoding="utf-8")
                .splitlines(),
                "verify": golden.outcome(book.verify),
                "plan": plan,
                "explore": plan.explore(other, features, target),
                "classify": [
                    explore.Target(
                        values=target, classification=False
                    ).classify(),
                    explore.Target(
                        values=(target > 0).astype(int), classification=True
                    ).classify(),
                ],
                "spearman": bivariate.Spearman().calculate(
                    features["signal"].to_numpy(), target.to_numpy()
                ),
                "kruskal": bivariate.Kruskal().calculate(
                    target.to_numpy(), (features["other"] > 0).to_numpy()
                ),
                "calculate": bivariate.Statistic.named("spearman").calculate(
                    features["noise"].to_numpy(), target.to_numpy(), "greater"
                ),
                "calibrate": [
                    online_fdr.Calibrator().calibrate(p) for p in (0.01, 0.5)
                ],
                "summarize": [
                    controls.Control.summarize(
                        "permuted_target",
                        "ledger",
                        3,
                        tuple(i % 4 for i in range(20)),
                    ),
                    golden.outcome(
                        controls.Control.summarize,
                        "permuted_target",
                        "ledger",
                        3,
                        (0, 1, 0, 2),
                    ),
                ],
                "control": controls.Control.resample(
                    lambda f, t: int(
                        abs(numpy.corrcoef(f["signal"], t)[0, 1]) > 0.3
                    ),
                    features,
                    target,
                    observed=1,
                    b=20,
                    seed=0,
                ),
            },
        )


class TestScreen:
    def test_screen(self, golden):
        rng = numpy.random.default_rng(0)
        n = 200
        frame = pandas.DataFrame(
            {f"x{i}": rng.normal(size=n) for i in range(3)}
        )
        frame["y"] = rng.integers(0, 2, n)
        frame["leak"] = frame["y"] + rng.normal(scale=0.1, size=n)
        report = scanner.Scanner(
            target="y", task="classification", cfg=FAST
        ).screen(frame)
        golden.check(
            "deferred_screen",
            {
                "report": report,
                "suspects": [(f.feature, f.mechanism) for f in report.suspects],
                "regression": scanner.Scanner(
                    target="y", task="regression", cfg=FAST
                ).screen(frame.assign(y=frame["x0"] * 2 + rng.normal(size=n))),
            },
        )


class TestQualify:
    def test_run(self, golden):
        rng = numpy.random.default_rng(0)
        rows = 300
        a = rng.normal(size=rows)
        target = pandas.Series(
            (a + rng.normal(size=rows) > 0).astype(int), name="y"
        )
        features = pandas.DataFrame({"a": a, "copy": target.to_numpy() * 1.0})
        note = attestations.Affidavit(
            column="copy",
            attestation=provenance.Attestation(
                attestor="A. Owner",
                role="data owner",
                statement="recorded before the moment",
                evidence="ticket DATA-1",
                date="2026-01-01",
                scope=SCOPE,
                expires="2026-12-31",
            ),
            seconds=3600.0,
        )
        plain = qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            scope=SCOPE,
            today=TODAY,
        )
        attested = qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            attestations=(note,),
            scope=SCOPE,
            today=TODAY,
        )
        golden.check(
            "deferred_qualify",
            {
                "plain": plain,
                "quarantined": plain.quarantined,
                "attested": attested,
                "attested_quarantined": attested.quarantined,
                "checks": attested.checks,
            },
        )


class TestJournal:
    def test_entries(self, golden, tmp_path):
        book = journal.Journal.locate(tmp_path / "runs" / "run1")
        empty = [book.read(), book.current(), book.rejected()]
        book.start("cfg")
        book.decide("plan", approved=False, reviewer="ann", reason="no")
        book.witness()
        golden.check(
            "deferred_journal",
            {
                "genesis": journal.GENESIS,
                "digest": journal.Sealer(key=None, run="r").digest(
                    {"kind": "opened", "run": "r"}
                ),
                "path": book.path,
                "empty": empty,
                "entries": book.read(),
                "current": book.current(),
                "rejected": book.rejected(),
                "head": book.head,
            },
            masked=("time", "previous"),
        )
