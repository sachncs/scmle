"""Golden tests of modules under change elsewhere, recorded later.

Deferred: the hypothesis ledger (`scmle.assurance.ledger`), the leakage
screen (`scmle.assurance.admissibility.screen`), the admissibility run that
calls it (`scmle.assurance.admissibility.qualify`) and the custody journal
(`scmle.assurance.custody.journal`). Each test is skipped until its expected
file exists; record with `SCMLE_GOLDEN_DEFERRED=1 SCMLE_GOLDEN_RECORD=1`.
"""

import datetime
from fractions import Fraction

import numpy
import pandas

from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import provenance
from scmle.assurance.admissibility import qualify
from scmle.assurance.admissibility import screen
from scmle.assurance.custody import journal
from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import ledger
from scmle.assurance.ledger import multiplicity
from scmle.assurance.ledger import online_fdr
from tests.golden.assurance.worlds import Pending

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
            config=online_fdr.Settings(online_fdr.ELOND, Fraction(1, 10)),
            alpha_confirm=Fraction(1, 20),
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


@Pending.mark("deferred_budget", "the ledger budget is under change")
class TestBudget:
    def test_alpha(self, golden):
        alpha = budget.Alpha.create(0.05, 0.1)
        golden.check(
            "deferred_budget",
            {
                "alpha": alpha.to_dict(),
                "parse": [
                    budget.parse("1/20", "a"),
                    golden.outcome(budget.parse, "x", "a"),
                ],
                "exact": [
                    budget.exact(0.25, "a"),
                    golden.outcome(budget.exact, -1, "a"),
                ],
                "remaining": budget.remaining(alpha),
                "spend": golden.outcome(budget.spend, alpha, Fraction(1, 100)),
                "apportion": golden.outcome(
                    budget.apportion, alpha, {"a": 1, "b": 3}
                ),
                "harmonic": [budget.harmonic(n) for n in (1, 2, 10)],
                "allot": {
                    c.value: budget.allot(alpha, 4, c)
                    for c in budget.Correction
                },
                "gammas": [budget.gammas(i, None) for i in (1, 2, 3)]
                + [budget.gammas(2, 5)],
                "adjust": {
                    c.value: multiplicity.adjust(
                        [0.001, 0.02, 0.04, 0.3], c, Fraction(1, 20)
                    )
                    for c in budget.Correction
                },
                "harmonics": multiplicity.harmonics(4),
                "monotone": multiplicity.monotone([0.3, 0.1, 0.2]),
                "ratchet": multiplicity.ratchet([0.3, 0.1, 0.2]),
            },
        )


@Pending.mark("deferred_ledger", "the ledger is under change")
class TestLedger:
    def test_register(self, golden, tmp_path):
        features, target = World.data()
        book = World.book(tmp_path / "ledger.jsonl")
        handles = [book.register(World.spec(c)) for c in features.columns]
        results = [book.test(h, features, target) for h in handles]
        plan = explore.hypothesize(features, "continuous")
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
                "explore": explore.explore(other, features, target, plan),
                "classify": [
                    explore.classify(target, False),
                    explore.classify((target > 0).astype(int), True),
                ],
                "spearman": bivariate.spearman(
                    features["signal"].to_numpy(), target.to_numpy()
                ),
                "kruskal": bivariate.kruskal(
                    target.to_numpy(), (features["other"] > 0).to_numpy()
                ),
                "calculate": bivariate.calculate(
                    "spearman",
                    features["noise"].to_numpy(),
                    target.to_numpy(),
                    "greater",
                ),
                "calibrate": [online_fdr.calibrate(p) for p in (0.01, 0.5)],
                "summarize": [
                    controls.summarize(
                        "permuted_target",
                        "ledger",
                        3,
                        tuple(i % 4 for i in range(20)),
                    ),
                    golden.outcome(
                        controls.summarize,
                        "permuted_target",
                        "ledger",
                        3,
                        (0, 1, 0, 2),
                    ),
                ],
                "control": controls.control(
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


@Pending.mark("deferred_screen", "the leakage screen is under change")
class TestScreen:
    def test_screen(self, golden):
        rng = numpy.random.default_rng(0)
        n = 200
        frame = pandas.DataFrame(
            {f"x{i}": rng.normal(size=n) for i in range(3)}
        )
        frame["y"] = rng.integers(0, 2, n)
        frame["leak"] = frame["y"] + rng.normal(scale=0.1, size=n)
        report = screen.screen(frame, "y", "classification", FAST)
        golden.check(
            "deferred_screen",
            {
                "report": report,
                "suspects": [(f.feature, f.mechanism) for f in report.suspects],
                "regression": screen.screen(
                    frame.assign(y=frame["x0"] * 2 + rng.normal(size=n)),
                    "y",
                    "regression",
                    FAST,
                ),
            },
        )


@Pending.mark("deferred_qualify", "the admissibility run calls the screen")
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
            "copy",
            provenance.Attestation(
                "A. Owner",
                "data owner",
                "recorded before the moment",
                "ticket DATA-1",
                "2026-01-01",
                SCOPE,
                "2026-12-31",
            ),
            3600.0,
        )
        plain = qualify.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            scope=SCOPE,
            today=TODAY,
        )
        attested = qualify.run(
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


@Pending.mark("deferred_journal", "the custody journal is under change")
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
                "digest": journal.digest({"kind": "opened", "run": "r"}),
                "path": book.path,
                "empty": empty,
                "entries": book.read(),
                "current": book.current(),
                "rejected": book.rejected(),
                "head": book.head,
            },
            masked=("time", "previous"),
        )
