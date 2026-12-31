"""Thresholdout: derived terms, answers, budget, journal and the opening."""

from fractions import Fraction
import json
import math

import numpy
import pandas
import pytest

from scmle.assurance.custody import sealed
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.confirm import thresholdout
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.data.splitting.splitters import lockbox

ALPHA = Fraction(1, 20)


class Thresholdout:
    """Fixtures and helpers the thresholdout tests share."""

    @staticmethod
    def world(rows, seed):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {f"n{i}": rng.normal(size=rows) for i in range(4)}
        )
        target = features["n0"] * 0.6 + rng.normal(size=rows)
        return features, pandas.Series(target, name="y")

    @staticmethod
    def explored():
        x, y = Thresholdout.world(600, 1)
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=Fraction(1, 10)
            ),
            alpha=ALPHA,
            seed=3,
        )
        explore.Plan.hypothesize(x, explore.NUMERIC).explore(ledger, x, y)
        summary = controls.Control.summarize(
            "permuted_target", "strata", 6, (0,) * 20
        )
        ledger.negatives(summary.encode())
        return ledger, x, y

    @staticmethod
    def locker(features, target):
        resident = lockbox.Resident(features, target, tuple(range(len(target))))
        return sealed.Locker("C", resident, sealed.Journal())

    @staticmethod
    def above(guard):
        answer = guard.query(
            lambda f, y: (f["n0"].to_numpy() * y.to_numpy() > 0).astype(float)
        )
        return {"agreement": answer.value, "origin": answer.origin}


class TestThresholdout:
    """The thresholdout tests."""

    @staticmethod
    def coins(rows, seed, columns=3):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            rng.choice([-1, 1], size=(rows, columns)),
            columns=[f"f{i}" for i in range(columns)],
        )
        return features, pandas.Series(rng.choice([-1, 1], size=rows), name="y")

    @staticmethod
    def linked(rows, seed):
        features = TestThresholdout.coins(rows, seed)[0]
        return features, pandas.Series(
            features["f0"] * features["f1"], name="y"
        )

    @staticmethod
    def agree(column):
        return lambda f, y: (1 + f[column].to_numpy() * y.to_numpy()) / 2

    def test_the_terms_follow_the_written_derivation(self):
        terms = thresholdout.Terms(size=20000, queries=120, budget=20)
        levels = 101
        count = math.log(sum(math.comb(120, k) * levels**k for k in range(21)))
        sampling = math.sqrt((count + math.log(4 * 120 / 0.05)) / 40000)
        threshold = (0.1 - sampling) / (1 + 2 * math.log(40) / 4)
        assert thresholdout.Terms.transcripts(120, 20, 0.01) == pytest.approx(
            count, rel=1e-12
        )
        assert terms.sampling == pytest.approx(sampling, rel=1e-12)
        assert terms.threshold == pytest.approx(threshold, rel=1e-12)
        assert terms.noise == pytest.approx(threshold / 4, rel=1e-12)
        record = terms.encode()
        assert set(record) == {
            "size", "tolerance", "confidence", "queries", "budget", "step",
            "sampling", "threshold", "noise",
        }  # fmt: skip
        assert thresholdout.Terms.decode(record) == terms

    def test_the_minimum_is_the_smallest_size_that_fits(self):
        least = thresholdout.Terms.minimum(queries=120, budget=20)
        assert least == 8934
        thresholdout.Terms(size=least, queries=120, budget=20)
        with pytest.raises(errors.InputError, match="at least 8934 rows"):
            thresholdout.Terms(size=least - 1, queries=120, budget=20)

    @pytest.mark.parametrize(
        "changes",
        [
            {"tolerance": 0.0},
            {"tolerance": 1.0},
            {"confidence": 1.5},
            {"step": 0.0},
            {"queries": 0},
            {"budget": 0},
            {"budget": 101},
            {"size": 2.5},
            {"queries": True},
        ],
    )
    def test_invalid_terms_are_refused(self, changes):
        with pytest.raises(errors.InputError):
            thresholdout.Terms(**({"size": 100000} | changes))

    def test_a_coarse_step_has_no_minimum(self):
        with pytest.raises(errors.InputError, match="too coarse"):
            thresholdout.Terms.minimum(tolerance=0.1, step=0.5)

    def test_from_dict_names_missing_parameters(self):
        with pytest.raises(errors.InputError, match=r"lack \['step'\]"):
            thresholdout.Terms.decode(
                {"size": 1, "tolerance": 0.1, "confidence": 0.05}
                | {"queries": 1, "budget": 1}
            )

    @staticmethod
    def agreeing(f, y):
        return (1 + f["f0"].to_numpy() * f["f1"].to_numpy() * y.to_numpy()) / 2

    def test_matching_sets_answer_from_train_and_a_gap_spends_budget(self):
        train = self.linked(20000, 1)
        guard = thresholdout.Thresholdout(train, train)
        answer = guard.query(self.agreeing)
        assert answer == thresholdout.Answer(
            index=0, value=1.0, origin="train", left=10
        )
        other = thresholdout.Thresholdout(train, (train[0], -train[1]))
        answer = other.query(self.agreeing)
        assert answer.origin == "holdout" and answer.left == 9
        assert answer.value == round(answer.value / 0.01) * 0.01
        assert answer.value <= 0.02
        assert (other.asked, other.spent, other.left) == (1, 1, 9)

    def test_the_budget_and_the_query_count_are_enforced(self):
        train = self.linked(20000, 1)
        terms = thresholdout.Terms(size=20000, queries=3, budget=1)
        guard = thresholdout.Thresholdout(train, (train[0], -train[1]), terms)
        guard.query(self.agreeing)
        with pytest.raises(errors.LeakageError, match="budget of 1"):
            guard.query(self.agree("f1"))
        same = thresholdout.Thresholdout(train, train, terms)
        for column in ("f0", "f1", "f2"):
            same.query(self.agree(column))
        with pytest.raises(errors.LeakageError, match="its 3 answers"):
            same.query(self.agree("f0"))

    @pytest.mark.parametrize(
        ("query", "message"),
        [
            (lambda f, y: numpy.full(len(y), 1.5), r"lie in \[0, 1\]"),
            (lambda f, y: numpy.full(len(y), numpy.nan), "finite"),
            (lambda f, y: numpy.zeros(3), "score each of the 20000 train"),
        ],
    )
    def test_invalid_scores_are_refused_and_spend_nothing(self, query, message):
        train = self.coins(20000, 1)
        guard = thresholdout.Thresholdout(train, train)
        with pytest.raises(errors.InputError, match=message):
            guard.query(query)
        assert (guard.asked, guard.spent, guard.answers) == (0, 0, [])

    def test_the_terms_must_fit_the_holdout(self):
        rows = self.coins(20000, 1)
        with pytest.raises(errors.InputError, match="terms are for 30000 rows"):
            thresholdout.Thresholdout(
                rows, rows, thresholdout.Terms(size=30000)
            )
        small = self.coins(500, 2)
        with pytest.raises(errors.InputError, match="needs at least"):
            thresholdout.Thresholdout(small, small)

    def test_the_journal_resumes_with_the_budget_spent(self, tmp_path):
        journal = tmp_path / "reuse.json"
        train = self.linked(20000, 1)
        holdout = (train[0], -train[1])
        first = thresholdout.Thresholdout(train, holdout, journal=journal)
        given = [first.query(self.agreeing), first.query(self.agreeing)]
        stored = json.loads(journal.read_text(encoding="utf-8"))
        assert stored["schema_version"] == 1
        assert (stored["asked"], stored["spent"]) == (2, 2)
        again = thresholdout.Thresholdout(train, holdout, journal=journal)
        assert (again.asked, again.spent, again.answers) == (2, 2, given)
        assert again.query(self.agreeing) == first.query(self.agreeing)
        assert again.spent == 3

    def test_a_journal_for_other_rows_or_a_broken_one_is_refused(
        self, tmp_path
    ):
        journal = tmp_path / "reuse.json"
        train = self.coins(20000, 1)
        thresholdout.Thresholdout(train, train, journal=journal).query(
            self.agree("f0")
        )
        with pytest.raises(errors.LeakageError, match="other rows or terms"):
            thresholdout.Thresholdout(
                train, self.coins(20000, 3), journal=journal
            )
        journal.write_text("{", encoding="utf-8")
        with pytest.raises(errors.LeakageError, match="unreadable"):
            thresholdout.Thresholdout(train, train, journal=journal)

    def test_a_failed_write_spends_nothing(self, tmp_path, monkeypatch):
        train = self.linked(20000, 1)
        guard = thresholdout.Thresholdout(
            train, (train[0], -train[1]), journal=tmp_path / "reuse.json"
        )
        state = guard.generator.bit_generator.state

        def refuse(path, content):
            raise OSError("disk full")

        monkeypatch.setattr(thresholdout.durability.disk, "write", refuse)
        with pytest.raises(OSError, match="disk full"):
            guard.query(self.agreeing)
        assert (guard.asked, guard.spent, guard.answers) == (0, 0, [])
        assert guard.generator.bit_generator.state == state

    def test_the_policy_reuses_c_on_the_single_opening(self):
        ledger, x, y = Thresholdout.explored()
        source = Thresholdout.locker(*Thresholdout.world(20000, 2))
        session = thresholdout.Session(train=(x, y), analyst=Thresholdout.above)
        result = confirm.Opening.confirm(
            ledger,
            source,
            alpha=ALPHA,
            policy=confirm.THRESHOLDOUT,
            reuse=session,
        )
        assert result.outcome == confirm.CONFIRMED
        assert result.registered["thresholdout"]["status"] == "answered"
        assert result.registered["thresholdout"]["kind"] == "reuse"
        document = result.documents["thresholdout.json"]
        assert document["status"] == "answered"
        assert document["asked"] == 1 and len(document["answers"]) == 1
        assert (
            document["findings"]["agreement"] == document["answers"][0]["value"]
        )
        assert "state" not in document
        assert document["terms"]["size"] == 20000
        events = [e["event"] for e in source.log.entries]
        assert events.count("open") == 1

    def test_a_session_that_runs_into_the_budget_is_exhausted(self):
        ledger, x, y = Thresholdout.explored()
        source = Thresholdout.locker(*Thresholdout.world(20000, 2))

        def greedy(guard):
            while True:
                guard.query(lambda f, y: numpy.zeros(len(y)))

        session = thresholdout.Session(
            train=(x, y), analyst=greedy, queries=3, budget=1
        )
        result = confirm.Opening.confirm(
            ledger,
            source,
            alpha=ALPHA,
            policy=confirm.THRESHOLDOUT,
            reuse=session,
        )
        document = result.documents["thresholdout.json"]
        assert result.registered["thresholdout"]["status"] == "exhausted"
        assert document["asked"] == 3
        assert "its 3 answers" in document["findings"]["stopped"]

    def test_a_holdout_too_small_fails_the_claim_not_the_run(self):
        ledger, x, y = Thresholdout.explored()
        source = Thresholdout.locker(*Thresholdout.world(300, 2))
        session = thresholdout.Session(train=(x, y), analyst=Thresholdout.above)
        result = confirm.Opening.confirm(
            ledger,
            source,
            alpha=ALPHA,
            policy=confirm.THRESHOLDOUT,
            reuse=session,
        )
        assert result.outcome == confirm.CONFIRMED
        assert result.registered["thresholdout"]["status"] == "failed"
        assert [e["event"] for e in source.log.entries][-1] == "claims_failed"

    def test_the_policy_and_the_session_come_together(self):
        ledger, x, y = Thresholdout.explored()
        source = Thresholdout.locker(*Thresholdout.world(20000, 2))
        with pytest.raises(errors.ConfigError, match="needs a reuse session"):
            confirm.Opening.confirm(
                ledger, source, alpha=ALPHA, policy=confirm.THRESHOLDOUT
            )
        with pytest.raises(
            errors.ConfigError, match="needs the 'thresholdout'"
        ):
            confirm.Opening.confirm(
                ledger,
                source,
                alpha=ALPHA,
                reuse=thresholdout.Session(
                    train=(x, y), analyst=Thresholdout.above
                ),
            )
        assert not ledger.frozen and not source.opened
        confirm.Policy(name=confirm.THRESHOLDOUT).enforce()

    def test_a_crash_names_the_policy(self):
        failure = RuntimeError("boom")
        assert confirm.Policy().phrase("testing on C", failure) == (
            "the confirmation failed while testing on C (RuntimeError: boom); "
            "C is spent and all claims stay unverified (failure policy: "
            "unconfirmed)"
        )
        assert confirm.Policy(name="thresholdout").phrase(
            "testing on C", failure
        ) == (
            "the confirmation failed while testing on C (RuntimeError: boom); "
            "C is spent for the family and all its claims stay unverified; the "
            "reuse session's answers, if any, are attached (failure policy: "
            "thresholdout)"
        )
