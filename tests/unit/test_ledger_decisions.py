"""Result rows: budget exhaustion, late e-BH rejections, the e-value audit.

Wave C follow-ups (plan/thesis_plan.md section 1a): "budget exhausted" is an
explicit decision in the chain, not a silent `retain`; online e-BH's late
rejections (Fischer, Xu and Ramdas, arXiv:2407.20683, eqs. (6)-(7)) are
recorded and join the survivors; the replay audits the stored e-value of
every e-value rule (`online_fdr.Calibrated`).
"""

from fractions import Fraction

import pytest

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.assurance.ledger.ledger import records
from scmle.contracts import signing
from tests.unit.test_ledger_governed import LedgerGoverned

# A p-value whose calibrated e-value, 1 / (2 sqrt(0.002)) = 11.18, needs
# k = ceil(1 / (e alpha gamma)) = 2 under alpha = 1/10 and gamma = 1/2
# (horizon 2): alone it is not rejected (e-LOND needs e >= 20), and a second
# such value makes k* = 2, so online e-BH rejects the first one late.
LATE = 0.002


class Books:
    """Builds in-memory ledgers and re-chains edited rows."""

    @classmethod
    def ledger(cls, rule, horizon):
        return scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=rule, alpha=Fraction(1, 10), horizon=horizon
            ),
            alpha=Fraction(1, 20),
            seed=0,
        )

    @classmethod
    def record(cls, ledger, name, p):
        hypothesis = ledger.register(
            scmle.assurance.ledger.ledger.Test.create(
                name=name,
                family="bivariate",
                statistic="spearman",
                null=f"{name} is not associated with the target",
                column=name,
            )
        )
        outcome = bivariate.Outcome(p=p, statistic=0.3, effect=0.3, n=100)
        return ledger.record(hypothesis, outcome)

    @classmethod
    def rechain(cls, rows):
        """Recomputes every link and hash after an edit."""
        previous = records.GENESIS
        chained = []
        for row in rows:
            content = {
                "seq": row["seq"],
                "kind": row["kind"],
                "body": row["body"],
                "prev": previous,
            }
            chained.append({**content, "hash": signing.Signer.digest(content)})
            previous = chained[-1]["hash"]
        return chained

    @classmethod
    def replay(cls, rows):
        ledger = scmle.assurance.ledger.ledger.Ledger(None)
        for row in rows:
            ledger.ingest(row)
        return ledger


class TestExhausted:
    """A step given the level zero is recorded as `exhausted`."""

    def test_a_computed_result_past_the_horizon_is_exhausted(self, caplog):
        ledger = Books.ledger(online_fdr.ELOND, horizon=1)
        first = Books.record(ledger, "a", 1e-6)
        second = Books.record(ledger, "b", 1e-6)
        assert first.rejected
        assert second.decision == records.EXHAUSTED
        assert second.exhausted and not second.rejected
        assert second.check is not None and second.level == 0
        assert ledger.rows[-1]["body"]["decision"] == records.EXHAUSTED
        assert "budget exhausted" in caplog.text
        assert [h.identifier for h in ledger.survivors()] == ["h000001"]
        ledger.verify()

    @pytest.mark.parametrize(
        "decision", [records.RETAIN, records.NOT_TESTED, records.REJECT]
    )
    def test_an_exhausted_step_stored_as_anything_else_is_refused(
        self, decision
    ):
        ledger = Books.ledger(online_fdr.ELOND, horizon=1)
        Books.record(ledger, "a", 0.5)
        Books.record(ledger, "b", 0.5)
        rows = [dict(row) for row in ledger.rows]
        rows[-1] = {**rows[-1], "body": {**rows[-1]["body"]}}
        rows[-1]["body"]["decision"] = decision
        with pytest.raises(records.LedgerError, match="invalid decision"):
            Books.replay(Books.rechain(rows))

    def test_the_choices_follow_the_step(self):
        assert records.Outcome.choices(True, False, True) == ("exhausted",)
        assert records.Outcome.choices(False, True, True) == ("reject",)
        assert records.Outcome.choices(False, False, True) == ("retain",)
        assert records.Outcome.choices(False, False, False) == (
            "retain",
            "not_tested",
        )


class TestLate:
    """Online e-BH's late rejections are recorded and join the survivors."""

    def test_a_late_rejection_is_named_and_survives(self):
        ledger = Books.ledger(online_fdr.EBH, horizon=2)
        first = Books.record(ledger, "a", LATE)
        assert not first.rejected
        second = Books.record(ledger, "b", LATE)
        assert second.rejected
        assert ledger.rows[-1]["body"]["added"] == ["h000001"]
        assert ledger.results["h000001"].rejected
        assert "rejected late" in ledger.results["h000001"].reason
        assert [h.identifier for h in ledger.survivors()] == [
            "h000001",
            "h000002",
        ]
        assert ledger.freeze().hypotheses == ("h000001", "h000002")
        again = Books.replay(ledger.rows)
        assert again.results == ledger.results
        assert again.remaining == ledger.remaining

    def test_e_lond_names_no_late_rejection(self):
        ledger = Books.ledger(online_fdr.ELOND, horizon=2)
        Books.record(ledger, "a", LATE)
        Books.record(ledger, "b", LATE)
        assert all(row["body"]["added"] == [] for row in ledger.rows[2::2])
        assert ledger.survivors() == ()

    @pytest.mark.parametrize("added", [[], ["h000002"]])
    def test_a_row_hiding_or_inventing_a_late_rejection_is_refused(self, added):
        ledger = Books.ledger(online_fdr.EBH, horizon=2)
        Books.record(ledger, "a", LATE)
        Books.record(ledger, "b", LATE)
        rows = [dict(row) for row in ledger.rows]
        rows[-1] = {**rows[-1], "body": {**rows[-1]["body"], "added": added}}
        with pytest.raises(records.LedgerError, match="differs from"):
            Books.replay(Books.rechain(rows))

    def test_the_negative_control_counts_the_late_rejections(self, monkeypatch):
        features, target = LedgerGoverned.build()
        plan = explore.Plan.hypothesize(features[["f0", "f1"]], "numeric")
        codes = explore.Target(values=target, classification=False).vectorize()
        monkeypatch.setattr(
            bivariate.Spearman,
            "calculate",
            lambda *args: bivariate.Outcome(
                p=LATE, statistic=0.3, effect=0.3, n=100
            ),
        )
        config = online_fdr.Settings(
            rule=online_fdr.EBH, alpha=Fraction(1, 10), horizon=2
        )
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="c" * 64,
            config=config,
            alpha=Fraction(1, 20),
            seed=0,
        )
        results = plan.explore(ledger, features, codes)
        assert sum(r.rejected for r in results) == 1
        assert len(ledger.survivors()) == 2
        assert plan.tally(config, features, codes) == 2


class TestAudit:
    """The stored e-value of every e-value rule is the calibrated p."""

    @pytest.mark.parametrize(
        "rule", [online_fdr.ELOND, online_fdr.EBH, online_fdr.SPENDING]
    )
    def test_an_e_value_that_is_not_the_calibrated_p_is_refused(self, rule):
        ledger = Books.ledger(rule, horizon=None)
        Books.record(ledger, "a", 0.5)
        rows = [dict(row) for row in ledger.rows]
        body = {**rows[-1]["body"]}
        body["evidence"] = {**body["evidence"]}
        body["evidence"]["e"] *= 1 + 1e-9
        rows[-1] = {**rows[-1], "body": body}
        with pytest.raises(records.LedgerError, match="calibrated p"):
            Books.replay(Books.rechain(rows))

    def test_the_tolerance_admits_the_exact_value(self):
        ledger = Books.ledger(online_fdr.SPENDING, horizon=None)
        Books.record(ledger, "a", 0.5)
        Books.replay(ledger.rows)
