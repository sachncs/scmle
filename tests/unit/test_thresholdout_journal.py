"""A reuse journal of other rows blocks the opening, not just its claim.

`opening.Custody.evaluate` turns a crashing claim runner into `failed`
claims, but a `LeakageError` is a gate's refusal (`confirm.reuse_journal`: a
budget is never reset by starting over), so it is logged and propagated, as a
`LeakageError` from opening `C` is.
"""

import pandas
import pytest

from scmle.assurance.ledger import confirm
from scmle.assurance.ledger.confirm import opening
from scmle.assurance.ledger.confirm import records
from scmle.assurance.ledger.confirm import thresholdout
from scmle.contracts import errors
from tests.unit import test_thresholdout


class TestThresholdoutJournal:
    """The thresholdout journal tests."""

    def test_a_foreign_journal_blocks_the_confirmation(self, tmp_path):
        ledger, x, y = test_thresholdout.Thresholdout.explored()
        rows, labels = test_thresholdout.Thresholdout.world(20000, 2)
        journal = tmp_path / "journal.json"
        other = pandas.Series(-labels, name="y")
        thresholdout.Thresholdout((x, y), (rows, other), journal=journal).query(
            lambda f, t: (f["n0"].to_numpy() * t.to_numpy() > 0).astype(float)
        )
        source = test_thresholdout.Thresholdout.locker(rows, labels)
        session = thresholdout.Session(
            train=(x, y),
            analyst=test_thresholdout.Thresholdout.above,
            journal=journal,
        )
        with pytest.raises(errors.LeakageError, match="other rows or terms"):
            confirm.Opening.confirm(
                ledger,
                source,
                alpha=test_thresholdout.ALPHA,
                policy=confirm.THRESHOLDOUT,
                reuse=session,
            )
        assert [e["event"] for e in source.log.entries][-1] == "claims_failed"

    def test_evaluate_logs_and_propagates_a_refusal(self):
        def refused(features, target):
            raise errors.LeakageError("refused")

        runner = records.Docket(
            registered=(
                records.Commitment(
                    identifier="a", kind="reuse", statement="s", sha256="0" * 64
                ),
            ),
            run=refused,
        )
        log = test_thresholdout.sealed.Journal()
        with pytest.raises(errors.LeakageError, match="refused"):
            opening.Custody(log=log).evaluate(
                runner, (pandas.DataFrame(), pandas.Series())
            )
        assert log.entries[-1]["event"] == "claims_failed"
