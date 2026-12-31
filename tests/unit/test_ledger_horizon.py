"""The governed run passes its declared decision horizon to the rule.

plan/thesis_plan.md section 1a: gamma is derived from the declared decision
horizon (`online_fdr.Discount`), so the governed callers store it in the
rule's `Settings` and a hypothesis past it is refused as `exhausted`.
"""

import pytest

from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import governed
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import records
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_ledger_decisions import LATE
from tests.unit.test_ledger_governed import LedgerGoverned


class TestHorizon:
    """The governed run stores the declared horizon in the rule."""

    def test_the_declared_horizon_reaches_the_ledger(self, tmp_path):
        features, target = LedgerGoverned.build()
        explored = governed.Explored.scout(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            run_dir=tmp_path / "run",
            horizon=3,
        )
        config = explored.ledger.config
        assert config is not None and config.horizon == 3
        assert explored.ledger.header["rule"]["horizon"] == 3
        tested = list(explored.ledger.results.values())
        assert all(r.exhausted for r in tested[3:])
        assert not any(r.exhausted for r in tested[:3])

    def test_an_in_memory_ledger_keeps_the_horizon(self):
        features, target = LedgerGoverned.build()
        explored = governed.Explored.scout(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            run_dir=None,
            horizon=3,
        )
        config = explored.ledger.config
        assert config is not None and config.horizon == 3
        tested = list(explored.ledger.results.values())
        assert all(r.exhausted for r in tested[3:])

    def test_reopening_with_another_horizon_is_refused(self, tmp_path):
        features, target = LedgerGoverned.build()
        arguments = {
            "charter": CharterContracts.make_charter(),
            "features": features,
            "target": target,
            "classification": False,
            "run_dir": tmp_path / "run",
        }
        governed.Explored.scout(**arguments, horizon=3)
        with pytest.raises(records.LedgerError, match="different rule"):
            governed.Explored.scout(**arguments, horizon=4)

    def test_the_survey_counts_the_late_rejections(self, monkeypatch):
        features, target = LedgerGoverned.build()
        plan = explore.Plan.hypothesize(features[["f0", "f1"]], "numeric")
        monkeypatch.setattr(
            bivariate.Spearman,
            "calculate",
            lambda *args: bivariate.Outcome(
                p=LATE, statistic=0.3, effect=0.3, n=100
            ),
        )
        charter = CharterContracts.make_charter()
        ledger = governed.Explored.book(
            charter, None, online_fdr.EBH, horizon=2
        )
        control = plan.survey(
            ledger,
            charter,
            (),
            features,
            explore.Target(values=target, classification=False).vectorize(),
            None,
            "d" * 64,
        )
        assert len(ledger.survivors()) == 2
        assert control.observed == 2
