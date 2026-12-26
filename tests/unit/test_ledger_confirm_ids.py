"""The confirmation source must state its row ids before `C` opens.

The ledger checks the row ids against the recorded exposures before the
single opening (`Ledger.unseen`); a source that does not state them is
refused, never read as having no ids.
"""

import pytest

from scmle.assurance.custody import sealed
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
from tests.unit.test_charter_contracts import make_charter
from tests.unit.test_ledger_governed import build


class TestIds:
    """The confirmation source must state its row ids."""

    def test_a_source_without_ids_is_refused_before_it_opens(self):
        features, target = build()
        explored = governed.scout(
            charter=make_charter(),
            features=features,
            target=target,
            classification=False,
            run_dir=None,
        )
        opened = []

        class Anonymous:
            log = sealed.Journal()
            committed = True

            def mint(self):
                return "t"

            def open(
                self, token, actor="x", claims_hash=None, ledger_hash=None
            ):
                opened.append(token)

        with pytest.raises(AttributeError, match="ids"):
            governed.finalise(explored, source=Anonymous())
        assert opened == []
        assert explored.ledger.confirmation is None

    def test_the_protocol_names_the_ids(self):
        assert "ids" in dir(confirm.Source)
