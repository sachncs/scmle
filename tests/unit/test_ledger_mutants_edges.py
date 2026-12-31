"""Edge cases that mutants of the ledger helpers survived."""

import numpy
import pandas
import pytest

from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore


class TestLedgerMutantsEdges:
    """The ledger mutants edges tests."""

    def test_the_quantile_index_never_goes_below_the_smallest_count(self):
        assert controls.Quantile(q=0.1).rank(5) == 0
        assert controls.Quantile().rank(20) == 19
        assert controls.Quantile().rank(1) == 0

    def test_the_percentile_interval_reaches_the_ends_for_extreme_quantiles(
        self,
    ):
        assert controls.Quantile(q=0.99).bracket((1, 2)) == (2, 2)
        assert controls.Quantile(q=0.01).bracket((1, 5)) == (1, 1)

    def test_missing_labels_do_not_make_a_binary_target_multiclass(self):
        target = pandas.Series([0.0, 1.0, numpy.nan, 1.0, 0.0])
        assert (
            explore.Target(values=target, classification=True).classify()
            == explore.BINARY
        )
        three = pandas.Series([0.0, 1.0, 2.0, numpy.nan])
        assert (
            explore.Target(values=three, classification=True).classify()
            == explore.MULTICLASS
        )
        assert (
            explore.Target(values=target, classification=False).classify()
            == explore.NUMERIC
        )

    def test_a_text_regression_target_is_refused_in_full(self):
        with pytest.raises(ValueError) as caught:
            explore.Target(
                values=pandas.Series(["a", "b"]), classification=False
            ).vectorize()
        assert str(caught.value) == "a regression target must be numeric"
