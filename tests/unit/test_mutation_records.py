"""Exact statistics of the record-level leakage hypotheses."""

import datetime
import math

import numpy
import pandas
import pytest
from scipy import stats

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import records


class TestMutationRecords:
    """The mutation records tests."""

    @staticmethod
    def config():
        return leakage.Config(skill=0.9, ceiling=0.5)

    def test_keys_sort_numbers_by_value_not_by_text(self):
        frame = pandas.DataFrame({"x": [9, 10, 2]})

        found = records.Table(frame=frame, names=["x"]).keys()

        assert found[0].tolist() == [1, 2, 0]
        assert found[1].tolist() == [0, 1, 2]

    def test_keys_sort_mixed_types_by_their_text(self):
        frame = pandas.DataFrame(
            {
                "x": pandas.Series(
                    [datetime.date(2020, 1, 1), 1, "a"], dtype=object
                )
            }
        )

        found = records.Table(frame=frame, names=["x"]).keys()

        assert found[0].tolist() == [1, 0, 2]

    def test_precision_uses_the_satterthwaite_freedom(self):
        labels = numpy.array([0, 0, 0, 1, 1])
        outcome = numpy.array([0.0, 1.0, 1.0, 0.0, 1.0])

        ratio, groups, freedom = records.Mean.precision(
            labels, outcome, numpy.full(5, 0.5)
        )

        assert ratio == pytest.approx(0.1)
        assert groups == 2
        assert freedom == pytest.approx(25 / 11)

    def test_judge_gives_an_infinite_bound_to_an_exact_column(self):
        labels = numpy.array([0, 0, 1, 1])
        outcome = numpy.array([0.0, 1.0, 0.0, 1.0])

        (pending,) = records.Mean(
            name="x",
            values=numpy.full(4, 0.5),
            groups=[labels],
            targets=[outcome],
        ).judge(self.config())

        assert pending.observed == math.inf
        assert pending.bound == math.inf

    def test_excess_puts_the_constrained_means_on_the_schwarz_boundary(self):
        singles, pairs, triples, rows = 1000, 200, 5, 1400
        c = records.SCHWARZ * (rows - 1) / (rows - 2)

        ratio = records.Counts(
            singles=singles, pairs=pairs, triples=triples
        ).excess(rows)[1]

        middle = pairs / ratio
        shift = (pairs - middle) / 2
        assert middle**2 == pytest.approx(
            c * (singles + shift) * (triples + shift)
        )

    def test_duplication_counts_singles_pairs_and_triples(self):
        values = list(range(50)) + [100 + i for i in range(30)] * 2
        values += [200, 200, 200, 201, 201, 201]
        frame = pandas.DataFrame({"x": values, "y": [0] * len(values)})
        rows = len(values)
        cfg = self.config()

        found = records.Table(frame=frame, names=["x"]).duplication("y", cfg)

        p, ratio = records.Counts(singles=50, pairs=30, triples=2).excess(rows)
        c = records.SCHWARZ * (rows - 1) / (rows - 2)
        least = stats.chi2.ppf(1.0 - cfg.confidence, 60) / 2
        most = [stats.chi2.ppf(cfg.confidence, 2 * f + 2) / 2 for f in (50, 2)]
        assert found.p_value == p
        assert found.observed == ratio
        assert found.bound == pytest.approx(
            least / math.sqrt(c * most[0] * most[1])
        )
