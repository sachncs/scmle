"""Iterative stratification keeps rare labels in every subset."""

import numpy

from scmle.contracts import tasks
from scmle.data.splitting.splitters import splits


class TestAssign:
    """`splits.Multilabel.assign`, the iterative stratification."""

    @staticmethod
    def labels(rows=1000, seed=0):
        rng = numpy.random.default_rng(seed)
        rates = numpy.array([0.5, 0.3, 0.1, 0.05, 0.02])
        return (rng.random((rows, len(rates))) < rates).astype(int)

    @staticmethod
    def strategy(seed):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", targets=["y", "z"]),
            task="multilabel",
            validation={"seed": seed},
        )
        return splits.Multilabel(spec, tasks.Task.MULTILABEL)

    def test_every_subset_gets_its_share_of_every_label(self):
        matrix = self.labels()

        assigned = self.strategy(0).assign(matrix, [0.2] * 5)

        for subset in range(5):
            rows = assigned == subset
            assert abs(rows.sum() - 200) <= 2
            expected = matrix.sum(axis=0) / 5
            assert numpy.all(
                numpy.abs(matrix[rows].sum(axis=0) - expected) <= 2
            )

    def test_every_row_is_assigned_exactly_once(self):
        assigned = self.strategy(1).assign(self.labels(), [0.7, 0.3])

        assert set(assigned) == {0, 1} and len(assigned) == 1000

    def test_the_result_depends_only_on_the_seed(self):
        matrix = self.labels()

        first = self.strategy(3).assign(matrix, [0.5, 0.5])
        second = self.strategy(3).assign(matrix, [0.5, 0.5])
        other = self.strategy(4).assign(matrix, [0.5, 0.5])

        assert (first == second).all() and (first != other).any()

    def test_rows_with_no_label_are_still_placed(self):
        matrix = numpy.zeros((50, 3), dtype=int)

        assigned = self.strategy(0).assign(matrix, [0.5, 0.5])

        assert abs((assigned == 0).sum() - 25) <= 1
