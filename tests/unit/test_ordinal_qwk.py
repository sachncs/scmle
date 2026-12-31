"""Quadratic weighted kappa over the full declared level set."""

import numpy
import pytest
from sklearn import metrics

from scmle.contracts import errors
from scmle.evaluation import ordinal

TOLERANCE = 1e-8


class TestOrdinalQwk:
    """The ordinal qwk tests."""

    @staticmethod
    def sample(
        seed: int, absent: int | None
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Five levels guessed within one, optionally with one level never seen."""
        rng = numpy.random.default_rng(seed)
        truth = rng.integers(0, 5, size=400)
        guess = numpy.clip(truth + rng.integers(-1, 2, size=400), 0, 4)
        if absent is not None:
            truth, guess = (
                numpy.where(v == absent, absent + 1, v) for v in (truth, guess)
            )
        return truth, guess

    @pytest.mark.parametrize("absent", [None, 1, 2, 3])
    def test_qwk_matches_sklearn_on_the_declared_levels(
        self, absent: int | None
    ) -> None:
        truth, guess = self.sample(absent or 0, absent)
        assert absent is None or absent not in numpy.union1d(truth, guess)
        expected = metrics.cohen_kappa_score(
            truth, guess, weights="quadratic", labels=list(range(5))
        )
        assert ordinal.Kappa.measure(truth, guess) == pytest.approx(
            expected, abs=TOLERANCE
        )
        assert ordinal.Kappa.measure(
            truth, guess, levels=range(5)
        ) == pytest.approx(expected, abs=TOLERANCE)

    def test_qwk_keeps_an_absent_middle_level_as_a_gap(self) -> None:
        truth = numpy.array([0, 1, 3, 4, 0, 3])
        guess = numpy.array([1, 0, 4, 3, 0, 1])
        expected = metrics.cohen_kappa_score(
            truth, guess, weights="quadratic", labels=[0, 1, 2, 3, 4]
        )
        observed = metrics.cohen_kappa_score(truth, guess, weights="quadratic")
        assert abs(expected - observed) > TOLERANCE
        assert ordinal.Kappa.measure(truth, guess) == pytest.approx(
            expected, abs=TOLERANCE
        )

    def test_qwk_refuses_ranks_outside_the_declared_levels(self) -> None:
        with pytest.raises(
            errors.InputError, match="outside the declared levels"
        ):
            ordinal.Kappa.measure(
                numpy.array([0, 1, 5]), numpy.array([0, 1, 2]), levels=range(3)
            )

    def test_qwk_refuses_empty_ranks(self) -> None:
        with pytest.raises(errors.InputError, match="at least one level rank"):
            ordinal.Kappa.measure(numpy.array([]), numpy.array([]))
