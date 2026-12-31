"""The simulated worlds of the C3 calibration scenarios."""

import zlib

import numpy
import pandas
import pytest

from benchmarks.evidence import calibration
from benchmarks.evidence import worlds
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import outcome
from scmle.assurance.admissibility.screen import settings
from scmle.contracts import errors
from scmle.evaluation import sequential

# Fresh rows of the Monte Carlo check of `worlds.skill`. The squared error
# of a row has standard deviation about sqrt(2) (unit Gaussian noise
# dominates), so the skill's Monte Carlo standard error is
# sqrt(2) / sqrt(FRESH) / 1.25 = 0.0018, and TOLERANCE is 3.5 of them: a
# correct truth fails with chance below 5e-4.
FRESH = 400_000
TOLERANCE = 0.0063


# A trial of `sequential.contrast` the earlier rule refused for positivity
# on its fitted propensities alone (found among trials 0..399, of which 27
# were refused).
REFUSED = 37


class TestEvidenceWorlds:
    """The evidence worlds tests."""

    @staticmethod
    def world(seed: int) -> tuple[outcome.Problem, numpy.ndarray]:
        """One screen-skill world as `worlds.temper` draws it."""
        rng = numpy.random.default_rng(seed)
        x = rng.standard_normal(worlds.SCREEN_ROWS)
        y = worlds.TILT * x + rng.standard_normal(worlds.SCREEN_ROWS)
        problem = outcome.Problem.form(
            pandas.Series(y), "regression", leakage.CERTIFIED, None, None
        )
        return problem, x

    @staticmethod
    def hats(x: numpy.ndarray, cuts: numpy.ndarray) -> numpy.ndarray:
        """Hat functions on `cuts`, flat beyond the end knots."""
        width = numpy.diff(cuts)
        where = numpy.clip(numpy.searchsorted(cuts, x, "right") - 1, 0, None)
        where = numpy.minimum(where, len(cuts) - 2)
        weight = numpy.clip((x - cuts[where]) / width[where], 0.0, 1.0)
        phi = numpy.zeros((len(x), len(cuts)))
        rows = numpy.arange(len(x))
        phi[rows, where] = 1.0 - weight
        phi[rows, where + 1] += weight
        return phi

    def test_the_skill_truth_is_the_fresh_skill_of_the_fold_fits(self) -> None:
        problem, x = self.world(7)
        truth = worlds.skill(problem, x)
        cuts = numpy.unique(
            numpy.quantile(x, numpy.linspace(0, 1, settings.KNOTS + 1))
        )
        design = self.hats(x, cuts)
        rng = numpy.random.default_rng(8)
        fresh = rng.standard_normal(FRESH)
        outcome = worlds.TILT * fresh + rng.standard_normal(FRESH)
        novel = self.hats(fresh, cuts)
        loss = 0.0
        for train, test in problem.splits:
            y = problem.y[train]
            phi = design[train]
            gram = phi.T @ phi + settings.RIDGE * numpy.eye(phi.shape[1])
            beta = numpy.linalg.solve(gram, phi.T @ (y - y.mean()))
            error = outcome - (y.mean() + novel @ beta)
            loss += len(test) / len(x) * float(numpy.mean(error**2))
        expected = 1.0 - loss / (1.0 + worlds.TILT**2)
        assert truth == pytest.approx(expected, abs=TOLERANCE)

    def test_the_skill_truth_sits_below_the_oracle(self) -> None:
        oracle = worlds.TILT**2 / (1 + worlds.TILT**2)
        truths = [worlds.skill(*self.world(seed)) for seed in range(20)]
        assert all(truth < oracle for truth in truths)

    def test_temper_is_judged_against_the_fold_skill(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(worlds, "skill", lambda problem, x: 0.1)
        monkeypatch.setattr(fitting.Bootstrap, "temper", lambda *args: 0.15)
        assert worlds.temper(numpy.random.default_rng(0)) == {"covered": 0.0}
        monkeypatch.setattr(fitting.Bootstrap, "temper", lambda *args: 0.05)
        assert worlds.temper(numpy.random.default_rng(0)) == {"covered": 1.0}

    def test_a_changed_screen_basis_stops_the_skill_truth(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        problem, x = self.world(3)
        monkeypatch.setattr(
            fitting.Column,
            "basis",
            lambda column: numpy.ones((len(column.series), 1)),
        )
        with pytest.raises(errors.BlockedError):
            worlds.skill(problem, x)

    def test_a_fitted_extreme_within_its_error_is_not_refused(self) -> None:
        # The product no longer refuses the trial on its fitted propensities ...
        found = calibration.run("sequential.contrast", REFUSED)
        assert "error" not in found
        assert "covered" in found
        # ... since every true propensity of that world lies well inside the
        # declared support [clip, 1 - clip].
        clip = sequential.Config().clip
        seed = [REFUSED, zlib.crc32(b"sequential.contrast"), calibration.STREAM]
        chances = worlds.regimes(numpy.random.default_rng(seed))[1]
        assert chances.min() > 2 * clip
        assert chances.max() < 1 - 2 * clip

    def test_the_regimes_panel_is_the_sustained_world(self) -> None:
        frame, chances = worlds.regimes(numpy.random.default_rng(0))
        assert len(frame) == 2 * worlds.SUBJECTS
        assert chances.shape == (worlds.SUBJECTS, 2)
        assert set(frame["a"].unique()) <= {0.0, 1.0}
