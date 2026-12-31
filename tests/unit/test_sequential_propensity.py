"""Later-period overlap trimming and the small-sample sandwich correction."""

import zlib

import numpy
import pandas
import pytest

from benchmarks.evidence import calibration
from benchmarks.evidence import worlds
from scmle.evaluation import sequential
from scmle.evaluation.sequential import estimator
from scmle.evaluation.sequential import sandwich
from scmle.evaluation.sequential import weighting
import scmle.evaluation.sequential.panel

# Trials of `sequential.trimmed` that the first-period-only rule refused
# because a second-period fitted propensity left the declared support
# (found by running `calibration.run` over trials 0..199).
REFUSED = (23, 29, 39, 63, 85, 151, 174, 190)
# Subjects of the leave-one-out comparison: small enough to refit every
# deletion, large enough that one Newton step from the full fit is close.
SUBJECTS = 150
# The one-step deletion change differs from the exact refit by a second
# order term, O(1 / n^2) against the O(1 / n) change; at 150 subjects the
# sum of squares agrees within 5% (3.6% at seed 3), while the uncorrected
# sandwich falls 6% short of the exact jackknife there.
AGREEMENT = 0.05


class TestSequentialPropensity:
    """The sequential propensity tests."""

    @staticmethod
    def panel(trial: int) -> pandas.DataFrame:
        """The panel of one `sequential.trimmed` trial."""
        seed = [trial, zlib.crc32(b"sequential.trimmed"), calibration.STREAM]
        return worlds.regimes(numpy.random.default_rng(seed))[0]

    @staticmethod
    def estimand() -> sequential.Estimand:
        """The estimand `worlds.sustain` declares."""
        return sequential.Estimand(
            name="sustained",
            subject="id",
            time="t",
            treatment="a",
            outcome="y",
            baseline_covariates=("b",),
            time_varying_covariates=("l",),
            population="simulated",
            assumptions=worlds.SEQUENTIAL,
        )

    @pytest.mark.parametrize("trial", REFUSED)
    def test_trimming_rescues_a_later_period_refusal(self, trial: int) -> None:
        policy = sequential.Config(trimming="crump")
        found = sequential.Estimator(self.estimand(), policy).fit(
            self.panel(trial)
        )
        record = found.diagnostics["trimming"]
        assert len(record["thresholds"]) == 2
        assert record["subjects"] > 0

    @pytest.mark.parametrize("trial", REFUSED)
    def test_the_untrimmed_policy_now_estimates_them(self, trial: int) -> None:
        # Their second-period fitted propensities leave the declared support
        # only within the fit's sampling error (`weighting.Logit.overlap`).
        found = sequential.Estimator(self.estimand()).fit(self.panel(trial))
        assert "trimming" not in found.diagnostics
        assert found.reference["passed"] is True

    def test_the_kept_set_reads_the_regime_histories_not_the_observed_one(
        self,
    ) -> None:
        frame = self.panel(REFUSED[0])
        matrices = scmle.evaluation.sequential.panel.Matrices.tabulate(
            frame, self.estimand()
        )
        policy = sequential.Config(trimming="crump")
        outside, thresholds = estimator.Crump().select(matrices, policy, (1, 0))
        treatment = matrices.treatment
        expected = numpy.zeros(len(treatment), dtype=bool)
        for index, threshold in enumerate(thresholds):
            covariates = matrices.confound(index)
            model = weighting.Logit.fit(covariates, treatment[:, index], policy)
            for value in (1.0, 0.0):
                history = covariates.copy()
                history[:, :index] = value
                chance = model.predict(history)
                expected |= (chance < threshold) | (chance > 1 - threshold)
        assert numpy.array_equal(outside, expected)

    @staticmethod
    def system(seed: int) -> tuple[sandwich.Stack, numpy.ndarray]:
        """An inverse-propensity weighted mean and its exact jackknife."""
        rng = numpy.random.default_rng(seed)
        covariates = rng.standard_normal((SUBJECTS, 1))
        chance = 1 / (1 + numpy.exp(-covariates[:, 0]))
        treatment = (rng.uniform(size=SUBJECTS) < chance).astype(float)
        outcome = rng.standard_normal(SUBJECTS) + treatment + covariates[:, 0]
        policy = sequential.Config()

        def mean(rows: numpy.ndarray) -> float:
            fitted = weighting.Logit.fit(
                covariates[rows], treatment[rows], policy
            ).probability
            weight = numpy.where(treatment[rows] == 1.0, 1 / fitted, 0.0)
            return float(weight @ outcome[rows] / weight.sum())

        every = numpy.arange(SUBJECTS)
        center = mean(every)
        exact = numpy.array(
            [center - mean(numpy.delete(every, i)) for i in every]
        )
        fitted = weighting.Logit.fit(covariates, treatment, policy).probability
        mask = treatment == 1.0
        weights = numpy.where(mask, 1 / fitted, 1.0)
        fit = sandwich.Fit(
            covariates=covariates,
            treatment=treatment,
            probability=fitted,
            sign=-1.0,
        )
        stacked = sandwich.Stack(
            fits=[fit],
            masks=(mask, ~mask),
            cumulative=weights,
            cap=1e9,
            outcome=outcome,
            means=(center, 0.0),
        )
        return stacked, exact

    def test_the_correction_tracks_the_exact_jackknife(self) -> None:
        stacked, exact = self.system(3)
        corrected = stacked.jackknife()[:, 0]
        plain = stacked.propagate()[:, 0]
        truth = float(numpy.sum(exact**2))
        assert float(numpy.sum(corrected**2)) == pytest.approx(
            truth, rel=AGREEMENT
        )
        assert float(numpy.sum(plain**2)) < (1 - AGREEMENT) * truth

    def test_a_weighted_mean_alone_is_jackknifed_exactly(self) -> None:
        rng = numpy.random.default_rng(0)
        outcome = rng.standard_normal(40)
        mask = numpy.arange(40) < 20
        weights = rng.uniform(1.0, 5.0, 40)
        center = float(weights[mask] @ outcome[mask] / weights[mask].sum())
        found = sandwich.Stack(
            fits=[],
            masks=(mask, ~mask),
            cumulative=weights,
            cap=1e9,
            outcome=outcome,
            means=(center, 0.0),
        ).jackknife()[:, 0]
        expected = numpy.zeros(40)
        for i in numpy.flatnonzero(mask):
            kept = mask.copy()
            kept[i] = False
            expected[i] = (
                center - weights[kept] @ outcome[kept] / weights[kept].sum()
            )
        assert found == pytest.approx(expected)

    def test_blocks_do_not_change_the_correction(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stacked, ignored = self.system(5)
        whole = stacked.jackknife()
        monkeypatch.setattr(sandwich, "BLOCK", 7)
        assert stacked.jackknife() == pytest.approx(whole, abs=1e-15)

    def test_the_limitations_state_the_correction_and_the_estimand(
        self,
    ) -> None:
        record = sequential.Estimator(
            self.estimand(), sequential.Config(trimming="crump")
        ).fit(self.panel(REFUSED[0]))
        assert "influence function" in record.limitations["uncertainty"]
        assert "covariate history" in record.limitations["trimming"]
