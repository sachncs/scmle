"""The cross-fitted sequential AIPW means and the sampling-error support."""

import dataclasses
import zlib

import numpy
import pandas
import pytest
from scipy import special

from benchmarks.evidence import calibration
from benchmarks.evidence import worlds
from scmle.contracts import errors
from scmle.evaluation import sequential
from scmle.evaluation.sequential import augmentation
from scmle.evaluation.sequential import declaration
from scmle.evaluation.sequential import report
from scmle.evaluation.sequential import weighting
import scmle.evaluation.sequential.panel

# Trials of `sequential.contrast` the earlier rule refused because some
# fitted propensity left [0.01, 0.99] while every true one lay inside it
# (37 is the trial `test_evidence_worlds` names; 0 and 7 are among the 113
# such refusals of the 1,786-trial pilot).
REFUSED = (37,)
# Subjects of the doubly robust check: the contrast's standard error there
# is about 0.27 * sqrt(400 / 8000) = 0.06.
LARGE = 8000
# Standard errors a correct estimator's error stays within: the chance of a
# normal error beyond 4 is 6e-5.
SIGMAS = 4.0
# Where the misspecified world's treatment chance jumps: away from the
# covariate's centre of symmetry 0, so E[L | A] is not zero and treatment
# confounds the outcome.
CUT = 0.3


class TestSequentialAipw:
    """The sequential aipw tests."""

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

    @staticmethod
    def panel(trial: int) -> pandas.DataFrame:
        """The panel of one `sequential.contrast` trial."""
        seed = [trial, zlib.crc32(b"sequential.contrast"), calibration.STREAM]
        return worlds.regimes(numpy.random.default_rng(seed))[0]

    @pytest.mark.parametrize("trial", REFUSED)
    def test_fitted_extremes_within_their_error_are_estimated(
        self, trial: int
    ) -> None:
        found = sequential.Estimator(self.estimand()).fit(self.panel(trial))
        positivity = found.diagnostics["positivity"]
        assert sum(positivity["outside_within_error"]) > 0
        assert positivity["level"] == weighting.SUPPORT
        low, high = found.contrast.interval
        assert low < high
        assert found.reference["passed"] is True

    @staticmethod
    def logit(
        covariates: numpy.ndarray, propensity: numpy.ndarray
    ) -> weighting.Logit:
        """A propensity model whose fitted chances are `propensity`."""
        return weighting.Logit(
            covariates=covariates,
            coefficients=numpy.zeros(covariates.shape[1] + 1),
            probability=propensity,
        )

    def test_a_propensity_confidently_outside_the_support_is_refused(
        self,
    ) -> None:
        # Half the subjects have a chance 0.001 against a declared floor of
        # 0.01: with 10,000 of them the logit's standard error is about 0.32,
        # and the gap of 2.3 on the logit scale exceeds the 5.6 standard
        # errors (1.8) the support level allows.
        rows = 20000
        covariates = numpy.repeat([[-1.0], [1.0]], rows // 2, axis=0)
        propensity = numpy.where(covariates[:, 0] < 0, 0.001, 0.5)
        with pytest.raises(errors.InputError, match="beyond the propensity"):
            self.logit(covariates, propensity).overlap(3, 0.01, 1)

    def test_a_rare_extreme_within_its_error_is_counted_not_refused(
        self,
    ) -> None:
        covariates = numpy.linspace(-1.0, 1.0, 400)[:, None]
        propensity = special.expit(-2.0 + 3.0 * covariates[:, 0])
        count = self.logit(covariates, propensity).overlap(0, 0.01, 2)
        assert count == int(numpy.sum(propensity < 0.01))
        assert count > 0

    def test_propensities_inside_the_support_count_none(self) -> None:
        covariates = numpy.linspace(-1.0, 1.0, 200)[:, None]
        propensity = special.expit(0.5 * covariates[:, 0])
        assert self.logit(covariates, propensity).overlap(0, 0.01, 2) == 0

    def test_the_folds_are_balanced_and_reproducible(self) -> None:
        policy = sequential.Config(seed=4)
        folds = policy.partition(403)
        sizes = numpy.bincount(folds, minlength=declaration.FOLDS)
        assert sizes.max() - sizes.min() <= 1
        assert numpy.array_equal(folds, policy.partition(403))

    @staticmethod
    def misspecified(
        rng: numpy.random.Generator,
    ) -> scmle.evaluation.sequential.panel.Matrices:
        """A panel whose treatment jumps where the covariate passes `CUT`.

        The chance of treatment is expit(2 * (L > CUT) - 1): asymmetric in the
        covariate, so treatment is confounded with the outcome (the unadjusted
        contrast is about 2.4 against a truth of 1). The logistic propensity
        models, linear in the covariate, are wrong; the outcome is linear in
        the covariates, so the outcome models are right and the doubly robust
        mean is consistent for `2 * STEP`.
        """
        base = rng.standard_normal((LARGE, 1))
        varying = rng.standard_normal((LARGE, 2, 1))
        chances = special.expit(2.0 * (varying[:, :, 0] > CUT) - 1.0)
        treatment = (rng.uniform(size=(LARGE, 2)) < chances).astype(float)
        outcome = (
            worlds.STEP * treatment.sum(axis=1)
            + varying[:, :, 0].sum(axis=1)
            + base[:, 0]
            + rng.standard_normal(LARGE)
        )
        return scmle.evaluation.sequential.panel.Matrices(
            periods=[0, 1],
            subjects=list(range(LARGE)),
            treatment=treatment,
            outcome=numpy.column_stack((outcome, outcome)),
            baseline=base,
            varying=varying,
        )

    @staticmethod
    def unadjusted(
        matrices: scmle.evaluation.sequential.panel.Matrices,
    ) -> float:
        """The difference of mean outcomes between the two regimes' followers."""
        treatment = matrices.treatment
        outcome = matrices.outcome[:, -1]
        treated = numpy.all(treatment == 1, axis=1)
        control = numpy.all(treatment == 0, axis=1)
        return float(outcome[treated].mean() - outcome[control].mean())

    @staticmethod
    def ipw(
        matrices: scmle.evaluation.sequential.panel.Matrices,
        policy: sequential.Config,
    ) -> float:
        """The Hajek inverse-weighted contrast under the linear propensities."""
        treatment = matrices.treatment
        outcome = matrices.outcome[:, -1]
        means = []
        for regime in (1.0, 0.0):
            chance = numpy.ones(len(treatment))
            for index in range(treatment.shape[1]):
                fitted = weighting.Logit.fit(
                    matrices.confound(index), treatment[:, index], policy
                ).probability
                chance *= fitted if regime else 1.0 - fitted
            follows = numpy.all(treatment == regime, axis=1)
            weights = follows / chance
            means.append(
                float(numpy.sum(weights * outcome) / numpy.sum(weights))
            )
        return means[0] - means[1]

    def test_a_correct_outcome_model_rescues_a_wrong_propensity(self) -> None:
        matrices = self.misspecified(numpy.random.default_rng(11))
        policy = sequential.Config(weight=1e6)
        folds = policy.partition(LARGE)
        target, comparator = (
            augmentation.Augmentation.augment(
                augmentation.Regime(
                    matrices=matrices, policy=policy, value=value, folds=folds
                )
            )
            for value in (1, 0)
        )
        contrast = target.estimate - comparator.estimate
        error = float(
            numpy.sqrt(
                numpy.sum((target.influence - comparator.influence) ** 2)
            )
        )
        truth = 2 * worlds.STEP
        # The world is confounded and the propensity is wrong: neither the
        # unadjusted contrast nor the inverse weighting alone recovers the
        # truth, so only the outcome models can.
        assert abs(self.unadjusted(matrices) - truth) > SIGMAS * error
        assert abs(self.ipw(matrices, policy) - truth) > SIGMAS * error
        assert abs(contrast - truth) <= SIGMAS * error

    def test_the_audit_flags_a_primary_that_disagrees(self) -> None:
        # Outcome models of 1 in every period and no residual: the scalar
        # recomputation of the mean is 1.
        part = augmentation.Augmentation(
            prediction=numpy.ones((4, 3)),
            weights=numpy.ones((4, 2)),
            estimate=1.0,
            influence=numpy.zeros(4),
        )
        agreeing = report.Estimate(
            regime="always_treated",
            treatment=1,
            estimate=1.0,
            standard_error=0.1,
            interval=(0.8, 1.2),
            rows=4,
            weights=4.0,
            ess=4.0,
        )
        off = dataclasses.replace(
            agreeing,
            regime="always_control",
            treatment=0,
            estimate=1.5,
            interval=(1.3, 1.7),
        )
        record = augmentation.Augmentation.audit(
            (part, part), (agreeing, off), 1e-9
        )
        assert [item["estimate"] for item in record["regimes"]] == [1.0, 1.0]
        assert record["regimes"][0]["passed"] is True
        assert record["regimes"][1]["absolute_difference"] == pytest.approx(0.5)
        assert record["passed"] is False
        assert record["contrast"] == 0.0
