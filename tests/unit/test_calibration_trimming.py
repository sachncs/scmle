"""Crump et al. (2009) propensity trimming in sequential IPW, off by default."""

import pathlib
import zlib

import numpy
import pandas
import pytest
from scipy import optimize

from benchmarks.evidence import calibration
from benchmarks.evidence import worlds
from scmle.contracts import errors
from scmle.evaluation import sequential
from scmle.evaluation.sequential import estimator

# A trial of `sequential.contrast` the earlier positivity rule refused on
# fitted propensities alone (`test_evidence_worlds.REFUSED`).
REFUSED = 37
# Propensities of the large-sample check of `estimator.Crump.threshold`:
# the sample threshold of 200,000 uniform draws moves from its limit by
# about 1e-3 (the order of 1 / sqrt(n) on the cut-point), so TOLERANCE is
# several of those.
DRAWS = 200_000
TOLERANCE = 5e-3


class TestCalibrationTrimming:
    """The calibration trimming tests."""

    @staticmethod
    def panel(trial: int) -> pandas.DataFrame:
        """The panel of one `sequential.contrast` trial."""
        seed = [trial, zlib.crc32(b"sequential.contrast"), calibration.STREAM]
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

    @staticmethod
    def limit() -> float:
        """Crump's threshold for propensities uniform on (0, 1), in closed form.

        For e uniform on [a, 1 - a], E[1 / (e (1 - e))] is
        2 ln((1 - a) / a) / (1 - 2 a); the rule solves
        1 / (a (1 - a)) = 2 E[1 / (e (1 - e)) | a <= e <= 1 - a].
        """

        def gap(a: float) -> float:
            inside = 2 * numpy.log((1 - a) / a) / (1 - 2 * a)
            return float(1 / (a * (1 - a)) - estimator.Crump.factor * inside)

        return float(optimize.brentq(gap, 1e-6, 0.49))

    def test_the_default_policy_does_not_trim(self) -> None:
        assert sequential.Config().trimming == "none"
        found = sequential.Estimator(self.estimand()).fit(self.panel(REFUSED))
        assert "trimming" not in found.diagnostics
        assert found.subjects.used == worlds.SUBJECTS

    def test_an_unknown_trimming_rule_is_refused(self) -> None:
        with pytest.raises(errors.InputError, match="trimming"):
            sequential.Config(trimming="tails")

    def test_the_threshold_solves_crumps_condition_for_uniform_propensities(
        self,
    ) -> None:
        draws = numpy.random.default_rng(0).uniform(1e-4, 1 - 1e-4, DRAWS)
        assert estimator.Crump.threshold(draws) == pytest.approx(
            self.limit(), abs=TOLERANCE
        )

    def test_propensities_with_overlap_are_not_trimmed(self) -> None:
        # 1 / (e (1 - e)) lies in [4, 4.17]: its maximum is under twice its mean.
        draws = numpy.random.default_rng(1).uniform(0.4, 0.6, 500)
        assert estimator.Crump.threshold(draws) == 0.0

    def test_crump_trimming_estimates_a_trial_the_default_refuses(self) -> None:
        policy = sequential.Config(trimming="crump")
        found = sequential.Estimator(self.estimand(), policy).fit(
            self.panel(REFUSED)
        )
        record = found.diagnostics["trimming"]
        assert record["rule"] == "crump"
        assert record["subjects"] > 0
        assert len(record["thresholds"]) == found.diagnostics["period_count"]
        assert all(0.0 <= a < 0.5 for a in record["thresholds"])
        assert found.subjects.used == worlds.SUBJECTS - record["subjects"]
        assert found.subjects.dropped == record["subjects"]
        assert "trimming" in found.limitations
        low, high = found.contrast.interval
        assert low < high

    def test_the_default_report_has_no_trimming_record(self) -> None:
        found = sequential.Estimator(self.estimand()).fit(self.panel(0))
        assert "trimming" not in found.diagnostics
        assert "trimming" not in found.limitations

    def test_a_policy_record_always_names_its_trimming_rule(self) -> None:
        assert sequential.Config().encode()["trimming"] == "none"
        assert (
            sequential.Config(trimming="crump").encode()["trimming"] == "crump"
        )

    def test_a_trimmed_estimation_reads_back_from_its_record(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        policy = sequential.Config(trimming="crump")
        found = sequential.Estimator(self.estimand(), policy).fit(
            self.panel(REFUSED)
        )
        path = tmp_path / "estimation.json"
        found.write(path)
        again = sequential.Estimation.read(path)
        assert again.policy.trimming == "crump"
        assert again.digest() == found.digest()
