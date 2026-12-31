"""Back-door AIPW and randomized difference adapters match their engines."""

import numpy
import pandas
import pytest

from scmle.assurance.charter import causal
from scmle.causal.identification import aipw
from scmle.causal.identification import battery
from scmle.causal.identification import sensitivity
from scmle.causal.identification.run import adjustment
from scmle.contracts import errors
from tests.unit.test_identification_run import IdentificationRun

COVARIATES = "unconfoundedness_given:a,b"


class TestUnitIdentificationadjustment:
    """The unit identificationadjustment tests."""

    @staticmethod
    def block(**changes):
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": (COVARIATES, "positivity", "no_interference"),
            "strategies": ("backdoor_aipw",),
            "controls": (
                causal.Outcome(variable="nco"),
                causal.Exposure(variable="e"),
            ),
            "sensitivity": causal.Confounding(
                benchmark="strongest_observed", strength=1.0
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def worlds():
        x = IdentificationRun.observational(1500, 1)
        c = IdentificationRun.observational(1500, 2)
        rng = numpy.random.default_rng(5)
        x["e"] = (rng.uniform(size=len(x)) < 0.5).astype(float)
        c["e"] = (rng.uniform(size=len(c)) < 0.5).astype(float)
        return x, c

    def test_a_backdoor_adapter_reads_its_covariates_and_starts_unfitted(self):
        x, ignored = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        assert adjustment.Backdoor.name == "backdoor_aipw"
        assert adapter.covariates == ("a", "b")
        assert adapter.nuisances is None
        none = adjustment.Backdoor(
            self.block(assumptions=("positivity",)), x, 0, "linear", 0.01
        )
        assert none.covariates == ()

    def test_a_backdoor_estimate_before_prepare_raises(self):
        x, c = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        with pytest.raises(
            errors.InputError, match="prepare\\(\\) must run first"
        ):
            adapter.estimate(c, 0.95)

    def test_a_backdoor_sensitivity_before_prepare_raises(self):
        x, c = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        with pytest.raises(
            errors.InputError, match="prepare\\(\\) must run first"
        ):
            adapter.sensitivity(c, 0.95)

    def test_a_backdoor_prepare_records_overlap_and_the_nuisance_digest(self):
        x, ignored = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 4, "linear", 0.01)
        adapter.prepare()
        assert set(adapter.design) == {
            "overlap_on_x",
            "nuisance_digest",
            "learner",
        }
        assert adapter.design["learner"] == "linear"
        assert adapter.design["nuisance_digest"] == adapter.nuisances.digest
        assert adapter.design["overlap_on_x"]["passed"] is True
        assert adapter.refusal is None

    def test_a_backdoor_estimate_equals_the_aipw_engine_on_the_same_rows(self):
        x, c = self.worlds()
        spec = self.block()
        adapter = adjustment.Backdoor(spec, x, 0, "linear", 0.01)
        adapter.prepare()
        est = adapter.estimate(c, 0.9)
        nuisances = aipw.Nuisances.fit(x, ("a", "b"), "t", "y", 0, "linear")
        direct = nuisances.estimate(
            c, "t", "y", "ATE", 0.9, spec.trim, spec.retained
        )
        assert (est.estimate, est.se, est.low, est.high, est.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert est.detail == {"population": direct.population}
        assert adapter.design["overlap_on_c"] == direct.overlap
        assert adapter.design["population"] == direct.population
        assert 1.5 < est.estimate < 2.5

    def test_a_backdoor_reckoning_refits_for_another_outcome(self):
        x, c = self.worlds()
        spec = self.block()
        adapter = adjustment.Backdoor(spec, x, 0, "linear", 0.01)
        est = adapter.reckon(c, 0.9, "nco")
        nuisances = aipw.Nuisances.fit(x, ("a", "b"), "t", "nco", 0, "linear")
        direct = nuisances.estimate(
            c, "t", "nco", "ATE", 0.9, spec.trim, spec.retained
        )
        assert (est.estimate, est.se, est.low, est.high, est.n) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
        )
        assert est.detail == {}
        default = adapter.reckon(c, 0.9)
        assert default.estimate == pytest.approx(
            adapter.reckon(c, 0.9, "y").estimate
        )

    def test_backdoor_controls_test_each_outcome_and_exposure(self):
        x, c = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        tests = adapter.controls(c, 0.9)
        assert [(t.name, t.kind) for t in tests] == [
            ("negative_outcome:nco", "negative_outcome"),
            ("negative_exposure:e", "negative_exposure"),
        ]
        nco = adapter.reckon(c, 0.9, "nco")
        assert tests[0].estimate == nco.estimate
        assert tests[0].se == nco.se

    def test_backdoor_sensitivity_notes_a_missing_block_or_covariate(self):
        x, c = self.worlds()
        plain = adjustment.Backdoor(
            self.block(sensitivity=None), x, 0, "linear", 0.01
        )
        assert plain.sensitivity(c, 0.9) == {
            "holds": None,
            "note": "no sensitivity block in the charter",
        }
        bare = adjustment.Backdoor(
            self.block(
                assumptions=("unconfoundedness_given:none", "positivity")
            ),
            x,
            0,
            "linear",
            0.01,
        )
        assert bare.sensitivity(c, 0.9) == {
            "holds": None,
            "note": "benchmarking needs a covariate",
        }

    def test_backdoor_sensitivity_assesses_the_linear_summary_on_c(self):
        x, c = self.worlds()
        adapter = adjustment.Backdoor(self.block(), x, 0, "linear", 0.01)
        adapter.prepare()
        out = adapter.sensitivity(c, 0.9)
        matrix = adapter.nuisances.design.matrix(c)
        names = tuple(f"x{j}" for j in range(matrix.shape[1]))

        frame = pandas.DataFrame(matrix, columns=list(names))
        frame["t"] = c["t"].to_numpy(dtype=float)
        frame["y"] = c["y"].to_numpy(dtype=float)
        expected = sensitivity.Sensitivity.assess(
            frame, "t", "y", names, "strongest_observed", 1.0, 0.9
        ).encode()
        scale = out.pop("scale")
        assert out == expected
        assert scale.startswith("linear-model coefficient of the treatment")

    @staticmethod
    def randomized():
        spec = TestUnitIdentificationadjustment.block(
            strategies=("randomized_diff",),
            assumptions=("randomized_assignment", "no_interference"),
        )
        c = IdentificationRun.observational(800, 3)
        c["t"] = (numpy.arange(len(c)) % 2).astype(float)
        return adjustment.Experiment(spec, c, 0, "linear", 0.01), c

    def test_a_randomized_estimate_is_the_difference_in_means(self):
        adapter, c = self.randomized()
        assert adjustment.Experiment.name == "randomized_diff"
        est = adapter.estimate(c, 0.9)
        direct = aipw.Difference.contrast(c, "t", "y", 0.9)
        assert (est.estimate, est.se, est.low, est.high, est.n, est.df) == (
            direct.estimate,
            direct.se,
            direct.low,
            direct.high,
            direct.n,
            direct.df,
        )
        other = adapter.reckon(c, 0.9, "nco")
        assert (
            other.estimate
            == aipw.Difference.contrast(c, "t", "nco", 0.9).estimate
        )
        assert adapter.reckon(c, 0.9).estimate == est.estimate

    def test_randomized_controls_skip_exposures(self):
        adapter, c = self.randomized()
        tests = adapter.controls(c, 0.9)
        assert [t.name for t in tests] == ["negative_outcome:nco"]
        assert tests[0].kind == "negative_outcome"
        est = adapter.reckon(c, 0.9, "nco")
        expected = battery.Test.wald(
            "n", "negative_outcome", est.estimate, est.se, est.df
        )
        assert tests[0].p_value == expected.p_value

    def test_randomized_sensitivity_is_not_applicable(self):
        adapter, c = self.randomized()
        assert adapter.sensitivity(c, 0.9) == {
            "holds": True,
            "note": "randomized assignment: no unmeasured confounding to bound",
            "applicable": False,
        }
