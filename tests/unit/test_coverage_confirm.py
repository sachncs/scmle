"""The coverage claim on C: one registered, exact one-sided test."""

import dataclasses

import numpy
import pandas
from scipy import stats

from scmle.assurance import coverage_confirm
from scmle.assurance.ledger import confirm
from scmle.evaluation import conformal
from scmle.evaluation import task_gate

CHOICE = coverage_confirm.Choice.principal("regression")


class Band:
    conformal = conformal.Regression(
        scores=tuple(numpy.linspace(0.0, 1.0, 100))
    )
    quantile = None

    def interval(self, features, coverage, method):
        centre = features["x"].to_numpy(dtype=float)
        return pandas.DataFrame(
            {
                "prediction": centre,
                "lower": centre - 1.0,
                "upper": centre + 1.0,
            }
        )


class TestCoverageConfirm:
    """The coverage confirm tests."""

    def test_the_primary_choice_is_fixed_by_the_task(self):
        assert CHOICE.encode() == {
            "method": "residual",
            "level": 0.9,
            "tolerance": 0.02,
            "alpha": 0.05,
        }
        assert (
            coverage_confirm.Choice.principal("binary_classification").method
            == "pooled"
        )
        assert coverage_confirm.Choice.principal("ranking") is None

    def test_the_p_value_is_the_exact_binomial_tail_above_the_floor(self):
        # Enforces website/src/pages/docs/artifacts.astro:62.
        # Enforces website/src/pages/docs/causal-decision.astro:76.
        decided = CHOICE.decide(95, 100)
        assert decided["floor"] == 0.88
        assert decided["p_value"] == stats.binom.sf(94, 100, 0.88)
        assert decided["status"] == "confirmed"
        assert CHOICE.decide(90, 100)["status"] == "unverified"

    def test_the_decision_tests_at_the_choice_alpha(self):
        loose = dataclasses.replace(CHOICE, alpha=0.2)
        assert CHOICE.decide(92, 100)["status"] == "unverified"
        assert loose.decide(92, 100)["status"] == "confirmed"
        assert loose.decide(92, 100)["alpha"] == 0.2
        assert (
            loose.decide(92, 100)["one_sided_lower_limit"]
            > CHOICE.decide(92, 100)["one_sided_lower_limit"]
        )

    def test_a_shortfall_is_reported_not_confirmed(self):
        # Enforces website/src/pages/docs/causal-decision.astro:76.
        low = CHOICE.decide(60, 100)
        assert low["status"] == "unverified" and low["coverage"] == 0.6

    def test_few_rows_cannot_confirm(self):
        assert CHOICE.decide(10, 10)["status"] == "unverified"
        assert CHOICE.decide(0, 0)["status"] == "unverified"

    def test_the_registration_hash_depends_on_the_claim_and_the_choice(self):
        first = CHOICE.registration("a" * 64)
        assert (
            first.identifier == "coverage_nominal" and first.kind == "coverage"
        )
        assert first.sha256 == CHOICE.registration("a" * 64).sha256
        assert first.sha256 != CHOICE.registration("b" * 64).sha256
        other = dataclasses.replace(CHOICE, tolerance=0.05)
        assert first.sha256 != other.registration("a" * 64).sha256

    def test_the_runner_tests_the_released_rows_once(self):
        runner = coverage_confirm.Confirmation.rig(
            Band(), "regression", "c" * 64
        )
        assert runner is not None and len(runner.registered) == 1
        rng = numpy.random.default_rng(0)
        x = pandas.DataFrame({"x": rng.normal(size=400)})
        y = x["x"] + rng.uniform(-1.0, 1.0, 400)  # always inside the band
        ran = runner.run(x, y)
        document = ran.documents[coverage_confirm.DOCUMENT]
        assert ran.statuses == {"coverage_nominal": "confirmed"}
        assert document["covered"] == document["rows"] == 400

    def test_no_calibration_or_no_interval_task_gives_no_runner(self):
        class Bare:
            conformal = None

        assert (
            coverage_confirm.Confirmation.rig(Bare(), "regression", "c" * 64)
            is None
        )
        assert (
            coverage_confirm.Confirmation.rig(Band(), "ranking", "c" * 64)
            is None
        )
        assert (
            coverage_confirm.Confirmation.abstain("x")["status"]
            == confirm.NOT_EVALUATED
        )

    @staticmethod
    def run_band_rows():
        rng = numpy.random.default_rng(0)
        x = pandas.DataFrame({"x": rng.normal(size=400)})
        y = x["x"] + rng.uniform(-1.0, 1.0, 400)
        runner = coverage_confirm.Confirmation.rig(
            Band(), "regression", "c" * 64
        )
        return runner.run(x, y)

    def test_a_passed_task_type_keeps_the_status_and_records_its_gate(self):
        document = self.run_band_rows().documents[coverage_confirm.DOCUMENT]
        assert document["status"] == "confirmed"
        assert document["task_gate"] == {
            "task": "regression",
            "gate": "passed",
            "capped": False,
        }

    def test_a_task_type_that_has_not_passed_its_gate_is_capped_at_unverified(
        self,
        monkeypatch,
    ):
        # Enforces website/src/pages/docs/artifacts.astro:62.
        # Enforces website/src/pages/docs/causal-decision.astro:41.
        monkeypatch.setattr(
            task_gate.Gate, "status", lambda self, task: "no_referent"
        )
        ran = self.run_band_rows()
        document = ran.documents[coverage_confirm.DOCUMENT]
        assert ran.statuses == {"coverage_nominal": "unverified"}
        assert document["status"] == "unverified"
        assert document["task_gate"]["capped"] is True
        assert document["task_gate"]["gate"] == "no_referent"
        assert document["covered"] == document["rows"] == 400

    def test_the_cap_never_raises_a_status(self):
        assert (
            coverage_confirm.Confirmation.cap("regression", "unverified")
            == "unverified"
        )
        assert (
            coverage_confirm.Confirmation.cap("regression", "confirmed")
            == "confirmed"
        )
        assert (
            coverage_confirm.Confirmation.cap("ordinal", "confirmed")
            == "unverified"
        )
