"""Guarantees of website/src/pages/docs/modeling.astro."""

import types

import numpy
import pytest

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import continuous
from scmle.evaluation.parameter_estimation import declaration
from scmle.evaluation.parameter_estimation import inputs
from scmle.models.deeplearning import networks
from scmle.pipeline import rules


class TestFastBudget:
    """The opt-in deep models under the fast-model time budget."""

    def situation(self, budget):
        """Planning facts for a small binary table under a time budget."""
        spec = tasks.Config(
            data=tasks.Dataset(uri="x.csv", target="y"),
            resources=tasks.Resources(budget=budget),
        )
        profile = types.SimpleNamespace(
            manifest=types.SimpleNamespace(rows=569),
            plan=types.SimpleNamespace(features=("a", "b"), cardinal=()),
            summary={"n_classes": 2},
        )
        return rules.Situation(
            spec=spec, profile=profile, task=tasks.Task.BINARY
        )

    def test_under_300_seconds_the_plan_rejects_both_opt_ins_as_slow(self):
        """Enforces website/src/pages/docs/modeling.astro:66."""
        opted = [networks.FT_TRANSFORMER, networks.Jepa()]
        reason = f"time budget < {tasks.FAST_BUDGET_SECONDS}s: fast models only"

        short = []
        kept = rules.Budget().apply(self.situation(299), opted, short)
        enough = []
        allowed = rules.Budget().apply(self.situation(300), opted, enough)

        assert tasks.FAST_BUDGET_SECONDS == 300
        assert kept == []
        rejected = [d for d in short if d.action is experiments.Edict.REJECT]
        assert [(d.technique, d.reason) for d in rejected] == [
            ("torch_ft_transformer", reason),
            ("torch_jepa", reason),
        ]
        assert allowed == opted
        assert enough == []


class TestContinuousRow:
    """The `continuous_ipw_ate` row of the estimator matrix."""

    assumptions = (
        "consistency",
        "conditional_exchangeability",
        "continuous_treatment_positivity",
        "linear_dose_response",
        "normal_conditional_treatment_density",
    )

    def world(self, pull):
        """A 400-row dose world whose confounder pulls the dose by `pull`.

        Args:
            pull: The confounder's coefficient on the dose, so the
                treatment variance ratio is `1 + pull^2`.

        Returns:
            The design (dose, age) and the outcome.
        """
        rng = numpy.random.default_rng(4)
        age = rng.normal(size=400)
        dose = pull * age + rng.normal(size=400)
        outcome = 0.8 + 1.75 * dose + 0.45 * age + rng.normal(0, 0.5, 400)
        return numpy.column_stack([dose, age]), outcome

    def fit(self, pull):
        """The estimator on the world of `pull`, IID covariance."""
        matrix, outcome = self.world(pull)
        policy = config.Config(
            estimator="continuous_ipw_ate",
            covariance="iid",
            treatment=0,
            continuous_treatment_assumptions=self.assumptions,
        )
        estimand = declaration.Estimand(
            name="n",
            outcome="y",
            population="p",
            likelihood="gaussian",
            features=("dose", "age"),
            assumptions=("x",),
        )
        sample = inputs.Sample.ingest(
            matrix,
            outcome,
            estimand,
            continuous.Continuous(policy=policy),
            None,
        )
        return continuous.Continuous(policy=policy).fit(sample)

    def test_the_propensity_model_is_propagated_with_a_t_reference(self):
        """Enforces website/src/pages/docs/modeling.astro:443."""
        found = self.fit(0.4)
        assert found.diagnostics["nuisance_model_uncertainty"] == "propagated"
        assert found.diagnostics["uncertainty_method"] == (
            "stacked_estimating_equation_sandwich"
        )
        assert found.diagnostics["degrees_of_freedom"] < 400

    def test_weights_without_a_fourth_moment_are_refused(self):
        """Enforces website/src/pages/docs/modeling.astro:443.

        Also enforces website/src/pages/docs/modeling.astro:431.
        """
        assert continuous.TAIL == 4 / 3
        # 1 + 0.8^2 = 1.64, past the 4/3 bound by far more than the
        # estimate's sampling error on 400 rows (about 0.08).
        with pytest.raises(errors.InputError, match="fourth moment"):
            self.fit(0.8)
