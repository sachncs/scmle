"""The identification tier's shortfall when no sensitivity analysis ran."""

import types

from scmle.causal.identification import tier


class TestMutationTier:
    """The mutation tier tests."""

    def test_a_missing_sensitivity_analysis_is_the_only_shortfall(self) -> None:
        facts = types.SimpleNamespace(
            ran=True,
            negative=True,
            gate="battery",
            replicated=True,
            holds=None,
        )
        found = tier.Inputs.diagnose(facts, {}, {"battery"})
        assert found == ["no sensitivity analysis was declared or possible"]
