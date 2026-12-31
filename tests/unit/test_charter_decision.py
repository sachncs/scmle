"""The charter's decision block: validation and round trips."""

from fractions import Fraction

import pytest

import scmle.assurance.charter.decision


class CharterDecision:
    """Fixtures and helpers the charter decision tests share."""

    @staticmethod
    def plan(**overrides):
        values = {
            "unit": "user",
            "primary": "conversion",
            "assignment": 0.5,
            "delta": 0.005,
            "tolerance": 0.01,
            "limit": 1000,
            "promotion": Fraction(1, 50),
            "rollback": Fraction(1, 100),
            "guardrails": (
                scmle.assurance.charter.decision.Guardrail(
                    name="latency", margin=20.0, low=0, high=500
                ),
            ),
        }
        values.update(overrides)
        return scmle.assurance.charter.decision.Experiment(**values)


class TestCharterDecision:
    """The charter decision tests."""

    def test_the_full_block_round_trips_through_its_record(self):
        layer = scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(
                unit="EUR per case",
                cost=2.0,
                gates=scmle.assurance.charter.decision.Gates(
                    clip=20.0, penalty=0.01
                ),
            ),
            fairness=(
                scmle.assurance.charter.decision.Constraint(
                    attribute="sex",
                    criterion="equal_opportunity",
                    gap=0.05,
                    mechanism="group_thresholds",
                    attestation="legal",
                ),
            ),
            rollout=CharterDecision.plan(),
        )
        assert (
            scmle.assurance.charter.decision.Layer.decode(layer.encode())
            == layer
        )
        assert "rollout" in layer.encode()
        bare = scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(unit="EUR")
        )
        assert "rollout" not in bare.encode()
        assert (
            scmle.assurance.charter.decision.Layer.decode(bare.encode()) == bare
        )

    def test_group_thresholds_need_an_attestation(self):
        with pytest.raises(ValueError, match="attestation"):
            scmle.assurance.charter.decision.Constraint(
                attribute="sex",
                criterion="equal_opportunity",
                gap=0.05,
                mechanism="group_thresholds",
            )
        scmle.assurance.charter.decision.Constraint(
            attribute="sex",
            criterion="equal_opportunity",
            gap=0.05,
            mechanism="reweighing",
        )

    @pytest.mark.parametrize(
        "build",
        [
            lambda: scmle.assurance.charter.decision.Constraint(
                attribute="s",
                criterion="unknown",
                gap=0.1,
                mechanism="reweighing",
            ),
            lambda: scmle.assurance.charter.decision.Constraint(
                attribute="s",
                criterion="equalized_odds",
                gap=0.0,
                mechanism="reweighing",
            ),
            lambda: scmle.assurance.charter.decision.Constraint(
                attribute="s",
                criterion="equalized_odds",
                gap=0.1,
                mechanism="magic",
            ),
            lambda: scmle.assurance.charter.decision.Constraint(
                attribute="s",
                criterion="equalized_odds",
                gap=0.1,
                mechanism="reweighing",
                minimum=1,
            ),
            lambda: scmle.assurance.charter.decision.Policy(
                unit="u", baselines=("treat_all", "treat_all")
            ),
            lambda: scmle.assurance.charter.decision.Policy(
                unit="u", baselines=("best",)
            ),
            lambda: scmle.assurance.charter.decision.Policy(
                unit="u", calibration=1.0
            ),
            lambda: scmle.assurance.charter.decision.Gates(clip=0.5),
            lambda: scmle.assurance.charter.decision.Gates(propensity=0.0),
            lambda: scmle.assurance.charter.decision.Gates(penalty=-1.0),
            lambda: scmle.assurance.charter.decision.Guardrail(
                name="g", margin=0.0
            ),
            lambda: scmle.assurance.charter.decision.Guardrail(
                name="g", margin=1.0, low=1.0, high=1.0
            ),
            lambda: CharterDecision.plan(assignment=1.0),
            lambda: CharterDecision.plan(delta=2.0),
            lambda: CharterDecision.plan(promotion=Fraction(1, 1)),
            lambda: CharterDecision.plan(limit=1),
            lambda: CharterDecision.plan(
                guardrails=(
                    scmle.assurance.charter.decision.Guardrail(
                        name="conversion", margin=0.1
                    ),
                )
            ),
            lambda: CharterDecision.plan(srm=0.0),
        ],
    )
    def test_invalid_blocks_are_refused(self, build):
        with pytest.raises(ValueError):
            build()

    def test_the_plan_builds_its_budget_and_rejects_unknown_fields(self):
        rollout = CharterDecision.plan(horizon=5)
        budget = rollout.budget()
        assert budget.promotion == Fraction(1, 50) and budget.horizon == 5
        record = rollout.encode()
        with pytest.raises(ValueError, match="unexpected"):
            scmle.assurance.charter.decision.Experiment.decode(
                {**record, "x": 1}
            )
        with pytest.raises(ValueError, match="missing"):
            scmle.assurance.charter.decision.Experiment.decode(
                {k: v for k, v in record.items() if k != "salt"}
            )

    # --- the block inside the charter ---------------------------------------

    @staticmethod
    def with_cost_model():
        from scmle.assurance.framing import costs

        return costs.Tariff(
            c_00=0.0,
            c_01=100.0,
            c_10=5.0,
            c_11=0.0,
            low=0.02,
            high=0.15,
            sources=(costs.Basis.HUMAN,) * 4,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def layer():
        return scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(unit="EUR per case"),
            rollout=CharterDecision.plan(),
        )

    def test_a_charter_without_the_layer_keeps_its_hash_and_format(self):
        # Enforces website/src/pages/docs/api-stability.astro:50.
        # Enforces website/src/pages/docs/qualification.astro:67.
        from tests.unit.test_charter_contracts import CharterContracts
        from tests.unit.test_charter_rules import FROZEN_HASH

        charter = CharterContracts.make_charter()
        assert charter.decision is None
        assert charter.digest == FROZEN_HASH
        assert "decision" not in charter.encode()
        assert charter.edition == 2

    def test_the_layer_changes_the_hash_round_trips_and_needs_format_five(self):
        # Enforces website/src/pages/docs/api-stability.astro:74.
        # Enforces website/src/pages/docs/causal-decision.astro:69.
        import json

        from scmle.assurance.charter import contracts
        from tests.unit.test_charter_contracts import CharterContracts

        base = CharterContracts.make_charter(costs=self.with_cost_model())
        charter = CharterContracts.make_charter(
            costs=self.with_cost_model(), decision=self.layer()
        )
        assert charter.digest != base.digest
        assert charter.edition == 5
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter
        other = CharterContracts.make_charter(
            costs=self.with_cost_model(),
            decision=scmle.assurance.charter.decision.Layer(
                model=scmle.assurance.charter.decision.Policy(
                    unit="EUR per case", calibration=0.05
                ),
                rollout=CharterDecision.plan(),
            ),
        )
        assert other.digest != charter.digest

    def test_a_layer_without_a_cost_model_is_refused(self):
        from tests.unit.test_charter_contracts import CharterContracts

        with pytest.raises(ValueError, match="needs costs"):
            CharterContracts.make_charter(decision=self.layer())

    def test_a_layer_in_an_older_format_is_refused(self, tmp_path):
        # Enforces website/src/pages/docs/api-stability.astro:50.
        import json

        from scmle.assurance.charter import sealing
        from scmle.contracts import errors
        from tests.unit.test_charter_contracts import CharterContracts

        charter = CharterContracts.make_charter(
            costs=self.with_cost_model(), decision=self.layer()
        )
        wrapper = sealing.File.envelope(charter, "k")
        assert wrapper["format"] == 5
        wrapper["format"] = 4
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="decision"):
            sealing.File(path=path).read(signing_key="k")
