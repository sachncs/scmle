"""The fairness and assurance sections of the configuration and their refusals."""

import pydantic
import pytest

from scmle.contracts import tasks
from scmle.contracts.tasks import equity
from scmle.contracts.tasks import holistic
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import gates


class TestTasksAssurance:
    """The tasks assurance tests."""

    @staticmethod
    def make(**changes):
        data = {"uri": "file://x.csv", "target": "y"}
        data.update(changes.pop("data", {}))
        return tasks.Config(data=data, **changes)

    @staticmethod
    def refused(message, **changes):
        with pytest.raises(pydantic.ValidationError, match=message):
            TestTasksAssurance.make(**changes)

    def test_assurance_is_on_by_default_with_the_research_variables(self):
        made = self.make().assurance
        assert made.extended.chosen() == {}
        assert made.gates.floor is None
        assert (
            made.gates.margin,
            made.gates.alpha,
            made.gates.ece,
            made.gates.cover,
            made.gates.slack,
            made.gates.fragile,
            made.gates.leak,
            made.gates.pii,
            made.gates.beta,
        ) == (0.0, 0.05, 0.02, 0.93, 0.05, 0.10, 0.60, 0.005465, 0.05)
        assert made.optout == {}
        assert made.budget == holistic.SHARE

    def test_the_extended_groups_are_the_research_groups(self):
        assert set(holistic.Extended.model_fields) == {
            "evasion",
            "poisoning",
            "privacy",
            "fairness",
            "explanations",
            "shift",
            "labels",
            "comparison",
        }
        made = self.make(assurance={"extended": {"evasion": 60, "labels": 5.5}})
        assert made.assurance.extended.chosen() == {
            "evasion": 60.0,
            "labels": 5.5,
        }

    def test_the_gate_variables_are_the_research_names(self):
        assert set(holistic.Gates.model_fields) == {
            "floor",
            "margin",
            "alpha",
            "ece",
            "cover",
            "slack",
            "fragile",
            "leak",
            "pii",
            "beta",
        }

    def test_the_opt_out_names_mirror_the_gate_registry(self):
        names = {gate.name for gate in gates.Gates.default().gates}
        assert holistic.GATES == names == frozenset(bars.Gate.registry)

    def test_an_opt_out_keeps_its_reason(self):
        made = self.make(
            assurance={"optout": {"privacy": " no personal rows "}}
        )
        assert made.assurance.optout == {"privacy": "no personal rows"}

    @pytest.mark.parametrize(
        ("assurance", "message"),
        [
            ({"optout": {"nope": "why"}}, "unknown gates \\['nope'\\]"),
            ({"optout": {"privacy": "  "}}, "needs a reason"),
            ({"gates": {"zap": 1}}, "unknown keys \\['zap'\\] in Gates"),
            (
                {"extended": {"bogus": 1}},
                "unknown keys \\['bogus'\\] in Extended",
            ),
            ({"surprise": 1}, "unknown keys \\['surprise'\\] in Assurance"),
            ({"extended": {"evasion": 0}}, "greater than 0"),
            ({"budget": 1.0}, "less than 1"),
            ({"gates": {"alpha": 0.0}}, "greater than 0"),
            ({"gates": {"leak": 0.5}}, "greater than 0.5"),
            ({"gates": {"cover": 1.5}}, "less than or equal to 1"),
            ({"gates": {"floor": float("inf")}}, "finite"),
            ({"gates": {"floor": "high"}}, "valid number"),
        ],
    )
    def test_bad_assurance_is_refused(self, assurance, message):
        self.refused(message, assurance=assurance)

    def test_the_fairness_section_declares_columns_and_groups(self):
        made = self.make(
            fairness={
                "sensitive": ["sex", "band"],
                "privileged": {"sex": ["male"]},
                "mitigation": "Reweighing",
            }
        ).fairness
        assert made.sensitive == ["sex", "band"]
        assert made.privileged == {"sex": ["male"]}
        assert made.mitigation == "Reweighing"

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            (
                {"data": {"sensitive": ["s"]}},
                "'sensitive' is now 'fairness.sensitive'",
            ),
            (
                {"data": {"sensitive_columns": ["s"]}},
                "'sensitive_columns' is now 'fairness.sensitive'",
            ),
            (
                {"fairness": {"column": "s"}},
                "'column' is now 'fairness.sensitive'",
            ),
            ({"fairness": {"criterion": "x"}}, "now 'fairness.parity and"),
            (
                {"fairness": {"trigger": 0.1}},
                "'trigger' is now 'fairness.parity'",
            ),
            (
                {"fairness": {"cost": 0.1}},
                "'cost' is now 'fairness.mitigation'",
            ),
            ({"parity": {}}, "'parity' is now 'fairness'"),
            ({"version": 1}, "version 1 is refused"),
            (
                {"fairness": {"mitigation": "reweighing", "sensitive": ["s"]}},
                "use Reweighing",
            ),
            (
                {"fairness": {"mitigation": "group_thresholds"}},
                "use RejectOptionClassification",
            ),
            ({"fairness": {"mitigation": "none"}}, "use None"),
            ({"fairness": {"mitigation": " ", "sensitive": ["s"]}}, "AIF360"),
            ({"fairness": {"sensitive": ["s", "s"]}}, "must not repeat"),
            (
                {"fairness": {"sensitive": ["s"], "privileged": {"t": ["a"]}}},
                "not in fairness.sensitive",
            ),
            (
                {"fairness": {"sensitive": ["s"], "privileged": {"s": []}}},
                "lists no value",
            ),
            ({"fairness": {"parity": 0.0}}, "greater than 0"),
            ({"fairness": {"surprise": 1}}, "unknown keys \\['surprise'\\]"),
        ],
    )
    def test_old_and_bad_fairness_keys_are_refused(self, changes, message):
        self.refused(message, **changes)

    def test_the_new_sections_round_trip_through_the_stored_layout(self):
        made = self.make(
            fairness={"sensitive": ["s"], "privileged": {"s": [1]}},
            assurance={"optout": {"card": "draft"}, "gates": {"floor": 0.7}},
        )
        again = tasks.Config.model_validate_json(made.model_dump_json())
        assert again == made
        assert again.digest() == made.digest()

    def test_the_fairness_section_is_exported(self):
        assert tasks.Fairness is equity.Fairness
        assert tasks.Assurance is holistic.Assurance
