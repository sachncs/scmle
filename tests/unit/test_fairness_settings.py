"""The config's fairness variables reach the fairness probes."""

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import harm
from scmle.evaluation.fairness import intersection
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import settings
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import verdict
from tests import planted


class TestSettings:
    def test_defaults_are_the_documented_constants(self):
        found = settings.Settings.decode(None)
        assert (found.parity, found.opportunity, found.impact, found.power) == (
            settings.PARITY,
            settings.OPPORTUNITY,
            settings.IMPACT,
            settings.POWER,
        )
        assert dict(found.privileged) == {}

    def test_decode_reads_the_section_and_ignores_the_rest(self):
        found = settings.Settings.decode(
            {
                "sensitive": ["group"],
                "mitigation": None,
                "parity": 0.2,
                "power": 0.9,
                "privileged": {"group": [1]},
                "graph": {"zip": ["group"]},
            }
        )
        assert found.parity == 0.2 and found.power == 0.9
        assert dict(found.privileged) == {"group": (1,)}
        assert dict(found.graph) == {"zip": ("group",)}

    def test_the_config_graph_reaches_the_settings(self):
        section = tasks.Fairness(sensitive=["group"], graph={"zip": ["group"]})
        found = settings.Settings.decode(section.model_dump())
        assert dict(found.graph) == {"zip": ("group",)}

    @pytest.mark.parametrize("name", ["parity", "impact", "power"])
    def test_a_bar_out_of_range_is_refused(self, name):
        with pytest.raises(errors.InputError, match=name):
            settings.Settings.decode({name: 1.5})


class TestProbes:
    def test_configure_sets_the_bars_the_verdict_holds(self):
        sections = {"fairness": {"parity": 0.6, "impact": 0.5}}
        parity = audit.Parity.configure(sections)
        impact = audit.Impact.configure(sections)
        assert parity.threshold().value == 0.6
        assert audit.Odds.configure(sections).threshold().value == 0.6
        assert impact.threshold().value == 0.5
        epsilon = intersection.Differential.configure(sections).epsilon
        assert epsilon == pytest.approx(0.693, abs=1e-3)

    def test_a_looser_declared_bar_turns_the_planted_gap_into_a_pass(self):
        inputs = planted.Planted.biased(rows=2000).inputs()
        strict = audit.Parity().compute(inputs)
        loose = audit.Parity.configure({"fairness": {"parity": 0.9}})
        found = loose.compute(inputs)
        assert strict["status"] == verdict.Status.FAIL
        assert found["status"] == verdict.Status.PASS
        assert found["threshold"]["value"] == 0.9

    def test_the_power_reaches_the_sample_size_rule(self):
        tight = audit.Parity.configure({"fairness": {"power": 0.99}})
        assert tight.rule().power == 0.99
        assert tight.rule().effect == settings.PARITY

    def test_the_declared_privileged_group_is_recorded(self):
        inputs = planted.Planted.biased().inputs()
        declared = settings.Settings(privileged={"group": (0,)})
        found = audit.Parity(declared).compute(inputs)
        assert found["detail"]["privileged"] == "declared"
        assert audit.Parity().compute(inputs)["detail"]["privileged"] == (
            "majority"
        )

    def test_mitigation_and_its_cost_check_share_the_variables(self):
        declared = settings.Settings(parity=0.3)
        chosen = mitigation.Rejection(declared)
        checked = harm.Harm(chosen)
        assert checked.parity == 0.3
        assert harm.Harm(declared=declared).chosen.parity == 0.3

    def test_a_probe_without_a_section_takes_its_defaults(self):
        built = audit.Parity.configure({})
        assert built.parity == settings.PARITY


class TestLineup:
    def test_the_lineup_hands_its_sections_to_every_probe(self):
        sections = {"fairness": {"parity": 0.9}}
        lineup = assessment.Lineup.choose(
            registry={"C1": [audit.Parity]}, sections=sections
        )
        found = assessment.Assessment.conduct(
            planted.Planted.biased(rows=2000).inputs(),
            allowance=60.0,
            lineup=lineup,
        )
        parity = found.verdicts[audit.Parity.name]
        assert parity.threshold.value == 0.9
        assert parity.status is verdict.Status.PASS
