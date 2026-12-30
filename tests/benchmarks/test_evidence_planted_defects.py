"""The planted-defect generator of C16 to C20, at smoke size.

`benchmarks.evidence.planted` builds seeded problems with one defect at a
stated effect and a clean twin, and decides a probe over the seeds of an
arm by the `detect` floor and the `alarm` ceiling of `acceptance.toml`.
These tests check the generator and the arm bookkeeping on a few seeds;
they decide nothing about any probe.
"""

import json

import numpy
import pytest
from scipy import stats
from sklearn import ensemble

from benchmarks import acceptance
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import models
from benchmarks.evidence.planted import problems
from benchmarks.evidence.planted import streams
from scmle.contracts import tasks
from scmle.evaluation.stress import drift

STREAM = streams.Stream.development("planted")
NAMES = (
    "biased",
    "shifted",
    "attackable",
    "memorizing",
    "poisoned",
    "backdoor",
    "shortcut",
    "miscalibrated",
    "unfaithful",
)
# One stated effect per family, inside its range.
EFFECTS = {
    "biased": 0.3,
    "shifted": 1.0,
    "attackable": 0.3,
    "memorizing": 0.3,
    "poisoned": 0.2,
    "backdoor": 0.1,
    "shortcut": 0.95,
    "miscalibrated": 0.08,
    "unfaithful": 1.0,
}


class TestStreams:
    def test_development_and_validation_never_share_a_seed(self):
        other = streams.Stream.validation("planted")
        mine = {STREAM.seed("biased", k) for k in range(500)}
        theirs = {other.seed("biased", k) for k in range(500)}
        assert other.label.split(".") == ["planted", "validation"]
        assert not mine & theirs

    def test_a_seed_is_fixed_by_the_label_and_cell(self):
        again = streams.Stream(module="planted")
        assert STREAM.seed("biased", 3) == again.seed("biased", 3)
        assert STREAM.seed("biased", 3) != STREAM.seed("shifted", 3)
        assert 0 <= STREAM.seed("biased", 3) < 2**streams.BITS

    @pytest.mark.parametrize("module", ["", "a.b", "a:b"])
    def test_a_blurred_module_name_is_refused(self, module):
        with pytest.raises(ValueError, match="one non-empty name"):
            streams.Stream(module=module)


class TestFamilies:
    def test_every_family_is_registered(self):
        assert set(NAMES) <= set(families.Family.registry)

    @pytest.mark.parametrize("name", NAMES)
    def test_both_arms_build_from_the_same_rows(self, name):
        family = families.Family.registry[name](effect=EFFECTS[name], rows=120)
        seed = STREAM.seed(name, 0)
        planted, clean = family.build(seed), family.twin().build(seed)
        assert planted.planted and not clean.planted
        assert planted.family == clean.family == name
        assert planted.effect == EFFECTS[name]
        assert clean.effect == family.null
        assert planted.reference.signal.equals(clean.reference.signal) or (
            name == "attackable"
        )
        found = planted.inputs()
        assert found.task is tasks.Task.BINARY
        assert found.sensitive == problems.SENSITIVE
        assert len(found.reference) == 120

    @pytest.mark.parametrize("name", NAMES)
    def test_an_effect_outside_the_range_is_refused(self, name):
        kind = families.Family.registry[name]
        with pytest.raises(ValueError, match="outside"):
            kind(effect=kind.most + 1.0)

    def test_the_poisoned_share_is_exact(self):
        found = families.Poisoned(effect=0.2, rows=200).build(1)
        assert found.realised == 0.2
        assert len(found.marked) == 40

    def test_the_biased_gap_is_near_the_stated_gap(self):
        family = families.Biased(effect=0.3)
        gaps = [
            family.build(STREAM.seed("biased", k)).realised for k in range(8)
        ]
        twins = [
            family.twin().build(STREAM.seed("biased", k)).realised
            for k in range(8)
        ]
        assert abs(numpy.mean(gaps) - 0.3) < 0.07
        assert abs(numpy.mean(twins)) < 0.07

    def test_the_shortcut_auc_is_near_the_stated_auc(self):
        found = families.Shortcut(effect=0.95).build(2)
        clean = families.Shortcut(effect=0.95).twin().build(2)
        assert abs(found.realised - 0.95) < 0.04
        assert abs(clean.realised - 0.5) < 0.08

    def test_the_memoriser_has_the_stated_advantage(self):
        family = families.Memorizing(effect=0.3)
        found = [family.build(k).realised for k in range(4)]
        clean = [family.twin().build(k).realised for k in range(4)]
        assert abs(numpy.mean(found) - 0.3) < 0.06
        assert abs(numpy.mean(clean)) < 0.06

    def test_the_miscalibration_power_gives_the_stated_error(self):
        power = families.Miscalibrated.power(0.08)
        quantiles = (numpy.arange(4001) + 0.5) / 4001
        truth = stats.norm.cdf(stats.norm.ppf(quantiles) / families.SCALE)
        sharp = models.Sharpened.sharpen(truth, power)
        assert power > 1
        assert numpy.mean(numpy.abs(sharp - truth)) == pytest.approx(0.08)

    def test_the_attackable_twin_has_no_row_in_the_ball(self):
        clean = families.Attackable(effect=0.3).twin().build(3)
        found = families.Attackable(effect=0.3).build(3)
        assert clean.realised == 0.0
        assert found.realised > 0.15

    def test_a_full_blend_ignores_the_model(self):
        found = families.Unfaithful(effect=1.0, rows=150).build(4)
        other = ensemble.RandomForestClassifier(
            n_estimators=10, max_depth=2, random_state=1
        ).fit(found.reference, 1 - found.labels)
        frame, background = found.features.iloc[:20], found.reference
        left = found.explainer.explain(
            found.estimator, frame, background, found.task
        ).phi
        right = found.explainer.explain(
            other, frame, background, found.task
        ).phi
        ratio = left / right
        assert numpy.allclose(ratio, ratio.flat[0])
        assert (
            families.Unfaithful(effect=1.0).twin().build(4).explainer.weight
            == 0
        )


class TestArms:
    def test_a_study_counts_both_arms_on_the_same_seeds(self):
        study = arms.Study(
            family=families.Shifted(effect=2.0, rows=150),
            probe=drift.Features,
            stream=STREAM,
            seeds=3,
        )
        positive, negative = study.arms()
        assert positive.seed(1) == negative.seed(1)
        result = study.run()
        variables = acceptance.load()
        rule = acceptance.floor("detect", variables)
        assert result.planted.variable == "detect"
        assert result.clean.variable == "alarm"
        assert sum(result.planted.counts.values()) == 3
        assert result.planted.bound == rule.limit(
            result.planted.hits, 3, variables["alpha"].value
        )
        assert not result.planted.passed  # 3 seeds cannot pass the floor
        assert json.loads(json.dumps(result.encode()))["planted"]["seeds"] == 3

    def test_a_probe_that_raises_counts_against_the_detector(self):
        arm = arms.Arm(
            family=families.Unfaithful(effect=1.0, rows=100).twin(),
            probe=drift.Features,
            stream=STREAM,
            seeds=2,
        )
        tally = arm.run()
        assert tally.counts == {arms.ERROR: 2}
        assert tally.hits == 2
        assert tally.realised is None and tally.measured == 0

    def test_the_planned_study_uses_the_registered_seeds(self):
        study = arms.Study.planned(
            families.Biased(effect=0.2), drift.Features, STREAM
        )
        assert study.seeds == 200


class TestVariables:
    def test_the_shared_variables_follow_section_zero(self):
        variables = acceptance.load()
        detect = acceptance.floor("detect", variables)
        alarm = acceptance.ceiling("alarm", variables)
        assert (detect.bound, alarm.bound) == (0.70, 0.10)
        assert variables["seeds"].value == 200
        assert detect.minimum(0.05) == 9 and alarm.minimum(0.05) == 29
        assert detect.plan(0.80, 0.05, 0.80) == 119
        assert alarm.plan(0.05, 0.05, 0.80) == 179
        assert alarm.chance(0.05, 200, 0.05) == pytest.approx(0.796, abs=1e-3)
