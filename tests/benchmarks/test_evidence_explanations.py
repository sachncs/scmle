"""The C19 evidence module runs at smoke size and follows its registration.

docs/preregistration/c19.md fixes ten studies; these tests check that the
module builds exactly those, that the planted defects stay out of the
probe registry, that a smoke run decides as registered, and that the
registration's sample-size rows follow from `benchmarks.acceptance`. No
test reads the validation stream.
"""

import pathlib
import re

import pytest

from benchmarks import acceptance
from benchmarks.evidence.explanations import defects
from benchmarks.evidence.explanations import studies
import benchmarks.evidence.explanations.__main__
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation.holistic import probe
from scmle.explainability import sanity
from scmle.explainability import stability

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRATION = ROOT / "docs" / "preregistration" / "c19.md"
NAMES = (
    "additivity",
    "randomization",
    "agreement",
    "deletion",
    "removal",
    "labels",
    "invariance",
    "neighbours",
    "interaction",
    "shortcut",
)
ROW = re.compile(
    r"^\| `(\w+)` \| (floor|ceiling) \| ([\d.]+) \| ([\d.]+) \| (\d+) \| "
    r"(\d+) \|$",
    re.MULTILINE,
)


class TestRegistration:
    def test_the_registration_has_every_section(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        assert text.startswith("# C19 ")
        for section in (
            "## Criterion",
            "## Population and data",
            "## Split",
            "## Statistic",
            "## Decision rule",
            "## Sample size",
            "## What counts as a failure",
            "## Grader",
            "## Where the current module differs",
        ):
            assert section in text

    def test_sample_sizes_follow_from_acceptance(self):
        variables = acceptance.load()
        power = variables["power"].value
        rows = ROW.findall(REGISTRATION.read_text(encoding="utf-8"))
        assert len(rows) == 4
        for name, kind, truth, alpha, least, planned in rows:
            rule = variables[name].rule
            assert rule is not None and kind == type(rule).__name__.lower()
            assert rule.minimum(float(alpha)) == int(least)
            assert rule.plan(float(truth), float(alpha), power) == int(planned)

    def test_every_study_is_registered_in_order(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        designs = studies.Design.registered(acceptance.load())
        assert tuple(d.name for d in designs) == NAMES
        for design in designs:
            assert f"| {design.name} | `" in text
            assert design.probe.ids[0] in text
        exact = {d.name for d in designs if d.exact}
        assert exact == {"additivity", "invariance"}

    def test_effects_are_read_from_the_claim_variables(self):
        variables = acceptance.load()
        designs = {d.name: d for d in studies.Design.registered(variables)}
        assert designs["additivity"].family.effect == (
            variables["C19_weight"].value
        )
        assert designs["shortcut"].family.effect == (
            variables["C19_shortcut"].value
        )
        assert designs["interaction"].family.effect == (
            variables["C19_interaction"].value
        )
        assert designs["neighbours"].family.budget == int(
            variables["C19_budget"].value
        )


class TestDefects:
    def test_each_defect_stands_in_for_its_probe(self):
        assert defects.Defect.registry == {
            stability.Randomized: defects.Cached,
            stability.Invariance: defects.Zeroed,
            stability.Neighbours: defects.Starved,
        }

    def test_defects_stay_out_of_the_probe_registry(self):
        listed = {
            kind for kinds in probe.Probe.registry.values() for kind in kinds
        }
        assert not listed & set(defects.Defect.registry.values())

    def test_the_families_register(self):
        assert families.Family.registry["broken"] is defects.Broken
        assert families.Family.registry["interacting"] is defects.Interacting

    def test_broken_hands_the_defect_to_the_planted_arm_only(self):
        family = defects.Broken(effect=1.0, budget=50, rows=60)
        problem = family.build(7)
        planted = family.probe(stability.Neighbours, problem)
        assert isinstance(planted, defects.Starved)
        assert planted.samples == 50 and planted.shared is False
        clean = family.twin().probe(stability.Neighbours, problem)
        assert type(clean) is stability.Neighbours

    def test_broken_refuses_a_probe_without_a_defect(self):
        family = defects.Broken(effect=1.0, rows=60)
        with pytest.raises(ValueError, match="no planted defect"):
            family.probe(sanity.Additivity, family.build(7))

    def test_the_cached_explainer_ignores_later_models(self):
        family = defects.Broken(effect=1.0, rows=60)
        problem = family.build(3)
        cached = defects.Cached()
        inputs = problem.inputs()
        rows = problem.features.head(5)
        background = problem.reference.head(20)
        first = cached.attribute(inputs, rows, background)
        other = defects.Broken(effect=1.0, rows=60).build(4)
        later = cached.attribute(other.inputs(), rows, background)
        assert later is first

    def test_the_interaction_changes_only_the_label(self):
        planted = defects.Interacting(effect=1.0, rows=80).build(5)
        clean = defects.Interacting(effect=1.0, rows=80).twin().build(5)
        assert planted.reference.equals(clean.reference)
        assert not planted.labels.equals(clean.labels)


class TestSmoke:
    def test_the_deterministic_studies_decide_exactly(self):
        report = studies.Evidence().run(
            streams.Split.DEVELOPMENT,
            1,
            ("additivity", "invariance"),
            smoke=True,
        )
        assert report.stream == "explanations.development"
        assert [found.passed for found in report.outcomes] == [True, True]
        # Two of ten studies cannot make the claim hold.
        assert report.passed is False
        encoded = report.encode()
        assert encoded["failed"] == [] and encoded["holm"] == []

    def test_failures_come_first(self):
        report = studies.Evidence().run(
            streams.Split.DEVELOPMENT, 1, ("shortcut", "additivity")
        )
        encoded = report.encode()
        # One seed cannot pass a Clopper-Pearson row, so shortcut fails.
        assert encoded["failed"] == ["shortcut"]
        assert [o["study"] for o in encoded["outcomes"]] == [
            "shortcut",
            "additivity",
        ]
        assert [entry["arm"] for entry in encoded["holm"]] == [
            "planted",
            "clean",
        ]

    def test_an_unknown_study_is_refused(self):
        with pytest.raises(ValueError, match="not registered"):
            studies.Evidence().run(streams.Split.DEVELOPMENT, 1, ("nothing",))

    def test_the_digest_is_stable(self):
        first = studies.Evidence().digest()
        assert first == studies.Evidence().digest()
        assert re.fullmatch(r"[0-9a-f]{64}", first)


class TestCommand:
    @pytest.mark.parametrize(
        "arguments", [[], ["--smoke", "--write"], ["--smoke", "--validation"]]
    )
    def test_wrong_options_are_refused(self, arguments):
        assert (
            benchmarks.evidence.explanations.__main__.Command().main(arguments)
            == 2
        )
