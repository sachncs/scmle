"""C17 evidence (benchmarks/evidence/attacks) at smoke size.

The registered run is docs/preregistration/c17.md; these tests show the
studies build, run and decide on the development stream, that the
counting is conservative on both arms, and that the validation stream is
drawn only by the registered run. They decide nothing.
"""

import pathlib
import re

import numpy
import pytest

from benchmarks import acceptance
from benchmarks.evidence.attacks import __main__
from benchmarks.evidence.attacks import defects
from benchmarks.evidence.attacks import studies
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRATION = ROOT / "docs" / "preregistration" / "c17.md"
# The studies cheap enough for a unit test at two seeds per arm (the
# HopSkipJump studies take about 5 and 20 seconds a seed pair).
CHEAP = (
    "noise",
    "tree",
    "conformance",
    "flips",
    "backdoor",
    "consistent",
    "spectral",
    "extraction",
    "corruption",
)


class TestRegistration:
    def test_the_designs_are_the_registered_table(self):
        text = REGISTRATION.read_text(encoding="utf-8")
        table = re.findall(r"^\| `(\w+)` \| `[\w.]+` \(", text, re.MULTILINE)
        designs = studies.Design.registered(acceptance.load())
        assert [d.name for d in designs] == table
        assert len(designs) == 12

    def test_the_effects_come_from_acceptance(self):
        variables = acceptance.load()
        designs = {d.name: d for d in studies.Design.registered(variables)}
        assert designs["excess"].family.effect == pytest.approx(
            variables["C17_attackable"].value
        )
        assert designs["flips"].family.effect == pytest.approx(
            variables["C17_penalty"].value
        )
        assert designs["backdoor"].family.effect == pytest.approx(
            variables["C17_open"].value
        )
        extractable = designs["extraction"].family
        assert extractable.level == pytest.approx(variables["C17_linear"].value)
        assert extractable.twin().level == pytest.approx(
            variables["C17_scramble"].value
        )


class TestDefects:
    def test_the_new_families_register_by_name(self):
        for name in ("amplifying", "susceptible", "extractable"):
            assert name in families.Family.registry

    def test_amplifying_labels_lead_by_the_registered_rows(self):
        found = defects.Amplifying(effect=4.0, lead=5).build(7)
        assert int(found.labels.sum()) == 205
        assert int(found.target.sum()) == 205
        assert numpy.isclose(found.estimator.C, 1e-4)
        twin = defects.Amplifying(effect=4.0, lead=5).twin().build(7)
        assert numpy.isclose(twin.estimator.C, 1.0)
        assert (twin.labels == found.labels).all()

    def test_the_susceptible_twin_cannot_see_the_trigger(self):
        twin = defects.Susceptible(effect=2.0).twin().build(3)
        stamped = twin.features.assign(noise=99.0, group=99)
        assert (
            twin.estimator.predict(stamped)
            == twin.estimator.predict(twin.features)
        ).all()

    def test_scrambled_answers_are_fixed_per_row(self):
        planted = defects.Extractable(effect=1.0).build(5)
        twin = defects.Extractable(effect=1.0, scramble=0.5).twin().build(5)
        assert planted.realised == pytest.approx(1.0)
        assert 0.4 < twin.realised < 0.6
        first = twin.estimator.predict_proba(twin.features)
        assert numpy.array_equal(
            first, twin.estimator.predict_proba(twin.features)
        )
        assert numpy.allclose(first.sum(axis=1), 1.0)


class TestSmoke:
    @pytest.fixture(scope="class")
    def report(self):
        return studies.Evidence().run(
            streams.Split.DEVELOPMENT, studies.SMOKE, CHEAP, smoke=True
        )

    def test_every_cheap_study_runs_on_development(self, report):
        assert report.stream == "attacks.development"
        assert [found.study for found in report.outcomes] == list(CHEAP)
        for found in report.outcomes:
            assert all(row.seeds in (0, studies.SMOKE) for row in found.rows)

    def test_the_report_puts_failures_and_gaps_first(self, report):
        encoded = report.encode()
        assert encoded["smoke"] is True
        assert encoded["decides"] is False
        assert encoded["passed"] is False
        assert encoded["unassessable"][0]["row"] == "conformance.planted"
        passed = [found["passed"] for found in encoded["outcomes"]]
        assert passed == sorted(passed)
        assert len(encoded["holm"]) == sum(
            row.assessable and row.variable != studies.EXACT
            for found in report.outcomes
            for row in found.rows
        )

    def test_the_conformance_twin_is_decided_exactly(self, report):
        found = next(f for f in report.outcomes if f.study == "conformance")
        planted, clean = found.rows
        assert not planted.assessable
        assert clean.variable == studies.EXACT
        assert clean.passed == (clean.hits == 0)
        assert clean.bound is not None
        assert clean.pvalue() is None

    def test_two_seeds_cannot_pass_a_statistical_row(self, report):
        # Floor(0.70).minimum = 9 and Ceiling(0.10).minimum = 29 seeds;
        # an exact row needs no minimum, and the run still decides nothing.
        rows = [
            row
            for found in report.outcomes
            for row in found.rows
            if row.variable != studies.EXACT
        ]
        assert not any(row.passed for row in rows)
        assert not report.decides


class TestCounting:
    def test_a_call_with_no_time_counts_against_both_arms(self):
        variables = acceptance.load()
        design = next(
            d
            for d in studies.Design.registered(variables)
            if d.name == "excess"
        )
        stream = streams.Stream.development(studies.MODULE)
        planted, clean = design.rows(stream, 1, 0.0, variables)
        assert planted.hits == 0
        assert clean.hits == 1
        assert "pass" not in clean.counts


class TestCommand:
    def test_validation_needs_the_registered_run(self):
        assert __main__.Command().main(["--smoke", "--validation"]) == 2

    def test_one_mode_is_required(self):
        assert __main__.Command().main([]) == 2
        assert __main__.Command().main(["--smoke", "--write"]) == 2

    def test_the_digest_covers_the_generator(self):
        assert studies.Evidence().digest() == studies.Evidence().digest()
        assert len(studies.Evidence().digest()) == 64
