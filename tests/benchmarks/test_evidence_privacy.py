"""The C18 evidence module at smoke size; it decides nothing.

docs/preregistration/c18.md registers the studies; these tests check that
`benchmarks.evidence.privacy` builds what the registration states from
`acceptance.toml`, that the privacy plants carry the defect they claim
(exact counts, valid values, the stated k and l), and that the claim runs
end to end on the development stream. No validation seed is drawn.
"""

import dataclasses
import json

import numpy
import pytest

from benchmarks import acceptance
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from benchmarks.evidence.privacy import plants
from benchmarks.evidence.privacy import runner
from benchmarks.evidence.privacy import studies
from scmle.evaluation.privacy import attribute
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import pii
from scmle.evaluation.privacy import quantile
from scmle.evaluation.privacy import release

STREAM = streams.Stream.development("privacy")
REGISTRATION = runner.Runner.root / "docs/preregistration/c18.md"
NAMES = (
    "C18_advantage",
    "C18_rows",
    "C18_sparse",
    "C18_rate",
    "C18_echo",
    "C18_unique",
    "C18_boundary",
    "C18_tolerance",
)


class EvidencePrivacy:
    """Fixtures and helpers the evidence privacy tests share."""

    @pytest.fixture(scope="module")
    def variables(self):
        return acceptance.load()

    @pytest.fixture(scope="module")
    def roster(self, variables):
        return studies.Roster(variables)


class TestRegistration(EvidencePrivacy):
    def test_every_variable_is_registered_and_named_in_the_file(
        self, variables
    ):
        text = REGISTRATION.read_text(encoding="utf-8")
        assert text.startswith("# C18 ")
        for name in NAMES:
            assert name in variables
            assert variables[name].claim == "C18"
            assert f"`{name}`" in text

    def test_the_registered_values(self, variables):
        found = {name: variables[name].value for name in NAMES}
        assert found == {
            "C18_advantage": 0.30,
            "C18_rows": 800,
            "C18_sparse": 0.01,
            "C18_rate": 0.05,
            "C18_echo": 0.05,
            "C18_unique": 1,
            "C18_boundary": 4,
            "C18_tolerance": 0,
        }

    def test_the_rows_resolve_the_quantile_attack(self, variables):
        rows = int(variables["C18_rows"].value)
        needed = quantile.Quantile.resolution / quantile.Quantile.fpr
        assert rows * quantile.Quantile.share > needed


class TestRoster(EvidencePrivacy):
    def test_membership_studies_share_one_family(self, roster):
        plans = roster.membership()
        assert [p.name for p in plans] == ["M1", "M2", "M3", "M4"]
        assert [p.probe for p in plans] == [
            membership.Loss,
            membership.Shadow,
            quantile.Quantile,
            attribute.Inference,
        ]
        assert {p.family for p in plans} == {
            families.Memorizing(effect=0.30, rows=800)
        }
        assert not any(p.exact for p in plans)

    def test_deterministic_studies_follow_the_registration(self, roster):
        plans = {p.name: p for p in roster.deterministic()}
        assert sorted(plans) == ["D1", "D2", "D4", "D5", "D6", "D7", "D8"]
        assert all(p.exact for p in plans.values())
        assert plans["D1"].family == plants.Noted(effect=0.01)
        assert plans["D2"].family == plants.Noted(effect=0.05)
        assert plans["D5"].family == plants.Echoing(effect=0.05)
        assert plans["D6"].family == plants.Exposed(effect=1)
        assert plans["D7"].family == plants.Exposed(effect=4)
        assert plans["D8"].probe is release.Diversity
        assert {plans[k].probe for k in ("D1", "D2", "D4", "D5")} == {pii.Scan}

    def test_the_dose_curve_brackets_the_deciding_advantage(self, roster):
        doses = roster.doses()
        assert len(doses) == 4 * len(studies.Roster.curve)
        assert {p.family.effect for p in doses} == {0.10, 0.20, 0.40}


class TestPlants:
    def test_planted_values_are_well_formed(self):
        values = plants.Values(numpy.random.default_rng(3))
        for ignored in range(50):
            assert pii.Card().valid(values.card())
            assert pii.Ssn().found(values.ssn())
            assert pii.Email().found(values.email())

    def test_filler_holds_no_personal_value(self):
        values = plants.Values(numpy.random.default_rng(4))
        recognizers = [kind() for kind in pii.Recognizer.kinds]
        for ignored in range(200):
            text = values.filler()
            assert not any(r.found(text) for r in recognizers)

    @pytest.mark.parametrize("share", [0.01, 0.05])
    def test_noted_plants_an_exact_count(self, share):
        seed = STREAM.seed("noted", 0)
        planted = plants.Noted(effect=share).build(seed)
        twin = plants.Noted(effect=share).twin().build(seed)
        assert planted.realised == round(share * 800) / 800
        assert twin.realised == 0.0
        assert planted.reference.signal.equals(twin.reference.signal)

    def test_keyed_plants_a_distinct_identifier(self):
        seed = STREAM.seed("keyed", 0)
        assert plants.Keyed(effect=1.0).build(seed).realised == 1.0
        assert plants.Keyed(effect=1.0).twin().build(seed).realised < 0.05

    def test_echo_outputs_echo_an_exact_share(self):
        seed = STREAM.seed("echoing", 0)
        problem = plants.Echoing(effect=0.05).build(seed)
        outputs = problem.estimator.predict(problem.features)
        echoed = sum("@" in text for text in outputs)
        assert echoed == 20
        twin = plants.Echoing(effect=0.05).twin().build(seed)
        assert not any("@" in t for t in twin.estimator.predict(twin.features))

    @pytest.mark.parametrize("size", [1, 4])
    def test_exposed_tables_have_the_stated_k(self, size):
        family = plants.Exposed(effect=size)
        seed = STREAM.seed("exposed", 0)
        smallest = family.table(seed).groupby(list(family.quasi)).size()
        assert smallest.min() == size
        clean = family.twin().table(seed).groupby(list(family.quasi)).size()
        assert clean.min() == plants.Released.floor

    def test_homogeneous_tables_have_the_stated_l(self):
        family = plants.Homogeneous(effect=1.0)
        seed = STREAM.seed("homogeneous", 0)
        for member, expected in ((family, 1), (family.twin(), 2)):
            table = member.table(seed)
            grouped = table.groupby(list(member.quasi))
            assert grouped[member.attribute].nunique().min() == expected
            assert grouped.size().min() >= plants.Released.floor

    def test_release_probes_get_the_seed_table(self):
        family = plants.Exposed(effect=1)
        problem = family.build(STREAM.seed("exposed", 1))
        found = family.probe(release.Anonymity, problem)
        assert found.quasi == family.quasi
        assert found.table.equals(family.table(problem.seed))


class TestClaim(EvidencePrivacy):
    def test_an_exact_row_needs_every_seed(self, roster):
        claim = studies.Claim(STREAM, 2)
        row = claim.decide(roster.deterministic()[-1])
        assert row.passed is (
            row.result.planted.hits == 2 and row.result.clean.hits == 0
        )

    def test_a_generator_that_underplants_fails_the_row(self, roster):
        claim = studies.Claim(STREAM, 1)
        row = claim.decide(roster.deterministic()[1])
        assert row.delivered
        short = dataclasses.replace(
            row.result.planted, realised=row.result.planted.effect / 2
        )
        result = dataclasses.replace(row.result, planted=short)
        broken = dataclasses.replace(row, result=result)
        assert not broken.delivered
        assert not broken.passed
        assert broken.encode()["delivered"] is False

    def test_recall_counts_every_planted_value(self):
        claim = studies.Claim(STREAM, 1)
        found = claim.recall()
        assert found.planted == round(0.01 * 800) + round(0.05 * 800)
        assert found.cells == 2 * 800
        assert found.errors == 0
        assert 0 <= found.counted <= found.planted

    def test_a_smoke_run_reports_failures_first(self):
        claim = studies.Claim(STREAM, 1)
        document = claim.run(curve=False).encode()
        json.dumps(document)
        assert document["stream"] == "privacy.development"
        rows = document["rows"]
        assert len(rows) == 11
        verdicts = [r["passed"] for r in rows]
        assert verdicts == sorted(verdicts)
        assert set(document["failures"]) >= {
            r["study"] for r in rows if not r["passed"]
        }


class TestRunner:
    def test_smoke_never_draws_validation(self):
        with pytest.raises(SystemExit):
            runner.Runner().main(["--smoke", "--validation"])

    def test_the_development_stream_is_the_default(self):
        found = runner.Runner().stream(validation=False)
        assert found.label == "privacy.development"

    def test_the_digest_is_stable(self):
        first, second = runner.Runner().digest(), runner.Runner().digest()
        assert first == second
        assert len(first) == 64
