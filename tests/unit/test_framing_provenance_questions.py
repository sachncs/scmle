import numpy

from scmle.assurance.framing import provenance
from scmle.assurance.framing import questions
from scmle.contracts import qualification


class TestFramingProvenanceQuestions:
    """The framing provenance questions tests."""

    def test_unsigned_llm_field_caps_the_claim_and_a_signature_lifts_it(self):
        # Enforces docs/ARTIFACTS.md:87.
        # Enforces website/src/pages/docs/causal-decision.astro:46.
        sources = [provenance.Filling.TEMPLATE, provenance.Filling.LLM]
        assert (
            provenance.Filling.grade(
                qualification.Tier.CONFIRMED, sources, signed=False
            )
            is qualification.Tier.UNVERIFIED
        )
        assert (
            provenance.Filling.grade(
                qualification.Tier.CONFIRMED, sources, signed=True
            )
            is qualification.Tier.CONFIRMED
        )
        human = [provenance.Filling.HUMAN]
        assert (
            provenance.Filling.grade(
                qualification.Tier.CONFIRMED, human, signed=False
            )
            is qualification.Tier.CONFIRMED
        )
        assert (
            provenance.Filling.grade(
                qualification.Tier.CONFIRMED,
                human,
                signed=True,
                cost_from_data=True,
            )
            is qualification.Tier.UNVERIFIED
        )

    @staticmethod
    def flip_at(point):
        return lambda v: "a" if v < point else "b"

    def test_tipping_point_is_found_and_robust_unknowns_are_not_asked(self):
        flips = questions.Unknown(
            name="t",
            low=0.05,
            high=0.5,
            form="a threshold",
            verdict=self.flip_at(0.3),
        )
        steady = questions.Unknown(
            name="u",
            low=0.0,
            high=1.0,
            form="a number",
            verdict=lambda v: "same",
        )
        asked, robust = questions.Unknown.ask([flips, steady])
        assert [q.slot for q in asked] == ["t"]
        assert abs(asked[0].tipping - 0.3) < 1e-9
        assert asked[0].verdicts == ("a", "b")
        assert robust == [
            {"slot": "u", "low": 0.0, "high": 1.0, "verdict": "same"}
        ]

    def test_derivable_unknowns_are_not_asked(self):
        flips = questions.Unknown(
            name="t",
            low=0.05,
            high=0.5,
            form="a threshold",
            verdict=self.flip_at(0.3),
        )
        assert questions.Unknown.ask([flips], derivable={"t"}) == ([], [])

    def test_gain_sign_verdict_flips_with_the_threshold(self):
        rng = numpy.random.default_rng(5)
        y = (rng.random(2000) < 0.3).astype(float)
        a = (rng.random(2000) < numpy.where(y == 1, 0.8, 0.45)).astype(float)
        b = (rng.random(2000) < numpy.where(y == 1, 0.55, 0.15)).astype(float)
        found = questions.Unknown(
            name="t",
            low=0.05,
            high=0.5,
            form="x",
            verdict=questions.Contest(y, a, b).verdict,
        ).tipover()
        assert found is not None and 0.05 < found.tipping < 0.5
