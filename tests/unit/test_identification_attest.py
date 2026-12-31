"""Signed attestations of the identification assumptions."""

import json

import pytest

from scmle.assurance.charter import causal
from scmle.causal.identification import attest
from scmle.causal.identification.run import analysis
from tests.unit.test_identification_run import ASSUMPTIONS
from tests.unit.test_identification_run import BUDGET
from tests.unit.test_identification_run import GATES
from tests.unit.test_identification_run import IdentificationRun

KEY = "attestor-key"
SCOPE = "ab" * 32
TODAY = "2026-11-06"
ATTESTORS = (
    causal.Attestor(
        name="Dr. A. Rivera",
        role="study statistician",
        assumptions=ASSUMPTIONS[:2],
    ),
    causal.Attestor(
        name="J. Okafor", role="domain lead", assumptions=ASSUMPTIONS[2:]
    ),
)


class IdentificationAttest:
    """Fixtures and helpers the identification attest tests share."""

    @staticmethod
    def record(assumption, attestor="Dr. A. Rivera", **changes):
        values = {
            "assumption": assumption,
            "attestor": attestor,
            "statement": "I judge this assumption to hold for this population",
            "evidence": "design memo 2026-10",
            "date": "2026-11-01",
            "expires": "2027-11-01",
            "scope": SCOPE,
        }
        values.update(changes)
        return attest.Attestation(**values).signed(KEY)


class TestIdentificationAttest:
    """The identification attest tests."""

    @staticmethod
    def everything():
        return (
            IdentificationAttest.record(ASSUMPTIONS[0]),
            IdentificationAttest.record(ASSUMPTIONS[1]),
            IdentificationAttest.record(ASSUMPTIONS[2], "J. Okafor"),
        )

    @staticmethod
    def apply(records, key=KEY, today=TODAY, attestors=ATTESTORS):
        return attest.Applied.apply(
            attestors, records, ASSUMPTIONS, SCOPE, today, key
        )

    def test_valid_signed_attestations_name_every_assumption(self):
        found = self.apply(self.everything())
        assert found.rejected == {}
        assert found.accepted == {
            ASSUMPTIONS[0]: "Dr. A. Rivera",
            ASSUMPTIONS[1]: "Dr. A. Rivera",
            ASSUMPTIONS[2]: "J. Okafor",
        }

    @pytest.mark.parametrize(
        ("mutate", "reason"),
        [
            (
                lambda r: attest.Attestation(
                    **{**r.encode(), "statement": "x"}
                ),
                "signature",
            ),
            (
                lambda r: IdentificationAttest.record(
                    r.assumption, scope="cd" * 32
                ),
                "scope",
            ),
            (
                lambda r: IdentificationAttest.record(
                    r.assumption, expires="2026-11-02"
                ),
                "valid",
            ),
            (
                lambda r: IdentificationAttest.record(
                    r.assumption, date="2026-12-01"
                ),
                "valid",
            ),
            (
                lambda r: IdentificationAttest.record(
                    r.assumption, "J. Okafor"
                ),
                "not permitted",
            ),
            (
                lambda r: IdentificationAttest.record(
                    r.assumption, "Someone Else"
                ),
                "not named",
            ),
        ],
    )
    def test_an_attestation_that_does_not_count_is_rejected_with_a_reason(
        self, mutate, reason
    ):
        first = self.everything()[0]
        found = self.apply((mutate(first), *self.everything()[1:]))
        assert ASSUMPTIONS[0] not in found.accepted
        assert reason in found.rejected[ASSUMPTIONS[0]]
        assert len(found.accepted) == 2

    def test_a_wrong_or_missing_key_accepts_nothing(self):
        assert self.apply(self.everything(), key="other").accepted == {}
        missing = self.apply(self.everything(), key=None)
        assert (
            missing.accepted == {} and "key" in missing.rejected[ASSUMPTIONS[0]]
        )

    def test_no_attestation_for_an_assumption_is_reported(self):
        found = self.apply(self.everything()[:2])
        assert "no signed attestation" in found.rejected[ASSUMPTIONS[2]]

    def test_the_file_round_trips_and_refuses_duplicates(self, tmp_path):
        path = tmp_path / "attestations.json"
        items = self.everything()
        path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "attestations": [i.encode() for i in items],
                }
            )
        )
        assert attest.Attestation.load(path) == items
        path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "attestations": [items[0].encode(), items[0].encode()],
                }
            )
        )
        with pytest.raises(ValueError, match="one attestation"):
            attest.Attestation.load(path)
        path.write_text(json.dumps({"format_version": 2, "attestations": []}))
        with pytest.raises(ValueError, match="format_version"):
            attest.Attestation.load(path)

    @staticmethod
    def go(spec, attestors, report=None):
        return analysis.Identification(
            spec=spec,
            x=IdentificationRun.observational(1200, 1),
            budget=BUDGET,
            seed=0,
        ).identify(
            IdentificationRun.observational(1200, 2),
            attestors=attestors,
            certified=GATES,
            attestations=report,
        )

    def test_the_tier_rises_above_unverified_only_with_verified_attestations(
        self,
    ):
        spec = IdentificationRun.block()
        verified = self.apply(self.everything())
        rejected = self.apply(self.everything(), key="other")
        up = self.go(spec, verified.accepted, verified.encode())
        down = self.go(spec, rejected.accepted, rejected.encode())
        assert up.documents["causal_claims.json"]["tier"] in (
            "attested",
            "confirmed",
        )
        claims = down.documents["causal_claims.json"]
        assert claims["tier"] == "unverified"
        assert "no named attestor" in " ".join(claims["reasons"])
        assert claims["attestations"]["accepted"] == []
        assert claims["attestations"]["rejected"]
        accepted = up.documents["causal_claims.json"]["attestations"][
            "accepted"
        ]
        assert {a["assumption"] for a in accepted} == set(ASSUMPTIONS)
