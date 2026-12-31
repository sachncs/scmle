"""Core qualification records: validation and JSON round trips."""

import json
import math

import pytest

from scmle.contracts import qualification


class TestQualificationContracts:
    """The qualification contracts tests."""

    @staticmethod
    def make_check(**overrides):
        values = {
            "identifier": "missingness.age",
            "null": "missingness of age is independent of the target",
            "statistic": 12.5,
            "p_value": 0.01,
            "interval": None,
            "effect": 0.2,
            "n": 500,
            "decision": qualification.Decision.WARN,
            "subset": qualification.Subset.EXPLORATION,
            "seeds": (7, "missingness.age", 0),
            "tier": qualification.Tier.UNVERIFIED,
        }
        values.update(overrides)
        return qualification.Check(**values)

    def test_check_round_trips_through_json(self):
        check = self.make_check()
        restored = qualification.Check.decode(
            json.loads(json.dumps(check.encode()))
        )
        assert restored == check
        assert restored.seeds == (7, "missingness.age", 0)

    def test_check_accepts_an_interval_instead_of_a_p_value(self):
        check = self.make_check(p_value=None, interval=(0.1, 0.4))
        assert qualification.Check.decode(check.encode()) == check

    def test_check_needs_a_p_value_or_an_interval(self):
        with pytest.raises(ValueError, match="p_value or interval"):
            self.make_check(p_value=None, interval=None)

    @pytest.mark.parametrize("p_value", [math.nan, -0.01, 1.01, math.inf])
    def test_check_rejects_invalid_p_values(self, p_value):
        with pytest.raises(ValueError, match="p_value"):
            self.make_check(p_value=p_value)

    @pytest.mark.parametrize("field", ["statistic", "effect"])
    def test_check_rejects_non_finite_numbers(self, field):
        with pytest.raises(ValueError, match=field):
            self.make_check(**{field: math.nan})

    def test_check_rejects_inverted_or_non_finite_intervals(self):
        with pytest.raises(ValueError, match="interval"):
            self.make_check(interval=(0.5, 0.1))
        with pytest.raises(ValueError, match="interval"):
            self.make_check(interval=(0.1, math.inf))

    def test_check_rejects_negative_n_and_blank_text(self):
        with pytest.raises(ValueError, match="n must"):
            self.make_check(n=-1)
        with pytest.raises(ValueError, match="identifier"):
            self.make_check(identifier="  ")
        with pytest.raises(ValueError, match="null"):
            self.make_check(null="")

    @pytest.mark.parametrize(
        "subset",
        [
            qualification.Subset.EXPLORATION,
            qualification.Subset.FORWARD,
            qualification.Subset.ALL,
        ],
    )
    def test_confirmed_tier_requires_the_confirmation_set(self, subset):
        with pytest.raises(ValueError, match="confirmed"):
            self.make_check(subset=subset, tier=qualification.Tier.CONFIRMED)

    def test_confirmed_tier_is_allowed_on_the_confirmation_set(self):
        check = self.make_check(
            subset=qualification.Subset.CONFIRMATION,
            tier=qualification.Tier.CONFIRMED,
        )
        assert check.tier is qualification.Tier.CONFIRMED

    def test_unknown_enum_values_are_rejected_when_loading(self):
        record = self.make_check().encode()
        record["decision"] = "maybe"
        with pytest.raises(ValueError):
            qualification.Check.decode(record)

    def test_loading_rejects_unknown_and_missing_fields(self):
        record = self.make_check().encode()
        with pytest.raises(ValueError, match="unexpected"):
            qualification.Check.decode({**record, "extra": 1})
        del record["effect"]
        with pytest.raises(ValueError, match="missing"):
            qualification.Check.decode(record)

    @staticmethod
    def make_claim(**overrides):
        values = {
            "identifier": "claim.age-effect",
            "statement": "age is associated with churn",
            "checks": ("assoc.age",),
            "adjusted_p_value": 0.003,
            "effect": 0.3,
            "tier": qualification.Tier.CONFIRMED,
            "assumptions": ("confirmation set opened once",),
        }
        values.update(overrides)
        return qualification.Claim(**values)

    def test_claim_round_trips_through_json(self):
        claim = self.make_claim()
        restored = qualification.Claim.decode(
            json.loads(json.dumps(claim.encode()))
        )
        assert restored == claim

    def test_claim_needs_checks_and_a_p_value_to_be_confirmed(self):
        with pytest.raises(ValueError, match="checks"):
            self.make_claim(checks=())
        with pytest.raises(ValueError, match="confirmed"):
            self.make_claim(adjusted_p_value=None)
        unconfirmed = self.make_claim(
            adjusted_p_value=None, tier=qualification.Tier.UNVERIFIED
        )
        assert unconfirmed.adjusted_p_value is None

    @pytest.mark.parametrize("p_value", [math.nan, -0.1, 1.5])
    def test_claim_rejects_invalid_adjusted_p_values(self, p_value):
        with pytest.raises(ValueError, match="adjusted_p_value"):
            self.make_claim(adjusted_p_value=p_value)

    @staticmethod
    def make_certificate(**overrides):
        values = {
            "detector": "label_noise.confident_learning",
            "defect": "label_flip",
            "planted": 100,
            "detected": 80,
            "clean": 1000,
            "alarms": 20,
            "seeds": (7, "certificate.label_noise", 0),
        }
        values.update(overrides)
        return qualification.Certificate(**values)

    def test_certificate_rates_and_round_trip(self):
        certificate = self.make_certificate()
        assert certificate.recall == pytest.approx(0.8)
        assert certificate.fallout == pytest.approx(0.02)
        restored = qualification.Certificate.decode(
            json.loads(json.dumps(certificate.encode()))
        )
        assert restored == certificate

    def test_certificate_wilson_lower_bound_matches_a_known_value(self):
        # Wilson 95% interval for 8 successes in 10 trials: (0.4902, 0.9433).
        certificate = self.make_certificate(planted=10, detected=8)
        assert certificate.bound(0.95) == pytest.approx(0.4902, abs=1e-3)

    def test_certificate_lower_bound_is_below_the_point_estimate(self):
        certificate = self.make_certificate()
        assert certificate.bound() < certificate.recall

    def test_certificate_edge_cases(self):
        perfect = self.make_certificate(planted=50, detected=50, alarms=0)
        assert perfect.bound() < 1.0
        assert perfect.fallout == 0.0

    def test_certificate_rejects_impossible_counts(self):
        with pytest.raises(ValueError, match="detected"):
            self.make_certificate(detected=101)
        with pytest.raises(ValueError, match="planted"):
            self.make_certificate(planted=0, detected=0)
        with pytest.raises(ValueError, match="alarms"):
            self.make_certificate(alarms=1001)
        with pytest.raises(ValueError, match="clean"):
            self.make_certificate(clean=0, alarms=0)

    def test_lower_bound_rejects_bad_confidence(self):
        with pytest.raises(ValueError, match="confidence"):
            self.make_certificate().bound(1.0)
