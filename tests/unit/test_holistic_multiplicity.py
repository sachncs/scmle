"""Tests for the multiplicity corrections across holistic verdicts."""

import json

import numpy
import pytest
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import verdict


class Kit:
    """Builds families of verdicts with stated p-values."""

    def make(
        self,
        pvalue: float | None,
        *,
        family: str = "slices",
        correction: verdict.Correction = verdict.Correction.HOLM,
        status: verdict.Status = verdict.Status.FAIL,
    ) -> verdict.Verdict:
        detail = {} if pvalue is None else {"pvalue": pvalue}
        return verdict.Verdict(
            status=status,
            ids=("L1",),
            axis=verdict.Axis.SLICES,
            cost=verdict.Cost.CHEAP,
            statistic=0.2,
            family=family,
            correction=correction,
            detail=detail,
        )

    def family(
        self,
        pvalues: list[float | None],
        correction: verdict.Correction = verdict.Correction.HOLM,
    ) -> dict[str, verdict.Verdict]:
        return {
            f"slice{index}": self.make(p, correction=correction)
            for index, p in enumerate(pvalues)
        }


class TestProcedures:
    def test_holm_matches_the_step_down_by_hand(self):
        pvalues = numpy.array([0.01, 0.04, 0.03, 0.005])
        adjusted = multiplicity.Holm().adjust(pvalues)
        # Sorted 0.005, 0.01, 0.03, 0.04 scaled by 4, 3, 2, 1 then
        # running maximum: 0.02, 0.03, 0.06, 0.06.
        assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])

    def test_bh_matches_scipy(self):
        rng = numpy.random.default_rng(3)
        pvalues = rng.uniform(size=12) ** 2
        adjusted = multiplicity.Hochberg().adjust(pvalues)
        assert adjusted == pytest.approx(stats.false_discovery_control(pvalues))

    def test_every_correction_has_a_procedure(self):
        for correction in verdict.Correction:
            procedure = multiplicity.Procedure.of(correction)
            assert procedure.correction is correction


class TestMultiplicity(Kit):
    def test_planted_chance_failures_do_not_survive_holm(self):
        recorded = self.family([0.001, 0.04, 0.03, 0.045, 0.02])
        review = multiplicity.Multiplicity().review(recorded)
        (family,) = review.families
        assert family.discoveries == ("slice0",)
        assert family.correction is verdict.Correction.HOLM
        assert "FWER" in family.guarantee
        assert all(e.status is verdict.Status.FAIL for e in family.entries)

    def test_clean_family_has_no_discovery(self):
        recorded = self.family([0.4, 0.7, 0.2, 0.9])
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.discoveries == ()

    def test_bh_finds_more_than_holm_on_the_same_family(self):
        pvalues = [0.01, 0.02, 0.03, 0.04, 0.5]
        holm = multiplicity.Multiplicity().review(self.family(pvalues))
        bh = multiplicity.Multiplicity().review(
            self.family(pvalues, verdict.Correction.BH)
        )
        assert len(bh.families[0].discoveries) == 4
        assert holm.families[0].discoveries == ("slice0",)

    def test_expected_false_alarms_count_measured_verdicts_only(self):
        recorded = {
            **self.family([0.01, 0.2]),
            "alone": self.make(None, family=""),
            "cut": self.make(
                0.5, family="", status=verdict.Status.UNASSESSABLE
            ),
        }
        review = multiplicity.Multiplicity(alpha=0.05).review(recorded)
        assert review.tests == 3
        assert review.expected == pytest.approx(0.15)
        assert review.families[0].expected == pytest.approx(0.10)

    def test_missing_pvalue_counts_as_one_and_is_listed(self):
        recorded = self.family([0.02, None])
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.missing == ("slice1",)
        found = {entry.name: entry for entry in family.entries}
        assert found["slice0"].adjusted == pytest.approx(0.04)
        assert found["slice1"].survives is None

    def test_truncated_members_are_corrected_too(self):
        recorded = self.family([0.001])
        recorded["late"] = self.make(0.3, status=verdict.Status.TRUNCATED)
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert len(family.entries) == 2

    def test_unmeasured_members_are_listed_as_excluded(self):
        recorded = self.family([0.001])
        recorded["cut"] = self.make(0.3, status=verdict.Status.SKIPPED)
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.excluded == ("cut",)
        assert [entry.name for entry in family.entries] == ["slice0"]

    def test_family_with_nothing_measured_is_still_reported(self):
        recorded = {"cut": self.make(0.3, status=verdict.Status.UNASSESSABLE)}
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.entries == ()
        assert family.excluded == ("cut",)
        assert family.expected == 0.0

    def test_invalid_pvalues_are_treated_as_missing(self):
        recorded = self.family([1.5, float("nan")])
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.missing == ("slice0", "slice1")

    def test_mixed_corrections_apply_the_strictest_and_record_all(self):
        recorded = {
            "first": self.make(0.01),
            "second": self.make(0.02, correction=verdict.Correction.BH),
            "third": self.make(0.03, correction=verdict.Correction.NONE),
        }
        review = multiplicity.Multiplicity().review(recorded)
        (family,) = review.families
        assert family.correction is verdict.Correction.HOLM
        assert family.declared == tuple(multiplicity.STRICTNESS)
        # Holm on (0.01, 0.02, 0.03): 0.03, 0.04, 0.04.
        adjusted = [entry.adjusted for entry in family.entries]
        assert adjusted == pytest.approx([0.03, 0.04, 0.04])
        back = multiplicity.Review.decode(
            json.loads(json.dumps(review.encode()))
        )
        assert back == review

    def test_bh_and_none_mixed_apply_bh(self):
        recorded = {
            "first": self.make(0.01, correction=verdict.Correction.NONE),
            "second": self.make(0.04, correction=verdict.Correction.BH),
        }
        (family,) = multiplicity.Multiplicity().review(recorded).families
        assert family.correction is verdict.Correction.BH
        assert family.declared == (
            verdict.Correction.NONE,
            verdict.Correction.BH,
        )

    def test_a_single_correction_is_recorded_alone(self):
        (family,) = (
            multiplicity.Multiplicity()
            .review(self.family([0.01, 0.2]))
            .families
        )
        assert family.declared == (verdict.Correction.HOLM,)

    def test_alpha_outside_the_unit_interval_is_refused(self):
        with pytest.raises(errors.InputError, match="alpha"):
            multiplicity.Multiplicity(alpha=1.0).review({})

    def test_review_round_trips_through_json(self):
        recorded = self.family([0.001, 0.3, None])
        recorded["cut"] = self.make(0.3, status=verdict.Status.SKIPPED)
        review = multiplicity.Multiplicity().review(recorded)
        back = multiplicity.Review.decode(
            json.loads(json.dumps(review.encode()))
        )
        assert back == review
