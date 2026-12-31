"""The causal and decision records write single-word keys (stage B, phase 5).

Each write-only record routes `encode` through its `KEYS` migration: the
new keys are written, and `KEYS.downgrade` gives back the version-1 layout,
so a version-1 sample still reads. None of these records hashes itself; the
rollout journal hashes each row as stored, so a version-1 row still
verifies.
"""

import dataclasses

from scmle.causal.identification import aipw
from scmle.causal.identification import attest
from scmle.causal.identification import battery
from scmle.causal.identification import certified
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import rd
from scmle.causal.identification import sensitivity
from scmle.causal.identification import synth
from scmle.decision import netbenefit
from scmle.decision import ope
from scmle.decision import rollout
from scmle.decision import threshold
from scmle.decision.constraints import satisfaction


class CausalDecisionKeys:
    """Fixtures and helpers the causal decision keys tests share."""

    @staticmethod
    def filled(kind, **given):
        """An instance whose every field holds its own name, unless given."""
        values = {f.name: f.name for f in dataclasses.fields(kind)}
        values.update(given)
        return kind(**values)


# record, the written keys it gains, the version-1 keys it loses
CASES = {
    "aipw": (
        CausalDecisionKeys.filled(aipw.Estimate),
        {"received", "digests"},
        {"n_input", "nuisance_digest"},
    ),
    "replication": (
        CausalDecisionKeys.filled(
            battery.Replication, strata={"a": [1.0, 0.1]}
        ),
        {"sign", "agreeing", "heterogeneity"},
        {"pooled_sign", "same_sign", "p_heterogeneity"},
    ),
    "gate": (
        CausalDecisionKeys.filled(certified.Gate),
        {"rows"},
        {"min_rows"},
    ),
    "did": (
        CausalDecisionKeys.filled(did.Estimate),
        {"untreated", "pretrend", "drift", "horizon"},
        {"n_never", "pretrend_p", "max_pre_change", "mean_horizon"},
    ),
    "iv": (
        CausalDecisionKeys.filled(iv.Estimate),
        {"wald", "stage", "fstat", "ar"},
        {
            "wald_low",
            "wald_high",
            "first_stage",
            "f_stat",
            "ar_kind",
            "ar_low",
            "ar_high",
        },
    ),
    "rd": (
        CausalDecisionKeys.filled(rd.Estimate),
        {"corrected", "counts", "density"},
        {"bias_corrected", "n_left", "n_right", "density_p"},
    ),
    "sensitivity": (
        CausalDecisionKeys.filled(sensitivity.Sensitivity),
        {"rvalpha"},
        {"rv_alpha"},
    ),
    "synth": (
        CausalDecisionKeys.filled(synth.Estimate),
        {"rmspe", "floor", "placebos"},
        {"pre_rmspe", "post_rmspe", "min_p", "placebo_ratios"},
    ),
    "satisfaction": (
        CausalDecisionKeys.filled(satisfaction.Satisfaction),
        {"gap", "estimate", "upper", "small"},
        {"max_gap", "point_gap", "upper_bound", "small_groups"},
    ),
    "benefit": (
        CausalDecisionKeys.filled(netbenefit.Benefit),
        {"everyone", "useful"},
        {"treat_all", "useful_range"},
    ),
    "ope": (
        CausalDecisionKeys.filled(ope.Estimate),
        {"ess", "truncation"},
        {"ess_ratio", "clipped_share"},
    ),
    "rollout": (
        CausalDecisionKeys.filled(rollout.Decision),
        {"evalues", "lower", "challenger"},
        {"log_e", "lower_bound", "challenger_units"},
    ),
}


class TestCausalDecisionKeys:
    """The causal decision keys tests."""

    def test_iv_writes_infinite_ends_as_text_inside_the_nested_objects(self):
        record = CausalDecisionKeys.filled(
            iv.Estimate,
            wald_low=float("-inf"),
            wald_high=1.0,
            ar_low=float("-inf"),
            ar_high=float("inf"),
        )
        found = record.encode()
        assert found["wald"] == {"low": "-inf", "high": 1.0}
        assert found["ar"]["low"] == "-inf"
        assert found["ar"]["high"] == "inf"

    def test_the_applied_attestations_write_the_evaluation_date_as_evaluated(
        self,
    ):
        applied = attest.Applied(
            accepted={},
            records=(),
            rejected={"a": "none"},
            evaluated="2026-01-02",
        )
        written = applied.encode()
        assert written["evaluated"] == "2026-01-02"
        assert "evaluated_on" not in written
        old = applied.spelling.read(written)
        assert old == {
            "evaluated_on": "2026-01-02",
            "accepted": [],
            "rejected": {"a": "none"},
        }
        assert applied.spelling.write(old) == written

    def test_the_thresholding_record_writes_cost_interval_and_stable(self):
        check = CausalDecisionKeys.filled(threshold.Calibration)
        record = threshold.Thresholding(
            rule=threshold.Threshold(threshold=0.3, path="bayes"),
            tier="attested",
            check=check,
            recheck=None,
            cost=1.5,
            interval=(1.0, 2.0),
            stable=(0.2, 0.4),
        )
        written = record.encode()
        assert written["cost"] == 1.5
        assert written["interval"] == [1.0, 2.0]
        assert written["stable"] == [0.2, 0.4]
        old = record.spelling.read(written)
        assert old["expected_cost"] == 1.5
        assert old["cost_interval"] == [1.0, 2.0]
        assert old["stable_range"] == [0.2, 0.4]
