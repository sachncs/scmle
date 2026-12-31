"""Admissibility certificates: the stored file is current, honest and reproducible."""

import json

import pandas
import pytest

from benchmarks.qualification import f4_certify
from scmle.assurance.admissibility import asof
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.contracts import qualification


class TestQualificationF4Certify:
    """The qualification f4 certify tests."""

    @staticmethod
    def stored():
        return certificates.Store.load(f4_certify.STORE_PATH)

    def test_the_stored_certificates_are_for_the_current_code(self):
        store = self.stored()
        digests = f4_certify.current_digests()
        for detector, digest in digests.items():
            state = store.state(detector, digest)
            assert state is certificates.Freshness.CURRENT, detector

    def test_every_required_defect_type_has_an_outcome_on_file(self):
        store = self.stored()
        digests = f4_certify.current_digests()
        for detector, defects in f4_certify.required_defects().items():
            (cert,) = store.current(detector, digests[detector])
            assert {o.certificate.defect for o in cert.outcomes} == set(defects)

    def test_stale_and_missing_certificates_are_reported(self):
        empty = certificates.Store()
        found = f4_certify.problems(empty)
        assert found and all(item.endswith(": missing") for item in found)
        store = self.stored()
        forged = {
            d: (
                "0" * 64,
                next(iter(defects)),
            )
            for d, defects in f4_certify.required_defects().items()
        }
        report = store.audit(forged)
        assert set(report.stale) == set(forged)

    def test_planned_sizes_follow_the_phase_floors(self):
        assert f4_certify.NULL_REPLICATES >= 1000
        assert f4_certify.PLANT_REPLICATES >= 200
        assert f4_certify.LEAK_POLICY.recall == 0.9
        assert f4_certify.LEAK_POLICY.alarms == 0.05

    def test_measurements_agree_with_the_certificate(self):
        document = json.loads(
            f4_certify.MEASUREMENTS_PATH.read_text(encoding="utf-8")
        )
        store = self.stored()
        (cert,) = store.current(
            leakage.DETECTOR_ID, leakage.Config.fingerprint()
        )
        for outcome in cert.outcomes:
            c = outcome.certificate
            assert c.alarms == document["suspect_false_alarms"]
            assert c.detected == document["detected"][c.defect]
            assert c.clean == document["null_replicates"]
            assert c.planted == document["plant_replicates_per_type"]
        assert document["settings"]["skill"] == leakage.CERTIFIED.skill
        assert document["alpha"] == leakage.CERTIFIED.alpha

    def test_the_99_percent_band_is_the_normal_band(self):
        low, high = f4_certify.band_99(0.05, 1000)
        assert low == pytest.approx(
            0.05 - 2.5758293035489004 * 0.0068920243760451
        )
        assert high == pytest.approx(
            0.05 + 2.5758293035489004 * 0.0068920243760451
        )

    def test_plant_leak_produces_the_four_defect_columns(self):
        frame = f4_certify.breast_cancer().head(120)
        target = frame[f4_certify.TARGET]
        copy = f4_certify.plant_leak(frame, "leak_copy", 0)
        assert (copy == target).all()
        noisy = f4_certify.plant_leak(frame, "leak_noisy_copy", 0)
        assert 0 <= (noisy != target).sum() <= 12
        threshold = f4_certify.plant_leak(frame, "leak_threshold", 0)
        assert ((threshold > 0.5).astype(int) == target).mean() > 0.9
        missing = f4_certify.plant_leak(frame, "leak_missing_for_class", 0)
        assert missing.isna().any() and missing.notna().any()
        assert (missing.isna() == (target == target.iloc[0])).all()
        assert set(leakage.LEAK_DEFECTS) == {
            "leak_copy",
            "leak_noisy_copy",
            "leak_threshold",
            "leak_missing_for_class",
        }

    def test_a_planted_leak_replicate_is_detected_and_a_null_one_is_not(self):
        suspect, p = f4_certify.plant_replicate("leak_copy", 1)
        assert suspect and p == pytest.approx(1 / 200)
        suspect, p = f4_certify.null_replicate(1)
        assert not suspect
        assert f4_certify.replicate(
            "leak_copy", 1
        ) == f4_certify.plant_replicate("leak_copy", 1)
        assert f4_certify.replicate("", 1) == f4_certify.null_replicate(1)

    def test_asof_world_is_clean_and_overwrites_are_found_exactly(self):
        rows, log = f4_certify.asof_world(0)
        detect = f4_certify.asof_detector(log)
        assert not detect(rows).any()
        plan = f4_certify.overwrite_plan()
        planted = plan.plant(rows, 0)
        flags = detect(planted.frame)
        assert flags.sum() == planted.row_mask.sum() > 0
        assert (flags == planted.row_mask).all()

    def test_gap_world_is_clean_and_unexplained_gaps_are_found_exactly(self):
        frame = f4_certify.gap_frame(0)
        assert (frame["explained"] != 0).sum() > 0
        assert not f4_certify.gap_detector(frame).any()
        planted = f4_certify.gap_plan().plant(frame, 0)
        flags = f4_certify.gap_detector(planted.frame)
        assert flags.sum() == planted.row_mask.sum() > 0
        assert (flags == planted.row_mask).all()

    def test_the_cheap_certificates_reproduce_and_pass(self):
        first = f4_certify.certify_asof()
        again = f4_certify.certify_asof()
        assert first == again
        for cert in (first, f4_certify.certify_reconciliation()):
            (outcome,) = cert.outcomes
            assert outcome.passed
            assert outcome.certificate.alarms == 0
            assert outcome.certificate.recall == 1.0
            assert outcome.recall[0] >= 0.9

    def test_detector_code_hashes_cover_the_whole_module(self):
        assert (
            f4_certify.current_digests()[asof.DETECTOR_ID]
            == hashing.Code(objects=(asof,)).digest()
        )
        assert f4_certify.current_digests()[reconciliation.DETECTOR_ID] == (
            hashing.Code(objects=(reconciliation,)).digest()
        )
        assert isinstance(f4_certify.asof_world(0)[0], pandas.DataFrame)

    def test_the_measured_verdicts_are_the_ones_the_gates_rely_on(self):
        store = self.stored()
        digests = f4_certify.current_digests()
        (cert,) = store.current(
            leakage.DETECTOR_ID, digests[leakage.DETECTOR_ID]
        )
        verdicts = {o.certificate.defect: o.passed for o in cert.outcomes}
        # Measured, not tuned: a 2 percent noisy copy sits at the 0.95 ceiling
        # and its recall lower bound (0.66) misses the 0.9 floor.
        assert verdicts == {
            "leak_copy": True,
            "leak_noisy_copy": False,
            "leak_threshold": True,
            "leak_missing_for_class": True,
        }
        # So the skill test stays descriptive: gating needs every leak type.
        assert (
            leakage.CERTIFIED.adjudicate(store)
            is certificates.Authority.DESCRIPTIVE
        )
        for detector in (asof.DETECTOR_ID, reconciliation.DETECTOR_ID):
            (other,) = store.current(detector, digests[detector])
            assert all(o.passed for o in other.outcomes)
        assert f4_certify.problems(store) == []
        assert f4_certify.audit_labels(store)["uncertified"] == [
            "f4-leakage-skill/leak_noisy_copy"
        ]

    @staticmethod
    def issued(failing=()):
        """A store certified for the current code, built without the shipped file.

        Every required defect type is measured on the planned replicate counts
        and detected every time, except the types in `failing`, which detect
        nothing and so miss the recall floor.
        """
        digests = f4_certify.current_digests()
        store = certificates.Store()
        for detector, defects in f4_certify.required_defects().items():
            results = [
                qualification.Certificate(
                    detector=detector,
                    defect=defect,
                    planted=f4_certify.PLANT_REPLICATES,
                    detected=(
                        0 if defect in failing else f4_certify.PLANT_REPLICATES
                    ),
                    clean=f4_certify.NULL_REPLICATES,
                    alarms=0,
                    seeds=(0,),
                )
                for defect in defects
            ]
            store.add(
                certificates.Certification.certify(
                    detector,
                    digests[detector],
                    "0" * 64,
                    f4_certify.SEEDS,
                    results,
                    f4_certify.LEAK_POLICY,
                )
            )
        return store

    def test_one_uncertified_leak_type_keeps_the_skill_test_descriptive(self):
        """The gate logic of the test above, on a store built for this code."""
        store = self.issued()
        assert f4_certify.problems(store) == []
        assert f4_certify.audit_labels(store)["uncertified"] == []
        assert (
            leakage.CERTIFIED.adjudicate(store) is certificates.Authority.GATING
        )
        store = self.issued(failing=("leak_noisy_copy",))
        assert (
            leakage.CERTIFIED.adjudicate(store)
            is certificates.Authority.DESCRIPTIVE
        )
        assert f4_certify.problems(store) == []
        assert f4_certify.audit_labels(store)["uncertified"] == [
            "f4-leakage-skill/leak_noisy_copy"
        ]
