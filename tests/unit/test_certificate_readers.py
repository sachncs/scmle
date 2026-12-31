"""Every shipped certificate store is read by the gate it justifies (C1).

A missing or stale certificate must block the certified action of its gate:
the extract reconciliation cannot block as certified, the baseline claim is
not issued, the decision threshold is not `attested`, and an L1 alarm does
not retrain. A current, passing certificate lets the gate act.
"""

import datetime
import json
import types

import numpy
import pandas
import pytest

from benchmarks.evidence.faults import criteria
from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.framing import baseline
from scmle.assurance.framing import costs
from scmle.assurance.ingest import reconcile
import scmle.certificates
from scmle.contracts import qualification
from scmle.decision import threshold
from scmle.governance import deployment_ledger
from scmle.governance.loop import cycle
from scmle.governance.loop import terms
import scmle.governance.loop.warrant

STALE = "c" * 64
CORPUS = "b" * 64
HUMAN_KEY = "human-key"


class Source:
    """A source whose row count disagrees with the extract."""

    def scalar(self, ignored):
        return 12


class TestCertificateReaders:
    """The certificate readers tests."""

    @pytest.fixture(name="shelf")
    def fixture_shelf(self, tmp_path, monkeypatch):
        """An empty certificate folder in place of the shipped stores."""
        folder = tmp_path / "certificates"
        folder.mkdir()
        monkeypatch.setattr(scmle.certificates, "DIRECTORY", folder)
        return folder

    @staticmethod
    def store(folder, name, detectors):
        """Writes a detector store: detector -> (code digest, defect types)."""
        items = []
        for detector, (digest, defects) in detectors.items():
            results = [
                qualification.Certificate(
                    detector=detector,
                    defect=defect,
                    planted=200,
                    detected=200,
                    clean=1000,
                    alarms=0,
                    seeds=(0, "t", 0),
                )
                for defect in defects
            ]
            items.append(
                certificates.Certification.certify(
                    detector,
                    digest,
                    CORPUS,
                    [0],
                    results,
                    certificates.Standard(
                        recall=0.9, alarms=0.05, confidence=0.95
                    ),
                )
            )
        certificates.Store(items).save(folder / name)

    @staticmethod
    def gates(folder, name, entries):
        """Writes a gate store: key -> (method hash or None, passed)."""
        document = {"version": 1, "gates": {}}
        for key, (method, passed) in entries.items():
            entry = {"code_hash": STALE, "passed": passed}
            if method is not None:
                entry["method_hash"] = method
            document["gates"][key] = entry
        (folder / name).write_text(json.dumps(document), encoding="utf-8")

    def test_every_certificate_store_has_a_product_reader(self):
        unread = [s for s, found in criteria.readers().items() if not found]
        assert not unread

    # ---- ingest and f4: the extract reconciliation ----------------------------

    @staticmethod
    def reconciled(folder, ingest_digest, f4_digest):
        TestCertificateReaders.store(
            folder,
            reconcile.STORE,
            {reconcile.DETECTOR_ID: (ingest_digest, reconcile.DEFECT_TYPES)},
        )
        TestCertificateReaders.store(
            folder,
            reconcile.F4_STORE,
            {
                reconciliation.DETECTOR_ID: (
                    f4_digest,
                    (reconciliation.DEFECT_TYPE,),
                )
            },
        )

    @staticmethod
    def decisions():
        report = reconcile.Report.crosscheck(
            Source(), pandas.DataFrame({"x": range(10)}), "t"
        )
        return [c.decision for c in report.result.checks]

    def test_reconciliation_without_certificates_cannot_block(self, shelf):
        warrant = reconcile.Report.authority()
        assert warrant.status is certificates.Authority.DESCRIPTIVE
        assert reconcile.STORE in warrant.reason
        assert self.decisions() == [qualification.Decision.WARN]

    def test_a_stale_reconciliation_certificate_cannot_block(self, shelf):
        self.reconciled(
            shelf, STALE, hashing.Code(objects=(reconciliation,)).digest()
        )
        warrant = reconcile.Report.authority()
        assert warrant.status is certificates.Authority.DESCRIPTIVE
        assert "stale" in warrant.reason
        assert self.decisions() == [qualification.Decision.WARN]
        self.reconciled(shelf, reconcile.Report.fingerprint(), STALE)
        assert "stale" in reconcile.Report.authority().reason

    def test_current_reconciliation_certificates_let_a_gap_block(self, shelf):
        self.reconciled(
            shelf,
            reconcile.Report.fingerprint(),
            hashing.Code(objects=(reconciliation,)).digest(),
        )
        assert (
            reconcile.Report.authority().status is certificates.Authority.GATING
        )
        assert self.decisions() == [qualification.Decision.BLOCK]

    # ---- framing: the baseline claim -------------------------------------------

    @staticmethod
    def tariff():
        return costs.Tariff(
            c_00=0.0,
            c_01=100.0,
            c_10=5.0,
            c_11=0.0,
            low=0.02,
            high=0.15,
            sources=(costs.Basis.HUMAN,) * 4,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def claim():
        rng = numpy.random.default_rng(0)
        n = 4000
        y = (rng.random(n) < 0.2).astype(float)
        b = (rng.random(n) < 0.5).astype(float)
        a = y.copy()
        clusters = numpy.arange(n) % 200
        rule = {"name": "oracle"}
        model = TestCertificateReaders.tariff()
        guard = baseline.Evaluator(
            baseline.Registration.freeze(model, rule, 0.05)
        )
        return guard.evaluate(y, a, b, clusters, rule=rule, model=model)

    def test_a_baseline_claim_without_a_certificate_is_not_issued(self, shelf):
        outcome = self.claim()
        assert outcome.status == "not_issued"
        assert not outcome.issued
        assert any(baseline.STORE in r for r in outcome.reasons)

    def test_a_stale_baseline_certificate_blocks_the_claim(self, shelf):
        self.store(
            shelf,
            baseline.STORE,
            {baseline.DETECTOR_ID: (STALE, (baseline.DEFECT_TYPE,))},
        )
        outcome = self.claim()
        assert outcome.status == "not_issued"
        assert any("stale" in r for r in outcome.reasons)

    def test_a_current_baseline_certificate_lets_the_claim_issue(self, shelf):
        self.store(
            shelf,
            baseline.STORE,
            {
                baseline.DETECTOR_ID: (
                    hashing.Code(
                        objects=(baseline.Selectivity.screen,)
                    ).digest(),
                    (baseline.DEFECT_TYPE,),
                )
            },
        )
        outcome = self.claim()
        assert outcome.status == "issued"
        assert outcome.issued

    # ---- f11: the decision threshold -------------------------------------------

    @staticmethod
    def calibrated():
        rng = numpy.random.default_rng(1)
        p = rng.beta(1, 6, 6000)
        y = (rng.random(6000) < p).astype(float)
        return p, y

    def test_a_threshold_without_a_certificate_is_unverified(self, shelf):
        p, y = self.calibrated()
        decision = threshold.Thresholding.operate(p, y, self.tariff(), seed=1)
        assert decision.rule.path == "bayes"
        assert decision.tier == "unverified"
        record = decision.encode()["certificate"]
        assert record["status"] == "descriptive"
        assert threshold.STORE in record["reason"]

    @pytest.mark.parametrize(
        ("method", "passed", "word"),
        [
            (None, True, "stale"),
            (STALE, True, "stale"),
            ("current", False, "floor"),
        ],
    )
    def test_a_stale_or_failed_threshold_certificate_is_unverified(
        self, shelf, method, passed, word
    ):
        current = threshold.Thresholding.fingerprint()
        self.gates(
            shelf,
            threshold.STORE,
            {
                key: (current[key] if method == "current" else method, passed)
                for key in threshold.GATES
            },
        )
        p, y = self.calibrated()
        decision = threshold.Thresholding.operate(p, y, self.tariff(), seed=1)
        assert decision.tier == "unverified"
        assert word in decision.encode()["certificate"]["reason"]

    def test_a_current_threshold_certificate_keeps_the_tier(self, shelf):
        current = threshold.Thresholding.fingerprint()
        self.gates(
            shelf,
            threshold.STORE,
            {key: (current[key], True) for key in threshold.GATES},
        )
        p, y = self.calibrated()
        decision = threshold.Thresholding.operate(p, y, self.tariff(), seed=1)
        assert decision.tier == "attested"
        assert decision.encode()["certificate"]["status"] == "gating"

    # ---- loop: an L1 alarm may retrain only when certified ---------------------

    @staticmethod
    def loop(tmp_path, retrained):
        policy = terms.Preregistration(
            reference=0.10,
            tolerance=0.05,
            scope="model-v1:stream-a",
            tau=0.5,
            matured=3,
            target=0.6,
            maturity=0,
            timeout=2,
            retrain=True,
        )
        opened = cycle.Loop.open(
            tmp_path / "deploy",
            types.SimpleNamespace(charter_hash="a" * 64),
            policy,
            hooks=terms.Hooks(retrain=lambda: retrained.append("c9") or "c9"),
            verification_keys={
                deployment_ledger.Grant.thumbprint(HUMAN_KEY): HUMAN_KEY
            },
            system_keys=["system-key"],
            today=lambda: datetime.date(2026, 11, 4),
        )
        opened.alarm = types.SimpleNamespace(
            test=types.SimpleNamespace(crossed=True, evidence=40.0), encode=dict
        )
        return opened

    @staticmethod
    def certify_loop(folder, passed=True, inputs=None):
        current = scmle.governance.loop.warrant.Retraining.fingerprint()
        document = {
            "version": 1,
            "charter_inputs": inputs
            or {"reference_risk": 0.10, "tolerance": 0.05, "alpha_alarm": 0.05},
            "gates": {
                key: {
                    "code_hash": STALE,
                    "method_hash": current,
                    "passed": passed,
                }
                for key in scmle.governance.loop.warrant.GATES
            },
        }
        (folder / scmle.governance.loop.warrant.STORE).write_text(
            json.dumps(document), encoding="utf-8"
        )

    def test_an_uncertified_alarm_escalates_instead_of_retraining(
        self, tmp_path, shelf
    ):
        retrained = []
        opened = self.loop(tmp_path, retrained)
        newest = opened.alert(2, verified=True)
        assert newest.question["action"] == "l1_alarm_investigate"
        assert (
            scmle.governance.loop.warrant.STORE
            in newest.question["detail"]["reason"]
        )
        assert retrained == []

    @pytest.mark.parametrize(
        ("passed", "inputs", "word"),
        [
            (False, None, "floor"),
            (
                True,
                {"reference_risk": 0.2, "tolerance": 0.05, "alpha_alarm": 0.05},
                "settings",
            ),
        ],
    )
    def test_a_failed_or_other_loop_certificate_does_not_retrain(
        self, tmp_path, shelf, passed, inputs, word
    ):
        self.certify_loop(shelf, passed, inputs)
        retrained = []
        newest = self.loop(tmp_path, retrained).alert(2, verified=True)
        assert newest.question["action"] == "l1_alarm_investigate"
        assert word in newest.question["detail"]["reason"]
        assert retrained == []

    def test_a_certified_alarm_retrains(self, tmp_path, shelf):
        self.certify_loop(shelf)
        retrained = []
        opened = self.loop(tmp_path, retrained)
        assert opened.alert(2, verified=True) is None
        assert retrained == ["c9"]

    def test_charter_inputs_keep_only_numbers(self, shelf):
        document = {
            "gates": {},
            "charter_inputs": {
                "tolerance": 0.05,
                "flag": True,
                "name": "x",
                "n": 3,
            },
        }
        (shelf / "loop_certificates.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
        found = scmle.certificates.Shelf(name="loop_certificates.json").inputs()
        assert found == {"tolerance": 0.05, "n": 3.0}
        assert scmle.certificates.Shelf(name="absent.json").inputs() == {}

    @pytest.mark.parametrize("passed", [None, "true", 1, 1.0, "yes"])
    def test_a_gate_whose_passed_is_not_the_boolean_true_does_not_gate(
        self, shelf, passed
    ):
        entry = {"method_hash": "current"}
        if passed is not None:
            entry["passed"] = passed
        (shelf / "gate.json").write_text(
            json.dumps({"gates": {"g": entry}}), encoding="utf-8"
        )
        warrant = scmle.certificates.Shelf(name="gate.json").examine(
            {"g": "current"}
        )
        assert warrant.status is certificates.Authority.DESCRIPTIVE
        assert "missed its pre-registered floor" in warrant.reason

    def test_a_gate_that_passed_on_the_current_code_gates(self, shelf):
        (shelf / "gate.json").write_text(
            json.dumps({"gates": {"g": {"method_hash": "m", "passed": True}}}),
            encoding="utf-8",
        )
        warrant = scmle.certificates.Shelf(name="gate.json").examine({"g": "m"})
        assert warrant.status is certificates.Authority.GATING
