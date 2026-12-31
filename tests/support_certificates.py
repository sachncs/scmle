"""Current certificates for tests whose subject is not the certificate.

Since C1 the framing claim, the decision threshold and the loop's L1
retrain each refuse to act unless the shipped certificate that justifies
them is current. The shipped stores are re-measured by the qualification
harness, not by tests, so a test of what those gates do once licensed must
supply a current certificate itself. The `certified` fixture does that: it
copies the shipped stores to a temporary folder, points
`scmle.certificates.DIRECTORY` at it, and writes current, passing
certificates for the framing selective-labels screen
(`baseline.Selectivity.authority`)
and the f11 gates A1 and A1c (`threshold.Thresholding.fingerprint`). For
the loop it writes, at each read, a certificate for gates H1 and H2 measured under the
reading policy's own settings, so the real reader (`warrant.Retraining.examine`) still
runs and checks hashes and settings.

What the gates do without a current certificate is tested in
`tests/unit/test_certificate_readers.py`. Load this module with
`pytest_plugins = ["tests.support_certificates"]` and mark a test file
`pytestmark = pytest.mark.usefixtures("certified")`.
"""

import json
import shutil

import pytest

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.framing import baseline
import scmle.certificates
from scmle.contracts import qualification
from scmle.decision import threshold
import scmle.governance.loop.warrant

CORPUS = "b" * 64
"""Corpus hash of the written certificates; no test reads it back."""
TRIALS = 200
"""Planted trials per written certificate, all detected: a pass under any
pre-registered floor the stores use."""


class SupportCertificates:
    """The support certificates helpers."""

    @staticmethod
    def framing(folder):
        """Writes a current, passing framing selective-labels certificate.

        Args:
            folder: The certificate folder.
        """
        result = qualification.Certificate(
            detector=baseline.DETECTOR_ID,
            defect=baseline.DEFECT_TYPE,
            planted=TRIALS,
            detected=TRIALS,
            clean=5 * TRIALS,
            alarms=0,
            seeds=(0, "t", 0),
        )
        item = certificates.Certification.certify(
            baseline.DETECTOR_ID,
            hashing.Code(objects=(baseline.Selectivity.screen,)).digest(),
            CORPUS,
            [0],
            [result],
            certificates.Standard(recall=0.9, alarms=0.05, confidence=0.95),
        )
        certificates.Store([item]).save(folder / baseline.STORE)

    @staticmethod
    def gates(folder, name, hashes, inputs):
        """Writes a gate store whose gates passed on the given hashes.

        Args:
            folder: The certificate folder.
            name: File name of the store.
            hashes: Gate key to its current `method_hash`.
            inputs: The `charter_inputs` object.
        """
        document = {
            "version": 1,
            "charter_inputs": inputs,
            "gates": {
                key: {
                    "code_hash": digest,
                    "method_hash": digest,
                    "passed": True,
                }
                for key, digest in hashes.items()
            },
        }
        (folder / name).write_text(json.dumps(document), encoding="utf-8")

    @pytest.fixture(name="certified")
    def fixture_certified(self, tmp_path, monkeypatch):
        """Shipped stores, with current certificates for C1's gates."""
        folder = tmp_path / "certified"
        shutil.copytree(scmle.certificates.DIRECTORY, folder)
        monkeypatch.setattr(scmle.certificates, "DIRECTORY", folder)
        self.framing(folder)
        self.gates(
            folder, threshold.STORE, threshold.Thresholding.fingerprint(), {}
        )
        module = scmle.governance.loop.warrant
        reader = module.Retraining.examine

        def examine(retraining):
            settings = {
                stored: getattr(retraining.policy, field)
                for stored, field in module.SETTINGS.items()
            }
            current = module.Retraining.fingerprint()
            self.gates(
                folder,
                module.STORE,
                dict.fromkeys(module.GATES, current),
                settings,
            )
            return reader(retraining)

        monkeypatch.setattr(module.Retraining, "examine", examine)
        return folder
