"""Production refuses vouched-for pickles, as it refuses bundles (SEC-1, SEC-2).

`trusted=True` lets an unsigned deep-learning checkpoint or document or image
package load anywhere but production. With `SCMLE_ENV=production` each loader
refuses it before reading the file, so `joblib.load` is never reached.
"""

import hashlib
import io
import json

import joblib
import pytest

from scmle import envelope
from scmle.contracts import errors
from scmle.models import documents
from scmle.models import images
from scmle.models.deeplearning import estimators
from scmle.models.deeplearning import jepa
from scmle.models.deeplearning import torch


class TestProductionTrust:
    """The production trust tests."""

    @pytest.fixture(autouse=True)
    def production(self, monkeypatch):
        """Runs each test in production with no key and a tripwired unpickler."""

        def refuse(*args, **kwargs):
            raise AssertionError("joblib.load was reached")

        monkeypatch.setenv("SCMLE_ENV", " Production ")
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        monkeypatch.delenv("SCMLE_SIGNING_KEY_FILE", raising=False)
        monkeypatch.setattr(joblib, "load", refuse)

    @staticmethod
    def pickled() -> bytes:
        buffer = io.BytesIO()
        joblib.dump({"weights": [1, 2, 3]}, buffer)
        return buffer.getvalue()

    @pytest.mark.parametrize(
        "restore",
        [torch.Classifier.restore, jepa.Embedder.restore],
    )
    def test_production_refuses_a_trusted_checkpoint(self, tmp_path, restore):
        path = envelope.Envelope(meta={}, payload=self.pickled()).seal(
            tmp_path / "unsigned.bin"
        )
        with pytest.raises(errors.ArtifactError, match="SCMLE_ENV=production"):
            restore(path, trusted=True)

    @pytest.mark.parametrize("module", [documents, images])
    def test_production_refuses_a_trusted_package(self, tmp_path, module):
        (tmp_path / "model.joblib").write_bytes(self.pickled())
        manifest = {
            "schema_version": module.archive.MANIFEST,
            "model_path": "model.joblib",
            "artifact_digest": hashlib.sha256(self.pickled()).hexdigest(),
            "signature": None,
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(errors.ArtifactError, match="SCMLE_ENV=production"):
            module.Classifier.load(tmp_path, trusted=True)

    def test_every_envelope_read_and_check_refuses_trust_in_production(
        self, tmp_path
    ):
        path = envelope.Envelope(meta={}, payload=self.pickled()).seal(
            tmp_path / "unsigned.bin"
        )
        with pytest.raises(errors.ArtifactError, match="SCMLE_ENV=production"):
            envelope.Envelope.read(path, trusted=True)
        unsigned = envelope.Manifest(content={}).sign()
        with pytest.raises(errors.ArtifactError, match="SCMLE_ENV=production"):
            envelope.Manifest(content=unsigned).check(tmp_path, trusted=True)

    def test_the_production_check_lives_only_in_the_envelope(self):
        assert not hasattr(estimators, "vouch")
