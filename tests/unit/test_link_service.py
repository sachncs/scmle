"""The service checks the bundle signature and stays unready after failing.

C12 links of the threat-model and service pages.
"""

import pathlib
import shutil

import pytest

from scmle.contracts import errors
from scmle.deploy import attest
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import verify
from scmle.inference import guard

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "link-service-signing-key-5d2e"


class TestLinkService:
    """The link service tests."""

    @pytest.fixture(scope="module")
    def signed_service(self, tmp_path_factory):
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        folder = tmp_path_factory.mktemp("link") / "service"
        packaging.Service.scaffold(
            parity.Model(spec=golden.spec).handwrite(), folder, key=KEY
        )
        return folder

    def test_the_service_checks_the_bundle_signature_itself(
        self, signed_service, tmp_path
    ):
        # Enforces website/src/pages/docs/threat-model.astro:16.
        # Without the provenance statement, outside production, the bundle
        # signature is the only check that can tell the keys apart.
        folder = tmp_path / "service"
        shutil.copytree(signed_service, folder)
        (folder / attest.PROVENANCE_FILE).unlink()
        staging = {"SCMLE_ENV": "staging", "SCMLE_SIGNING_KEY": KEY}
        assert verify.Verified.inspect(folder, staging)
        with pytest.raises(errors.ArtifactError, match="bundle signature"):
            verify.Verified.inspect(
                folder,
                {
                    "SCMLE_ENV": "staging",
                    "SCMLE_SIGNING_KEY": "another-key-0000",
                },
            )

    def test_a_failed_verification_cannot_be_started_again(self):
        # Enforces website/src/pages/docs/service.astro:7.
        readiness = guard.Readiness()
        readiness.begin(guard.Phase.VERIFYING)
        readiness.fail("bundle signature is invalid")
        for step in guard.STEPS:
            with pytest.raises(errors.ScmleError, match="from failed"):
                readiness.begin(step)
        snapshot = readiness.snapshot()
        assert snapshot["ready"] is False and snapshot["phase"] == "failed"
        assert snapshot["reason"] == "bundle signature is invalid"
