"""The release gate's refusals, word for word."""

import dataclasses

from scmle.deploy import livetests
from tests import support_release


class TestMutationGate:
    """The mutation gate tests."""

    def test_an_unsigned_model_is_named(self) -> None:
        candidate = support_release.SupportRelease.candidate(
            model=support_release.SupportRelease.version(signed=False)
        )
        assert candidate.veto(support_release.KEY) == [
            "the model artifact is unsigned"
        ]

    def test_every_missing_staging_check_is_listed(self) -> None:
        staged = support_release.SupportRelease.staging_record()
        thin = dataclasses.replace(staged, evidence=staged.evidence[:1]).signed(
            support_release.KEY
        )
        candidate = support_release.SupportRelease.candidate(
            "production", record=thin
        )
        missing = ", ".join(livetests.CHECK_NAMES[1:])
        assert candidate.audit(support_release.KEY) == [
            f"staging evidence is missing: {missing}"
        ]
