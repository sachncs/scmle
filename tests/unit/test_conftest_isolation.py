"""The shared fixtures keep test state out of the caller's state folder."""

import os
import pathlib

from scmle.assurance.custody import journal


class TestConftestIsolation:
    """The conftest isolation tests."""

    def test_custody_counters_land_under_the_test_folder(self, tmp_path):
        folder = pathlib.Path(os.environ[journal.STORE])
        assert folder.is_relative_to(tmp_path)

    def test_confirmations_land_under_the_test_folder(self, tmp_path):
        folder = pathlib.Path(os.environ["SCMLE_CONFIRMATIONS"])
        assert folder.is_relative_to(tmp_path)

    def test_the_certified_fixture_is_available(self, request):
        assert request.getfixturevalue("certified").is_dir()
