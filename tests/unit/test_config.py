"""Tests for project configuration files."""

import json

import pytest

from scmle.contracts import errors
from scmle.runtime import config


class TestConfig:
    """The config tests."""

    def test_sections_build_typed_specs_and_reject_unknown_names(
        self, tmp_path
    ):
        path = tmp_path / "sections.json"
        path.write_text(json.dumps({"search": {"leaders": 1}}))
        assert config.Overlay.read(path).sections["search"].leaders == 1
        assert config.Overlay.read(None).sections == {}
        path.write_text(json.dumps({"mystery": {}}))
        with pytest.raises(errors.ConfigError, match="unknown config sections"):
            config.Overlay.read(path)
