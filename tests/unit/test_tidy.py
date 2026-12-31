"""Holds the integration tests to current spellings.

`tests/unit/test_conventions.py` checks `scmle/`, `tests/` and `benchmarks/`
(the fault harnesses included) for private names.

The integration tests that are not about migrating spellings write their
configuration in the current vocabulary, so loading it warns of no
former name.
"""

import pathlib
import warnings

import pytest

from scmle.contracts import tasks
from tests import support

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPELLED = (
    ROOT / "tests" / "integration" / "test_cli.py",
    ROOT / "tests" / "integration" / "test_runner_project.py",
    ROOT / "tests" / "integration" / "test_characterization.py",
)
FORMER = ("top_models", "exclude_families", "time_budget")


class TestTidy:
    """The tidy tests."""

    @pytest.mark.parametrize(
        "path", SPELLED, ids=lambda p: str(p.relative_to(ROOT))
    )
    def test_integration_tests_write_current_spellings(self, path):
        text = path.read_text(encoding="utf-8")
        assert not [word for word in FORMER if word in text]

    def test_fast_models_read_without_a_former_name(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            families = support.FAST_MODELS.families
            loaded = tasks.Candidates.model_validate(
                {"exclude": {"families": families}}
            )
        assert loaded.families == families
