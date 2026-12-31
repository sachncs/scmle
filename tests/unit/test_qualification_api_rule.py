"""Qualification types stay below the pinned top-level API."""

import json
from pathlib import Path

import scmle
from scmle.assurance.ledger import budget
from scmle.contracts import qualification
from scmle.runtime import randomness
from scripts import check_api_compatibility

SNAPSHOT = Path(__file__).parents[1] / "fixtures" / "public_api.json"
NEW_NAMES = {
    "Check",
    "Claim",
    "Certificate",
    "Tier",
    "Decision",
    "Subset",
    "ErrorBudget",
    "ExplorationBudget",
    "ConfirmationBudget",
    "Correction",
    "spawn",
}


class TestQualificationApiRule:
    """The qualification api rule tests."""

    def test_no_previously_pinned_name_changed(self):
        # Enforces website/src/pages/docs/api-stability.astro:36.
        pinned = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["surfaces"]
        current = check_api_compatibility.current_snapshot()["surfaces"]

        assert pinned
        for module_name, names in pinned.items():
            for name, record in names.items():
                assert current[module_name][name] == record, (module_name, name)

    def test_new_types_are_not_package_root_names(self):
        # Enforces website/src/pages/docs/api-stability.astro:36.
        assert all(not hasattr(scmle, name) for name in NEW_NAMES)

    def test_new_modules_expose_the_documented_names(self):
        assert qualification.Check and qualification.Claim
        assert qualification.Certificate and qualification.Tier
        assert budget.Alpha and randomness.Stream.spawn
