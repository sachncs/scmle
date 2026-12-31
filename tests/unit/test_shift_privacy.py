"""Adversarial validation writes no raw cell value of the user's data."""

import dataclasses
import json

import test_diagnostics

from scmle.contracts import tasks
from scmle.evaluation import shift
from scmle.pipeline import suite

SECRET = "sk_live_plantedb7e1c0ffee"


class TestShiftPrivacy:
    """The shift privacy tests."""

    @staticmethod
    def planted():
        """Inputs whose free-text input carries a distinctive secret per row."""
        base = test_diagnostics.Diagnostics.make_inputs(
            tasks.Task.BINARY, rows=600
        )
        plan = dataclasses.replace(base.plan, extras=("note",))
        features = base.features.copy()
        features["note"] = [
            f"customer {n} asked us to call back; token {SECRET}{n}"
            for n in range(len(features))
        ]
        reference = features.copy()
        reference["note"] = [
            f"earlier customer {n} wrote {SECRET}{n}"
            for n in range(len(reference))
        ]
        return dataclasses.replace(
            base, features=features, reference=reference, plan=plan
        )

    def test_a_free_text_input_is_compared_and_never_quoted(self):
        reports = suite.Suite(members=(shift.Adversary(),)).run(self.planted())

        written = json.dumps(reports["adversarial_validation"])
        assert SECRET not in written
        assert "customer" not in written
        assert reports["adversarial_validation"]["available"] is True
