"""Golden tests: the signed modality package and its explanations (deferred).

`kinds.package` seals a run's bundle through `scmle/artifacts/bundle`,
which is being edited elsewhere, and `kinds.explanation` explains a sealed
package; their expected files are not recorded yet, so each test is
skipped until a recording run (SCMLE_GOLDEN_RECORD=1) writes its file.
"""

import os
import pathlib

import numpy
import pytest

from scmle.artifacts.bundle import layout
from scmle.pipeline.kinds import explanation
from scmle.pipeline.kinds import package

DATA = pathlib.Path(__file__).parent / "data"
RECORD = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"


class Deferral:
    """Skips deferred tests."""

    @staticmethod
    def deferred(stem):
        """Skips a deferred test until its expected file is recorded."""
        return pytest.mark.skipif(
            not (DATA / f"{stem}.json").exists() and not RECORD,
            reason="deferred: the module is being edited; record it later",
        )


class TestPackage:
    """The bundle fingerprint a package binds."""

    @Deferral.deferred("TestPackage.test_fingerprint")
    def test_fingerprint(self, golden, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        empty = golden.attempt(package.fingerprint, bundle)
        (bundle / layout.MANIFEST_FILE).write_text('{"a": 1}', "utf-8")
        golden.place(tmp_path)
        golden.check(
            {
                "empty": empty,
                "fingerprint": package.fingerprint(bundle),
                "manifest": layout.MANIFEST_FILE,
            }
        )


class TestExplanation:
    """The checks of the local explanations."""

    @Deferral.deferred("TestExplanation.test_checks")
    def test_checks(self, golden):
        rng = numpy.random.default_rng(2)
        shape = (3, explanation.REPEATS + 1, 4)
        stacked = rng.normal(size=shape)
        gradients = rng.normal(size=shape)
        gradients[1] = 0.0
        golden.check(
            {
                "screen": explanation.screen(
                    stacked, gradients, stacked.mean(axis=(0, 1))
                ),
                "require": [
                    golden.attempt(explanation.require, suite, blank, 3)
                    for suite, blank in (
                        ({"status": "available", "passed": True}, 0),
                        ({"status": "available", "passed": True}, 1),
                        ({"status": "unavailable", "passed": False}, 0),
                    )
                ],
            }
        )
