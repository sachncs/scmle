"""Golden tests: the signed modality package and its explanations.

`kinds.package` seals a run's bundle through `scmle/artifacts/bundle`, and
`kinds.explanation` explains a sealed package.
"""

import pathlib

import numpy

from scmle.artifacts.bundle import layout
from scmle.pipeline.kinds import explanation
from scmle.pipeline.kinds import package

DATA = pathlib.Path(__file__).parent / "data"


class TestPackage:
    """The bundle fingerprint a package binds."""

    def test_fingerprint(self, golden, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        empty = golden.attempt(package.Package.fingerprint, bundle)
        (bundle / layout.MANIFEST_FILE).write_text('{"a": 1}', "utf-8")
        golden.place(tmp_path)
        golden.check(
            {
                "empty": empty,
                "fingerprint": package.Package.fingerprint(bundle),
                "manifest": layout.MANIFEST_FILE,
            }
        )


class TestExplanation:
    """The checks of the local explanations."""

    def test_checks(self, golden):
        rng = numpy.random.default_rng(2)
        shape = (3, explanation.REPEATS + 1, 4)
        stacked = rng.normal(size=shape)
        gradients = rng.normal(size=shape)
        gradients[1] = 0.0
        golden.check(
            {
                "screen": explanation.Explainer.screen(
                    stacked, gradients, stacked.mean(axis=(0, 1))
                ),
                "require": [
                    golden.attempt(
                        explanation.Explainer.require, suite, blank, 3
                    )
                    for suite, blank in (
                        ({"status": "available", "passed": True}, 0),
                        ({"status": "available", "passed": True}, 1),
                        ({"status": "unavailable", "passed": False}, 0),
                    )
                ],
            }
        )
