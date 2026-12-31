"""Pinned split manifests: a platform that differs shows as a new hash.

The fixtures are generated from fixed seeds and a fixed data hash, carved
with the in-process protocol (no vault process), and hashed. The expected
hashes are constants. If a platform, a numpy, pandas or scikit-learn release
changes a row id, a fold or a row-content root, this test fails there. One
machine cannot compare platforms with each other: the constants were pinned
on macOS arm64 with Python 3.14.8, numpy 2.5.4, pandas 3.0.6 and
scikit-learn 1.9.1. Equality on Windows and under the lowest supported
dependencies is established only when the `cross-platform` and
`minimal-dependencies` jobs of `.github/workflows/ci.yml` (which run
`tests/unit`) pass; it has not been observed from this machine.
"""

import numpy
import pandas

from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from tests.unit.test_charter_contracts import CharterContracts

DATA_HASH = "7" * 64
GROUPED_SHA256 = (
    "906092c88872ce936fe998e1c0b1325435de2da2b94fd9baf3d1f8f34e8342e6"
)
TEMPORAL_SHA256 = (
    "537f0f74a11a72eca74e316d483d9a0106e17d1266cee935fe20f8424126c274"
)


class TestCustodyGolden:
    """The custody golden tests."""

    @staticmethod
    def classification_frame(rows=1200):
        rng = numpy.random.default_rng(2024)
        return pandas.DataFrame(
            {
                "t": numpy.arange(rows),
                "g": numpy.arange(rows) // 4,
                "x": rng.normal(size=rows),
                "z": rng.integers(0, 50, size=rows),
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )

    @staticmethod
    def inventory(spec, task, frame):
        split = splitters.Splitter(spec, task).split(frame)
        vault = sealed.Vault(sealed.Journal(), process=False)
        return (
            pipeline.Sealing(
                charter=CharterContracts.make_charter(effect=0.3, quota=5),
                split=split,
                frame=frame,
                spec=spec,
                task=task,
                digest=DATA_HASH,
                vault=vault,
            )
            .sequester()
            .manifest
        )

    @staticmethod
    def grouped():
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", group="g"),
            validation=tasks.Validation(strategy="group", seed=5),
        )
        return TestCustodyGolden.inventory(
            spec, tasks.Task.BINARY, TestCustodyGolden.classification_frame()
        )

    @staticmethod
    def temporal():
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", time="t"),
            validation=tasks.Validation(strategy="temporal", seed=5),
        )
        return TestCustodyGolden.inventory(
            spec, tasks.Task.BINARY, TestCustodyGolden.classification_frame()
        )

    def test_the_grouped_manifest_has_its_pinned_hash(self):
        manifest = self.grouped()
        assert manifest.sets.confirmation and manifest.roots
        assert manifest.sha256 == GROUPED_SHA256

    def test_the_temporal_manifest_has_its_pinned_hash(self):
        manifest = self.temporal()
        assert manifest.sets.confirmation and manifest.roots
        assert manifest.sha256 == TEMPORAL_SHA256

    def test_the_two_fixtures_differ_and_each_is_repeatable(self):
        assert self.grouped().sha256 != self.temporal().sha256
        assert self.grouped().sha256 == self.grouped().sha256
