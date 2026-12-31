"""A trained bundle traces back to its run's inputs (ML-10, claim C6)."""

import json

from benchmarks import reliability
import scmle.artifacts.bundle


class TestBundleTrace:
    """The bundle trace tests."""

    def test_the_bundle_names_the_seed_configuration_data_and_split(
        self, tmp_path
    ):
        project = reliability.fast_project(
            reliability.binary_data(), "y", tmp_path
        )
        result = project.run()
        run = result.directory
        info = scmle.artifacts.bundle.Bundle.load(
            run / "model", trusted=True
        ).info
        evaluation = json.loads((run / "evaluation.json").read_text("utf-8"))
        dataset = json.loads((run / "dataset_manifest.json").read_text("utf-8"))

        assert info.seed == project.spec.validation.seed
        assert info.configuration == project.spec.digest()
        assert info.dataset == dataset["digests"]["data"]
        assert info.split == evaluation["digests"]["split"]
        assert info.commit and info.threads
