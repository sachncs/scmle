"""Breadth slices: definitions are well formed and nothing unsupported is
in the production registry.

The definitions under ``benchmarks/breadth/`` are written before any slice is
built. These tests keep them honest (nothing run, nothing fixed, nothing
claimed) and keep the production registry to what has evidence.
"""

import copy
import pathlib
import re

import pytest

from benchmarks import breadth
from scmle.contracts import capabilities
from scmle.contracts import modalities
from scmle.contracts import tasks
from scmle.models import registry
from scmle.pipeline import roster

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs" / "BREADTH.md"
UNSUPPORTED_NAMES = frozenset(
    {
        "kmeans",
        "k_means",
        "gaussian_mixture",
        "agglomerative",
        "dbscan",
        "hdbscan",
        "apriori",
        "fp_growth",
        "eclat",
        "pca",
        "kernel_pca",
        "tsne",
        "umap",
        "svd",
        "nmf",
        "autoencoder",
        "arima",
        "sarima",
        "prophet",
        "ets",
        "bert",
        "resnet",
        "vit",
        "wav2vec",
        "clip",
        "gnn",
        "gcn",
        "graphsage",
        "ray_train",
        "horovod",
        "kafka_consumer",
    }
)
FAMILIES = {
    capabilities.Family.TRANSFORMER.value,
    capabilities.Family.TEXT_TRANSFORMER.value,
    capabilities.Family.VISION_TRANSFORMER.value,
    capabilities.Family.AUDIO_TRANSFORMER.value,
    capabilities.Family.VIDEO_TRANSFORMER.value,
    capabilities.Family.MULTIMODAL_TRANSFORMER.value,
    capabilities.Family.JEPA.value,
}


class TestBreadth:
    """The breadth tests."""

    def test_the_definition_files_are_exactly_the_declared_slices(self):
        found = {path.stem for path in breadth.FOLDER.glob("*.json")}
        assert found == set(breadth.SLICES)

    @pytest.mark.parametrize("name", breadth.SLICES)
    def test_each_definition_is_well_formed(self, name):
        definition = breadth.load(name)
        assert breadth.problems(name, definition) == []
        assert tuple(definition["benchmarks"]) == breadth.SECTIONS
        assert definition["status"] == "definition_only"

    @pytest.mark.parametrize("name", breadth.SLICES)
    def test_nothing_is_run_fixed_or_declared(self, name):
        definition = breadth.load(name)
        assert definition["deployment_requirement"]["declared"] is False
        assert definition["deployment_requirement"]["declared_by"] is None
        for section in definition["benchmarks"].values():
            assert section["status"] == "not_run"
            assert all(v is None for v in section["parameters"].values())

    @staticmethod
    def mutated(change):
        """A copy of the clustering definition after ``change``."""
        definition = copy.deepcopy(breadth.load("clustering"))
        change(definition)
        return breadth.problems("clustering", definition)

    def test_a_malformed_definition_is_reported(self):
        def claim(d):
            d["status"] = "qualified"

        def run(d):
            d["benchmarks"]["drift"]["status"] = "passed"

        def fix(d):
            d["benchmarks"]["robustness"]["parameters"]["ari_floor"] = 0.7

        def drop(d):
            del d["benchmarks"]["explanation"]

        def blank(d):
            d["benchmarks"]["monitoring"]["metric"] = " "

        def cite(d):
            d["evidence_in_repo"].append("scmle/does_not_exist.py")

        def declare(d):
            d["deployment_requirement"]["declared"] = True

        def silent(d):
            d["not_claimed"] = []

        def stages(d):
            d["lifecycle_required"] = ["ingestion"]

        for change, word in (
            (claim, "status"),
            (run, "not_run"),
            (fix, "fixed"),
            (drop, "exactly"),
            (blank, "empty"),
            (cite, "does not exist"),
            (declare, "declared"),
            (silent, "disclaim"),
            (stages, "lifecycle"),
        ):
            assert any(word in item for item in self.mutated(change)), (
                change.__name__
            )

    def test_every_supported_capability_is_tabular_library_inference(self):
        found = roster.Roster().enrol().catalogue()
        supported = [
            c for c in found if c.status is capabilities.Status.SUPPORTED
        ]
        assert supported
        for capability in supported:
            assert capability.key.modality is capabilities.Modality.TABULAR
            assert capability.key.inference is capabilities.Inference.LIBRARY

    def test_no_pretrained_or_multimodal_family_is_supported(self):
        found = roster.Roster().enrol().catalogue()
        for capability in found:
            if capability.key.family in FAMILIES:
                assert capability.status is capabilities.Status.EXPERIMENTAL

    def test_streaming_inference_is_not_declared_supported(self):
        found = roster.Roster().enrol().catalogue()
        assert not [
            c
            for c in found
            if c.key.inference is capabilities.Inference.STREAMING
            and c.status is capabilities.Status.SUPPORTED
        ]

    def test_unsupported_algorithms_are_not_in_the_model_registry(self):
        assert UNSUPPORTED_NAMES.isdisjoint(registry.Catalog.inventory())

    def test_unsupervised_families_are_not_task_types(self):
        values = {task.value for task in tasks.Task}
        for word in ("clustering", "association", "dimensionality"):
            assert not [v for v in values if word in v]

    def test_an_extension_adapter_never_inherits_supported(self):
        key = capabilities.Coordinate(
            modality=capabilities.Modality.IMAGE,
            task=tasks.Task.BINARY,
            family="acme_cnn",
            evaluation=capabilities.Evaluation.STANDARD,
            uncertainty=capabilities.Uncertainty.NONE,
            fairness=capabilities.Fairness.NONE,
            explainability=capabilities.Explainability.NONE,
            inference=capabilities.Inference.LIBRARY,
        )
        declared = roster.Roster.describe(key)
        assert declared.status is capabilities.Status.EXTENSION_ONLY

    def test_only_the_contract_module_can_name_a_supported_modality(self):
        # Enforces docs/BREADTH.md:54.
        # Enforces website/src/pages/docs/migrations.astro:25.
        # Enforces website/src/learn/breadth.html:27.
        named = []
        for path in (ROOT / "scmle").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            own = (
                path.relative_to(ROOT).as_posix()
                == "scmle/contracts/modalities.py"
            )
            pattern = (
                "Status.SUPPORTED" if own else "modalities.Status.SUPPORTED"
            )
            if pattern in text:
                named.append(path.relative_to(ROOT).as_posix())
        assert named == ["scmle/contracts/modalities.py"]
        assert modalities.Status.SUPPORTED.value == "supported"

    @staticmethod
    def table_rows():
        """Rows of the status table in docs/BREADTH.md, by slice."""
        rows = {}
        for line in DOCUMENT.read_text(encoding="utf-8").splitlines():
            match = re.match(r"\|\s*`(\w+)`\s*\|(.*)\|\s*$", line)
            if match:
                rows[match.group(1)] = [
                    c.strip() for c in match.group(2).split("|")
                ]
        return rows

    def test_the_status_table_covers_every_slice_and_qualifies_none(self):
        rows = self.table_rows()
        assert set(rows) == set(breadth.SLICES)
        for name, cells in rows.items():
            assert cells[0] == f"`{breadth.load(name)['built']}`", name
            assert cells[1] == "no", name

    def test_the_document_does_not_claim_exactly_once_streaming(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        assert "Exactly-once streaming is not claimed" in text
        assert "no slice is qualified" in text.lower()
