"""Tests for deterministic software inventory generation."""

import pytest

from scmle.governance import sbom


class TestSbom:
    """The sbom tests."""

    def test_sbom_has_deterministic_component_identity(self):
        # Enforces website/src/pages/docs/operations.astro:60.
        packages = {"Pandas": "2.2.0", "scikit_learn": "1.6.0"}
        first = sbom.Sbom(
            distributions=packages,
            software="0.1.0b1",
            observed="2026-10-20T00:00:00+00:00",
        ).build("run-1")
        second = sbom.Sbom(
            distributions=dict(reversed(list(packages.items()))),
            software="0.1.0b1",
            observed="2026-10-20T00:00:00+00:00",
        ).build("run-1")

        assert first == second
        assert [item["name"] for item in first["components"]] == [
            "pandas",
            "scikit-learn",
        ]
        assert first["components"][1]["purl"] == "pkg:pypi/scikit-learn@1.6.0"

    def test_sbom_rejects_empty_inventory_and_invalid_names(self):
        with pytest.raises(ValueError, match="must not be empty"):
            sbom.Sbom(distributions={}, software="0.1.0b1").build("run-1")
        with pytest.raises(ValueError, match="invalid distribution name"):
            sbom.Sbom(
                distributions={"bad name": "1.0"}, software="0.1.0b1"
            ).build("run-1")

    def test_every_dependency_ref_names_a_component_in_the_document(self):
        document = sbom.Sbom(
            distributions={"pandas": "2.2.0"},
            software="0.1.0b1",
            observed="2026-10-20T00:00:00+00:00",
        ).catalogue(
            model="m",
            version="1",
            digest="sha256:" + "a" * 64,
            image="python:3.12",
        )
        known = {item["bom-ref"] for item in document["components"]}
        known.add(document["metadata"]["component"]["bom-ref"])
        for entry in document["dependencies"]:
            assert entry["ref"] in known
            assert set(entry["dependsOn"]) <= known
