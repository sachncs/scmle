"""Focused tests for runtime facts at the capability boundary."""

import json
import pathlib

import numpy
import pandas
import pytest

from scmle.contracts import capabilities
from scmle.contracts import tasks
import scmle.models.registry
from scmle.models.sklearn import classical
from scmle.pipeline import orchestrator
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.runtime import resource_observation


class TestCapabilityResourceObservation:
    """The capability resource observation tests."""

    @staticmethod
    def binary_frame() -> pandas.DataFrame:
        """Build a small deterministic frame for the planning integration."""
        rng = numpy.random.default_rng(23)
        return pandas.DataFrame(
            {
                "feature": rng.normal(size=80),
                "y": rng.integers(0, 2, size=80),
            }
        )

    @staticmethod
    def capability(resources: capabilities.Resources):
        """Return the baseline binary capability used by the test gate."""
        return capabilities.Capability(
            key=capabilities.Coordinate(
                modality=capabilities.Modality.TABULAR,
                task=tasks.Task.BINARY,
                family="baseline",
                evaluation=capabilities.Evaluation.STANDARD,
                uncertainty=capabilities.Uncertainty.NONE,
                fairness=capabilities.Fairness.NONE,
                explainability=capabilities.Explainability.NONE,
                inference=capabilities.Inference.LIBRARY,
            ),
            status=capabilities.Status.SUPPORTED,
            extras=("core",),
            resources=resources,
            modes=("resource observation unavailable",),
            links=(
                "tests/integration/test_capability_resource_observation.py",
            ),
        )

    @staticmethod
    def observation(
        *,
        cpu_cores: int | None,
        memory_gb: float | None,
        disk_gb: float | None,
    ) -> resource_observation.Observation:
        """Build a fixed observation for tests without probing the host."""
        environment = capabilities.Environment(
            extras=frozenset({"core"}),
            cores=cpu_cores,
            memory=memory_gb,
            disk=disk_gb,
        )
        return resource_observation.Observation(
            environment,
            captured="2026-01-01T00:00:00+00:00",
            disk="/tmp",
            observations={"core": True},
            sources={
                "cpu_cores": "test",
                "memory_gb": "test",
                "disk_gb": "test",
                "extra:core": "test",
            },
        )

    @staticmethod
    def make_spec() -> tasks.Config:
        """Return a planning-only project specification."""
        return tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )

    def test_observation_captures_bounded_facts_and_unknowns(
        self, monkeypatch, tmp_path
    ):
        """The probe serializes CPU, memory, disk, extras, and null unknowns."""
        monkeypatch.setattr(
            resource_observation.Observation,
            "processors",
            staticmethod(lambda: (4, "test.cpu")),
        )
        monkeypatch.setattr(
            resource_observation.Observation,
            "memory",
            staticmethod(lambda: (8.0, "test.memory")),
        )
        monkeypatch.setattr(
            resource_observation.Observation,
            "freespace",
            staticmethod(lambda path: (12.0, f"test.disk:{path}")),
        )
        monkeypatch.setattr(
            resource_observation.Observation,
            "optionals",
            staticmethod(
                lambda: (
                    frozenset({"core", "deeplearning"}),
                    {"core": True, "deeplearning": True},
                    {"extra:core": "test", "extra:deeplearning": "test"},
                )
            ),
        )

        record = resource_observation.Observation.observe(tmp_path).encode()

        assert record["environment"] == {
            "available_extras": ["core", "deeplearning"],
            "cpu_cores": 4,
            "memory_gb": 8.0,
            "disk_gb": 12.0,
            "gpu_available": None,
            "network_available": None,
        }
        assert record["optional_extras"]["deeplearning"]["available"] is True
        assert record["observations"]["gpu_available"]["value"] is None

    def test_bound_observation_is_used_by_the_capability_gate(
        self, monkeypatch
    ):
        """A context-bound observation is applied by the existing gate call."""
        record = self.capability(
            capabilities.Resources(
                cores=2,
                memory=4.0,
                disk=1.0,
            )
        )
        registry = capabilities.Registry((record,))
        monkeypatch.setattr(
            resource_observation.Observation,
            "observe",
            classmethod(
                lambda cls, disk=None: self.observation(
                    cpu_cores=2,
                    memory_gb=4.0,
                    disk_gb=1.0,
                )
            ),
        )
        project = orchestrator.Orchestrator(
            self.make_spec(),
            self.binary_frame(),
            registry=scmle.models.registry.Catalog((classical.Dummy(),)),
            capabilities=registry,
        )
        context = project.start()
        ingestion.Ingest().execute(context)
        profiling.Profiling().execute(context)

        plan = planning.Planning().devise(context)

        assert plan.candidates == ("dummy",)

    def test_unknown_declared_facts_fail_closed_and_are_persisted(
        self, monkeypatch, tmp_path
    ):
        """The planning gate rejects unknown facts after saving its evidence."""
        record = self.capability(
            capabilities.Resources(
                cores=2,
                memory=4.0,
                disk=1.0,
            )
        )
        registry = capabilities.Registry((record,))
        monkeypatch.setattr(
            resource_observation.Observation,
            "observe",
            classmethod(
                lambda cls, disk=None: self.observation(
                    cpu_cores=None,
                    memory_gb=None,
                    disk_gb=None,
                )
            ),
        )
        project = orchestrator.Orchestrator(
            self.make_spec(),
            self.binary_frame(),
            registry=scmle.models.registry.Catalog((classical.Dummy(),)),
            capabilities=registry,
        )

        with pytest.raises(capabilities.UnsupportedError) as failure:
            project.run(tmp_path)

        diagnostics = failure.value.details["diagnostics"]
        assert {item["code"] for item in diagnostics} == {
            "unknown_cpu_cores",
            "unknown_memory_gb",
            "unknown_disk_gb",
        }
        evidence_path = (
            pathlib.Path(failure.value.details["run_dir"])
            / "evidence"
            / "capability_resources.json"
        )
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        assert evidence["environment"]["cpu_cores"] is None
        assert evidence["environment"]["available_extras"] == ["core"]
