"""Public opt-in integration tests for experimental tabular model paths."""

import dataclasses
from importlib import util

import numpy
import pandas
import pytest

import scmle.api.project
import scmle.artifacts.bundle
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models.deeplearning import estimators
from scmle.models.deeplearning import jepa
from scmle.models.deeplearning import networks
import scmle.models.registry
from scmle.models.sklearn import classical
from scmle.pipeline import orchestrator
from scmle.pipeline import roster
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling


class TestExperimentalModels:
    """The experimental models tests."""

    def test_unknown_experimental_model_fails_closed(self):
        """A typo in the public opt-in list cannot silently change the candidate set."""
        registry = scmle.models.registry.Catalog((classical.Dummy(),))

        with pytest.raises(
            errors.ConfigError,
            match="unknown experimental model",
        ):
            registry.candidates(
                tasks.Task.BINARY,
                rows=100,
                experimental=("torch_jepa",),
            )

    def test_unavailable_explicit_experimental_model_fails_closed(
        self, monkeypatch
    ):
        """An explicit model cannot silently fall back when its extra is absent."""
        representation = networks.Jepa()
        monkeypatch.setattr(representation, "available", lambda: False)
        registry = scmle.models.registry.Catalog(
            (classical.Dummy(), representation)
        )

        with pytest.raises(
            errors.ConfigError,
            match="explicit experimental model 'torch_jepa'",
        ):
            registry.candidates(
                tasks.Task.BINARY,
                rows=100,
                experimental=("torch_jepa",),
            )

    def test_transformer_and_jepa_are_explicit_opt_in_candidates(
        self, monkeypatch
    ):
        """Both experimental adapters enter planning only after opt-in.

        Also enforces website/src/pages/docs/modeling.astro:128.
        """
        transformer = networks.FT_TRANSFORMER
        representation = networks.Jepa()
        monkeypatch.setattr(transformer, "available", lambda: True)
        monkeypatch.setattr(representation, "available", lambda: True)
        registry = scmle.models.registry.Catalog(
            (classical.Dummy(), transformer, representation)
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            models=tasks.Candidates(
                experimental=[transformer.name, representation.name]
            ),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )
        frame = pandas.DataFrame(
            {"feature": numpy.arange(120.0), "y": numpy.arange(120) % 2}
        )
        project = orchestrator.Orchestrator(spec, frame, registry=registry)
        context = project.start()
        context.services.capabilities.bind(
            capabilities.Environment(
                extras=frozenset({"core", "deeplearning"}),
                cores=1,
                memory=8.0,
                disk=1.0,
                available=False,
                online=False,
            )
        )
        ingestion.Ingest().execute(context)
        profiling.Profiling().execute(context)

        plan = planning.Planning().devise(context)

        assert {transformer.name, representation.name} <= set(plan.candidates)
        decisions = {
            decision.technique: decision.reason
            for decision in plan.decisions
            if decision.technique in {transformer.name, representation.name}
            and decision.action is not None
        }
        assert "experimental-only" in decisions[transformer.name]
        assert "experimental-only" in decisions[representation.name]
        context.close()

    def test_jepa_has_a_complete_experimental_tabular_capability(self):
        """The public JEPA path has a task-level capability declaration."""
        registry = roster.Roster().enrol()

        key = capabilities.Coordinate(
            modality=capabilities.Modality.TABULAR,
            task=tasks.Task.BINARY,
            family=capabilities.Family.JEPA.value,
            evaluation=capabilities.Evaluation.STANDARD,
            uncertainty=capabilities.Uncertainty.NONE,
            fairness=capabilities.Fairness.NONE,
            explainability=capabilities.Explainability.NONE,
            inference=capabilities.Inference.LIBRARY,
        )

        declaration = registry.records.get(key)

        assert declaration is not None
        assert declaration.status is capabilities.Status.EXPERIMENTAL
        assert declaration.extras == ("deeplearning",)
        assert "multimodal JEPA" in " ".join(declaration.limitations)

    def test_jepa_ignores_supervised_labels(self, monkeypatch):
        """A downstream target is never forwarded into JEPA representation fit."""
        received_targets = []

        def capture_fit(instance, features, target, sample_weight=None):
            del features, sample_weight
            received_targets.append(numpy.asarray(target))
            return instance

        monkeypatch.setattr(estimators.Estimator, "fit", capture_fit)
        features = numpy.ones((8, 2))
        labels = numpy.arange(8)

        jepa.Embedder().fit(features, labels)

        numpy.testing.assert_array_equal(received_targets[0], numpy.zeros(8))

    def test_jepa_adapter_builds_a_serializable_pipeline_when_torch_is_available(
        self,
        monkeypatch,
    ):
        """The adapter exposes representation and prediction stages together."""
        adapter = networks.Jepa()
        monkeypatch.setattr(adapter, "available", lambda: True)

        candidate = adapter.build(
            tasks.Task.BINARY,
            seed=11,
            params={"hidden_size": 32, "embedding_size": 16, "epochs": 3},
        )

        assert [step[0] for step in candidate.steps] == [
            "representation",
            "model",
        ]
        assert candidate.get_params()["representation__embedding_size"] == 16
        assert candidate.get_params()["model__random_state"] == 11

    @pytest.mark.skipif(
        util.find_spec("torch") is None,
        reason="the optional deeplearning extra is not installed",
    )
    @pytest.mark.parametrize(
        "model_name",
        ["torch_ft_transformer", "torch_jepa"],
    )
    def test_explicit_deep_model_project_packages_and_predicts(
        self, binary_frame, tmp_path, model_name
    ):
        """An opt-in tabular deep model uses normal package/predict APIs."""
        project = scmle.api.project.Project(
            data=binary_frame,
            target="y",
            budget=600,
            directory=tmp_path,
            enforcement="cooperative",
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
            models=tasks.Candidates(experimental=[model_name]),
        )
        plan = dataclasses.replace(
            project.plan(),
            candidates=(model_name,),
        )

        result = project.run(plan)
        features = binary_frame.drop(columns="y").head(12)
        saved = result.bundle.save(tmp_path / f"{model_name}-bundle")
        loaded = scmle.artifacts.bundle.Bundle.load(saved, trusted=True)

        assert result.model == model_name
        assert len(result.bundle.predict(features)) == 12
        numpy.testing.assert_array_equal(
            loaded.predict(features),
            result.bundle.predict(features),
        )
