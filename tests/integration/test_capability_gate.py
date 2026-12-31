"""Pre-training capability boundary tests."""

import dataclasses
import importlib.util

import numpy
import pandas
import pytest

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models.deeplearning import networks
import scmle.models.registry
from scmle.models.sklearn import adapters
from scmle.models.sklearn import classical
from scmle.pipeline import engine
from scmle.pipeline import kinds
from scmle.pipeline import orchestrator
from scmle.pipeline import roster
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling


class TestCapabilityGate:
    """The capability gate tests."""

    @staticmethod
    def binary_frame() -> pandas.DataFrame:
        """Builds a deterministic tabular fixture."""
        rng = numpy.random.default_rng(7)
        return pandas.DataFrame(
            {
                "feature": rng.normal(size=120),
                "y": rng.integers(0, 2, size=120),
            }
        )

    @staticmethod
    def profiled(
        model_registry: scmle.models.registry.Catalog | None = None,
        spec: tasks.Config | None = None,
    ) -> engine.Board:
        """Builds a profiled run's board without entering model fitting."""
        project_spec = spec or tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )
        models = model_registry or scmle.models.registry.Catalog(
            (
                classical.Dummy(),
                adapters.LOGISTIC_REGRESSION,
            )
        )
        project = orchestrator.Orchestrator(
            project_spec, TestCapabilityGate.binary_frame(), registry=models
        )
        board = project.start()
        ingestion.Ingest().execute(board)
        profiling.Profiling().execute(board)
        return board

    def test_tabular_beta_plan_has_an_explicit_library_capability_path(self):
        """The existing tabular plan succeeds through declared capabilities."""
        board = self.profiled()

        plan = planning.Planning().devise(board)

        assert set(plan.candidates) == {"dummy", "logistic_regression"}
        declarations = board.services.capabilities.catalogue()
        assert declarations
        assert {
            declaration.key.modality
            for declaration in declarations
            if declaration.status is capabilities.Status.SUPPORTED
        } == {capabilities.Modality.TABULAR}
        assert {
            declaration.status
            for declaration in declarations
            if declaration.key.modality is not capabilities.Modality.TABULAR
        } == {capabilities.Status.EXPERIMENTAL}
        assert {declaration.key.inference for declaration in declarations} == {
            capabilities.Inference.LIBRARY
        }
        family = board.services.capabilities.find(
            capabilities.Family.JEPA.value
        )
        assert family is not None
        assert family.status is capabilities.Status.EXPERIMENTAL
        assert family.modalities == (capabilities.Modality.TABULAR,)

    def test_deep_learning_paths_declare_their_optional_extra(self):
        """Deep-learning capability declarations identify their installation gate."""
        registry = roster.Roster().enrol()

        for task in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ):
            key = capabilities.Coordinate(
                modality=capabilities.Modality.TABULAR,
                task=task,
                family="deep_learning",
                evaluation=capabilities.Evaluation.STANDARD,
                uncertainty=capabilities.Uncertainty.NONE,
                fairness=capabilities.Fairness.NONE,
                explainability=capabilities.Explainability.NONE,
                inference=capabilities.Inference.LIBRARY,
            )
            assert registry.require(key).extras == ("deeplearning",)

    def test_ft_transformer_uses_an_experimental_tabular_boundary(self):
        """FT-Transformer must not inherit supported deep-learning status."""
        adapter = networks.FT_TRANSFORMER
        assert adapter.family == "deep_learning"
        assert adapter.architecture == "ft_transformer"
        assert adapter.boundary == "transformer"

        registry = roster.Roster().enrol()
        declaration = registry.find("transformer")
        assert declaration is not None
        assert declaration.status is capabilities.Status.EXPERIMENTAL
        assert declaration.modalities == (capabilities.Modality.TABULAR,)

        board = self.profiled()
        key = planning.Planning().requisition(
            board, tasks.Task.BINARY, adapter.boundary
        )
        diagnostics = registry.diagnose(key, rows=120)
        assert {item.code for item in diagnostics} == {
            "status_not_allowed",
        }

    @pytest.mark.skipif(
        importlib.util.find_spec("torch") is None,
        reason="the optional deeplearning extra is not installed",
    )
    def test_experimental_transformer_requires_explicit_model_opt_in(self):
        """An experimental FT-Transformer can be selected only by declaration.

        Also enforces website/src/pages/docs/modeling.astro:101.
        """
        adapter = networks.FT_TRANSFORMER
        registry = scmle.models.registry.Catalog((classical.Dummy(), adapter))
        default_board = self.profiled(model_registry=registry)
        default_plan = planning.Planning().devise(default_board)
        assert adapter.name not in default_plan.candidates

        spec = default_board.services.spec.model_copy(
            update={"models": tasks.Candidates(experimental=[adapter.name])}
        )
        opted_in_board = self.profiled(model_registry=registry, spec=spec)
        opted_in_plan = planning.Planning().devise(opted_in_board)
        assert adapter.name in opted_in_plan.candidates

    def test_capability_family_is_used_before_training(self):
        """A coarse deep-learning family cannot bypass its boundary identity."""

        class ExperimentalTransformerAdapter(classical.Dummy):
            """Test adapter with the FT-Transformer boundary identity."""

            name = "experimental_transformer"
            family = "deep_learning"
            boundary = "transformer"

        board = self.profiled(
            model_registry=scmle.models.registry.Catalog(
                (ExperimentalTransformerAdapter(),)
            )
        )

        with pytest.raises(capabilities.UnsupportedError):
            planning.Planning().devise(board)

    def test_extension_only_foundation_adapter_cannot_break_auto_planning(
        self,
        monkeypatch,
    ):
        """An installed extension-only model must not enter the beta plan.

        Also enforces website/src/pages/docs/capabilities.astro:10.
        """
        registry = scmle.models.registry.Catalog.stock()
        adapter = registry.get("tabpfn")
        monkeypatch.setattr(adapter, "available", lambda: True)

        plan = planning.Planning().devise(
            self.profiled(model_registry=registry)
        )

        assert "tabpfn" not in plan.candidates

    def test_unimplemented_contract_dimensions_are_not_promoted(self):
        """Missing modality, uncertainty, and explanation paths fail closed.

        Also enforces website/src/pages/docs/capabilities.astro:139.
        Also enforces website/src/pages/docs/evidence.astro:32.
        """
        registry = roster.Roster().enrol()
        key = capabilities.Coordinate(
            modality=capabilities.Modality.TABULAR,
            task=tasks.Task.BINARY,
            family="linear",
            evaluation=capabilities.Evaluation.STANDARD,
            uncertainty=capabilities.Uncertainty.NONE,
            fairness=capabilities.Fairness.NONE,
            explainability=capabilities.Explainability.NONE,
            inference=capabilities.Inference.LIBRARY,
        )

        assert registry.require(key).status is capabilities.Status.SUPPORTED
        for unsupported in (
            dataclasses.replace(key, modality=capabilities.Modality.IMAGE),
            dataclasses.replace(
                key, uncertainty=capabilities.Uncertainty.CONFORMAL
            ),
            dataclasses.replace(
                key, explainability=capabilities.Explainability.FULL
            ),
        ):
            with pytest.raises(capabilities.UnsupportedError):
                registry.require(unsupported)

    def test_empty_override_fails_before_model_fitting(self):
        """An empty injected registry cannot silently fall back to defaults."""
        board = self.profiled()
        board.services = dataclasses.replace(
            board.services, capabilities=capabilities.Registry()
        )

        with pytest.raises(
            capabilities.UnsupportedError,
            match="unsupported capability before training",
        ):
            planning.Planning().devise(board)

    def test_declared_non_tabular_modality_fails_closed_before_model_fitting(
        self,
    ):
        """A modality declaration cannot silently inherit tabular support.

        Also enforces website/src/pages/docs/api.astro:44.
        Also enforces website/src/pages/docs/data.astro:25.
        """
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y", modality="image"),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )
        board = self.profiled(spec=spec)

        with pytest.raises(
            capabilities.UnsupportedError,
            match="unsupported capability",
        ) as failure:
            planning.Planning().devise(board)

        assert failure.value.details["key"]["modality"] == "image"
        assert board.get(ingestion.Intake).manifest.modality == "image"

    def test_file_backed_text_declaration_refuses_a_pdf_before_reading(
        self,
        tmp_path,
    ):
        """A text declaration refuses a PDF by name before any file is read.

        Every declared modality now has a registered kind, so the boundary a
        file-backed text source meets is the text kind's own refusal, not the
        tabular reader: it names the PDF and the document modality that reads
        one.

        Also enforces website/src/pages/docs/data.astro:25.
        """
        source = tmp_path / "notes"
        (source / "a").mkdir(parents=True)
        (source / "a" / "one.txt").write_text("a note\n")
        (source / "a" / "two.pdf").write_bytes(b"%PDF-1.4\n")
        spec = tasks.Config(
            data=tasks.Dataset(
                uri=str(source), target="label", modality="text"
            ),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )
        project = orchestrator.Orchestrator(spec, None)

        with pytest.raises(
            errors.DataError,
            match="declare the document modality",
        ) as failure:
            ingestion.Ingest().execute(project.start())

        assert kinds.KINDS.pick(spec.data) is kinds.KINDS["text"]
        assert failure.value.details == {
            "uri": str(source),
            "files": [str(source / "a" / "two.pdf")],
        }

    def test_unlisted_model_family_fails_before_model_fitting(self):
        """A planner candidate needs its own explicit family declaration."""

        class UnlistedAdapter(classical.Dummy):
            """Test adapter representing an undeclared model family."""

            name = "unlisted_model"
            family = "unlisted"

        model_registry = scmle.models.registry.Catalog((UnlistedAdapter(),))
        board = self.profiled(model_registry=model_registry)

        with pytest.raises(capabilities.UnsupportedError):
            planning.Planning().devise(board)

    def test_group_thresholds_reject_non_binary_tasks_before_fitting(self):
        """The registry boundary rejects a known unsupported fairness path."""
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            task="regression",
            fairness=tasks.Fairness(
                sensitive=["group"], mitigation="RejectOptionClassification"
            ),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
        )
        frame = self.binary_frame().assign(
            group="a", y=lambda value: value.feature
        )
        project = orchestrator.Orchestrator(
            spec,
            frame,
            registry=scmle.models.registry.Catalog((classical.Dummy(),)),
        )
        board = project.start()
        ingestion.Ingest().execute(board)
        profiling.Profiling().execute(board)

        with pytest.raises(
            capabilities.UnsupportedError,
            match="has no method for the regression task",
        ):
            planning.Planning().devise(board)
