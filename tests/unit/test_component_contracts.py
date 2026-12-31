"""Contract tests: every pluggable component honours its declared API."""

import abc
import inspect
import subprocess
import sys
import textwrap

import pytest

from scmle.contracts import models
import scmle.contracts.experiments
from scmle.data import feature_graph
from scmle.data.readers import tabular
from scmle.data.splitting import splitters
from scmle.data.validation import columns
from scmle.evaluation import diagnostics
from scmle.evaluation import selection
from scmle.models import registry
from scmle.models import thresholds
from scmle.monitoring import monitor
from scmle.optimization import optimizers
from scmle.pipeline import planner
from scmle.pipeline import policies
from scmle.pipeline import rules
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training
from scmle.preparation import resampling
from scmle.preparation import strategies
from scmle.preparation import synthesis
from scmle.runtime import scheduler
from scmle.runtime import state
from scmle.serving import server
from scmle.storage import stores


class TestComponentContracts:
    """The component contracts tests."""

    @staticmethod
    def concrete_subclasses(base, *modules):
        found = []
        for module in modules:
            found.extend(
                member
                for member in dict(
                    inspect.getmembers(module, inspect.isclass)
                ).values()
                if issubclass(member, base)
                and member is not base
                and (
                    member.__module__ == module.__name__
                    or member.__module__.startswith(f"{module.__name__}.")
                )
            )
        return found

    @pytest.mark.parametrize(
        ("base", "modules"),
        [
            (tabular.Reader, [tabular]),
            (columns.Family, [columns]),
            (splitters.Partitioner, [splitters]),
            (strategies.Strategy, [strategies]),
            (diagnostics.Diagnostic, [diagnostics]),
            (rules.Refiner, [planner]),
            (selection.Selector, [selection]),
            (
                interface.Stage,
                [
                    ingestion,
                    profiling,
                    planning,
                    training,
                    selecting,
                    assessment,
                    packaging,
                ],
            ),
            (policies.Reviewer, [policies]),
            (resampling.Resampler, [resampling]),
            (resampling.Indexed, [resampling]),
            (feature_graph.Operation, [feature_graph]),
            (synthesis.Synthesizer, [synthesis]),
            (thresholds.Objective, [thresholds]),
            (monitor.Advisor, [monitor]),
            (scheduler.Executor, [scheduler]),
            (optimizers.Optimizer, [optimizers]),
            (stores.Store, [stores]),
            (server.Server, [server]),
        ],
        ids=lambda value: getattr(value, "__name__", ""),
    )
    def test_every_concrete_component_implements_its_abstract_interface(
        self, base, modules
    ):
        # Enforces website/src/pages/docs/extensions.astro:134.
        implementations = self.concrete_subclasses(base, *modules)
        assert implementations, f"no implementations of {base.__name__} found"
        concrete = [
            cls for cls in implementations if not inspect.isabstract(cls)
        ]
        assert concrete, f"{base.__name__} has no concrete implementation"
        for cls in implementations:
            if inspect.isabstract(
                cls
            ):  # An intermediate base: needs a concrete heir.
                assert any(issubclass(other, cls) for other in concrete), (
                    cls.__name__
                )

    def test_every_model_adapter_declares_complete_metadata(self):
        adapters = registry.Catalog.stock(user=False).adapters
        assert len(adapters) >= 40
        names = set()
        for adapter in adapters.values():
            assert not inspect.isabstract(type(adapter))
            assert (
                adapter.name and adapter.family and adapter.capabilities.tasks
            )
            assert adapter.name not in names
            names.add(adapter.name)

    def test_strategy_registry_entries_are_self_describing(self):
        registered = strategies.Strategy.registry
        for name, strategy in registered.items():
            assert strategy.name == name and strategy.description
        assert set(strategies.Strategy.defaults()) | (
            strategies.Strategy.optionals()
        ) | {scmle.contracts.experiments.DEFAULT_STRATEGY} == set(registered)

    def test_the_stages_cover_the_lifecycle_states_in_order(self):
        states = [stage.state for stage in defaults.Confined.sequence()]
        assert len(set(states)) == 7
        assert states == sorted(states, key=list(state.Progress).index)

    def test_abstract_bases_cannot_be_instantiated(self):
        for base in (
            tabular.Reader,
            columns.Family,
            splitters.Partitioner,
            strategies.Strategy,
            resampling.Indexed,
            models.Model,
            stores.Store,
        ):
            assert inspect.isabstract(base)
            assert isinstance(base, abc.ABCMeta)
            with pytest.raises(TypeError):
                base()

    @staticmethod
    def run_isolated(code):
        return subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_registering_and_planning_never_imports_optional_libraries(self):
        """Spec: a registry entry must not import GPU / heavy dependencies."""
        # Enforces docs/DEPENDENCIES.md:8.
        result = self.run_isolated(
            """
        import sys
        import scmle
        from scmle.contracts import tasks
        from scmle.models import registry
        reg = registry.Catalog.stock()
        reg.candidates(tasks.Task.BINARY, 1000)
        heavy = ["lightgbm", "xgboost", "catboost", "optuna", "imblearn",
                 "mlflow", "ray", "torch", "tensorflow"]
        loaded = [name for name in heavy if name in sys.modules]
        assert not loaded, loaded
        """
        )
        assert result.returncode == 0, result.stderr

    def test_a_model_is_imported_only_when_it_is_built(self):
        # Enforces docs/DEPENDENCIES.md:8.
        pytest.importorskip("lightgbm")
        result = self.run_isolated(
            """
        import sys
        from scmle.contracts import tasks
        from scmle.models import registry
        reg = registry.Catalog.stock()
        assert "lightgbm" not in sys.modules
        reg.get("lightgbm").build(tasks.Task.BINARY, 0)
        assert "lightgbm" in sys.modules
        """
        )
        assert result.returncode == 0, result.stderr

    def test_the_workflow_is_a_compiled_dag_of_declared_dependencies(self):
        from scmle.contracts import errors
        from scmle.runtime import engine

        default = defaults.Confined.sequence()
        kinds = [type(s) for s in default]
        assert kinds[0] is ingestion.Ingest and kinds[-1] is packaging.Packaging
        shuffled = list(reversed(default))
        assert [type(s) for s in engine.CLASSES.order(shuffled)] == kinds
        with pytest.raises(errors.ConfigError, match="requires"):
            engine.CLASSES.order(default[1:])
        with pytest.raises(errors.ConfigError, match="more than once"):
            engine.CLASSES.order([*default, default[0]])

        class Left:
            requires = ()

        class Right:
            requires = (Left,)

        Left.requires = (Right,)
        with pytest.raises(errors.ConfigError, match="cycle"):
            engine.CLASSES.order([Left(), Right()])

    def test_a_replacement_stage_subclass_satisfies_dependencies(self):
        from scmle.runtime import engine

        class Custom(training.Training):
            pass

        swapped = [
            Custom() if isinstance(s, training.Training) else s
            for s in defaults.Confined.sequence()
        ]
        ordered = engine.CLASSES.order(swapped)
        assert [type(s) for s in ordered].count(Custom) == 1
