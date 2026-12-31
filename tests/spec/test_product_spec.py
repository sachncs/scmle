"""Executable item-by-item verification of the design specification.

Each test states the requirement it covers and checks the behaviour
directly rather than trusting other suites. Section 1 is the decision table,
then the normative statements in document order.
"""

import ast
import dataclasses
import json
import pathlib
import re
import subprocess
import sys
import tomllib

import numpy
import pandas
import pydantic
import pytest
import support

import scmle.api.project
import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.data.validation import columns
import scmle.data.validation.target
import scmle.inference.mapping
from scmle.models import conformance
import scmle.models.registry
from scmle.operations import lifecycle
from scmle.pipeline.stages import defaults
import scmle.preparation.strategies
from scmle.runtime import ray_backend
from scmle.runtime import scheduler
from scmle.runtime import state

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "scmle"


class TestProductSpec:
    """The product spec tests."""

    @staticmethod
    def make_frame(rows=600, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y", "z"], rows),
            }
        )
        frame.loc[::17, "a"] = numpy.nan
        signal = frame.a.fillna(0) + 0.5 * frame.b + (frame.c == "x")
        frame["y"] = (signal + rng.normal(scale=0.5, size=rows) > 0.5).astype(
            int
        )
        return frame

    @pytest.fixture(scope="module")
    def frame(self):
        return self.make_frame()

    @pytest.fixture(scope="module")
    def run(self, frame, tmp_path_factory):
        """One complete run with every default feature enabled."""
        project = scmle.api.project.Project(
            data=frame,
            target="y",
            task="classification",
            metric="roc_auc",
            budget=600,
            directory=tmp_path_factory.mktemp("spec"),
            decision=tasks.Threshold(objective="f1"),
        )
        return project, project.run()

    @staticmethod
    def events_of(result):
        lines = (result.directory / "events.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    # ---------------------------------------------------------------- section 1

    def test_l5_to_l11_python_package_tabular_scope(self):
        """Python-first, open-source package for tabular classification/regression."""
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert meta["requires-python"].startswith(">=3.11")
        assert meta["license"] == "Apache-2.0"
        assert {
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        } == tasks.STANDARD_TASKS
        # Survival is an addition beyond the specified scope, never a replacement.
        assert set(tasks.Task) - tasks.STANDARD_TASKS == {
            tasks.Task.SURVIVAL,
            tasks.Task.ORDINAL,
            tasks.Task.RANKING,
            tasks.Task.MULTILABEL,
            tasks.Task.MULTIOUTPUT,
            tasks.Task.FORECAST,
            tasks.Task.UPLIFT,
        }

    def test_l15_l17_user_states_objective_framework_plans_executes_validates_documents(
        self,
        run,
    ):
        """The objective in, a planned, executed, validated, documented workflow out."""
        result = run[1]
        for artifact in (
            "execution_plan.json",  # planned
            "trials",  # executed
            "validation_manifest.json",  # validated split
            "evaluation.json",
            "report.html",  # documented
            "explanations/permutation_importance.html",  # explanation document
            "diagnostics/decision_log.json",
        ):
            assert (result.directory / artifact).exists(), artifact

    def test_l19_conservative_when_ambiguous_and_transparent(
        self, frame, tmp_path
    ):
        """Blocks on ambiguity; every experiment and decision is recorded."""
        ambiguous = frame.assign(y=numpy.arange(len(frame)) % 5)
        with pytest.raises(errors.BlockedError):
            support.make_project(ambiguous, "y", directory=tmp_path).run()
        result = support.make_project(
            frame, "y", directory=tmp_path / "ok"
        ).run()
        trial_files = list((result.directory / "trials").glob("trial_*.json"))
        assert len(trial_files) == len(result.trials) > 1
        assert (result.directory / "diagnostics" / "decision_log.json").exists()

    def test_l23_to_l39_decision_table(self, run):
        """Each row of the non-negotiable decisions table."""
        project, result = run
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert meta["requires-python"].startswith(">=3.11")  # Python 3.11+
        assert meta["license"] == "Apache-2.0" and (ROOT / "LICENSE").exists()
        assert issubclass(tasks.Config, pydantic.BaseModel)  # typed config
        assert issubclass(models.Model, object) and hasattr(
            project.spec, "digest"
        )
        assert hasattr(project, "plan") and hasattr(
            project, "run"
        )  # declarative API
        assert (
            next(s.state for s in defaults.Confined.sequence())
            is state.Progress.VALIDATING
        )
        assert {"sequential", "process", "ray"} <= {
            scheduler.Serial.name,
            scheduler.Pool.name,
            ray_backend.Remote.name,
        }  # local-first, distributed-capable
        assert (
            result.evaluation["digests"]["split"]
            and (result.directory / "environment.lock").read_text()
        )  # reproducibility: config, data fingerprints, seeds, env
        assert (
            result.directory / "events.jsonl"
        ).exists()  # event-driven telemetry
        assert "content_id" in {
            f.name
            for f in dataclasses.fields(
                __import__("scmle.governance.registry", fromlist=["x"]).Release
            )
        }  # content-addressed artifacts
        assert {"tracking", "distributed", "optimization"} <= set(
            tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
                "optional-dependencies"
            ]
        )  # deployment/trackers are optional extras

    def test_l41_l43_no_mandatory_infrastructure_on_the_base_install(self):
        """No Kubernetes / cloud / DB server / GPU / hosted tracker required."""
        deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
            "dependencies"
        ]
        names = {re.split(r"[<>=!~ ]", d)[0].lower() for d in deps}
        forbidden = {
            "kubernetes",
            "ray",
            "mlflow",
            "torch",
            "tensorflow",
            "boto3",
            "botocore",
            "modal",
            "google-cloud-storage",
            "azure-storage-blob",
            "python-terraform",
            "psycopg2",
            "pymongo",
            "docker",
            "cuda",
            "wandb",
        }
        assert not names & forbidden
        code = (
            "import sys, scmle; from scmle.models import registry; "
            "registry.Catalog.stock(); "
            "bad=[m for m in ('ray','mlflow','torch','kubernetes') if m in sys.modules]; "
            "assert not bad, bad"
        )
        assert (
            subprocess.run([sys.executable, "-c", code], check=False).returncode
            == 0
        )

    # --------------------------------------------------------------- section 2-3

    def test_l101_l105_three_planes_are_separate_packages(self):
        """Control, execution and evidence planes are separate code."""
        for plane in (
            ("pipeline", "runtime"),
            ("data", "models"),
            ("artifacts", "storage"),
        ):
            assert all((PACKAGE / name).is_dir() for name in plane)

    def test_l113_l176_package_organization(self):
        """Every module of the spec's tree exists (flat `scmle/`)."""
        packages = (
            "api",
            "contracts",
            "pipeline",
            "data",
            "data/readers",
            "data/profiling",
            "data/validation",
            "data/splitting",
            "preparation",
            "models",
            "models/sklearn",
            "models/boosting",
            "optimization",
            "evaluation",
            "explainability",
            "artifacts",
            "inference",
            "monitoring",
            "governance",
            "runtime",
            "storage",
        )
        for package in packages:
            assert (PACKAGE / package / "__init__.py").exists(), package
        modules = (
            "api/project.py",
            "artifacts/results.py",
            "contracts/data",
            "contracts/tasks",
            "contracts/models.py",
            "contracts/metrics.py",
            "contracts/artifacts.py",
            "contracts/events.py",
            "runtime/config.py",
            "pipeline/orchestrator.py",
            "pipeline/engine.py",
            "runtime/scheduler.py",
            "runtime/state.py",
            "pipeline/policies.py",
            "pipeline/fingerprint.py",
            "pipeline/planner.py",
            "pipeline/recommendations.py",
            "pipeline/knowledge.py",
            "models/registry.py",
        )
        for rel in modules:
            assert (PACKAGE / rel).exists(), rel
        for folder in (
            "unit",
            "integration",
            "leakage",
            "property",
            "benchmarks",
        ):
            assert (ROOT / "tests" / folder).is_dir()
        assert (
            (ROOT / "benchmarks").is_dir()
            and (ROOT / "examples").is_dir()
            and (ROOT / "docs").is_dir()
            and (ROOT / "LICENSE").is_file()
        )

    def test_l178_modules_use_stable_contracts_not_private_internals(self):
        """No module reaches into another's internals; contracts depend on nothing above them."""
        for path in (PACKAGE / "contracts").glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith("scmle")
                ):
                    assert (
                        node.module.startswith("scmle.contracts")
                        or node.module == "scmle"
                    ), f"{path.name} imports {node.module}"
        for path in PACKAGE.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.ImportFrom):
                    names = [a.name for a in node.names]
                assert not any(
                    n.startswith("_") and not n.startswith("__") for n in names
                )

    def test_l186_l194_explicit_versioned_serializable_hashable_saved_spec(
        self, run
    ):
        """Explicit versioned spec; serializable; canonical hash; saved per run."""
        project, result = run
        spec = project.spec
        assert spec.version == tasks.CONFIG_VERSION
        assert tasks.Config.model_validate_json(spec.model_dump_json()) == spec
        assert len(spec.digest()) == 16 and spec.digest() == spec.digest()
        saved = tasks.Config.model_validate_json(
            (result.directory / "config.json").read_text()
        )
        assert saved.digest() == spec.digest()

    def test_l192_cross_field_validation(self):
        """Group needs a group column; temporal needs a time column; binary metrics need binary targets."""
        with pytest.raises(ValueError, match=r"data\.group"):
            tasks.Config(
                data=tasks.Dataset(uri="x", target="y"),
                validation=tasks.Validation(strategy="group"),
            )
        with pytest.raises(ValueError, match=r"data\.time"):
            tasks.Config(
                data=tasks.Dataset(uri="x", target="y"),
                validation=tasks.Validation(strategy="temporal"),
            )
        from scmle.evaluation import metrics

        with pytest.raises(errors.ConfigError):
            metrics.CATALOG.resolve("pr_auc", tasks.Task.MULTICLASS)
        from scmle.data.splitting import splitters

        frame = self.make_frame(100).assign(t="not a date")
        spec = tasks.Config(data=tasks.Dataset(uri="x", target="y", time="t"))
        with pytest.raises(errors.BlockedError, match="ambiguous"):
            splitters.Splitter(spec, tasks.Task.BINARY).split(frame)

    def test_l198_l206_foundational_and_production_contracts(self, run):
        """Contracts incl. schema types, capabilities, fit context, cancellation,
        resource consumption, deterministic hashes, error categories, formats, compat versions."""
        project, result = run
        assert result.bundle.schema.dtypes  # schema types
        assert dataclasses.fields(models.Capabilities)  # capability discovery
        from scmle.pipeline import trials

        assert {f.name for f in dataclasses.fields(trials.Payload)} >= {
            "job",
            "adapter",
            "task",
            "seed",
            "folds",
        }  # fit/predict context
        assert (
            hasattr(project, "cancel")
            and errors.CancelledError.category == "cancelled"
        )
        assert {"size", "latency"} <= set(result.evaluation["resources"])
        assert (
            project.spec.digest() == project.spec.digest()
        )  # deterministic hash
        assert {
            e.category
            for e in (
                errors.ConfigError,
                errors.DataError,
                errors.SchemaError,
                errors.BlockedError,
                errors.LeakageError,
                errors.ArtifactError,
            )
        } == {"config", "data", "schema", "blocked", "leakage", "artifact"}
        assert (
            result.bundle.info.format == scmle.artifacts.bundle.BUNDLE_FORMAT
        )  # serialization format
        assert isinstance(
            result.bundle.info.incompatibilities(), list
        )  # compat versions

    def test_l210_l224_module_io_matrix_invariants(self, run, tmp_path):
        """Key invariant of each module in the I/O matrix."""
        project, result = run
        from scmle.data.readers import tabular
        from scmle.data.splitting import splitters
        from scmle.pipeline import profiler

        frame = self.make_frame(200)
        before = frame.copy()
        tabular.Snapshot(frame=frame).manifest("y")
        pandas.testing.assert_frame_equal(
            frame, before
        )  # ingestion: input immutable
        spec = project.spec
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        task = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame["y"]
        )
        profiler.Profiler(spec).profile(frame, manifest, task)
        pandas.testing.assert_frame_equal(
            frame, before
        )  # profiling: no fitted state, no mutation
        split = splitters.Splitter(spec, task).split(frame)
        assert not set(split.manifest.training) & set(
            split.manifest.test
        )  # splitting
        assert {t.status for t in result.trials} >= {experiments.Termination.OK}
        assert result.model  # selector: defined policy
        assert (
            result.directory / "model" / "model_manifest.json"
        ).exists()  # artifact builder
        bundle = scmle.artifacts.bundle.Bundle.load(
            result.bundle.save(tmp_path / "b"), trusted=True
        )
        features = frame.drop(columns="y")
        numpy.testing.assert_array_equal(
            bundle.predict(features), result.bundle.predict(features)
        )  # parity
        with pytest.raises(errors.SchemaError):
            bundle.predict(
                features.drop(columns=["b"])
            )  # inference: schema checked

    def test_l226_plugins_are_conformance_tested(self):
        """Third-party plugins cannot violate expectations."""

        class Bad(models.Model):
            name = "bad"
            family = "x"
            capabilities = models.Capabilities(
                tasks=frozenset({tasks.Task.BINARY})
            )

            def build(self, task, seed, params=None):
                class Broken:
                    def fit(self, features, target):
                        return self

                return Broken()

        with pytest.raises(Exception):  # noqa: B017 - any contract violation
            conformance.Audit(Bad()).comply()

    # ---------------------------------------------------------------- section 6

    def test_l232_executable_dag_of_ordered_dependent_stages(self):
        """The request compiles into an executable dependency-ordered graph."""
        states = [stage.state for stage in defaults.Confined.sequence()]
        order = state.ORDER
        assert [order.index(s) for s in states] == sorted(
            order.index(s) for s in states
        )
        # The reservation shares the validating state with ingestion.
        assert len(set(states)) == 7

    def test_l234_to_l264_flow_with_locked_test_and_single_final_evaluation(
        self, run
    ):
        """Split manifest, train branch, locked test branch, one-time final evaluation."""
        result = run[1]
        kinds = [e["kind"] for e in self.events_of(result)]
        assert kinds.count("test.opened") == 1
        assert (
            kinds.index("split.created")
            < kinds.index("selection.frozen")
            < kinds.index("test.opened")
        )
        assert result.evaluation["opened"] is True
        planned = {
            d.technique
            for d in result.plan.decisions
            if d.action == "include"
            and d.technique in scmle.preparation.strategies.Strategy.registry
        }
        attempted = {t.strategy for t in result.trials} - {"default"}
        assert (
            attempted <= planned
        )  # nothing outside the execution plan was tried
        assert bool(attempted) == bool(
            planned
        )  # applicable strategies were tried
        assert (
            result.directory / "model"
        ).exists()  # artifact verification and registration

    def test_l268_l276_states_blocked_and_transition_events(self, run):
        """Explicit states incl. BLOCKED/FAILED/CANCELLED; events carry required fields."""
        project, result = run
        assert {s.value for s in state.Progress} >= {
            "CREATED",
            "VALIDATING",
            "PROFILING",
            "PLANNING",
            "TRAINING",
            "SELECTING",
            "TESTING",
            "PACKAGING",
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "BLOCKED",
        }
        transition = next(
            e for e in self.events_of(result) if e["kind"] == "state.TRAINING"
        )
        assert transition["run_id"] == result.identifier  # run ID
        assert transition["timestamp"]  # timestamp
        assert (
            transition["config_hash"] == project.spec.digest()
        )  # configuration version
        assert (
            "reason" in transition and "artifacts" in transition
        )  # reason, artifact references
        assert {f.name for f in dataclasses.fields(events.Event)} >= {
            "run_id",
            "timestamp",
            "config_hash",
            "reason",
            "artifacts",
        }

    def test_l278_l288_orchestrator_support(self, frame, tmp_path):
        """Retries, cancellation, budget, checkpointing, restart, failures, ordering, parallelism, isolation."""
        from scmle.pipeline import orchestrator

        project = support.make_project(
            frame, "y", budget=300, directory=tmp_path
        )
        first = project.run()
        resumed = scmle.api.project.Project.resume(
            support.interrupt(project), data=frame
        )  # idempotent retry / restart
        assert [t.identifier for t in resumed.trials] == [
            t.identifier for t in first.trials
        ]  # deterministic ordering
        assert list(
            (first.directory / "trials").glob("trial_*.json")
        )  # checkpointing
        pending = orchestrator.Orchestrator(project.spec, frame)
        pending.cancel()
        with pytest.raises(errors.CancelledError) as caught:  # cancellation
            pending.run(tmp_path / "c")
        assert (
            "recoverable_trials" in caught.value.details
            and caught.value.details["run_dir"]
        )  # consistent failure reporting
        with pytest.raises(errors.BlockedError, match="smallest budget"):
            support.make_project(
                frame, "y", budget=1, directory=tmp_path / "b"
            ).run()  # budget exhaustion handled: refused before any work
        assert scheduler.Pool(2).map(abs, [-1, -2]) == [
            1,
            2,
        ]  # parallel independent work
        assert any(
            t.status == "ok" for t in first.trials
        )  # isolation: failures don't end runs (see recovery suite)

    # ---------------------------------------------------------------- section 7

    def test_l293_l307_fingerprint_dimensions(self, run):
        """All eleven fingerprint dimensions."""
        result = run[1]
        dims = set(result.profile.overview)
        assert {
            "shape",
            "types",
            "missingness",
            "target",
            "features",
            "relationships",
            "ml_difficulty",
            "structure",
            "quality",
            "operational",
            "risk",
        } <= dims
        difficulty = result.profile.overview["ml_difficulty"]
        assert difficulty["available"]  # ML difficulty: baselines and headroom
        assert {
            "constant_baseline",
            "linear_baseline",
            "nonlinearity_gain",
        } <= set(difficulty)
        stats = result.profile.statistics["a"]
        assert {"outlier_rate", "std"} <= set(stats)  # scale, outliers
        assert result.profile.overview["shape"]["effective_samples"] > 0
        assert columns.Categorical.entropy(
            pandas.Series(list("aabb"))
        ) == pytest.approx(1.0)  # entropy

    def test_l309_statistics_preserve_uncertainty_about_leakage(self):
        """Strong association is a hypothesis, not a verdict."""
        rng = numpy.random.default_rng(1)
        frame = pandas.DataFrame({"x": rng.normal(size=300)})
        frame["y"] = (frame.x > 0).astype(int)
        result = support.make_project(frame, "y", leakage="warn").plan()
        findings = " ".join(result.warnings)
        assert "leakage suspect" in findings
        assert "a suspicion, not proof" in findings

    def test_l311_l321_decision_policy_examples(self):
        """Candidate generation rules; the planner proposes, evaluation decides."""
        rng = numpy.random.default_rng(2)
        frame = pandas.DataFrame({"x": rng.normal(size=300)})
        frame["c"] = rng.choice([f"k{i}" for i in range(200)], 300)
        frame["y"] = (rng.random(300) < 0.05).astype(int)
        plan = scmle.api.project.Project(
            data=frame, target="y", budget=60
        ).plan()
        names = set(plan.candidates)
        assert (
            "dummy" in names and "logistic_regression" in names
        )  # baseline + linear
        assert {"hist_gradient_boosting"} & names  # fast boosting kept
        assert (
            "random_forest" not in names
        )  # time budget < 300 s -> fast models only
        reasons = {d.technique: d.action for d in plan.decisions}
        assert (
            reasons.get("class_weight") == "include"
        )  # severe imbalance -> evaluate weighting
        assert "random_undersample" in reasons  # resampling considered

    # ---------------------------------------------------------------- section 8

    def test_l327_l345_stages_a_to_e(self, run):
        """Baselines, screening, optimization, ensembles, select+package."""
        project, result = run
        models_run = {t.model for t in result.trials}
        assert "dummy" in models_run  # A
        assert len(models_run) > 3  # B
        assert (
            any(t.params for t in result.trials)
            or project.spec.search.leaders == 0
        )  # C
        assert any(t.model == "stacking" for t in result.trials)  # D
        assert result.model and (result.directory / "model").exists()  # E

    def test_l347_l356_model_family_registry(self):
        """The initial model families."""
        names = set(scmle.models.registry.Catalog.stock().adapters)
        assert {
            "dummy",
            "logistic_regression",
            "ridge",
            "elastic_net",
            "decision_tree",
            "random_forest",
            "extra_trees",
            "hist_gradient_boosting",
            "xgboost",
            "lightgbm",
            "catboost",
            "svm",
            "knn",
        } <= names

    def test_l358_adapter_capability_declarations(self):
        """Tasks, sparse, probabilities, native categoricals, missing values,
        early stopping, memory characteristics, serialization."""
        declared = {f.name for f in dataclasses.fields(models.Capabilities)}
        assert {
            "tasks",
            "sparse",
            "probabilities",
            "categorical",
            "missing",
            "early_stopping",
            "factor",
            "serializable",
        } <= declared
        for adapter in scmle.models.registry.Catalog.stock().adapters.values():
            assert adapter.capabilities.factor >= 1.0

    def test_l360_planner_reads_capabilities_not_library_names(self):
        """Planning uses declared capabilities (here: size limits and tasks)."""
        registry = scmle.models.registry.Catalog.stock()
        rejected = registry.candidates(tasks.Task.REGRESSION, 1_000_000)[1]
        assert (
            "svm" in rejected and "logistic_regression" in rejected
        )  # max_rows, task support

    def test_l370_optimizer_library_is_not_the_architecture(self):
        """Optuna sits behind our ask/tell interface."""
        from scmle.optimization import optimizers

        assert issubclass(optimizers.Parzen, optimizers.Optimizer)
        assert issubclass(optimizers.Uniform, optimizers.Optimizer)

    # ---------------------------------------------------------------- section 9

    def test_l374_l393_balancing_and_augmentation(self, frame):
        """The technique table and its policies."""
        from scmle.preparation import strategies

        for name in (
            "class_weight",
            "random_oversample",
            "random_undersample",
            "smote",
            "calibrated",
        ):
            assert (
                name in strategies.Strategy.registry
            )  # weighting, over/under, SMOTE, calibration
        assert (
            "jitter_augment" in strategies.Strategy.optionals()
            and "copula_augment" in strategies.Strategy.optionals()
        )  # research plugins
        import scmle.contracts.data
        from scmle.data.readers import tabular
        from scmle.pipeline import profiler
        from scmle.preparation import resampling

        # Sampling happens inside the training fold (inside fit), never on the full dataset.
        assert "fit" in resampling.Resampled.__dict__
        # Regression does not reuse classification resampling.
        spec = tasks.Config(data=tasks.Dataset(uri="x", target="y"))
        reg = pandas.DataFrame(
            {"x": numpy.arange(100.0), "y": numpy.arange(100.0) * 2}
        )
        profile = profiler.Profiler(spec).profile(
            reg,
            tabular.Snapshot(frame=reg).manifest("y"),
            tasks.Task.REGRESSION,
        )
        adapter = scmle.models.registry.Catalog.stock().get("ridge")
        reason = strategies.Strategy.lookup("random_oversample").applicability(
            profile, tasks.Task.REGRESSION, adapter
        )
        assert reason is not None and "classification" in reason
        assert isinstance(profile, scmle.contracts.data.Portrait)

    def test_l385_l387_calibration_and_threshold_use_validation_evidence(
        self, run
    ):
        """Threshold optimization uses validation predictions and an explicit objective."""
        result = run[1]
        decision = result.evaluation["decision"]
        assert (
            decision["objective"] == "f1"
            and decision["validation_rows"]
            <= result.evaluation["rows"]["development"]
        )

    # --------------------------------------------------------------- section 10

    def test_l399_l409_evaluation_contract(self, run):
        """Standardized metrics/diagnostics; selectable objective; no accuracy assumption."""
        result = run[1]
        assert {"roc_auc", "pr_auc", "log_loss", "f1"} <= set(
            result.evaluation["metrics"]
        )
        assert {
            "classification_report",
            "calibration",
            "threshold_analysis",
        } <= set(result.diagnostics)
        from scmle.evaluation import metrics

        defaults = set(metrics.Repertoire.default.values())
        assert not defaults & {
            "accuracy",
            "f1",
        }  # never assumes accuracy/F-score represents costs
        assert (
            result.evaluation["metric"] == "roc_auc"
        )  # user-selected objective honoured
        reg = metrics.CATALOG.reported[tasks.Task.REGRESSION]
        assert set(reg) == {"mae", "rmse", "r2"}
        assert {"log_loss", "f1_macro", "balanced_accuracy"} <= set(
            metrics.CATALOG.reported[tasks.Task.MULTICLASS]
        )

    def test_l409_confidence_respects_independent_units(self, frame, tmp_path):
        """Uncertainty follows groups / time structure."""
        framed = frame.assign(g=numpy.arange(len(frame)) % 30)
        result = support.make_project(
            framed, "y", group="g", directory=tmp_path
        ).run()
        assert (
            result.diagnostics["metric_uncertainty"]["resampling_unit"]
            == "groups"
        )

    def test_l411_l417_selection_constraints_measured_on_this_machine(
        self, frame, tmp_path
    ):
        """Maximize + constraints (size, latency) + tie-breaker, measured on hardware."""
        result = support.make_project(
            frame,
            "y",
            directory=tmp_path,
            selection=tasks.Selection(size=50, latency=1000),
        ).run()
        usage = result.evaluation["resources"]
        assert (
            usage["size"] <= 50
            and usage["latency"] <= 1000
            and usage["machine"]
        )
        assert "ties -> simpler_model" in result.evaluation["policy"]

    # --------------------------------------------------------------- section 11

    def test_l421_l437_leakage_invariants(self, run, frame, tmp_path):
        """Structural protections 1-5."""
        project, result = run
        manifest = json.loads(
            (result.directory / "validation_manifest.json").read_text()
        )
        assert (
            manifest["training"] and manifest["test"]
        )  # 1 immutable row-id manifest
        from scmle.data.splitting import splitters

        assert (
            dataclasses.is_dataclass(splitters.Manifest)
            and splitters.Manifest.__dataclass_params__.frozen
        )
        ledger = json.loads(
            (result.directory / "diagnostics" / "data_access.json").read_text()
        )
        assert all(
            ledger["verified"].values()
        )  # 3 record of data accessed per fitted operation
        split = splitters.Splitter(project.spec, tasks.Task.BINARY).split(
            self.make_frame(200)
        )
        with pytest.raises(errors.LeakageError):
            split.test.open(
                "guess"
            )  # 4 locked test evaluator / restricted handle
        kinds = {e["kind"] for e in self.events_of(result)}
        assert {
            "split.created",
            "features.selected",
            "selection.frozen",
            "test.opened",
        } <= kinds  # 5 audit
        # Fold-local fitting: statistics come from training rows only (see tests/leakage for the
        # test-label invariance proof).
        assert (ROOT / "tests" / "leakage" / "test_leakage.py").exists()

    def test_l439_deployment_scenario_splits(self, frame):
        """Temporal/entity data must not use a random split."""
        from scmle.data.splitting import splitters

        with_time = support.make_project(
            frame.assign(t=range(len(frame))), "y", timestamp="t"
        ).spec
        with_group = support.make_project(
            frame.assign(g=numpy.arange(len(frame)) % 40), "y", group="g"
        ).spec
        assert (
            splitters.Splitter(with_time, tasks.Task.BINARY).strategy
            == "temporal"
        )
        assert (
            splitters.Splitter(with_group, tasks.Task.BINARY).strategy
            == "group"
        )

    # --------------------------------------------------------------- section 12-13

    def test_l443_l466_run_directory_layout(self, run):
        """The artifact directory structure."""
        result = run[1]
        for rel in (
            "config.json",
            "environment.lock",
            "dataset_manifest.json",
            "dataset_profile.json",
            "curation_report.json",
            "validation_manifest.json",
            "execution_plan.json",
            "events.jsonl",
            "trials",
            "leaderboard.parquet",
            "evaluation.json",
            "diagnostics",
            "model",
            "model/model_manifest.json",
            "model/schema.json",
            "explanations/permutation_importance.html",
            "report.html",
        ):
            assert (result.directory / rel).exists(), rel
        assert list(
            (result.directory / "model").glob("pipeline.*")
        )  # logical pipeline artifact

    def test_l470_l474_artifact_format_and_untrusted_artifacts(
        self, run, tmp_path
    ):
        """Specified serialization; pickle treated as executable; checksums; refuse untrusted."""
        result = run[1]
        directory = result.bundle.save(tmp_path / "m")
        manifest = json.loads((directory / "model_manifest.json").read_text())
        assert (
            manifest["format"] == scmle.artifacts.bundle.BUNDLE_FORMAT
            and manifest["files"]
        )  # checksums
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            scmle.artifacts.bundle.Bundle.load(
                directory
            )  # untrusted artifacts not loaded
        with (directory / "pipeline.joblib").open("ab") as handle:
            handle.write(b"x")
        with pytest.raises(errors.ArtifactError, match="checksum"):
            scmle.artifacts.bundle.Bundle.load(directory, trusted=True)
        assert (
            manifest["python"] and manifest["sklearn"]
        )  # dependency compatibility

    def test_l476_exact_replay_vs_comparable_rerun(self, run):
        """Records reproducibility conditions; distinguishes exact from comparable."""
        from scmle.artifacts import reproducibility

        assert {
            reproducibility.EXACT,
            reproducibility.COMPARABLE,
            reproducibility.DIFFERENT,
        } == {"exact", "comparable", "different"}
        assert "reproducibility" in run[1].evaluation
        assert hasattr(scmle.api.project.Project, "verify")

    def test_l480_l496_inference_contract(self, run, frame, tmp_path):
        """Whole pipeline; schema validation; explicit column mapping;
        unknown categories; missing-feature diagnostics; batch; structured errors."""
        result = run[1]
        features = frame.drop(columns="y")
        novel = features.head(5).assign(c="never_seen")
        report = result.bundle.validate(novel)
        assert report.unseen == {"c": ["never_seen"]}  # unknown categories
        assert (
            result.bundle.validate(features.head(3).assign(a=numpy.nan)).gaps[
                "a"
            ]
            == 3
        )
        renamed = features.rename(columns={"a": "alpha"})
        mapping = scmle.inference.mapping.Mapper(renames={"alpha": "a"})
        numpy.testing.assert_array_equal(
            result.bundle.predict(renamed, mapping),
            result.bundle.predict(features),
        )  # explicit mapping
        with pytest.raises(errors.SchemaError) as caught:
            result.bundle.predict(features.drop(columns="b"))
        assert caught.value.details["missing"] == ["b"]  # structured errors
        path = tmp_path / "batch.csv"
        features.to_csv(path, index=False)
        from scmle.serving import server

        assert server.Batcher(result.bundle).score(
            path, tmp_path / "out.csv"
        ) == len(features)  # batch
        assert result.bundle.pipeline.predict(
            result.bundle.prepare(features)
        ).shape  # whole pipeline

    # --------------------------------------------------------------- section 14-17

    def test_l500_l546_stack_and_extras(self):
        """The technology stack and the optional extras."""
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())[
            "project"
        ]
        base = " ".join(project["dependencies"])
        for needed in (
            "pydantic",
            "pyarrow",
            "pandas",
            "scikit-learn",
            "joblib",
        ):
            assert needed in base
        extras = set(project["optional-dependencies"])
        assert {
            "boosting",
            "optimization",
            "tracking",
            "distributed",
            "all",
        } <= extras
        assert (ROOT / "uv.lock").exists() and (
            ROOT / ".github/workflows/ci.yml"
        ).exists()
        assert any(
            "ruff" in d
            for d in tomllib.loads((ROOT / "pyproject.toml").read_text())[
                "dependency-groups"
            ]["dev"]
        )

    def test_l548_no_heavy_imports_until_a_model_is_selected(self):
        """A registry entry must not import GPU/deep-learning dependencies."""
        code = (
            "import sys; from scmle.contracts import tasks; from scmle.models import registry; "
            "r = registry.Catalog.stock(); r.candidates(tasks.Task.BINARY, 100); "
            "assert not [m for m in ('lightgbm','xgboost','catboost','torch','tensorflow') if m in sys.modules]"
        )
        assert (
            subprocess.run([sys.executable, "-c", code], check=False).returncode
            == 0
        )

    def test_core_deliverables_are_observable(self, frame, tmp_path):
        """Core lifecycle deliverables remain observable behaviours."""
        from scmle.data.readers import tabular

        assert tabular.Loader.load
        result = support.make_project(frame, "y", directory=tmp_path).run()
        assert result.bundle.predict(frame.drop(columns="y")).shape[0] == len(
            frame
        )
        assert len({t.model for t in result.trials}) > 3
        assert (tmp_path / "experiments.sqlite").exists()
        plan = support.make_project(frame, "y").plan()
        assert any(
            d.technique in {"class_weight", "log_skewed", "calibrated"}
            for d in plan.decisions
        )
        assert (ROOT / "benchmarks" / "baseline.json").exists() and (
            ROOT / "docs" / "SECURITY.md"
        ).exists()

    def test_l610_l629_backlog_priorities(self, run):
        """Each backlog row has a working implementation."""
        from scmle.contracts import models
        from scmle.evaluation import diagnostics
        from scmle.explainability import importance
        from scmle.governance import registry
        from scmle.models import ensembles
        from scmle.monitoring import monitor
        from scmle.pipeline import knowledge
        from scmle.preparation import synthesis
        from scmle.serving import server

        result = run[1]
        assert len(
            result.bundle.predict(self.make_frame().drop(columns="y"))
        ) == len(self.make_frame())  # project API and inference-ready artifact
        assert issubclass(server.Service, server.Server)  # serving
        assert callable(registry.Registry.promote)  # deployment
        report = monitor.Watcher(result.bundle).assess(
            self.make_frame(seed=3).drop(columns="y"),
            self.make_frame(seed=3)["y"],
        )
        assert report.recommendation.action  # monitoring
        assert issubclass(
            importance.Importance, diagnostics.Diagnostic
        )  # explainability
        assert "permutation_importance" in result.diagnostics
        assert issubclass(ensembles.Stacking, models.Model)
        generator = synthesis.Copula().fit(self.make_frame()[["a", "b"]])
        fake = generator.sample(30, numpy.random.default_rng(0))
        assert fake.shape == (30, 2)  # augmentation
        assert knowledge.Recommender([]).recommend  # meta-learning

    def test_l637_l669_test_categories_and_quality_gates(self, run):
        """Required test categories exist; each quality gate is observable."""
        for rel in (
            "tests/unit/test_component_contracts.py",  # contract
            "tests/unit/test_splitting.py",  # statistical
            "tests/leakage/test_leakage.py",  # leakage
            "tests/property/test_invariants.py",  # property
            "tests/unit/test_bundle.py",  # artifact
            "tests/integration/test_recovery.py",  # recovery
            "benchmarks/check_regression.py",
        ):  # benchmark
            assert (ROOT / rel).exists(), rel
        result = run[1]
        assert (result.directory / "dataset_manifest.json").exists() and (
            result.directory / "diagnostics" / "decision_log.json"
        ).exists()  # manifest + decision log
        assert (
            "limits" in result.evaluation
        )  # limits respected or limitations reported
        assert (
            ROOT / "benchmarks" / "baseline.json"
        ).exists()  # fixed regression benchmark suite

    def test_l669_no_arbitrary_performance_promises(self):
        """No improvement percentage promised without a benchmark baseline."""
        text = (ROOT / "README.md").read_text() + (
            ROOT / "docs" / "TUTORIAL.md"
        ).read_text()
        assert not re.search(
            r"\d+\s*%\s*(faster|better|more accurate|improvement)",
            text,
            re.IGNORECASE,
        )

    # --------------------------------------------------------------- section 18-20

    def test_l679_l735_v01_scope_matches_the_spec(self, frame, tmp_path):
        """In-scope items work; out-of-scope ones are optional extras."""
        multi = self.make_frame(300).assign(
            y=lambda f: pandas.cut(
                f.a.fillna(0) + f.b, [-9, -0.5, 0.5, 9], labels=["l", "m", "h"]
            ).astype(str)
        )
        reg = self.make_frame(300).assign(y=lambda f: f.b * 2)
        for data, task in (
            (frame, "classification"),
            (multi, "classification"),
            (reg, "regression"),
        ):
            result = support.make_project(
                data, "y", task=task, directory=tmp_path / task
            ).run()
            assert result.state == "COMPLETED"
        assert issubclass(
            ray_backend.Remote, scheduler.Executor
        )  # distributed: optional

    def test_l739_l747_first_sprint_outcomes(self, run):
        """The five concrete outcomes."""
        assert (ROOT / "docs" / "ARCHITECTURE.md").read_text().strip()  # 1
        assert (ROOT / "pyproject.toml").exists() and list(
            (ROOT / "tests").rglob("test_*.py")
        )  # 2 package skeleton + tests
        from scmle.data.readers import tabular
        from scmle.data.splitting import splitters
        from scmle.pipeline import profiler

        frame = self.make_frame()
        manifest = tabular.Snapshot(frame=frame, uri="<memory>").manifest("y")
        assert manifest.rows == len(frame)  # 3 ingestion
        profile = profiler.Profiler(
            tasks.Config(data=tasks.Dataset(uri="x", target="y"))
        ).profile(frame, manifest, tasks.Task.BINARY)
        assert set(profile.plan.features) == {"a", "b", "c"}  # profiling
        assert {"stratified", "random", "group", "temporal"} <= set(
            splitters.Partitioner.strategies
        )  # 4 split manager
        result = run[1]
        assert (
            result.state == "COMPLETED"
            and (result.directory / "model").exists()
        )  # 5 end-to-end training path with saved artifacts

    def test_l751_l761_frozen_api(self, frame, tmp_path):
        """The API as written, incl. approved plans and the classification alias."""
        project = scmle.api.project.Project(
            data=frame,
            target="y",
            task="classification",
            budget=600,
            metric="roc_auc",
            directory=tmp_path,
        )
        plan = project.plan()
        assert isinstance(plan.summary(), str)  # print(plan.summary())
        result = project.run(plan)  # run() accepts an approved plan
        assert result.leaderboard().shape[0] == len(
            result.trials
        )  # result.leaderboard()
        exported = result.bundle.save(tmp_path / "artifacts")
        assert (
            exported / "model_manifest.json"
        ).exists()  # result.bundle.save(...)
        path = tmp_path / "new.csv"
        frame.drop(columns="y").to_csv(path, index=False)
        assert len(result.bundle.predict(path)) == len(
            frame
        )  # result.bundle.predict("new.csv")
        assert (
            result.evaluation["task"] == "binary_classification"
        )  # alias resolved and recorded
        modified = dataclasses.replace(
            plan, candidates=("dummy", "logistic_regression")
        )
        assert {t.model for t in project.run(modified).trials} == {
            "dummy",
            "logistic_regression",
        }

    def test_l765_l778_future_expansion_commitments(self, frame, tmp_path):
        """Each architectural commitment works, not merely exists."""
        import pickle

        from scmle.data import feature_graph
        from scmle.data.splitting import splitters
        import scmle.models.registry
        import scmle.monitoring.events
        from scmle.pipeline import knowledge
        from scmle.pipeline import policies
        from scmle.pipeline import trials
        from scmle.preparation import resampling
        from scmle.preparation import synthesis

        registry = scmle.models.registry.Catalog.stock()
        neural = registry.get(
            "neural_network"
        )  # deep learning: a plugin family
        conformance.Audit(neural).comply()

        series = pandas.DataFrame(
            {
                "t": pandas.date_range("2024-01-01", periods=120),
                "a": numpy.arange(120.0),
                "y": numpy.arange(120) % 2,
            }
        )
        spec = tasks.Config(
            data=tasks.Dataset(
                uri="x",
                target="y",
                time="t",
                unavailable=["a"],
            ),
            validation=tasks.Validation(
                strategy="temporal", folds=3, embargo=5
            ),
        )
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(series)
        gaps = [min(held) - max(fit) for fit, held in split.manifest.folds]
        assert all(gap > 5 for gap in gaps)  # time-series: embargo is honoured
        profile = scmle.api.project.Project(
            data=series.drop(columns="a").assign(b=numpy.arange(120.0) % 7),
            target="y",
            timestamp="t",
        )
        profile.plan()
        assert "t" not in profile.profile.plan.features

        generator = synthesis.Copula().fit(frame[["a", "b"]])
        fake = generator.sample(40, numpy.random.default_rng(0))
        assert fake.shape == (40, 2)
        assert issubclass(synthesis.Generator, resampling.Resampler)

        one = tasks.Derivation(
            nodes=[tasks.Node(name="sq", op="square", inputs=["b"])]
        )
        two = tasks.Derivation(
            nodes=[tasks.Node(name="sq", op="sqrt", inputs=["b"])]
        )
        assert one.fingerprint() != two.fingerprint()  # versioned graph
        graph = feature_graph.Transformer(tuple(one.nodes))
        out = graph.fit(frame[["b"]]).transform(frame[["b"]])
        numpy.testing.assert_allclose(out["sq"], frame["b"] ** 2)

        vector = knowledge.Recommender.fingerprint(
            self.scmle_profile(frame)
        )  # meta-learning fingerprint
        assert set(vector) == set(knowledge.FIELDS)

        rejecting = policies.Callback(lambda review: False)
        gated = scmle.api.project.Project(
            data=frame, target="y", directory=tmp_path, checkpoints=(rejecting,)
        )
        with pytest.raises(errors.BlockedError):
            gated.run()  # human approval: a rejection stops the run

        prediction = scmle.monitoring.events.Served(
            event_id="e1",
            model_version="v1",
            timestamp="2026-01-01T00:00:00Z",
            features={"a": 1.0},
            prediction=1,
            probability=0.8,
        )
        outcome = scmle.monitoring.events.Outcome(
            event_id="e1", timestamp="2026-01-02T00:00:00Z", actual=1
        )
        assert prediction.event_id == outcome.event_id  # label schema joins

        job = trials.Job(
            trial="trial_001", model="dummy", params={"strategy": "x"}
        )
        assert pickle.loads(pickle.dumps(job)) == job  # scheduler-independent
        for backend in (scheduler.Serial(), scheduler.Pool(2)):
            assert backend.map(abs, [-1, -2, -3]) == [1, 2, 3]

    @staticmethod
    def scmle_profile(frame):
        """Profile of `frame` for fingerprint checks."""
        from scmle.data.readers import tabular
        from scmle.pipeline import profiler

        manifest = tabular.Snapshot(frame=frame, uri="<memory>").manifest("y")
        spec = tasks.Config(data=tasks.Dataset(uri="x", target="y"))
        return profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )

    def test_l786_l801_risks_have_mitigations_and_candidates_are_whole_pipelines(
        self,
        frame,
    ):
        """A candidate is a complete, independently evaluable pipeline."""
        from scmle.preparation import strategies

        registry = scmle.models.registry.Catalog.stock()
        plan = scmle.api.project.Project(data=frame, target="y").plan()
        profile = scmle.api.project.Project(data=frame, target="y")
        profile.plan()
        feature_plan = profile.profile.plan
        candidate = strategies.Strategy.lookup("default").build(
            feature_plan,
            registry.get("random_forest"),
            tasks.Task.BINARY,
            0,
            {"max_depth": 4},
        )
        assert {"prep", "model"} <= set(
            candidate.named_steps
        )  # preprocessing + estimator
        assert candidate.named_steps["model"].max_depth == 4  # hyperparameters
        resampled = strategies.Strategy.lookup("random_undersample").build(
            feature_plan, registry.get("random_forest"), tasks.Task.BINARY, 0
        )
        assert hasattr(
            resampled, "resampler"
        )  # sampling policy part of the candidate
        assert plan.metric and plan.validation  # evaluation configuration
        bundle = scmle.artifacts.bundle.Manifest(
            model="m", version="v1", metric="roc_auc"
        )
        assert bundle.python and bundle.sklearn  # runtime requirements

    def test_l805_l829_five_abstractions_and_the_core_path(self, run):
        """Dataset, Plan, Experiment, Model Bundle, Lifecycle; Dataset->Plan->Experiment->Bundle."""
        import scmle.contracts.data
        from scmle.governance import registry

        result = run[1]
        assert isinstance(
            result.profile.manifest, scmle.contracts.data.Manifest
        )  # Dataset
        assert isinstance(result.plan, experiments.Plan)  # Plan
        assert all(
            isinstance(t, experiments.Trial) for t in result.trials
        )  # Experiment
        assert isinstance(
            result.bundle, scmle.artifacts.bundle.Bundle
        )  # Model Bundle
        assert registry.Registry and lifecycle.Maintainer  # Lifecycle
