"""Public API: `Project(...).plan()`, `.run()`, `result.bundle.predict()`."""

import dataclasses
import logging
import pathlib
import threading
from typing import Any
from typing import Literal

import pandas

from scmle.api import estimation
from scmle.artifacts import reproducibility
from scmle.artifacts import results
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data.readers import interchange
from scmle.evaluation import parameter_estimation
from scmle.pipeline import policies
from scmle.pipeline import products
from scmle.pipeline.kinds import package
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds import rows
import scmle.pipeline.orchestrator
import scmle.pipeline.recommendations
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling

logger = logging.getLogger(__name__)

__all__ = [
    "Cancellable",
    "LeakagePolicy",
    "Modality",
    "Project",
    "ValidationStrategy",
]

ValidationStrategy = Literal[
    "auto",
    "stratified",
    "stratified_events",
    "multilabel_stratified",
    "treatment_stratified",
    "random",
    "group",
    "temporal",
    "rolling",
]
LeakagePolicy = Literal["warn", "block"]


class Cancellable:
    """A run a caller can stop through one shared cancellation event.

    `Project`, `Modality` and `non_tabular.Modeler` each hold the flag of
    the run they drive, so cancelling any of them sets the one flag the
    engine checks between trials; none of them forwards the request.

    Attributes:
        flag: The cooperative cancellation event the engine run reads.
    """

    flag: threading.Event

    @property
    def cancelled(self) -> bool:
        """Whether cancellation was requested."""
        return self.flag.is_set()

    def cancel(self) -> None:
        """Requests cooperative cancellation of the run and its package."""
        logger.info("cancellation requested")
        self.flag.set()


@dataclasses.dataclass(eq=False, repr=False, kw_only=True)
class Definition:
    """What a project declares: its data, task, controls and outputs.

    `Project` takes these as its keyword-only constructor arguments, so a
    call names every one (`Project(data=frame, target="y")`). An inconsistent
    configuration raises pydantic's `ValidationError` when the project builds
    its specification.

    Attributes:
        data: Supported tabular path (CSV/TSV, JSON/JSONL, Excel, Parquet or
            Feather), or an in-memory table: pandas DataFrame, pyarrow
            Table, Polars frame, or anything implementing the Arrow stream
            protocol.
        target: Name of the target column, or for `multilabel` and
            `multioutput` tasks the list of all target columns.
        task: `auto`, `classification` (resolved from the target),
            `regression`, an explicit `binary_classification` or
            `multiclass_classification`, or one of `survival`, `ordinal`,
            `ranking`, `multilabel`, `multioutput`, `forecast` and
            `uplift`.
        metric: Primary metric; defaults per task.
        budget: Wall-clock budget in seconds.
        modality: Dataset family; a file needs a registered `kinds.Kind`.
        workers: Concurrent trial processes (1 = sequential).
        enforcement: `hard` supervises every trial in its own process and
            kills it past the time or memory limit; `cooperative` only stops
            new trials from starting (and allows in-process hooks).
        executor: `process` (default) or `ray`.
        address: Ray cluster to join (a local runtime if None).
        limit: Hard memory cap per trial, in GB.
        identifiers: Identifier columns excluded from features.
        group: Entity column that must not straddle splits.
        timestamp: Column ordering rows in time.
        cutoff: The prediction time, ISO 8601 text such as `2020-01-01`:
            a date column with values after it was not known when the
            prediction is made, and the leakage screen blocks it.
        known: Column to when it becomes known: `prediction` (by the time
            the prediction is made, as an unlisted column is taken to be) or
            `outcome` (only once the outcome is). The leakage screen blocks
            a feature declared `outcome`.
        temporal: Also let the model use the time column as a feature
            (off by default; models must extrapolate in time).
        excluded: Other columns to ignore.
        unavailable: Columns known only after the outcome
            (excluded; the feature-availability contract).
        delays: Columns whose value is known only that many rows
            after the row it describes; the model sees the value from that
            many rows earlier (needs `timestamp`).
        weight: Numeric column of per-row training weights (never a
            feature; not needed at prediction time; test metrics are also
            reported weighted).
        event: For `task="survival"`, the 0/1 column saying whether
            the event was observed (1) or the row was censored (0); the
            target is the time to the event or to censoring.
        query: For `task="ranking"`, the column identifying each
            row's query; the target is the relevance grade.
        memory: Largest in-memory size of the dataset, in GB; a bigger
            Parquet / CSV file is streamed (see `Dataset`).
        training: `sample` or `stream` for a streamed file.
        treatment: For `task="uplift"`, the 0/1 column saying whether
            a row was treated; the target is the outcome.
        horizon: For `task="forecast"`, how many steps ahead to predict
            (needs `timestamp`; `target` is the series value).
        period: Rows per season of a forecast series.
        lags: Lags of the value used as features (default 1, 2, 3
            and 7).
        windows: Rolling-window sizes (default 3 and 7).
        calendar: Date parts of the time column to add.
        encoding: `tfidf` (default) or `embedding` for free-text
            columns (needs the `embeddings` extra; falls back to TF-IDF with
            a warning when unavailable).
        model: Sentence-embedding model for `embedding`.
        order: For `task="ordinal"`, the target's labels from lowest
            to highest.
        unlabeled: What to do with rows whose target is missing: `block`
            (default), `ignore`, or `pseudo_label` (classification; used
            only if it wins in cross-validation).
        reference: Path of a recent sample of the population the model will
            serve; the development rows are compared with it.
        confidence: Smallest probability trusted as a label.
        constraints: Numeric feature to +1 / -1: predictions must
            never fall / rise as the feature grows (binary classification
            and regression).
        rows: Rows dropped between training and validation windows
            in temporal validation.
        span: Rolling validation: rows in each validation window.
        window: Rolling validation: rows in each training window (all
            earlier rows when omitted).
        entities: Temporal and rolling validation with `group`:
            `known` (default) forecasts the entities trained on, so an
            entity's past trains and its future is held out; `unseen`
            predicts new entities and keeps each on one side of every split.
        validation: Split strategy or `auto`.
        folds: Cross-validation folds.
        holdout: Share of rows locked away for the final test.
        seed: Random seed.
        search: Hyperparameter search settings; defaults to a small pruned
            random search. Use `Search(leaders=0)` to disable tuning.
        strategies: Which data strategies to evaluate; defaults to all. Use
            `Strategies(leaders=0)` to disable.
        models: Model names and families to exclude.
        ensemble: Stacking settings; `Stacking(size=0)` disables.
        graph: Declarative derived features (row-wise, fitted and
            time-series operations), versioned with the configuration.
        selection: Serving constraints (max model size, p95 latency).
        decision: Threshold optimization for binary tasks (objective f1,
            accuracy, balanced_accuracy or an explicit cost).
        fairness: The sensitive columns the fairness audit compares, their
            privileged groups, an optional AIF360 mitigation and the
            fairness gate variables.
        assurance: The holistic suite's opt-in groups and their budgets,
            the release gate variables, the declared gate opt-outs and the
            suite's share of the budget; on by default.
        problem: The decision, the population and the scores the model must
            reach on the locked rows (checked after the one test release).
        estimand: Explicit population quantity for a separate parameter
            estimation evidence track. It does not affect model selection.
        policy: Explicit likelihood, covariance, missingness, and
            uncertainty policy for parameter estimation.
        leakage: `warn` or `block` on leakage hypotheses.
        charter: Path of an analysis charter (`scmle charter init`). When
            given, the development rows are split into exploration rows and
            a sealed confirmation set the exploration steps cannot read; the
            charter is checked before any profiling.
        attestations: JSON file of per-column attestations that a
            strong predictor flagged by the leakage screen is legitimate.
            Used only with `charter`; each counts only for that charter and
            while valid, and is recorded in the ledger at tier `attested`.
        mode: The ledger mode of a charter run (`off`, `decisions`,
            `promotion` or `full`, the default): how much of the project
            shares one error budget (`scmle.pipeline.stages.modes`).
        home: The ledger home, which keeps each dataset's budget across
            runs and output folders (`scmle.assurance.ledger.home`); None
            reads `$SCMLE_LEDGER_HOME`, else a per-user folder.
        baseline: Used with `charter` on a binary task whose charter
            has a cost model: the 0/1 decisions of the current process. It
            is never a feature. A rule is frozen on the exploration rows and
            the claim that it beats the current process over the cost range
            is registered in the ledger and tested once on the confirmation
            set (`baseline_report.json`).
        subject: `frozen_rule` (default) or `selected_model`; the
            latter defers the opening of the confirmation set until the
            model selection is frozen and tests the selected model against
            the current process instead of the logistic rule.
        draft: The `framing_draft.json` written by `scmle frame` for
            the charter; a claim that depends on an LLM-filled field of an
            unsigned charter stays `unverified`.
        propensity: With `action`, the recorded
            probability of action 1; never a feature. It enables the
            off-policy value of the frozen rule (`policy_value.json`).
        action: With a charter decision block, the 0/1 action
            the current process logged; never a feature.
        ingest: Path of an ingest plan (JSON); needs a charter with an
            `ingest` block. Features are synthesized through the as-of views
            of the ingest plan's database before the data are split.
        checkpoints: Approval gates after planning and selection (the latter
            fires before the test set is opened).
        directory: Parent directory for run directories.
    """

    data: Any
    target: str | list[str]
    task: tasks.TaskRequest = "auto"
    metric: str | None = None
    budget: int = 1800
    modality: tasks.DatasetModality = "tabular"
    workers: int = 1
    enforcement: Literal["hard", "cooperative"] = "hard"
    executor: Literal["process", "ray"] = "process"
    address: str | None = None
    limit: float = 8.0
    identifiers: list[str] | None = None
    group: str | None = None
    timestamp: str | None = None
    cutoff: str | None = None
    known: dict[str, Literal["prediction", "outcome"]] | None = None
    temporal: bool = False
    excluded: list[str] | None = None
    unavailable: list[str] | None = None
    delays: dict[str, int] | None = None
    weight: str | None = None
    event: str | None = None
    query: str | None = None
    memory: float | None = None
    training: Literal["sample", "stream"] = "sample"
    treatment: str | None = None
    horizon: int | None = None
    period: int | None = None
    lags: list[int] | None = None
    windows: list[int] | None = None
    calendar: list[str] | None = None
    encoding: Literal["tfidf", "embedding"] = "tfidf"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    order: list[str | int] | None = None
    unlabeled: Literal["block", "ignore", "pseudo_label"] = "block"
    reference: str | None = None
    confidence: float = 0.9
    constraints: dict[str, int] | None = None
    rows: int = 0
    span: int | None = None
    window: int | None = None
    entities: Literal["known", "unseen"] = "known"
    validation: ValidationStrategy = "auto"
    folds: int = 5
    holdout: float = 0.2
    seed: int = 42
    search: tasks.Search | None = None
    strategies: tasks.Strategies | None = None
    models: tasks.Candidates | None = None
    ensemble: tasks.Stacking | None = None
    graph: tasks.Derivation | None = None
    selection: tasks.Selection | None = None
    decision: tasks.Threshold | None = None
    fairness: tasks.Fairness | None = None
    assurance: tasks.Assurance | None = None
    problem: tasks.Problem | None = None
    estimand: parameter_estimation.Estimand | None = None
    policy: parameter_estimation.Config | None = None
    leakage: LeakagePolicy = "warn"
    charter: str | pathlib.Path | None = None
    attestations: str | pathlib.Path | None = None
    mode: Literal["off", "decisions", "promotion", "full"] = "full"
    home: str | pathlib.Path | None = None
    baseline: str | None = None
    subject: Literal["frozen_rule", "selected_model"] = "frozen_rule"
    draft: str | pathlib.Path | None = None
    propensity: str | None = None
    action: str | None = None
    ingest: str | pathlib.Path | None = None
    checkpoints: tuple[policies.Reviewer, ...] = ()
    directory: str | pathlib.Path = "runs"

    def describe(self, frame: pandas.DataFrame | None) -> tasks.Dataset:
        """Builds the dataset section of a project's specification.

        Args:
            frame: The declared data as a pandas frame, or None for a path.

        Returns:
            The dataset declaration, with omitted lists and mappings empty.
        """
        return tasks.Dataset(
            uri="<in-memory>" if frame is not None else str(self.data),
            target=self.target
            if isinstance(self.target, str)
            else self.target[0],
            modality=self.modality,
            targets=[] if isinstance(self.target, str) else list(self.target),
            identifiers=self.identifiers or [],
            group=self.group,
            time=self.timestamp,
            cutoff=self.cutoff,
            known=self.known or {},
            temporal=self.temporal,
            excluded=self.excluded or [],
            unavailable=self.unavailable or [],
            delays=self.delays or {},
            weight=self.weight,
            event=self.event,
            query=self.query,
            memory=self.memory,
            training=self.training,
            treatment=self.treatment,
            horizon=self.horizon,
            period=self.period,
            lags=self.lags or [],
            windows=self.windows or [],
            calendar=self.calendar or [],
            encoding=self.encoding,
            embedder=self.model,
            order=self.order or [],
            unlabeled=self.unlabeled,
            reference=self.reference,
            confidence=self.confidence,
            monotonic=self.constraints or {},
            baseline=self.baseline,
            comparator=self.subject,
            propensity=self.propensity,
            action=self.action,
            ingest=None if self.ingest is None else str(self.ingest),
            draft=(None if self.draft is None else str(self.draft)),
        )


@dataclasses.dataclass(eq=False, repr=False, kw_only=True)
class Project(Definition, Cancellable):
    """A declarative ML project over a tabular dataset.

    The constructor takes the attributes of `Definition` as its arguments.

    Attributes:
        spec: The full project specification.
        declaration: The parameter-estimation declaration (`estimand` and
            `policy`).
        orchestrator: The orchestrator that executes the project.
        flag: The orchestrator's cancellation event (`Cancellable`).
        profile: The dataset profile, once `plan` has run.
    """

    def __post_init__(self) -> None:
        """Builds the specification and the orchestrator.

        Raises:
            ConfigError: If only one of `estimand` and `policy` is
                given.
        """
        frame = (
            interchange.Table(data=self.data).frame()
            if interchange.Table(data=self.data).tabular()
            else None
        )
        self.spec = self.configure(frame)
        self.directory = pathlib.Path(self.directory)
        self.declaration = estimation.Declaration(
            estimand=self.estimand, policy=self.policy
        )
        self.orchestrator = scmle.pipeline.orchestrator.Orchestrator(
            self.spec, frame, checkpoints=self.checkpoints
        )
        self.orchestrator.tracking = self.directory / "experiments.sqlite"
        self.flag = self.orchestrator.event
        self.profile: scmle.contracts.data.Portrait | None = None

    def configure(self, frame: pandas.DataFrame | None) -> tasks.Config:
        """Builds a project's full specification from its declaration.

        Args:
            frame: The declared data as a pandas frame, or None for a path.

        Returns:
            The specification, with each omitted settings block at its default.
        """
        return tasks.Config(
            data=self.describe(frame),
            task=self.task,
            metric=self.metric,
            validation=tasks.Validation(
                strategy=self.validation,
                embargo=self.rows,
                horizon=self.span,
                window=self.window,
                entities=self.entities,
                folds=self.folds,
                test=self.holdout,
                seed=self.seed,
            ),
            resources=tasks.Resources(
                budget=self.budget,
                workers=self.workers,
                enforcement=self.enforcement,
                executor=self.executor,
                cluster=self.address,
                memory=self.limit,
            ),
            search=self.search or tasks.Search(),
            strategies=self.strategies or tasks.Strategies(),
            models=self.models or tasks.Candidates(),
            ensemble=self.ensemble or tasks.Stacking(),
            derivation=self.graph or tasks.Derivation(),
            selection=self.selection or tasks.Selection(),
            decision=self.decision or tasks.Threshold(),
            fairness=self.fairness or tasks.Fairness(),
            assurance=self.assurance or tasks.Assurance(),
            problem=self.problem or tasks.Problem(),
            leakage=self.leakage,
            charter=None if self.charter is None else str(self.charter),
            attestations=(
                None if self.attestations is None else str(self.attestations)
            ),
            mode=self.mode,
            home=None if self.home is None else str(self.home),
        )

    def plan(self) -> experiments.Plan:
        """Analyzes the data and proposes a workflow; trains nothing.

        Returns:
            The proposed experiment plan. The dataset profile is kept as
            `profile`.
        """
        board = self.orchestrator.prepare()
        try:
            self.profile = board.get(profiling.Partition).profile
            made = board.get(planning.Blueprint)
        finally:
            board.close()
        return products.Product.require(made.plan, "plan")

    def recommendations(
        self,
    ) -> tuple[scmle.pipeline.recommendations.Recommendation, ...]:
        """Advice about the data and specification, from the profile.

        Returns:
            Recommendations for the user (never applied automatically).
        """
        board = self.orchestrator.prepare()
        try:
            return board.get(planning.Blueprint).recommendations
        finally:
            board.close()

    def run(self, plan: experiments.Plan | None = None) -> results.Run:
        """Executes the workflow.

        If an estimand and policy were declared, the parameter estimation runs
        before the workflow and its evidence is bound to the result after it.
        A refused estimate stops the run before anything is trained, and
        why it was refused is written to
        `output_dir/parameter_estimation_refusal.json`.

        Args:
            plan: An approved or modified plan restricting candidates.

        Returns:
            The completed run.

        Raises:
            ConfigError: If the declared estimate is refused for its
                configuration (see `estimate`).
            DataError: If it is refused for the data.
        """
        estimated = None
        if self.declaration.enabled:
            try:
                estimated = self.estimate()
            except estimation.REFUSALS as error:
                self.declaration.refuse(self.directory, error)
                raise
        result = self.orchestrator.run(
            self.directory,
            plan,
            declaration=self.declaration.encode(),
        )
        if estimated is not None:
            estimation.Binding(run=result, estimation=estimated).persist()
        return result

    def estimate(
        self, artifact_directory: str | pathlib.Path | None = None
    ) -> parameter_estimation.Estimation:
        """Estimates declared parameters without changing model selection.

        The estimation track is intentionally separate from the model selection
        track. It only runs when both scientific declarations are present, and
        it fails before fitting when the dataset or declaration is incompatible.

        Args:
            artifact_directory: Optional directory in which to write
                ``parameter_estimation.json``, or, when the estimate is
                refused, ``parameter_estimation_refusal.json`` with why.

        Returns:
            The declared parameter estimates and uncertainty evidence.

        Raises:
            ConfigError: If the estimand or policy is undeclared. A modality
                or treatment-column mismatch raises it from
                `estimation.Track.estimate`, and missing columns or values
                raise `DataError` from there.
        """
        track = estimation.Track.of(self.orchestrator, self.declaration)
        try:
            return track.estimate(artifact_directory)
        except estimation.REFUSALS as error:
            if artifact_directory is not None:
                self.declaration.refuse(artifact_directory, error)
            raise

    @classmethod
    def resume(
        cls,
        run_directory: str | pathlib.Path,
        data: pandas.DataFrame | None = None,
        checkpoints: tuple[policies.Reviewer, ...] = (),
    ) -> results.Run:
        """Continues an interrupted run from its saved configuration.

        Completed trials are reused; the rest are computed. The saved
        configuration and parameter-estimation declaration must be intact and
        match (`ArtifactError` or `ConfigError` otherwise), and a run that
        already completed cannot be resumed. A run whose test set was opened,
        or that has no intact custody journal beside its directory, is
        refused (`BlockedError`) whatever its files say, and a gate a
        checkpoint rejected stays rejected until one of `checkpoints`
        approves it.

        Args:
            run_directory: Directory of a cancelled, failed or crashed run.
            data: The original in-memory data, required only if the project was
                created from a DataFrame rather than a file.
            checkpoints: Approval gates consulted after the stages in their
                own `gates`, as for `Project`.

        Returns:
            The completed run.
        """
        run_path = pathlib.Path(run_directory)
        orchestrator = scmle.pipeline.orchestrator.Orchestrator.reload(
            run_path, frame=data, checkpoints=checkpoints
        )
        declaration = estimation.Envelope.unwrap(
            run_path, orchestrator.spec.digest()
        ).restore()
        estimated = None
        if declaration.enabled:
            estimated = estimation.Track.of(
                orchestrator, declaration
            ).estimate()
        result = orchestrator.resume(run_path)
        if estimated is not None:
            estimation.Binding(run=result, estimation=estimated).persist()
        return result

    @classmethod
    def verify(
        cls,
        run_directory: str | pathlib.Path,
        data: pandas.DataFrame | None = None,
        output_dir: str | pathlib.Path | None = None,
    ) -> reproducibility.Comparison:
        """Re-executes a finished run's configuration and compares the runs.

        Args:
            run_directory: A completed run directory.
            data: The original in-memory data, if the run used a DataFrame.
            output_dir: Parent directory for the rerun's new run directory
                (default: the original run's parent directory).

        Returns:
            A verdict whose level is `exact`, `comparable` or `different`.
        """
        original = pathlib.Path(run_directory)
        orchestrator = scmle.pipeline.orchestrator.Orchestrator.reload(
            original, frame=data
        )
        declaration = estimation.Envelope.unwrap(
            original, orchestrator.spec.digest()
        ).restore()
        estimated = None
        if declaration.enabled:
            estimated = estimation.Track.of(
                orchestrator, declaration
            ).estimate()
        rerun = orchestrator.run(
            output_dir or original.parent,
            declaration=declaration.encode(),
        )
        if estimated is not None:
            estimation.Binding(run=rerun, estimation=estimated).persist()
        return reproducibility.Comparison.judge(
            reproducibility.Facts.read(original),
            reproducibility.Facts.read(rerun.directory),
        )


class Modality(Cancellable):
    """Trains a typed non-tabular dataset on the shared engine and packages it.

    It takes an in-memory `kinds.prepared.Preparer` (one of
    `kinds.preparers`, or a caller's own) and, like `non_tabular.Modeler`,
    needs ``experimental_opt_in=True``. `train` runs its rows through the
    shared stages; `run` also seals the run as a signed modality package
    and loads it back verified. A caller's preparer trains only under a
    built-in modality with a registered kind: an extension family
    (`modalities.Bespoke`) has no kind and is refused by name, never run
    under another kind's records; `Curator` still curates it.

    Attributes:
        adapter: The preparer holding the samples.
        key: Key that signs the package.
        directory: Directory for the engine run (`engine`) and the package
            (`model`).
        seed: Seed of the split and the model.
        manifest: The dataset's identity and governance contract, if any.
        project: The engine project of the latest `train`, or None.
        flag: The cancellation event, shared with the engine project.
    """

    def __init__(
        self,
        adapter: prepared.Preparer,
        key: str | bytes,
        *,
        experimental_opt_in: bool = False,
        directory: str | pathlib.Path = "runs",
        seed: int = 42,
        manifest: scmle.contracts.data.Passport | None = None,
    ) -> None:
        """Defines an experimental modality run.

        Args:
            adapter: Preparer that owns modality validation and features.
            key: Non-empty key that signs the package.
            experimental_opt_in: Must be True to acknowledge the
                experimental status (`kinds.prepared.Preparer.consent`).
            directory: Directory for the engine run and the package (its
                `model` subdirectory, which must not already exist).
            seed: Deterministic split and model seed.
            manifest: Identity and governance contract of the dataset; a
                run refuses one whose modality, content digest or sample
                count is not the adapter's.

        Raises:
            UnsupportedError: If the opt-in is not given.
            KindError: If the adapter is not a `Preparer` or the seed or
                opt-in has the wrong type.
            InputError: If the signing key is empty.
        """
        if not isinstance(adapter, prepared.Preparer):
            raise errors.KindError("adapter must be a Preparer")
        prepared.Preparer.consent(experimental_opt_in, adapter.modality.value)
        prepared.Preparer.vet(key, seed)
        self.adapter = adapter
        self.key = key
        self.directory = pathlib.Path(directory)
        self.seed = seed
        self.manifest = manifest
        self.project: Project | None = None
        self.flag = threading.Event()

    @property
    def destination(self) -> pathlib.Path:
        """The signed modality package location (`model`)."""
        return self.directory / "model"

    def train(self, budget: int = 60) -> results.Run:
        """Trains the adapter's rows on the shared engine (`prepared`).

        Args:
            budget: Wall-clock budget in seconds.

        Returns:
            The run, declared under the kind of the adapter's modality.

        Raises:
            CancelledError: If cancellation was requested before the run.
            InputError: If the manifest does not describe the adapter's
                dataset, the adapter's curation has an unresolved blocking
                finding (`dossier.Curator.screen`), or `directory` is a file.
            UnsupportedError: If no kind is registered for the modality,
                as for every extension (`modalities.Bespoke`) modality;
                checked before curation runs.
        """
        self.abort()
        if self.directory.exists() and not self.directory.is_dir():
            raise errors.InputError("directory must be a directory")
        if self.manifest is not None:
            self.manifest.conform(
                self.adapter.modality.value,
                self.adapter.digest,
                len(self.adapter.samples),
            )
        modality = prepared.Preparer.resolve(self.adapter.modality.value)
        self.adapter.screen()
        table = prepared.Table.tabulate(self.adapter)
        self.project = Project(
            data=table.frame,
            target=prepared.TARGET,
            budget=budget,
            modality=modality,
            group=rows.KEY,
            models=table.admit(),
            seed=self.seed,
            directory=self.directory / "engine",
        )
        # The engine run stops on this modality's flag, not its own.
        self.project.orchestrator.event = self.project.flag = self.flag
        return self.project.run()

    def run(self, budget: int = 60) -> package.Model:
        """Trains, seals the signed package and loads it back verified.

        Args:
            budget: Wall-clock budget of the engine run in seconds.

        Returns:
            The verified package, which predicts from raw samples.

        Raises:
            CancelledError: If cancellation was requested before the run
                or before the package is written.
            InputError: If `train` refuses the adapter or the package
                directory already exists.
        """
        trained = self.train(budget)
        self.abort()
        package.Package.seal(trained, self.adapter, self.destination, self.key)
        return package.Model.load(self.adapter, self.destination, self.key)

    def abort(self) -> None:
        """Raises if cancellation was requested.

        Raises:
            CancelledError: If `cancel` was called.
        """
        if self.cancelled:
            raise errors.CancelledError(
                "modality run cancelled before publication",
                {"modality": self.adapter.modality.value},
            )
