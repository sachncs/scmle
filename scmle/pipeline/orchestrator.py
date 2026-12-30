"""Orchestrator: runs the stage sequence under the state machine.

Stages (state machine): VALIDATING -> PROFILING -> PLANNING -> TRAINING ->
SELECTING -> TESTING -> PACKAGING -> COMPLETED, with FAILED / CANCELLED /
BLOCKED as exits. Every transition emits an event, finished trials are
checkpointed to disk as they complete, each finished stage leaves a record
and a completed run its marker (`archive`).
"""

import functools
import hashlib
from importlib import metadata
import json
import logging
import pathlib
import threading
from typing import Any
from typing import Self

import pandas

from scmle.artifacts import results
import scmle.artifacts.store
from scmle.assurance.custody import journal
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import events
from scmle.contracts import experiments
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import selection
import scmle.models.registry
from scmle.pipeline import archive
from scmle.pipeline import engine
from scmle.pipeline import policies
from scmle.pipeline import products
from scmle.pipeline import services
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import packaging
import scmle.pipeline.stages.interface
import scmle.pipeline.stages.planning
from scmle.runtime import logs
from scmle.runtime import state
import scmle.runtime.engine
from scmle.storage import stores

logger = logging.getLogger(__name__)


class Conductor:
    """The orchestrator's services, approval gates and run bookkeeping.

    Attributes:
        spec: Project specification.
        frame: In-memory dataset, or None to read `spec.data.uri`.
        registry: Model registry.
        policy: Selection policy.
        stages: Stage sequence, each non-stock stage confined.
        pipeline: Stage runner over `stages`.
        tracker: Experiment store, or None for a SQLite database next to
            the run directories.
        checkpoints: Approval gates.
        capabilities: Explicit capability declarations, or None.
        tracking: Where an existing tracking database is, or None.
        event: Cooperative cancellation flag.
    """

    def __init__(
        self,
        spec: tasks.Config,
        frame: pandas.DataFrame | None = None,
        registry: scmle.models.registry.Catalog | None = None,
        policy: selection.Selector | None = None,
        stages: tuple[scmle.pipeline.stages.interface.Stage, ...] | None = None,
        tracker: stores.Store | None = None,
        checkpoints: tuple[policies.Reviewer, ...] = (),
        capabilities: capabilities.Registry | None = None,
    ) -> None:
        """Initializes the orchestrator.

        Args:
            spec: Project specification.
            frame: In-memory dataset, if not read from `spec.data.uri`.
            registry: Model registry; defaults to the built-in adapters plus
                every installed plugin that passes the conformance suite.
            policy: Selection policy; defaults to `Averager` (best mean
                cross-validation score with the configured tie rule).
            stages: Stage sequence; defaults to the standard workflow. Any
                stage that is not a stock stage runs `Confined` (`confine`).
            checkpoints: Approval gates, each consulted after the stages in
                its own `gates` (planning and selection by default); any
                rejection blocks the run.
            tracker: Experiment store; defaults to a SQLite database next to
                the run directories.
            capabilities: Explicit capability declarations; defaults
                to the built-in tabular beta registry.
        """
        self.spec = spec
        self.frame = frame
        if registry is None:
            registry = scmle.models.registry.Catalog.stock()
            registry.load()
        self.registry = registry
        self.policy = policy or selection.Averager(spec.selection)
        self.stages = scmle.runtime.engine.CLASSES.order(
            self.confine(stages or defaults.Confined.sequence())
        )
        self.pipeline = engine.Pipeline(self.stages)
        self.tracker = tracker
        self.checkpoints = checkpoints
        self.capabilities = capabilities
        self.tracking: pathlib.Path | None = None
        self.event = threading.Event()

    def cancel(self) -> None:
        """Requests cooperative cancellation of a running workflow."""
        self.event.set()

    def start(
        self,
        store: scmle.artifacts.store.Workspace | None = None,
        log: events.Log | None = None,
        plan: experiments.Plan | None = None,
        **fields: Any,
    ) -> engine.Board:
        """Creates a run's board wired with this orchestrator's services.

        Args:
            store: Run directory, or None for a side-effect-free preview.
            log: Event log, or None for a preview.
            plan: Plan restricting which models may be considered.
            **fields: Further services (`services.Services.start`), such
                as `started`.

        Returns:
            A fresh board.
        """
        return engine.Board.start(
            services.Services.start(
                self.spec,
                self.registry,
                self.policy,
                store=store,
                capabilities=self.capabilities,
                log=log,
                plan=plan,
                event=self.event,
                frame=self.frame,
                **fields,
            )
        )

    def consult(self, gate: state.Progress, board: engine.Board) -> None:
        """Asks every checkpoint registered for `gate` and audits the verdicts.

        Args:
            gate: The state of the stage that just completed.
            board: The run's board, used to build each review and to record
                the verdict.

        A gate the run's custody journal records as rejected stays rejected
        until a checkpoint of this orchestrator approves it, so resuming
        without the checkpoint, or after deleting `events.jsonl`, does not
        lift a rejection.

        Raises:
            BlockedError: If any checkpoint rejects, or the gate was rejected
                before and no checkpoint here reviews it.
        """
        record = journal.Journal.locate(board.services.workspace.directory)
        reviewers = [c for c in self.checkpoints if gate in c.gates]
        earlier = record.rejected().get(gate.value)
        if earlier is not None and not reviewers:
            raise errors.BlockedError(
                f"{gate.value} was rejected by {earlier}; resume with a "
                "checkpoint that reviews it"
            )
        for checkpoint in reviewers:
            verdict = checkpoint.review(policies.Review.describe(gate, board))
            board.journal.emit(
                f"policy.{'approved' if verdict.approved else 'rejected'}",
                verdict.reason,
                data={"gate": gate.value, "reviewer": verdict.reviewer},
            )
            record.decide(
                gate.value, verdict.approved, verdict.reviewer, verdict.reason
            )
            if not verdict.approved:
                raise errors.BlockedError(
                    f"{gate.value} not approved by {verdict.reviewer}: "
                    f"{verdict.reason or 'no reason given'}"
                )

    @staticmethod
    def lock() -> str:
        """Lists installed distributions as sorted `name==version` lines.

        Returns:
            One `name==version` line per installed distribution, sorted and
            joined with newlines.
        """
        pins = {
            f"{d.metadata['Name']}=={d.version}"
            for d in metadata.distributions()
        }
        return "\n".join(sorted(pins))

    @staticmethod
    def confine(
        stages: tuple[scmle.pipeline.stages.interface.Stage, ...],
    ) -> tuple[scmle.pipeline.stages.interface.Stage, ...]:
        """Confines every stage that is not a stock stage, as enrolled ones are.

        Only the stock stages of the standard workflow
        (`defaults.Confined.sequence`), of exactly their own class, keep the
        raw locked test set: the reservation mints its token and the final
        evaluation opens it. Any other stage, a subclass of a stock stage
        included, runs with the locked set sealed (`defaults.Confined.enrol`),
        so a stage passed here directly cannot mint, bind or open it either.

        Args:
            stages: The stage sequence the orchestrator was given.

        Returns:
            The same stages, in the same order, each non-stock one confined.
        """
        stock = {
            type(stage)
            for stage in defaults.Confined.sequence()
            if not isinstance(stage, defaults.Confined)
        }
        return tuple(
            stage if type(stage) in stock else defaults.Confined.enrol(stage)
            for stage in stages
        )

    @staticmethod
    def recall(
        tracker: stores.Store | None, path: pathlib.Path | None
    ) -> tuple[experiments.Precedent, ...]:
        """Reads past runs for meta-learning without creating a database.

        Args:
            tracker: The store to read, or None to look for an existing database
                at `path`.
            path: Where the tracking database is, or None.

        Returns:
            Past runs, empty when no tracking database exists yet.
        """
        if tracker is None:
            if path is None or not path.exists():
                return ()
            tracker = stores.Sqlite(path)
        return tuple(tracker.history())

    @staticmethod
    def bind(
        spec: tasks.Config, approved: experiments.Plan | None
    ) -> tasks.Config:
        """Makes an approved or modified plan binding on a specification.

        The copy's validation strategy, time budget and metric are those of
        `approved`, validated with the rest of the specification. A plan that
        contradicts the specification, for example group validation without a
        group column, fails that validation with a `ValidationError`. The
        candidate models and task of the plan are not applied here; the stages
        read them from the board's approved plan.

        Args:
            spec: The specification.
            approved: The plan, or None to keep the specification as is.

        Returns:
            The specification the run uses.
        """
        if approved is None:
            return spec
        record = spec.model_dump()
        record["validation"]["strategy"] = approved.validation
        record["resources"]["budget"] = approved.budget
        record["metric"] = approved.metric
        return tasks.Config.model_validate(record)

    def enlist(
        self, store: scmle.artifacts.store.Workspace, log: events.Log
    ) -> stores.Store:
        """Opens the run's row in the experiment store, following the log.

        Args:
            store: The run directory.
            log: The run's event log.

        Returns:
            The experiment store.
        """
        tracker = self.tracker or stores.Sqlite(
            store.directory.parent / "experiments.sqlite"
        )
        tracker.commence(
            store.run,
            self.spec.digest(),
            str(store.directory),
            events.Event.stamp(),
        )
        tracker.revise(store.run, config_json=self.spec.canonize())
        log.listeners.append(functools.partial(tracker.listen, store.run))
        return tracker

    def declare(
        self,
        store: scmle.artifacts.store.Workspace,
        declaration: records.Layout | None,
    ) -> None:
        """Writes the parameter-estimation declaration and its lock.

        Args:
            store: The run directory.
            declaration: The declaration, or None for a disabled one; it
                names the hash of the project specification.
        """
        body: records.Layout = dict(
            declaration or {"schema_version": 1, "enabled": False}
        )
        body.pop("digest", None)
        body["project_config_hash"] = self.spec.digest()
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        store.write(
            "parameter_estimation_declaration.json", {**body, "digest": digest}
        )
        store.save("parameter_estimation_declaration.lock", f"{digest}\n")


class Orchestrator(Conductor):
    """Compiles a project specification into a run and executes it."""

    def prepare(self, approved: experiments.Plan | None = None) -> engine.Board:
        """Ingests, profiles and plans without training or writing files.

        Runs the planning stage and the stages it needs, with no state
        machine, reviewers, run store or log.

        Args:
            approved: Plan restricting which models may be considered.

        Applies `approved` to the specification first (see `bind`).

        Returns:
            A board, with no run store or log, holding the partition
            (`profiling.Partition`) and the blueprint (`planning.Blueprint`).
        """
        self.spec = self.bind(self.spec, approved)
        history = self.recall(self.tracker, self.tracking)
        board = self.start(plan=approved, history=history)
        self.pipeline = engine.Pipeline(self.stages)
        self.pipeline.advance(
            board, until=scmle.pipeline.stages.planning.Planning
        )
        return board

    def run(
        self,
        output_dir: str | pathlib.Path = "runs",
        approved: experiments.Plan | None = None,
        *,
        declaration: dict[str, Any] | None = None,
    ) -> results.Run:
        """Executes the full workflow in a new run directory.

        Failures surface from `execute`: a run that cannot safely continue
        raises `BlockedError`, a cancelled run raises `CancelledError`, and
        any other failure is raised as `ScmleError` (unexpected errors are
        wrapped). The run directory is in the error's `details["run_dir"]`.

        Args:
            output_dir: Parent directory for run directories and, unless a
                tracker was given, the tracking database.
            approved: Approved or modified plan restricting candidates.
            declaration: Declaration for the optional
                parameter-estimation evidence track, written (with the
                project config hash and its digest) to the run directory;
                a disabled declaration is written when None.

        Returns:
            The completed run.
        """
        self.spec = self.bind(self.spec, approved)
        store = scmle.artifacts.store.Workspace.create(output_dir)
        self.declare(store, declaration)
        store.write("config.json", json.loads(self.spec.canonize()))
        store.save("environment.lock", self.lock())
        journal.Journal.locate(store.directory).start(self.spec.digest())
        docket = archive.Directory(store.directory, self.spec.digest())
        logger.info("run %s created", store.run)
        with logs.Stamp.bind(run=store.run):
            return self.execute(store, approved, docket, "run created")

    def resume(self, run_directory: str | pathlib.Path) -> results.Run:
        """Continues an interrupted run, keeping the time it already spent.

        The configuration must be identical (same hash). The stage records
        are verified and the elapsed seconds they carry are kept, so the
        time budget is not restarted. A finished stage whose product is
        kept, authenticates with the signing key and was made from the same
        inputs is not run again: its product is loaded (`products`). The
        other stages before the locked test set are derived again from the
        same data and seeds; trials whose checkpoints were saved in the run
        directory are reused instead of recomputed, and a saved
        `execution_plan.json` is applied as the approved plan. The test set
        is never opened twice: the custody journal refuses a run whose test
        set was opened.

        Args:
            run_directory: Directory of a cancelled, failed or crashed run.

        Returns:
            The completed run.

        Raises:
            ConfigError: If the run already completed (it has
                `complete.json`) or the saved configuration differs from this
                orchestrator's.
            BlockedError: If a stage record was edited or has another
                format, or the run's custody journal (kept outside the run
                directory) is missing or edited, or records that its test set
                was opened (`Journal.admit`).
        """
        store = scmle.artifacts.store.Workspace.open(run_directory)
        docket = archive.Directory.open(store.directory, self.spec)
        logger.info("run %s resumed", store.run)
        with logs.Stamp.bind(run=store.run):
            return self.execute(store, docket.plan(), docket, "run resumed")

    @classmethod
    def reload(cls, run_directory: str | pathlib.Path, **kwargs: Any) -> Self:
        """Builds an orchestrator from a saved run's configuration.

        Args:
            run_directory: An existing run directory.
            **kwargs: Passed to the constructor (registry, policy, ...).

        Returns:
            An orchestrator whose spec is the run's saved configuration.
        """
        store = scmle.artifacts.store.Workspace.open(run_directory)
        return cls(archive.Directory.saved(store.directory), **kwargs)

    def execute(
        self,
        store: scmle.artifacts.store.Workspace,
        approved: experiments.Plan | None,
        docket: archive.Directory,
        reason: str,
    ) -> results.Run:
        """Runs the stage sequence under the state machine.

        The run ends in the completed, cancelled, blocked or failed state. On a
        cancellation or failure the error's `details` gain the run directory and
        the recoverable trial checkpoints.

        Args:
            store: Run directory.
            approved: Plan restricting candidates.
            docket: The run's stage records; their clock, which counts the
                seconds earlier attempts spent, starts the time budget, and
                their trial checkpoints are reused.
            reason: Reason attached to the first state event.

        Returns:
            The completed run.

        Raises:
            BlockedError: If a stage or an approval gate blocks the run.
            CancelledError: If the run is cancelled, or interrupted from the
                keyboard.
            ScmleError: If a stage fails; any other exception is wrapped in it.
        """
        log = events.Log(store.path("events.jsonl"))
        tracker = self.enlist(store, log)
        machine = state.Tracker(store.run, log, self.spec.digest(), reason)
        board = self.start(
            store=store,
            log=log,
            plan=approved,
            tracker=tracker,
            history=self.recall(tracker, self.tracking),
            checkpoints=docket.trials(),
            started=docket.started,
        )
        for name, failure in self.registry.failures.items():
            board.journal.emit("plugin.rejected", f"{name}: {failure}")
        self.pipeline = engine.Pipeline(self.stages, docket)
        try:
            self.pipeline.run(
                board,
                machine,
                self.consult,
                lambda: {
                    "run_dir": str(store.directory),
                    "recoverable_trials": docket.recoverable(),
                },
                ("model/", "evaluation.json"),
            )
            return products.Product.require(
                board.get(packaging.Package).result, "result"
            )
        finally:
            board.close()
