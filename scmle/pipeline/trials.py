"""Trial execution: cross-validate complete candidate pipelines.

A trial is described by a picklable `Payload` and evaluated by
`Payload.evaluate`, so the same code runs in-process or in a worker
process depending on the execution backend.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import importlib.metadata
import logging
import platform
import time
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

import numpy
import pandas
from sklearn import base
import threadpoolctl

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks
import scmle.contracts.metrics
from scmle.evaluation import metrics
from scmle.pipeline import engine
from scmle.preparation import preprocessing
from scmle.preparation import strategies
from scmle.runtime import limits

if TYPE_CHECKING:
    from scmle.pipeline.stages import profiling

logger = logging.getLogger(__name__)

# Fitted rows each fold's training score is computed on, at most
# (`Payload.crossfit`).
TRAIN_SCORE_ROWS = 2000


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Job:
    """What to evaluate.

    Attributes:
        trial: Identifier of the resulting trial.
        model: Registered model to evaluate.
        params: Hyperparameter overrides.
        folds: Evaluate only the first N folds (a cheaper rung for
            pruning); None evaluates all folds.
        strategy: Name of the data strategy that builds the candidate.
    """

    trial: str
    model: str
    params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    folds: int | None = None
    strategy: str = experiments.DEFAULT_STRATEGY


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Payload:
    """Everything a worker needs to evaluate one job, with no shared state.

    Attributes:
        job: The job.
        adapter: Model adapter that builds the estimator.
        strategy: Data strategy that assembles the candidate pipeline.
        plan: Feature columns by kind.
        task: Resolved task type.
        seed: Random seed.
        metric: Metric to optimize.
        positive: Positive class of a binary target, else None.
        features: Development features.
        target: Development labels.
        folds: Cross-validation folds (positions in the development data).
        threadcap: Threads each worker may use (None = library default).
        ceiling: Hard time ceiling for the trial (None = none).
        memory: Hard memory cap for the trial (None = none).
        weighted: Score folds with the feature plan's weight column.
        featurise: Builds the featuriser of the plan: the data kind's
            (`kinds.Kind.featurise`).
    """

    job: Job
    adapter: models.Model
    strategy: strategies.Strategy
    plan: data.Blueprint
    task: tasks.Task
    seed: int
    metric: scmle.contracts.metrics.Metric
    positive: Any
    features: pandas.DataFrame
    target: pandas.Series
    folds: Sequence[tuple[list[int], list[int]]]
    threadcap: int | None
    ceiling: float | None = None
    memory: float | None = None
    weighted: bool = False
    featurise: preprocessing.Featuriser | None = None

    @staticmethod
    def summarise(rows: pandas.Index) -> dict[str, Any]:
        """Summarizes the rows a fit or scoring call received.

        Args:
            rows: Index of the rows.

        Returns:
            A dict with the row count and a 16-character digest of the
            sorted row ids.
        """
        ordered = sorted(map(str, rows))
        digest = hashlib.sha256("\x1f".join(ordered).encode()).hexdigest()
        return {"rows": len(ordered), "digest": digest[:16]}

    @staticmethod
    def requirements(adapter: models.Model) -> dict[str, Any]:
        """Lists the Python version and the library versions a model needs.

        Args:
            adapter: The model adapter, whose `requires` names the
                libraries.

        Returns:
            A dict with `python` and `libraries` (name to installed version,
            or `unknown` if not installed).
        """
        needed = {}
        for module in adapter.requires:
            try:
                needed[module] = importlib.metadata.version(module)
            except importlib.metadata.PackageNotFoundError:
                # handled: uninstalled library recorded as 'unknown', documented
                needed[module] = "unknown"
        return {"python": platform.python_version(), "libraries": needed}

    def weigh(self, positions: numpy.ndarray) -> dict[str, numpy.ndarray]:
        """Builds scorer keyword arguments carrying the rows' weights.

        Args:
            positions: Row positions in the development data.

        Returns:
            `{"sample_weight": ...}` with the weight column's values at
            those positions, or an empty dict when the trial is not
            weighted.
        """
        if not self.weighted:
            return {}
        column = self.plan.weight
        values = self.features[column].iloc[positions].to_numpy(dtype=float)
        return {"sample_weight": values}

    def crossfit(
        self, pipeline: Any, result: experiments.Trial
    ) -> tuple[list[Any], list[Any]]:
        """Fits a clone of the pipeline on each fold and scores it.

        Args:
            pipeline: The unfitted candidate pipeline.
            result: The trial; gains the rows each fold fitted and
                evaluated.

        Returns:
            The raw held-out scores and the raw training scores (on at most
            `TRAIN_SCORE_ROWS` fitted rows), one per fold.
        """
        scorer = self.metric.scorer(self.positive)
        held = []
        seen = []
        with threadpoolctl.threadpool_limits(limits=self.threadcap):
            for fitted, evaluated in self.folds[: self.job.folds]:
                fit = numpy.asarray(fitted)
                evaluate = numpy.asarray(evaluated)
                candidate = cast("models.Estimator", base.clone(pipeline))
                candidate.fit(self.features.iloc[fit], self.target.iloc[fit])
                sample = fit[:TRAIN_SCORE_ROWS]
                held.append(
                    scorer(
                        candidate,
                        self.features.iloc[evaluate],
                        self.target.iloc[evaluate],
                        **self.weigh(evaluate),
                    )
                )
                seen.append(
                    scorer(
                        candidate,
                        self.features.iloc[sample],
                        self.target.iloc[sample],
                        **self.weigh(sample),
                    )
                )
                result.access.append(
                    {
                        "fit": self.summarise(self.features.index.take(fit)),
                        "evaluate": self.summarise(
                            self.features.index.take(evaluate)
                        ),
                    }
                )
        return held, seen

    def evaluate(self) -> experiments.Trial:
        """Cross-validates the job; never raises for model failures.

        Returns:
            An `OK` result with fold scores, or a `FAILED` one describing
            the error, so one broken candidate never ends the run.
        """
        job, metric = self.job, self.metric
        folds = self.folds[: job.folds]
        started = time.monotonic()
        result = experiments.Trial(
            job.trial,
            job.model,
            experiments.Termination.FAILED,
            metric.name,
            params=dict(job.params),
            strategy=job.strategy,
            evaluation={
                "metric": metric.name,
                "folds": len(folds),
                "seed": self.seed,
                "weighted": self.weighted,
            },
            runtime=Payload.requirements(self.adapter),
        )
        try:
            pipeline = self.strategy.build(
                self.plan,
                self.adapter,
                self.task,
                self.seed,
                job.params,
                featurise=self.featurise,
            )
            held, seen = self.crossfit(pipeline, result)
            scores = [metric.naturalise(float(s)) for s in held]
            result.folds = scores
            result.training = [metric.naturalise(float(s)) for s in seen]
            result.score = float(numpy.mean(scores))
            result.deviation = float(numpy.std(scores))
            result.status = experiments.Termination.OK
        except Exception as error:  # noqa: BLE001 -- isolation: any model failure is data
            # handled: model failure stored in the FAILED trial, with its trace
            logger.warning(
                "trial %s of %s failed with %s",
                job.trial,
                job.model,
                type(error).__qualname__,
            )
            failure = errors.Failure.of(error)
            result.error = failure.text
            result.failure = failure.encode()
        result.seconds = time.monotonic() - started
        return result

    def lose(self, error: Exception) -> experiments.Trial:
        """Builds a failed result for the trial whose worker was lost.

        Args:
            error: The error that reported the loss.

        Returns:
            A `FAILED` result whose error starts with `WorkerLost`.
        """
        job = self.job
        failure = errors.Failure.of(error)
        logger.warning("trial %s lost its worker", job.trial)
        return experiments.Trial(
            job.trial,
            job.model,
            experiments.Termination.FAILED,
            self.metric.name,
            params=dict(job.params),
            strategy=job.strategy,
            error=f"WorkerLost: {failure.text}",
            failure=failure.encode(),
        )

    def supervise(self) -> experiments.Trial:
        """Evaluates the job in a supervised process under hard limits.

        A trial killed for exceeding a limit, or lost with its process,
        becomes a `FAILED` result so the run continues.

        Returns:
            The trial result, `FAILED` with a `TrialError` message if a
            limit was exceeded.
        """
        supervisor = limits.Supervisor(ceiling=self.ceiling, memory=self.memory)
        try:
            trial: experiments.Trial = supervisor.run(Payload.evaluate, self)
        except limits.TrialError as error:
            # handled: limit breach returned as FAILED trial with TrialError
            # text
            logger.warning("trial %s exceeded a hard limit", self.job.trial)
            job = self.job
            return experiments.Trial(
                job.trial,
                job.model,
                experiments.Termination.FAILED,
                self.metric.name,
                params=dict(job.params),
                strategy=job.strategy,
                error=f"TrialError: {error}",
                failure=errors.Failure.of(error).encode(),
            )
        return trial


class Runner:
    """Evaluates candidate pipelines with failure isolation.

    Attributes:
        board: Run board.
        split: The data split.
        task: The resolved task.
        metric: The metric being optimized.
        profile: The development-set profile.
        plan: Feature columns by kind.
        folds: Cross-validation folds as lists of positions.
        featurise: Builds the featuriser of the plan: the data kind's.
    """

    def __init__(
        self,
        board: engine.Board,
        partition: "profiling.Partition",
        featurise: preprocessing.Featuriser | None = None,
    ) -> None:
        """Initializes the runner from the run's partition.

        Args:
            board: Run board, holding the services and the journal.
            partition: The partition: the split, profile, task and metric.
            featurise: Builds the featuriser of the plan
                (`kinds.Kind.featurise`); the table's by default.
        """
        self.board = board
        self.featurise = featurise
        self.split = partition.split
        self.task = partition.task
        self.metric = partition.metric
        self.profile = partition.profile
        self.plan = partition.profile.plan
        self.folds = [
            (list(train), list(val)) for train, val in self.split.manifest.folds
        ]

    @property
    def workers(self) -> int:
        """The concurrency of the execution backend."""
        return self.board.services.backend.workers

    def payload(self, job: Job) -> Payload:
        """Builds the self-contained payload for a job.

        Args:
            job: The job.

        Returns:
            The payload, with scoring weighted only if the selection spec asks
            for it, a weight column exists and the metric accepts weights.
        """
        board = self.board
        governor = board.services.governor
        return Payload(
            job=job,
            adapter=board.services.registry.get(job.model),
            strategy=strategies.Strategy.lookup(job.strategy),
            plan=self.plan,
            task=self.task,
            seed=board.services.spec.validation.seed,
            metric=self.metric,
            positive=metrics.Repertoire.positive(self.split.target, self.task),
            features=self.split.features,
            target=self.split.target,
            folds=self.folds,
            threadcap=governor.threadcap,
            ceiling=governor.deadline(),
            memory=board.services.spec.resources.memory,
            weighted=bool(
                board.services.spec.selection.weighted
                and self.plan.weight
                and self.metric.weightable()
            ),
            featurise=self.featurise,
        )

    def run(
        self,
        trial: str,
        model: str,
        params: Mapping[str, Any] | None = None,
        folds: int | None = None,
    ) -> experiments.Trial:
        """Evaluates a single candidate.

        Args:
            trial: Identifier for the result.
            model: Registered model to evaluate.
            params: Hyperparameter overrides.
            folds: Evaluate only the first N folds; None for all.

        Returns:
            The trial result.
        """
        job = Job(
            trial=trial, model=model, params=dict(params or {}), folds=folds
        )
        return self.dispatch([job])[0]

    def dispatch(
        self, jobs: Sequence[Job], first: bool = False
    ) -> list[experiments.Trial]:
        """Evaluates independent jobs, concurrently if the backend allows.

        Checkpointed results from an interrupted run are reused; only the
        remaining jobs are dispatched, `workers` at a time. Each group's
        payloads are built when it is dispatched, so its hard ceiling is the
        trial window left then, and a group that must not start (the window
        is closed or memory is full) is recorded as skipped with the reason.

        Args:
            jobs: Independent jobs.
            first: True when the first group holds the run's first trial,
                which runs above the memory limit (`Governor.skip`).

        Returns:
            Results in the order of `jobs`.
        """
        results: list[experiments.Trial | None] = [None] * len(jobs)
        pending: list[int] = []
        for index, job in enumerate(jobs):
            cached = self.reuse(job)
            if cached is not None:
                results[index] = cached
            else:
                pending.append(index)
        governor = self.board.services.governor
        function = Payload.supervise if governor.hard else Payload.evaluate
        size = max(self.workers, 1)
        for start in range(0, len(pending), size):
            slots = pending[start : start + size]
            reason = governor.skip(first=first and start == 0)
            if reason is not None:
                for index in slots:
                    results[index] = self.forgo(jobs[index], reason)
                continue
            self.board.services.check()
            payloads = [self.payload(jobs[index]) for index in slots]
            outputs = self.board.services.backend.map(
                function, payloads, Payload.lose
            )
            for index, output in zip(slots, outputs, strict=True):
                results[index] = output
        return [r for r in results if r is not None]

    def reuse(self, job: Job) -> experiments.Trial | None:
        """Returns a checkpointed result from an interrupted run, if valid.

        A checkpoint is reused only if the trial id, model and parameters
        match and it covers at least the requested folds; folds are
        deterministic, so a prefix of a full evaluation equals the cheaper
        rung that would have been computed.

        Args:
            job: The job about to run.

        Returns:
            A result view with exactly the requested folds, or None.
        """
        checkpoint = self.board.services.checkpoints.get(job.trial)
        usable = (experiments.Termination.OK, experiments.Termination.PRUNED)
        if (
            checkpoint is None
            or checkpoint.status not in usable
            or checkpoint.model != job.model
            or checkpoint.params != dict(job.params)
            or checkpoint.strategy != job.strategy
        ):
            return None
        wanted = len(self.folds) if job.folds is None else job.folds
        if len(checkpoint.folds) < wanted:
            return None
        scores = checkpoint.folds[:wanted]
        return experiments.Trial(
            job.trial,
            job.model,
            experiments.Termination.OK,
            checkpoint.metric,
            float(numpy.mean(scores)),
            float(numpy.std(scores)),
            list(scores),
            checkpoint.seconds,
            params=dict(checkpoint.params),
            strategy=checkpoint.strategy,
            access=list(checkpoint.access[:wanted]),
            evaluation={
                **checkpoint.evaluation,
                "folds": wanted,
            },
            runtime=dict(checkpoint.runtime),
            training=list(checkpoint.training[:wanted]),
        )

    def forgo(self, job: Job, reason: str) -> experiments.Trial:
        """Creates a `SKIPPED` result for a job that must not start.

        Args:
            job: The job that was not evaluated.
            reason: Why it was skipped.

        Returns:
            The result, keeping the job's parameters and strategy, with the
            reason as its error text.
        """
        return experiments.Trial(
            job.trial,
            job.model,
            experiments.Termination.SKIPPED,
            self.metric.name,
            params=dict(job.params),
            strategy=job.strategy,
            error=reason,
        )
