"""Task resolution, the first part of the profile stage."""

import dataclasses
import logging
from typing import ClassVar

import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.metrics
import scmle.data.validation.target
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface

logger = logging.getLogger(__name__)


class Requirement:
    """The columns a task needs beside its target, checked on the rows.

    Each subclass names the tasks it covers (`covers`) and is registered
    for them when it is defined; a task no subclass covers needs nothing
    more.

    Attributes:
        covers: The tasks the requirement applies to.
        registry: The requirement class of each covered task.
    """

    covers: ClassVar[tuple[tasks.Task, ...]] = ()
    registry: ClassVar[dict[tasks.Task, type["Requirement"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers the subclass for the tasks it covers.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.covers:
            Requirement.registry[task] = cls

    @classmethod
    def of(cls, task: tasks.Task) -> "Requirement":
        """The requirement of a task.

        Args:
            task: The resolved task.

        Returns:
            The registered requirement, or the base one, which needs
            nothing, for a task no subclass covers.
        """
        return cls.registry.get(task, Requirement)()

    def check(  # handled: the base requirement needs no further column
        self, spec: tasks.Config, frame: pandas.DataFrame, task: tasks.Task
    ) -> None:
        """Checks the columns the task needs; the base needs none.

        Args:
            spec: Project specification naming the columns.
            frame: The loaded data.
            task: The resolved task.
        """


class Survival(Requirement):
    """A survival task needs its event column."""

    covers = (tasks.Task.SURVIVAL,)

    def check(
        self, spec: tasks.Config, frame: pandas.DataFrame, task: tasks.Task
    ) -> None:
        """Checks the event column.

        Args:
            spec: Project specification naming the event column.
            frame: The loaded data.
            task: The resolved task; not consulted.
        """
        del task
        scmle.data.validation.target.Labels(frame).events(spec.data.event)


class Uplift(Requirement):
    """An uplift task needs its treatment column."""

    covers = (tasks.Task.UPLIFT,)

    def check(
        self, spec: tasks.Config, frame: pandas.DataFrame, task: tasks.Task
    ) -> None:
        """Checks the treatment column.

        Args:
            spec: Project specification naming the treatment column.
            frame: The loaded data.
            task: The resolved task; not consulted.
        """
        del task
        scmle.data.validation.target.Labels(frame).treatment(
            spec.data.treatment
        )


class Multitarget(Requirement):
    """A task with several targets needs every target column."""

    covers = (
        tasks.Task.MULTILABEL,
        tasks.Task.MULTIOUTPUT,
        tasks.Task.FORECAST,
    )

    def check(
        self, spec: tasks.Config, frame: pandas.DataFrame, task: tasks.Task
    ) -> None:
        """Checks the target columns.

        Args:
            spec: Project specification naming the targets.
            frame: The loaded data.
            task: The resolved task.
        """
        scmle.data.validation.target.Labels(frame).targets(
            spec.data.targets, task
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Resolution(products.Derived):
    """The resolved task and the labelled rows it is learned from.

    Attributes:
        task: The resolved task.
        metric: The primary metric.
        frame: The labelled rows (an ordinal target encoded as ranks).
        unlabeled: Rows without a target set aside by the `unlabeled`
            policy, or None when every row has one.
        labels: For an ordinal task, the labels from lowest to highest,
            else None.
        notes: The intake's repairs, and the rows set aside.
    """

    task: tasks.Task
    metric: scmle.contracts.metrics.Metric
    frame: pandas.DataFrame
    unlabeled: pandas.DataFrame | None
    labels: tuple[str | int, ...] | None
    notes: list[str]

    def summary(self) -> object:
        """The task, the metric and the rows set aside.

        Returns:
            The identity of the resolution.
        """
        return {
            "task": self.task,
            "metric": self.metric.name,
            "unlabeled": None
            if self.unlabeled is None
            else len(self.unlabeled),
            "ordinal": self.labels,
            "notes": list(self.notes),
        }


class Labelling(interface.Stage):
    """The unlabelled rows set aside, the task inferred, the target vetted.

    Part of `Profiling`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def sideline(
        self, board: engine.Board, frame: pandas.DataFrame
    ) -> tuple[pandas.DataFrame, pandas.DataFrame]:
        """Applies the `unlabeled` policy to rows with a missing target.

        Args:
            board: The run's board, holding the data specification.
            frame: The data, some of whose target values are missing.

        Returns:
            The labeled rows, and the others without the target column
            (their weight, if the data has one, defaults to 1).

        Raises:
            BlockedError: Under the default `block` policy.
        """
        data = board.services.spec.data
        missing = frame[data.target].isna()
        if data.unlabeled == "block":
            logger.debug("rows without a target block the run")
            raise errors.BlockedError(
                f"target '{data.target}' has {int(missing.sum())} missing "
                "values; set data.unlabeled to 'ignore' or 'pseudo_label' to "
                "use the unlabeled rows"
            )
        rows = frame[missing].drop(columns=[data.target]).reset_index(drop=True)
        if data.weight and data.weight in rows:
            rows[data.weight] = rows[data.weight].fillna(1.0)
        return frame[~missing].reset_index(drop=True), rows

    def infer(self, board: engine.Board, frame: pandas.DataFrame) -> Resolution:
        """Resolves the task and validates the target columns it needs.

        Args:
            board: The run's board, holding the intake's repairs.
            frame: The loaded data.

        Returns:
            The resolution: the task, the metric, the frame (with rows
            lacking a target set aside, or an ordinal target encoded), the
            rows set aside and the ordinal labels.

        Raises:
            ConfigError: If `pseudo_label` is used for a non-classification
                task, the approved plan's task differs from the one the data
                resolves to, or a success criterion names a metric that is not
                reported.
        """
        spec = board.services.spec
        notes = list(board.get(ingestion.Intake).notes)
        unlabeled = None
        if frame[spec.data.target].isna().any():
            frame, unlabeled = self.sideline(board, frame)
            notes.append(
                f"{len(unlabeled)} row(s) without a target were set aside "
                f"(policy '{spec.data.unlabeled}')"
            )
        task = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame[spec.data.target]
        )
        if (
            unlabeled is not None
            and spec.data.unlabeled == "pseudo_label"
            and not task.classification
        ):
            raise errors.ConfigError(
                "unlabeled='pseudo_label' supports classification only"
            )
        approved = board.services.plan
        if approved is not None and approved.task != task.value:
            raise errors.ConfigError(
                f"the approved plan is for {approved.task} but the data "
                f"resolves to {task.value}"
            )
        Requirement.of(task).check(spec, frame, task)
        labels = None
        if task is tasks.Task.ORDINAL:
            labels = tuple(spec.data.order)
            ranks = {label: rank for rank, label in enumerate(labels)}
            frame = frame.copy()
            frame[spec.data.target] = (
                frame[spec.data.target].map(ranks).astype(int)
            )
        metric = board.services.catalog.resolve(spec.primary, task)
        unknown = sorted(
            set(spec.problem.criteria)
            - set(board.services.catalog.reported[task])
        )
        if unknown:
            raise errors.ConfigError(
                f"success criteria name unreported metrics {unknown}; "
                "available: "
                f"{sorted(board.services.catalog.reported[task])}"
            )
        logger.info("task resolved")
        return Resolution(
            task=task,
            metric=metric,
            frame=frame,
            unlabeled=unlabeled,
            labels=labels,
            notes=notes,
        )

    def vet(self, spec: tasks.Config, frame: pandas.DataFrame) -> None:
        """Checks that the declared group, time and weight columns exist.

        Args:
            spec: The project specification.
            frame: The loaded data.

        Raises:
            DataError: If a declared group, time or weight column is missing
                from the data.
        """
        for role, column in (
            ("group", spec.data.group),
            ("time", spec.data.time),
            ("weight", spec.data.weight),
        ):
            if column and column not in frame.columns:
                logger.debug("a declared %s column is missing", role)
                raise errors.DataError(
                    f"{role} column '{column}' not found; "
                    f"columns: {list(frame.columns)[:20]}"
                )
