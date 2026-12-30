"""The profile stage: task, split and development profile."""

import dataclasses
import logging
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import tasks
import scmle.contracts.data
import scmle.contracts.metrics
from scmle.data.splitting import splitters
from scmle.evaluation import backtest
from scmle.pipeline import engine
from scmle.pipeline import kinds
from scmle.pipeline import knowledge
from scmle.pipeline import products
from scmle.pipeline.stages import impounding
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import surveying
import scmle.runtime.state

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Partition(products.Derived):
    """The task, the split and the development profile; made again on resume.

    It holds the locked test set, which is never written in clear.

    Attributes:
        task: The resolved task.
        metric: The primary metric.
        profile: The development-set profile.
        curation: The curation report.
        split: The split, with the locked test set.
        frame: The rows the later stages use.
        propensity: For an uplift task, how well the covariates predict
            treatment, else None.
        seasonal: Seasonal-naive forecasts for the locked rows of a
            forecast with a seasonal period, else None.
    """

    task: tasks.Task
    metric: scmle.contracts.metrics.Metric
    profile: scmle.contracts.data.Portrait
    curation: scmle.contracts.data.Curation | None
    split: splitters.Split
    frame: pandas.DataFrame
    propensity: dict[str, float | bool | str | None] | None = None
    seasonal: numpy.ndarray | None = None

    def summary(self) -> object:
        """The task, metric, split fingerprint and profile.

        Returns:
            The identity of the partition.
        """
        return {
            "task": self.task,
            "metric": self.metric.name,
            "split": self.split.manifest.fingerprint,
            "profile": self.profile.encode(),
        }

    def close(self) -> None:
        """Closes the locked test set the partition holds."""
        self.split.test.close()


class Profiling(impounding.Impounding):
    """Resolves the task, splits the data, and profiles the development rows.

    Only the target is looked at to resolve the task and to split (class
    counts for stratification, groups and time for the other protocols). Every
    statistic that drives a modelling decision (column statistics, feature
    selection, leakage hypotheses, the fingerprint) is then computed on the
    development partition alone, so the locked test rows never influence
    them.
    """

    recorded: ClassVar[str] = "ProfileStage"
    requires: ClassVar[tuple[type, ...]] = (ingestion.Ingest,)
    makes: ClassVar[type[products.Product] | None] = Partition
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.PROFILING
    )

    def describe(
        self,
        board: engine.Board,  # noqa: ARG002 -- Stage.describe
    ) -> str:
        """Names the stage.

        Args:
            board: The run's board; not consulted.

        Returns:
            The text "profile dataset".
        """
        return "profile dataset"

    def execute(self, board: engine.Board) -> Partition:
        """Resolves the task, splits the data and profiles the development set.

        Writes the profile, curation report and dataset card, enforces the
        leakage policy and, in a charter run, then runs the claim ledger. The
        validation helpers for the survival, uplift, multilabel, multioutput,
        forecast and ordinal targets raise their own errors.

        The resolution, the screen and the portrait are applied to the
        board as soon as they are made, because the claim ledger still
        reads them there; the claim ledger may amend the portrait, so the
        partition takes the profile and curation the board holds last.
        Until the partition is returned the stage owns the split: a failure
        after it closes the locked rows.

        The rows are the ingested ones (`ingestion.Intake`), read from the
        product the board holds.

        Args:
            board: The run's board; the partition is applied to it, so a
                caller that runs the stage outside the engine finds it there.

        Returns:
            The partition: the task, the metric, the split, the profile and
            curation report, and the rows the later stages use.

        Raises:
            BlockedError: If curation leaves unresolved blocking findings, or
                `leakage_policy` is `block` and a leakage hypothesis was raised
                or a screened column could not be checked.
            ConfigError: If `pseudo_label` is used for a non-classification
                task, the approved plan's task differs from the one the data
                resolves to, or a success criterion names a metric that is not
                reported.
            DataError: If a declared group, time or weight column is missing
                from the data.
        """
        intake = board.get(ingestion.Intake)
        resolution = self.infer(board, intake.frame)
        resolution.apply(board)
        self.vet(board.services.spec, resolution.frame)
        screen = self.synthesize(board, resolution.frame)
        screen.apply(board)
        split, rows, seasonal = self.divide(
            board, intake.kind, resolution.task, screen.frame
        )
        try:
            made = self.portray(
                board, resolution, screen.frame, split, rows, seasonal
            )
        except BaseException:
            split.test.close()
            raise
        made.apply(board)
        return made

    def portray(
        self,
        board: engine.Board,
        resolution: labelling.Resolution,
        frame: pandas.DataFrame,
        split: splitters.Split,
        rows: pandas.DataFrame,
        seasonal: numpy.ndarray | None,
    ) -> Partition:
        """Profiles and curates the development rows, then screens them.

        Args:
            board: The run's board; receives the portrait.
            resolution: The resolved task and labelled rows.
            frame: The whole data, with the synthesised features.
            split: The split just made.
            rows: The rows the later stages use.
            seasonal: The seasonal-naive forecasts of the locked rows, if any.

        Returns:
            The partition.
        """
        spec = board.services.spec  # reweighing may have set the weight
        task = resolution.task
        profile, development, propensity = self.survey(
            board, spec, task, frame, split
        )
        portrait = self.curate(board, frame, development, profile)
        portrait.apply(board)
        board.journal.emit(
            "features.selected",
            "feature set and exclusions fixed from the profile",
            ("dataset_profile.json",),
            {
                "numeric": list(profile.plan.numeric),
                "categorical": list(profile.plan.categorical),
                "dropped": dict(profile.plan.dropped),
            },
        )
        board.journal.track(
            fingerprint=knowledge.Recommender.fingerprint(profile),
            task=task.value,
        )
        self.enforce(spec, profile)
        self.ledger(board, task).apply(board)
        latest = board.get(surveying.Portrait)
        logger.info(
            "profiled %d development row(s) for a %s task",
            len(split.features),
            task.value,
        )
        return Partition(
            task=task,
            metric=resolution.metric,
            profile=latest.profile,
            curation=latest.curation,
            split=split,
            frame=rows,
            propensity=propensity,
            seasonal=seasonal,
        )

    def divide(
        self,
        board: engine.Board,
        kind: kinds.Kind,
        task: tasks.Task,
        frame: pandas.DataFrame,
    ) -> tuple[splitters.Split, pandas.DataFrame, numpy.ndarray | None]:
        """Splits the data under its kind's constraints; records the manifest.

        Also computes the seasonal baseline for a forecast with a seasonal
        period, seals the confirmation set under a charter and applies
        reweighing.

        Args:
            board: The run's board; receives the split's manifest.
            kind: The kind of the rows, whose split constraints apply
                (`kinds.Kind.constrain`).
            task: The resolved task.
            frame: The data to split.

        Returns:
            The split; under a charter, or when resources are hard-enforced,
            its locked rows are sealed in a separate vault process. Then the
            rows the later stages use: the development rows when sealed,
            else `frame`. Last, the seasonal-naive forecasts of the locked
            rows, or None.
        """
        split = kind.constrain(board.services.spec, task).split(frame)
        data = board.services.spec.data
        seasonal = None
        if task is tasks.Task.FORECAST and data.period:
            # Computed now: under hard isolation the frame held afterwards has
            # no locked rows, but the seasonal baseline needs their history.
            seasonal = backtest.Seasonal(
                frame=frame,
                value=data.value or "",
                group=data.group,
                steps=len(data.targets),
                period=data.period,
            ).repeat(numpy.asarray(split.manifest.test))
        chartered = bool(board.services.spec.charter)
        if chartered:
            custody = self.sequester(board, task, frame, split)
            custody.apply(board)  # from here `Board.close` closes the vault
            split = custody.outcome.split
        self.reweigh(board, task, split)
        isolation = "in-process protocol"
        # A charter requests custody regardless of the resource-enforcement
        # mode: sealing the rows must not depend on trial supervision.
        if board.services.governor.hard or chartered:
            split.test = self.seal(split.test)
            frame = split.features.assign(
                **{board.services.spec.data.target: split.target}
            )
            isolation = "separate vault process"
        board.journal.write("validation_manifest.json", split.manifest.encode())
        board.journal.track(split_fingerprint=split.manifest.fingerprint)
        board.journal.emit(
            "split.created",
            f"{split.manifest.strategy} split",
            ("validation_manifest.json",),
            {
                "fingerprint": split.manifest.fingerprint,
                "strategy": split.manifest.strategy,
                "development_rows": len(split.manifest.training),
                "test_rows": len(split.manifest.test),
                "test_set_isolation": isolation,
                "notes": list(split.manifest.notes),
            },
        )
        return split, frame, seasonal
