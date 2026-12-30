"""Pseudo-labelling of the final fit."""

import logging
from typing import Any

from scmle.contracts import experiments
from scmle.contracts import records
import scmle.evaluation.metrics
from scmle.pipeline import engine
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import remedy
from scmle.preparation import pseudo_labeling
from scmle.preparation import strategies

logger = logging.getLogger(__name__)


class Relabelling(remedy.Remedy):
    """Confident pseudo-labels added to the final fit when they help.

    Part of `Assessment`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def pseudolabel(
        self,
        board: engine.Board,
        selected: experiments.Trial,
        pipeline: Any,
    ) -> tuple[Any, examination.Pseudolabels]:
        """Adds confident pseudo-labels to the final fit when they help.

        The judgement uses only development folds. The unlabeled rows never
        touch the locked test rows. Does nothing unless the data specification
        asks for pseudo-labeling and unlabeled rows exist.

        Args:
            board: The run's board, holding the unlabeled rows and split.
            selected: The selected trial, used to build the template model.
            pipeline: The fitted final model.

        Returns:
            The pipeline to carry forward: the self-trained refit when
            cross-validation accepted it, otherwise `pipeline` unchanged
            (including when the judgement was abandoned for lack of time or
            confident rows); and the judgement's record
            (`examination.Pseudolabels`), empty when none was made.
        """
        data = board.services.spec.data
        unlabeled = board.get(labelling.Resolution).unlabeled
        if data.unlabeled != "pseudo_label" or unlabeled is None:
            return pipeline, examination.Pseudolabels()
        partition = board.get(profiling.Partition)
        split = partition.split
        task = partition.task
        metric = partition.metric
        template = strategies.Strategy.lookup(selected.strategy).build(
            partition.profile.plan,
            board.services.registry.get(selected.model),
            task,
            board.services.spec.validation.seed,
            selected.params,
            featurise=board.get(ingestion.Intake).kind.featurise,
        )
        folds = max(len(split.manifest.folds), 1)
        developed = max(len(split.features), 1)
        rows = max(
            developed * (folds - 1) / folds if folds > 1 else developed, 1
        )
        # A fold fits the plain pipeline and one self-trained on its rows
        # plus the unlabeled rows, priced as in `cost.Schedule.labelcost`.
        fold = cost.Schedule.foldcost(selected) * (2.0 + len(unlabeled) / rows)
        labeller = pseudo_labeling.Labeller(
            unlabeled=unlabeled, confidence=data.confidence
        )
        outcome = pseudo_labeling.Outcome.judge(
            template,
            split.features,
            split.target,
            split.manifest.folds,
            labeller,
            metric.scorer(
                scmle.evaluation.metrics.Repertoire.positive(split.target, task)
            ),
            lambda: bool(
                board.services.governor.overdue(
                    fold, cost.Schedule(board=board).hold()
                )
            ),
        )
        record: records.Layout = {
            "unlabeled_rows": len(unlabeled),
            "confidence": data.confidence,
            "outcome": None if outcome is None else outcome.encode(),
            "used": False,
        }
        if outcome is None or not outcome.accepted:
            return pipeline, examination.Pseudolabels(record=record)
        augmented, count = labeller.selftrain(
            pipeline, split.features, split.target
        )
        return augmented, examination.Pseudolabels(
            record=record | {"used": count > 0, "pseudo_rows": count}
        )
