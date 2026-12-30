"""Conformal calibration of the bundle's intervals and sets."""

import logging
from typing import Any
from typing import cast

import numpy
from sklearn import base

import scmle.artifacts.bundle
from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import experiments
from scmle.contracts import tasks
import scmle.contracts.models
from scmle.evaluation import conformal
from scmle.evaluation import cv_plus
from scmle.pipeline import engine
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import documentation
from scmle.pipeline.stages import profiling
from scmle.preparation import strategies

logger = logging.getLogger(__name__)

MARGINLESS = (
    tasks.Task.SURVIVAL,
    tasks.Task.ORDINAL,
    tasks.Task.RANKING,
    tasks.Task.MULTILABEL,
    tasks.Task.MULTIOUTPUT,
    tasks.Task.FORECAST,
    tasks.Task.UPLIFT,
)
"""Tasks without a conformal margin: it needs point predictions or labels."""


class Calibration(documentation.Documentation):
    """Prediction intervals and sets calibrated from out-of-fold predictions.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def waive(self, board: engine.Board, reason: str) -> None:
        """Records why the bundle will have no prediction intervals or sets.

        Args:
            board: The run's board that receives the event.
            reason: Why calibration was skipped.
        """
        logger.info("conformal calibration is skipped")
        board.journal.emit(
            "conformal.skipped",
            f"conformal calibration skipped: {reason}",
            data={"reason": reason},
        )

    def conformalise(
        self,
        board: engine.Board,
        selected: experiments.Trial,
        bundle: scmle.artifacts.bundle.Bundle,
    ) -> conformal.Calibrator | None:
        """Calibrates intervals or sets from out-of-fold predictions.

        The selected candidate is refit on each cross-validation fold's
        training rows and scored on its held-out rows, so every calibration
        score comes from a model that never saw that row. Under a charter whose
        unit of prediction is a new entity, one randomly chosen held-out score
        per entity is kept instead, and no fold models are kept.

        Args:
            board: The run's board, holding the split, budget and charter.
            selected: The selected trial, used to build the fold models.
            bundle: The model bundle; the fold models are kept on it when the
                CV+ rule applies.

        Returns:
            The calibrator, or None when the task has no conformal margin, the
            time budget is spent or too few held-out rows exist.
        """
        task = board.get(profiling.Partition).task
        if task in MARGINLESS:
            return None
        reason = cost.Schedule(board=board).halt(
            selected, "conformal calibration"
        )
        if reason:
            self.waive(board, reason)
            return None
        classes = list(bundle.classes or ())
        column = self.grouping(board)
        held = self.holdout(board, selected, classes, column)
        if held is None:
            return None
        labels, scores, entities, ensemble = held
        if column is not None:
            chosen = conformal.Calibrator.representatives(
                entities,
                board.services.random.generator(
                    board.services.spec.validation.seed, "conformal.entity", 0
                ),
            )
            labels = [labels[i] for i in chosen]
            scores = [scores[i] for i in chosen]
            ensemble = []
            board.journal.emit(
                "conformal.entity_wise",
                f"calibrated on one score for each of {len(chosen)} "
                "entities (unit_of_prediction: new_entity)",
                data={"entities": len(chosen)},
            )
        if len(labels) < conformal.MIN_CALIBRATION_ROWS:
            self.waive(
                board,
                f"only {len(labels)} "
                f"{'entities' if column else 'held-out rows'}; need "
                f"{conformal.MIN_CALIBRATION_ROWS}",
            )
            return None
        if task is tasks.Task.REGRESSION:
            self.retain(
                board,
                bundle,
                ensemble,
                numpy.asarray(labels, dtype=float),
                numpy.asarray(scores, dtype=float),
            )
            return conformal.Regression.calibrate(labels, scores)
        return conformal.Classification.classify(
            labels, numpy.asarray(scores), classes
        )

    def holdout(
        self,
        board: engine.Board,
        selected: experiments.Trial,
        classes: list[Any],
        column: str | None,
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]] | None:
        """Scores each fold's held-out rows with a model refit without them.

        Args:
            board: The run's board, holding the split, budget and charter.
            selected: The selected trial, rebuilt for each fold; the budget
                is checked before each fold.
            classes: The bundle's classes, in order (empty for regression).
            column: The entity column when calibration is entity-wise,
                else None.

        Returns:
            The held-out labels, scores (predictions, or class probabilities
            in `classes` order), entities and, for regression, the fold
            models; None when the time budget ran out (recorded).
        """
        labels: list[Any] = []
        scores: list[Any] = []
        entities: list[Any] = []
        ensemble: list[Any] = []
        partition = board.get(profiling.Partition)
        task = partition.task
        split = partition.split
        template = strategies.Strategy.lookup(selected.strategy).build(
            partition.profile.plan,
            board.services.registry.get(selected.model),
            task,
            board.services.spec.validation.seed,
            selected.params,
        )
        for positions, heldout in split.manifest.folds:
            reason = cost.Schedule(board=board).halt(
                selected, "conformal calibration"
            )
            if reason:
                self.waive(board, reason)
                return None
            fit = numpy.asarray(positions)
            evaluate = numpy.asarray(heldout)
            candidate = cast(
                "scmle.contracts.models.Estimator", base.clone(template)
            ).fit(split.features.iloc[fit], split.target.iloc[fit])
            rows = split.features.iloc[evaluate]
            labels.extend(split.target.iloc[evaluate])
            if column is not None:
                entities.extend(rows[column].astype(str))
            if task is tasks.Task.REGRESSION:
                scores.extend(candidate.predict(rows))
                ensemble.append(candidate)
                continue
            known = list(candidate.classes_)
            probabilities = candidate.predict_proba(rows)
            scores.extend(
                [
                    probabilities[i, known.index(c)] if c in known else 0.0
                    for c in classes
                ]
                for i in range(len(rows))
            )
        return labels, scores, entities, ensemble

    def grouping(self, board: engine.Board) -> str | None:
        """Returns the group column when the charter's unit is a new entity.

        Intervals for a new entity treat one score per entity as the
        exchangeable unit, so calibration keeps one random held-out row of
        each entity. Without a charter, or for any other unit, the result is
        None and row-wise calibration applies.

        Args:
            board: The run's board, supplying the charter path and data spec.

        Returns:
            The group column name, or None when row-wise calibration applies.
        """
        path = board.services.spec.charter
        if not path:
            return None
        charter = sealing.File(path=str(path)).read().charter
        if charter.purpose != contracts.NEW_ENTITY:
            return None
        return board.services.spec.data.group

    def retain(
        self,
        board: engine.Board,
        bundle: scmle.artifacts.bundle.Bundle,
        models: list[Any],
        observed: numpy.ndarray,
        predicted: numpy.ndarray,
    ) -> None:
        """Stores the fold models for CV+ intervals when the rule applies.

        CV+ needs each calibration row held out in exactly one fold; with
        `MIN_ROWS_FOR_SPLIT` or more rows the pooled margin is used instead,
        and a model set above the byte cap (`allowance`) is not kept. The
        source of the calibration scores is emitted either way, and the reason
        when no ensemble is kept.

        Args:
            board: The run's board, holding the split.
            bundle: The model bundle that receives the ensemble.
            models: The fold models, one per cross-validation fold.
            observed: The held-out labels.
            predicted: The held-out predictions.
        """
        split = board.get(profiling.Partition).split
        held = [fold[1] for fold in split.manifest.folds]
        plan = cv_plus.Plan.strategize(
            held=held,
            rows=len(split.features),
            observed=len(observed),
            models=models,
            limit=self.allowance(board),
        )
        board.journal.emit(
            "conformal.scores",
            f"calibration scores are {plan.mode.replace('_', ' ')}",
            data={"source": plan.mode, "rows": len(observed)},
        )
        if plan.folds is None:
            board.journal.emit(
                "cv_plus.skipped",
                f"CV+ ensemble not stored: {plan.reason}",
                data={"reason": plan.reason},
            )
            return
        bundle.plus = cv_plus.Ensemble(
            models=tuple(models),
            folds=plan.folds,
            residuals=numpy.abs(observed - predicted),
        )

    def allowance(self, board: engine.Board) -> int:
        """Returns the byte cap for kept fold models (charter's, else default).

        Args:
            board: The run's board, supplying the charter path.

        Returns:
            The byte limit from the charter's uncertainty block, or the default
            limit if the charter sets none.
        """
        path = board.services.spec.charter
        if path:
            block = sealing.File(path=str(path)).read().charter.uncertainty
            if block is not None and block.limit is not None:
                return block.limit
        return cv_plus.MAX_BYTES
