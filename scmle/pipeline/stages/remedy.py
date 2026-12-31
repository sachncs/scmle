"""Fairness mitigation and the incremental refit.

The mitigation is AIF360's, named by `fairness.mitigation` (an AIF360 class
name, `scmle.evaluation.fairness.mitigation.Mitigation.names`): the stage
runs its probe on one development fold and, whenever a mitigation runs,
the CM13 mitigation-cost check (`harm.Harm`). Reweighing is applied before
training (`impounding.Impounding.reweigh`); every mitigation is judged
here on development rows only, and the verdicts go to the decision log.
"""

import logging
from typing import Any

import numpy
import pandas

from scmle.contracts import experiments
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.data.readers import streaming
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import harm
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.holistic import verdict
from scmle.pipeline import engine
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.preparation import strategies

logger = logging.getLogger(__name__)


class Remedy(examination.Examination):
    """The AIF360 mitigation's judgement and the incremental refit.

    Part of `Assessment`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def mitigate(
        self,
        board: engine.Board,
        selected: experiments.Trial,
        pipeline: Any,
    ) -> tuple[Any, examination.Remedy]:
        """Runs the configured AIF360 mitigation and its cost check.

        The mitigation's probe and CM13 (`harm.Harm`, the mitigation-cost
        check) run on the selected candidate refitted on one development
        fold, with the fold's held-out rows as the evaluation rows; the
        locked rows are not read. Both verdicts go to the decision log
        (`edict`). The final model is returned unchanged: reweighing is
        applied before training, and the other mitigations are judged, not
        deployed.

        Args:
            board: The run's board; receives the decision-log entry.
            selected: The selected trial, rebuilt for the fold.
            pipeline: The fitted final model.

        Returns:
            `pipeline`, and the judgement (`examination.Remedy`): empty
            when no mitigation is configured, else the mitigation's name
            and both encoded verdicts.

        Raises:
            InputError: When the configured name is no mitigation (listing
                the valid names), is refused here, or has no method for
                the task.
        """
        fairness = board.services.spec.fairness
        if fairness.mitigation is None:
            return pipeline, examination.Remedy()
        partition = board.get(profiling.Partition)
        kind = mitigation.Mitigation.lookup(fairness.mitigation, partition.task)
        label = f"fairness:{fairness.mitigation}"
        inputs = self.bench(board, selected)
        if inputs is None:
            board.journal.enter(
                label,
                experiments.Edict.REJECT,
                "no development fold to judge the mitigation on",
            )
            return pipeline, examination.Remedy()
        method = kind.configure({"fairness": fairness.model_dump()})
        found = method.compute(inputs)
        price = harm.Harm(method).compute(inputs)
        board.journal.enter(
            label,
            self.edict(found, price),
            f"{kind.name} {found['status']}, mitigation cost (CM13) "
            f"{price['status']}",
        )
        logger.info(
            "mitigation %s: %s, cost %s",
            kind.name,
            found["status"],
            price["status"],
        )
        return pipeline, examination.Remedy(
            record={
                "mitigation": fairness.mitigation,
                "probe": kind.name,
                "verdict": found,
                "harm": price,
            }
        )

    @staticmethod
    def edict(*verdicts: records.Layout) -> experiments.Edict:
        """The decision-log action of the encoded verdicts.

        Args:
            *verdicts: The mitigation's verdict and CM13's.

        Returns:
            Include when every verdict passes, reject when one fails, and
            defer when none fails but one is undecided (unassessable,
            truncated or skipped).
        """
        statuses = {body["status"] for body in verdicts}
        if verdict.Status.FAIL in statuses:
            return experiments.Edict.REJECT
        if statuses == {verdict.Status.PASS}:
            return experiments.Edict.INCLUDE
        return experiments.Edict.DEFER

    def bench(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> diagnostics.Input | None:
        """The selected candidate fitted on one development fold.

        The last fold is used (the latest one under temporal folds). Under
        reweighing the fairness weight column is set to 1 on the fold, so
        the candidate is the unmitigated one the probe compares against.

        Args:
            board: The run's board, holding the split and feature plan.
            selected: The selected trial, rebuilt for the fold.

        Returns:
            The fold's training rows as the development rows and its
            held-out rows as the evaluation rows, with the held-out rows'
            entity groups (`entities`) and the temporal flag of the split,
            so every bootstrap of the mitigation probe and CM13 draws
            whole groups or circular blocks as the test-set probes do;
            None without a fold.
        """
        partition = board.get(profiling.Partition)
        split, task = partition.split, partition.task
        if not split.manifest.folds:
            return None
        train, held = (numpy.asarray(part) for part in split.manifest.folds[-1])
        features = split.features
        if tasks.FAIRNESS_WEIGHT in features:
            features = features.assign(**{tasks.FAIRNESS_WEIGHT: 1.0})
        seed = board.services.spec.validation.seed
        model = (
            strategies.Strategy.lookup(selected.strategy)
            .build(
                partition.profile.plan,
                board.services.registry.get(selected.model),
                task,
                seed,
                selected.params,
                featurise=board.get(ingestion.Intake).kind.featurise,
            )
            .fit(features.iloc[train], split.target.iloc[train])
        )
        return diagnostics.Input(
            estimator=model,
            features=features.iloc[held].reset_index(drop=True),
            target=split.target.iloc[held].reset_index(drop=True),
            task=task,
            metric=partition.metric,
            plan=partition.profile.plan,
            seed=seed,
            reference=features.iloc[train].reset_index(drop=True),
            labels=split.target.iloc[train].reset_index(drop=True),
            sensitive=tuple(board.services.spec.fairness.sensitive),
            groups=self.entities(board, features.iloc[held]),
            temporal=split.manifest.strategy == "temporal",
        )

    def entities(
        self, board: engine.Board, features: pandas.DataFrame
    ) -> pandas.Series | None:
        """The entity labels resampling must keep together, if any.

        The rule of the test-set probes (`summary.Inspection.inputs`): the
        rows of one `data.group` entity are drawn together under a group
        split or a charter custody that names an entity column.

        Args:
            board: The run's board, holding the split and custody.
            features: The rows to label.

        Returns:
            The rows' `data.group` labels, indexed from zero; None when
            rows are independent.
        """
        column = board.services.spec.data.group
        custody = board.find(exploration.Custody)
        clustered = custody is not None and custody.column is not None
        strategy = board.get(profiling.Partition).split.manifest.strategy
        if not column or not (strategy == "group" or clustered):
            return None
        return features[column].reset_index(drop=True)

    def relearn(
        self,
        board: engine.Board,
        pipeline: Any,
    ) -> Any:
        """Passes the whole development partition through an incremental model.

        The preprocessing stays as fitted on the development sample; the
        final estimator, which must support `partial_fit`, keeps learning from
        every development row, batch by batch, in one pass over the file.

        The pass is unpriced but bounded: before each batch it reads the
        time left before the run's end less the packaging reserve
        (`cost.Schedule.hold`), the end of the final evaluation. Once that has
        passed, the pass ends and the cut is recorded (`forgo`), so it
        overruns by at most one batch; the model keeps what it learned from
        the rows it saw, which `training.streamed` records.

        Args:
            board: The run's board, holding the stream and settings.
            pipeline: The fitted final model.

        Returns:
            `pipeline`, updated in place when the data is streamed for training,
            otherwise unchanged.
        """
        stream = board.get(ingestion.Intake).stream
        if stream is None or board.services.spec.data.training != "stream":
            return pipeline
        source = stream[0]
        data, seed = (
            board.services.spec.data,
            board.services.spec.validation.seed,
        )
        sampler = streaming.Sampler(
            fraction=board.services.spec.validation.test, seed=seed
        )
        preprocess, model = pipeline[:-1], pipeline.steps[-1][1]
        classes = getattr(pipeline, "classes_", None)
        governor, reserve = (
            board.services.governor,
            cost.Schedule(board=board).hold(),
        )
        offset, seen = 0, 0
        for batch in source.batches():
            if governor.left("finish") <= reserve:
                board.journal.forgo(
                    "relearn",
                    f"the streamed pass ended after {seen} development "
                    "rows: the final evaluation's end has passed; the model "
                    "keeps what it learned from them",
                )
                break
            positions = numpy.arange(offset, offset + len(batch))
            offset += len(batch)
            side = sampler.allot(positions)
            part = batch[side == streaming.DEVELOPMENT]
            if part.empty:
                continue
            features = part.drop(columns=[data.target])
            matrix = preprocess.transform(features)
            if classes is None:
                model.partial_fit(matrix, part[data.target])
            else:
                model.partial_fit(matrix, part[data.target], classes=classes)
            seen += len(part)
        board.journal.emit(
            "training.streamed",
            f"final model updated on {seen} streamed development rows",
            data={"rows": seen},
        )
        return pipeline
