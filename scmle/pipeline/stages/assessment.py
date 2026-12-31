"""The final evaluation stage on the locked test set."""

from collections.abc import Callable
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.custody import custodian
from scmle.assurance.custody import journal
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.models import thresholds
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import pacing
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import releasing
from scmle.pipeline.stages import scoring
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import summary
from scmle.preparation import pseudo_labeling
from scmle.preparation import strategies
from scmle.runtime import deadline
import scmle.runtime.state

logger = logging.getLogger(__name__)

MANDATORY = "the evaluation needs it, so it runs anyway and cannot be stopped"
"""What `pacing.Watch.admit` records for a step that cannot be bounded."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Exam(products.Derived):
    """The final model and its one test-set evaluation; never written.

    It holds the opened test rows. A run whose test set was opened is not
    resumed (`journal.Journal.admit`), so it is never needed again.

    Attributes:
        evaluation: The evaluation record.
        pipeline: The model refit on the development data.
        shipped: The model the bundle serves: the same choice refit on
            every row, or `pipeline` when it was not refit.
        rows: The opened test rows and labels.
        pseudolabels: The self-training judgement of the final fit.
        remedy: The AIF360 mitigation's judgement on development rows.
        decision: The decision threshold, its net benefit and the coverage
            claim's hash.
        readings: The reference scores and diagnostics of the test rows.
        audit: The holistic assessment of the test rows.
    """

    evaluation: records.Layout | None
    pipeline: models.Estimator | None
    shipped: models.Estimator | None
    rows: tuple[pandas.DataFrame, pandas.Series] | None
    pseudolabels: examination.Pseudolabels = dataclasses.field(
        default_factory=examination.Pseudolabels
    )
    remedy: examination.Remedy = dataclasses.field(
        default_factory=examination.Remedy
    )
    decision: examination.Decision = dataclasses.field(
        default_factory=examination.Decision
    )
    readings: examination.Readings = dataclasses.field(
        default_factory=examination.Readings
    )
    audit: summary.Audit = dataclasses.field(default_factory=summary.Audit)

    def apply(self, board: object) -> None:
        """Holds the exam and each of its parts on the board.

        Args:
            board: The run's board.
        """
        for part in (
            self.pseudolabels,
            self.remedy,
            self.decision,
            self.readings,
            self.audit,
        ):
            part.apply(board)
        super().apply(board)

    def summary(self) -> object:
        """The evaluation record and whether the test rows were opened.

        Returns:
            The evaluation and the opening.
        """
        return {"evaluation": self.evaluation, "opened": bool(self.rows)}


class Refitting(summary.Summary):
    """The final fit of the frozen candidate and its refit on every row.

    Part of `Assessment`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def refit(
        self,
        board: engine.Board,
        selected: experiments.Trial,
        task: tasks.Task,
    ) -> Any:
        """The selected pipeline fitted on all development data.

        Args:
            board: The run's board.
            selected: The selected trial.
            task: The resolved task.

        Returns:
            The refit made during selection if there is one, else a new fit.
        """
        pipeline = board.get(selecting.Choice).refits.get(selected.identifier)
        partition = board.get(profiling.Partition)
        if pipeline is None:
            split = partition.split
            pipeline = strategies.Strategy.lookup(selected.strategy).build(
                partition.profile.plan,
                board.services.registry.get(selected.model),
                task,
                board.services.spec.validation.seed,
                selected.params,
                featurise=board.get(ingestion.Intake).kind.featurise,
            )
            pipeline.fit(split.features, split.target)
        return pipeline

    def ship(
        self,
        board: engine.Board,
        evaluated: Any,
        rows: tuple[pandas.DataFrame, pandas.Series],
        pseudolabels: examination.Pseudolabels,
        due: float | None,
    ) -> tuple[Any, records.Layout]:
        """The frozen choice refit on development and test rows, to serve.

        Selection and the test score are done, so the held-out rows have no
        further use as a judge; a model fitted on every row is expected to
        be at least as good as the one evaluated, as a practitioner refits
        on all data after choosing. The same configuration, pseudo-labels,
        decision threshold and group thresholds are kept; rows keep their
        ingested order. The reported test metrics stay those of
        `evaluated`, which never saw the test rows, so they are a
        conservative estimate for the served model. The refit is skipped,
        on record, when a charter governs the run (its confirmatory claim
        is about the evaluated model itself), when training was streamed,
        or when its priced cost would not end before `due` (`Order.withhold`).
        Under hard enforcement it runs in a served process killed at `due`
        (`Order.dispatch`); a refit cut off there is recorded the same way, and
        `evaluated` is shipped in its place.

        Args:
            board: The run's board, holding the split and the selection.
            evaluated: The evaluated model, wrapped as it was scored.
            rows: The opened test rows and labels.
            pseudolabels: The final fit's self-training judgement; the
                refit self-trains again when the pseudo-labels were used.
            due: Monotonic time the refit must end by (None = no limit):
                the stage's end, before the packaging reserve.

        Returns:
            The model to serve and the record of the refit (`refit`, the
            `rows` it was fitted on and the `reason` it was skipped).
        """
        reason = Order.withhold(board, len(rows[0]))
        fitted = None
        if not reason:
            fitted, reason = Order.prepare(board, rows, pseudolabels).dispatch(
                due,
                board.services.spec.resources,
                board.journal.forgo,
            )
        if fitted is None:
            logger.info("the refit on every row was not shipped")
            reason = f"{reason}; the development refit is shipped instead"
            board.journal.forgo("refit on every row", reason)
            return evaluated, {
                "refit": False,
                "rows": len(board.get(profiling.Partition).split.features),
                "reason": reason,
            }
        count = len(board.get(profiling.Partition).split.features)
        count += len(rows[0])
        logger.info("the model refit on all %d rows is shipped", count)
        board.journal.emit(
            "model.shipped",
            f"selected model refit on all {count} rows to serve",
            data={"rows": count},
        )
        return thresholds.Wrapper.transplant(evaluated, fitted), {
            "refit": True,
            "rows": count,
            "reason": "",
        }

    def train(
        self,
        board: engine.Board,
        watch: pacing.Watch,
        selected: experiments.Trial,
    ) -> tuple[Any, examination.Pseudolabels]:
        """The final fit: the development refit, pseudo-labels, streamed pass.

        The development refit (when selection made none) cannot be bounded:
        the evaluation needs the model, and the fit does not read the clock.
        It is noted before it starts when priced past the stage's end. The
        streamed pass reads the clock before each batch and stops within one
        batch of the stage's end, on record (`remedy.Remedy.relearn`).
        Pseudo-labelling reads the clock only before each fold of its
        judgement, and its final self-training not at all, so the whole step
        is priced (`cost.Schedule.labelcost`) and refused, on record, when it
        would not end by the stage's end; the outcome is then that of a
        judgement abandoned for time: no pseudo-labels.

        Args:
            board: The run's board.
            watch: The stage's watch, which prices and times the steps.
            selected: The selected trial.

        Returns:
            The pipeline to carry forward and the judgement's record.
        """
        if selected.identifier not in board.get(selecting.Choice).refits:
            watch.admit(
                "refit",
                cost.Schedule(board=board).refitcost(selected),
                MANDATORY,
            )
        task = board.get(profiling.Partition).task
        pipeline = watch.run("refit", self.refit, board, selected, task)
        pipeline, pseudolabels = self.relabel(board, watch, selected, pipeline)
        return watch.run("relearn", self.relearn, board, pipeline), pseudolabels

    def relabel(
        self,
        board: engine.Board,
        watch: pacing.Watch,
        selected: experiments.Trial,
        pipeline: Any,
    ) -> tuple[Any, examination.Pseudolabels]:
        """Pseudo-labels the final fit when its priced cost fits the stage.

        Args:
            board: The run's board.
            watch: The stage's watch, which prices and times the step.
            selected: The selected trial.
            pipeline: The fitted final model.

        Returns:
            The pipeline to carry forward and the judgement's record (see
            `train`).
        """
        data = board.services.spec.data
        unlabeled = board.get(labelling.Resolution).unlabeled
        if (
            data.unlabeled == "pseudo_label"
            and unlabeled is not None
            and watch.admit(
                "pseudolabel",
                cost.Schedule(board=board).labelcost(selected, len(unlabeled)),
                "it is skipped; the final fit has no pseudo-labels",
            )
        ):
            return pipeline, examination.Pseudolabels(
                record={
                    "unlabeled_rows": len(unlabeled),
                    "confidence": data.confidence,
                    "outcome": None,
                    "used": False,
                }
            )
        judged: tuple[Any, examination.Pseudolabels] = watch.run(
            "pseudolabel", self.pseudolabel, board, selected, pipeline
        )
        return judged


class Assessment(Refitting):
    """Refits the frozen candidate and opens the locked test set once.

    The steps whose time scales with the data are bounded where they can
    be, against the stage's end (the run's end less the packaging reserve,
    `cost.Schedule.hold`): the refit on every row runs in a served process
    killed at that end, the development refit shipped in its place
    (`Order.dispatch`); pseudo-labelling is refused before it starts when
    its priced cost does not fit (`relabel`); the serving measurement times
    fewer rows (`cost.Schedule.meter`); the diagnostics run under hard
    deadlines (`summary.Served.sweep`) and the holistic probes under
    cooperative ones within `summary.Audit.allowance`; the streamed pass
    (`relearn`) stops within one batch of the stage's end, on record
    (`remedy.Remedy.relearn`). Two cannot be bounded, because the evaluation
    needs them: the development refit (priced when the trial was selected,
    `cost.Schedule.affordable`) and scoring the test rows (`measure`). Each
    runs to completion in this process; one that starts priced past the
    stage's end is noted before it starts (`pacing.Watch.admit`), and a late
    stage is noted when it ends (`pacing.Watch.close`), so no overrun is
    silent.
    """

    recorded: ClassVar[str] = "FinalEvaluationStage"
    requires: ClassVar[tuple[type, ...]] = (selecting.Selection,)
    makes: ClassVar[type[products.Product] | None] = Exam
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.TESTING
    )

    def describe(self, board: engine.Board) -> str:
        """Names the selected model.

        Args:
            board: The run's board, holding the selected trial.

        Returns:
            The text "final one-time test evaluation of" and the model name.
        """
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        return f"final one-time test evaluation of {selected.model}"

    def execute(self, board: engine.Board) -> Exam:
        """Refits on all development data and evaluates on the test set.

        A forecast is first backtested (`Examination.backtest`), blocking a
        short panel. Reuses the selection's refit if there is one. Applies
        pseudo-labeling, streamed training, the decision threshold and the
        fairness mitigation, registers the coverage claim, then opens the
        locked rows once, after the selection is frozen (`unlock`), for the
        reports and the holistic suite (`examine`, `audit`). The bundle's
        model is the choice refit on every row (`ship`). Each step is timed
        (`pacing.Watch`).

        Args:
            board: The run's board; its journal records events and files.

        Returns:
            The final model, test rows and evaluation, with the parts.
        """
        board.services.check()
        schedule = cost.Schedule(board=board)
        appraisal = scoring.Appraisal(board=board)
        watch = pacing.Watch.begin(
            board,
            self.recorded,
            board.services.governor.until("finish") - schedule.hold(),
        )
        rolling = watch.run("backtest", self.backtest, board)
        split = board.get(profiling.Partition).split
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        pipeline, pseudolabels = self.train(board, watch, selected)
        pipeline, threshold = watch.run("choose", appraisal.choose, pipeline)
        pipeline, remedy = watch.run(
            "mitigate", self.mitigate, board, selected, pipeline
        )
        claim = self.pledge(board)
        rows = watch.run("unlock", self.unlock, board, threshold)
        locked = split.test
        usage = watch.run("meter", schedule.meter, pipeline, split.features)
        watch.admit("measure", 0.0, f"it is unpriced; {MANDATORY}")
        scores = watch.run("measure", self.measure, board, pipeline, *rows)
        shipped, refit = watch.run(
            "ship", self.ship, board, pipeline, rows, pseudolabels, watch.due
        )
        readings = watch.run("examine", self.examine, board, pipeline, *rows)
        audit = watch.run("audit", self.audit, board, pipeline, rows, readings)
        benefit = watch.run(
            "appraise", appraisal.appraise, pipeline, *rows, threshold
        )
        decision = examination.Decision(
            threshold=threshold, benefit=benefit, claim=claim
        )
        watch.run("decide", self.decide, board, pipeline, *rows, decision)
        evaluation = watch.run(
            "document",
            self.document,
            board,
            pipeline,
            rows,
            scores,
            (pseudolabels, remedy),
            {"decision": threshold, "net_benefit": benefit},
        )
        watch.close()
        evaluation.update(
            self.stamp(board, usage, locked, rolling, refit, readings, audit)
        )
        return Exam(
            evaluation=evaluation,
            pipeline=pipeline,
            shipped=shipped,
            rows=rows,
            pseudolabels=pseudolabels,
            remedy=remedy,
            decision=decision,
            readings=readings,
            audit=audit,
        )

    def unlock(
        self,
        board: engine.Board,
        decision: records.Layout | None,
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Opens the locked rows once, bound to the frozen selection.

        The rows are first put in the custody of the run's journal
        (`custodian.Custodian`), which records their opening. Emits
        `test.opened` with the rows released and the split's fingerprint.

        Args:
            board: The run's board, holding the split and the selection.
            decision: The decision threshold the selection is frozen with.

        Returns:
            The test features and labels.
        """
        split = board.get(profiling.Partition).split
        binding = board.get(selecting.Choice).pin(decision)
        if not isinstance(split.test, custodian.Custodian):
            split.test = custodian.Custodian(
                split.test,
                journal.Journal.locate(board.services.workspace.directory),
            )
        locked = split.test
        locked.bind(binding)
        features, target = locked.open(locked.mint(), binding)
        logger.info("the locked test set is opened once")
        if (
            board.services.spec.data.weight == tasks.FAIRNESS_WEIGHT
            and tasks.FAIRNESS_WEIGHT not in features
        ):
            # Reweighing weights development rows only; locked rows carry a
            # neutral weight so the pipeline finds the column it expects.
            features = features.assign(**{tasks.FAIRNESS_WEIGHT: 1.0})
        board.journal.emit(
            "test.opened",
            "locked test set released once, after selection was frozen",
            data={
                "rows": len(features),
                "fingerprint": split.manifest.fingerprint,
            },
        )
        return features, target

    @staticmethod
    def stamp(
        board: engine.Board,
        usage: Any,
        locked: Any,
        rolling: records.Layout | None,
        refit: records.Layout,
        readings: examination.Readings,
        audit: summary.Audit,
    ) -> records.Layout:
        """The evaluation record's entries after the decision.

        The resource limits are read here, at the end of the final evaluation;
        packaging reads them again at its own end (`packaging.Packaging`).

        Args:
            board: The run's board, holding the governor and the journal.
            usage: The serving measurement (`cost.Schedule.meter`).
            locked: The test rows' custodian, which knows if they were opened.
            rolling: The forecast backtest's record, or None.
            refit: The record of the refit on every row (`Assessment.ship`).
            readings: The reference scores and diagnostic reports.
            audit: The holistic assessment of the test rows.

        Returns:
            The entries from `resources` to `reproducibility`, in order,
            then the encoded assessment (`releasing.ASSESSMENT`, None when
            none was conducted): packaging adds the card reconciliation
            (N2) to it, and the default release gates rule on it.
        """
        return {
            "resources": usage.encode(),
            "resource_limits": board.services.governor.report(),
            "skipped_for_time": board.journal.skipped,
            "test_set_opened": locked.opened,
            "rolling": rolling,
            "shipped": refit,
            "diagnostics": sorted(readings.diagnostics),
            "elapsed_seconds": board.services.elapsed(),
            "reproducibility": (
                "same seed/data/environment replays; threaded backends may "
                "differ"
            ),
            releasing.ASSESSMENT: None
            if audit.assessment is None
            else audit.assessment.encode(),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Order:
    """A refit on every row, as the served process receives it.

    Attributes:
        model: The unfitted pipeline.
        features: Every row's features.
        target: Every row's labels.
        unlabeled: Rows to self-train on, or None.
        confidence: The self-training confidence.
        selftrain: Whether the fit self-trains on `unlabeled`.
    """

    model: Any
    features: pandas.DataFrame
    target: pandas.Series
    unlabeled: pandas.DataFrame | None = None
    confidence: float = 0.0
    selftrain: bool = False

    def dispatch(
        self,
        due: float | None,
        resources: Any,
        forgo: Callable[[str, str], None],
    ) -> tuple[Any, str]:
        """Fits an order, killed at `due` under hard enforcement.

        Under hard enforcement the order is sent once to a served process
        (`deadline.Server`), over a pipe only this process holds, and the fit
        runs there, killed once `due` passes, so it ends by `due` plus
        `limits.SLACK_SECONDS` whatever the fit does; the fitted pipeline comes
        back over that pipe. When the order cannot be served (it does not
        pickle) it is fitted here, on record, bounded only by the price checked
        before it (`Order.withhold`); under cooperative enforcement it is fitted
        here.

        Args:
            due: Monotonic time it must end by (None = no limit).
            resources: The run's resource limits (enforcement, memory, CPUs).
            forgo: Records work done without its hard deadline.

        Returns:
            The fitted pipeline and "", or None and why it was cut off.
        """
        if resources.enforcement != "hard":
            return Fitter().fit(self), ""
        server = deadline.Server(
            self, (Fitter(),), resources.memory, resources.cpu
        )
        try:
            refused = server.ready(due)
            if refused is not None:
                forgo(
                    "hard deadline of the refit on every row",
                    f"{refused}; it ran in this process, bounded by its price "
                    "only",
                )
                return Fitter().fit(self), ""
            if server.process is None:
                return None, (
                    f"{deadline.CUT}: the served process was not ready by the "
                    "refit's deadline"
                )
            try:
                return server.call(0, "fit", {}, due), ""
            except deadline.CutError as error:
                # handled: returned as the reason; `ship` records it
                return None, str(error)
            except deadline.CallError as error:
                # handled: the served fit raised or its model would not come
                # back; fitted here, on record, so a real fault raises as it
                # does under cooperative enforcement
                forgo(
                    "hard deadline of the refit on every row",
                    f"the served refit failed ({error}); it ran in this "
                    "process, bounded by its price only",
                )
                return Fitter().fit(self), ""
        finally:
            server.stop()

    @classmethod
    def prepare(
        cls,
        board: engine.Board,
        rows: tuple[pandas.DataFrame, pandas.Series],
        pseudolabels: examination.Pseudolabels,
    ) -> "Order":
        """The refit of the frozen choice on development and test rows.

        Args:
            board: The run's board, holding the split and the selection.
            rows: The opened test rows and labels.
            pseudolabels: The final fit's self-training judgement; the refit
                self-trains again when the pseudo-labels were used.

        Returns:
            The order, with a new unfitted pipeline.
        """
        partition = board.get(profiling.Partition)
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        features, target = cls.pool(partition.split, rows)
        model = strategies.Strategy.lookup(selected.strategy).build(
            partition.profile.plan,
            board.services.registry.get(selected.model),
            partition.task,
            board.services.spec.validation.seed,
            selected.params,
            featurise=board.get(ingestion.Intake).kind.featurise,
        )
        return cls(
            model=model,
            features=features,
            target=target,
            unlabeled=board.get(labelling.Resolution).unlabeled,
            confidence=board.services.spec.data.confidence,
            selftrain=bool((pseudolabels.record or {}).get("used")),
        )

    @staticmethod
    def withhold(board: engine.Board, tested: int) -> str | None:
        """Why the selected model must not be refit on every row, or None.

        Args:
            board: The run's board, holding the split, selection and governor.
            tested: Number of test rows the refit would add.

        Returns:
            The reason: a charter governs the run, training was streamed, or
            the refit would not end before the packaging reserve.
        """
        if board.services.spec.charter is not None:
            return "a charter governs the run"
        if (
            board.get(ingestion.Intake).stream is not None
            and board.services.spec.data.training == "stream"
        ):
            return "training was streamed"
        split = board.get(profiling.Partition).split
        selected = products.Product.require(
            board.get(selecting.Choice).selected, "selected"
        )
        developed = max(len(split.features), 1)
        return board.services.governor.overdue(
            cost.Schedule(board=board).refitcost(selected)
            * (developed + tested)
            / developed,
            cost.Schedule(board=board).hold(),
        )

    @staticmethod
    def pool(
        split: Any, rows: tuple[pandas.DataFrame, pandas.Series]
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Development and test rows together, in their ingested order.

        Args:
            split: The split, holding the development rows and the manifest.
            rows: The opened test features and labels.

        Returns:
            Every row's features and labels, ordered by row id.
        """
        order = numpy.argsort(
            numpy.concatenate([split.manifest.training, split.manifest.test]),
            kind="stable",
        )
        parts = [split.features, rows[0], split.target, rows[1]]
        parts = [part.copy(deep=False) for part in parts]
        for part in parts:
            # `pandas.concat` compares the parts' `attrs`, which fails when a
            # user's frame keeps a Series there; the pooled rows need none.
            part.attrs = {}
        features = pandas.concat(parts[:2], ignore_index=True)
        target = pandas.concat(parts[2:], ignore_index=True)
        return (
            features.iloc[order].reset_index(drop=True),
            target.iloc[order].reset_index(drop=True),
        )


class Fitter:
    """Fits an `Order`; the served process's only target."""

    def fit(self, order: Order) -> Any:
        """Fits the order's pipeline, then self-trains when asked to.

        Args:
            order: The refit.

        Returns:
            The fitted pipeline.
        """
        fitted = order.model.fit(order.features, order.target)
        if order.selftrain and order.unlabeled is not None:
            fitted = pseudo_labeling.Labeller(
                unlabeled=order.unlabeled, confidence=order.confidence
            ).selftrain(fitted, order.features, order.target)[0]
        return fitted
