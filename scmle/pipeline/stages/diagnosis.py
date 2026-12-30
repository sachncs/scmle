"""Post-selection diagnostics run while packaging."""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import functools
import logging
from typing import Any
from typing import cast

import numpy
from sklearn import base

from scmle.contracts import experiments
from scmle.contracts import records
from scmle.contracts import tasks
import scmle.contracts.models
from scmle.evaluation import backtest
from scmle.evaluation import bias_variance
from scmle.evaluation import learning_curve
from scmle.evaluation import nested
from scmle.evaluation import sensitivity
import scmle.evaluation.metrics
from scmle.pipeline import engine
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import calibration
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.preparation import strategies

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Diagnostics:
    """The post-selection diagnostics of the selected model.

    Each report is None when it was not computed (budget spent, too few
    rows, or the task does not allow it). A nested, bias-variance or
    sensitivity report or learning curve whose fits raised is a record with
    a `skipped` reason (`Diagnosis.guard`), which the report names as such.

    Attributes:
        curve: The learning curve on the first fold.
        nested: The nested cross-validation estimate.
        variance: The bias-variance decomposition.
        sensitivity: The hyperparameter sensitivity.
    """

    curve: records.Layout | None
    nested: records.Layout | None
    variance: records.Layout | None
    sensitivity: records.Layout | None

    def entries(self) -> records.Layout:
        """The evaluation record's diagnostic entries, in record order.

        Returns:
            The learning curve, nested CV, bias-variance and sensitivity.
        """
        return {
            "learning_curve": self.curve,
            "nested_cv": self.nested,
            "bias_variance": self.variance,
            "sensitivity": self.sensitivity,
        }


class Resampling(calibration.Calibration):
    """The diagnostics that refit the selected candidate on resamples.

    Part of `Packaging` through `Diagnosis`, which inherits these methods
    unchanged; abstract, never run on its own.
    """

    def recipe(
        self, board: engine.Board, selected: experiments.Trial
    ) -> Callable[[Mapping[str, Any] | None], Any]:
        """Builds the selected candidate from given parameters.

        The candidate is featurised by the data's kind (`kinds.Kind.featurise`).

        Args:
            board: The run's board, holding the partition and the intake.
            selected: The selected trial.

        Returns:
            The builder of the unfitted candidate from its parameters.
        """
        partition = board.get(profiling.Partition)
        return functools.partial(
            strategies.Strategy.lookup(selected.strategy).build,
            partition.profile.plan,
            board.services.registry.get(selected.model),
            partition.task,
            board.services.spec.validation.seed,
            featurise=board.get(ingestion.Intake).kind.featurise,
        )

    def decompose(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Splits the selected model's error into bias and variance.

        Args:
            board: The run's board, holding the split and settings.
            selected: The selected trial.

        Returns:
            The decomposition; a record with a `skipped` reason when the task is
            not binary, multiclass or regression, or the budget was spent; None
            when no replicates are configured.
        """
        replicates = board.services.spec.selection.replicates
        partition = board.get(profiling.Partition)
        task = partition.task
        if not replicates:
            return None
        if task not in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ):
            return {"skipped": f"not defined for {task.value}"}
        split = partition.split
        build = self.recipe(board, selected)
        found = bias_variance.Refits(
            build=lambda: build(selected.params),
            features=split.features,
            target=split.target,
            classification=task.classification,
            replicates=replicates,
            seed=board.services.spec.validation.seed,
            stop=lambda: bool(
                cost.Schedule(board=board).halt(
                    selected, "bias-variance estimate"
                )
            ),
        ).decompose()
        if found is None:
            return {"skipped": "time budget spent or too few predictions"}
        return found.encode()

    def sensitivity(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Measures how the selected model's score varies with its inputs.

        The sources are the training seed, the resample and the split, and
        added noise. Fewer rows than the analysis minimum
        (`sensitivity.MIN_ROWS`) raise `ValueError` from
        `sensitivity.Sensitivity.analyze`.

        Args:
            board: The run's board, holding the split and settings.
            selected: The selected trial.

        Returns:
            The spread report with its dominant source; a record with a
            `skipped` reason for other tasks or when the budget was spent; None
            when no repeats are configured.
        """
        repeats = board.services.spec.selection.repeats
        partition = board.get(profiling.Partition)
        task = partition.task
        if not repeats:
            return None
        if task not in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ):
            return {"skipped": f"not defined for {task.value}"}
        if cost.Schedule(board=board).halt(selected, "sensitivity analysis"):
            return {"skipped": "time budget spent"}
        split = partition.split
        if len(split.target) < sensitivity.MIN_ROWS:
            return {"skipped": "too few rows"}
        build = self.recipe(board, selected)
        metric = partition.metric
        scorer = metric.scorer(
            scmle.evaluation.metrics.Repertoire.positive(split.target, task)
        )
        report = sensitivity.Sensitivity.analyze(
            sensitivity.Trials(
                build=lambda: build(selected.params),
                features=split.features,
                target=split.target,
                scorer=scorer,
                repeats=repeats,
                seed=board.services.spec.validation.seed,
            )
        )
        return {**report.encode(), "dominant": report.dominant()}

    def revalidate(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Estimates the optimism of the winning score by nested validation.

        Args:
            board: The run's board, holding the split and settings.
            selected: The selected trial.

        Returns:
            The nested-score record, with the mean and optimism in the metric's
            natural direction; a record with a `skipped` reason when the
            validation strategy is not random or stratified, the budget was
            spent or there were too few rows; None when nested validation is
            off.
        """
        if not board.services.spec.selection.nested:
            return None
        partition = board.get(profiling.Partition)
        split = partition.split
        if split.manifest.strategy not in {"random", "stratified"}:
            return {
                "skipped": f"not defined for {split.manifest.strategy} "
                "validation"
            }
        if cost.Schedule(board=board).halt(selected, "nested validation"):
            return {"skipped": "time budget spent"}
        task = partition.task
        adapter = board.services.registry.get(selected.model)
        build = self.recipe(board, selected)
        metric = partition.metric
        positive = scmle.evaluation.metrics.Repertoire.positive(
            split.target, task
        )
        result = nested.Scores.nest(
            build,
            adapter.space,
            split.features,
            split.target,
            [(f[0], f[1]) for f in split.manifest.folds],
            metric.scorer(positive),
            task.classification,
            board.services.spec.validation.seed,
            stop=lambda: bool(
                cost.Schedule(board=board).halt(selected, "nested validation")
            ),
        )
        if result is None:
            return {"skipped": "time budget spent or too few rows"}
        sign = 1.0 if metric.maximize else -1.0
        record = result.encode()
        record["mean_natural"] = sign * result.mean
        record["optimism_natural"] = sign * result.optimism
        return record


class Diagnosis(Resampling):
    """Post-selection diagnostics of the selected model.

    Part of `Packaging`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def probe(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> Diagnostics:
        """Computes the diagnostics, in the order their fits are budgeted.

        A diagnostic whose refits raise (`guard`) is skipped, never the run:
        these refits train on slices far smaller than the selected fit's,
        where a model can refuse a split its full fit accepts.

        Args:
            board: The run's board, holding the split, metric and budget.
            selected: The selected trial.

        Returns:
            The learning curve, nested CV, bias-variance and sensitivity.
        """
        return Diagnostics(
            curve=self.guard("learning curve", self.chart, board, selected),
            nested=self.guard(
                "nested validation", self.revalidate, board, selected
            ),
            variance=self.guard(
                "bias-variance", self.decompose, board, selected
            ),
            sensitivity=self.guard(
                "sensitivity", self.sensitivity, board, selected
            ),
        )

    def guard(
        self,
        name: str,
        compute: Callable[
            [engine.Board, experiments.Trial], dict[str, Any] | None
        ],
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Runs one diagnostic, turning a refused refit into a skip.

        Only `ValueError` (scikit-learn's refusal of a split, a class count
        or a shape, and NumPy's `LinAlgError`) and `ArithmeticError` are
        caught; anything else is a defect and propagates.

        Args:
            name: The diagnostic's name, for the log and the reason.
            compute: The diagnostic's method.
            board: The run's board.
            selected: The selected trial.

        Returns:
            The diagnostic's own result; on a caught failure a record whose
            `skipped` reason names the error.
        """
        try:
            return compute(board, selected)
        except (ValueError, ArithmeticError) as error:
            logger.warning(
                "%s skipped: its refits raised %s: %s",
                name,
                type(error).__name__,
                error,
            )
            return {"skipped": f"failed: {type(error).__name__}: {error}"}

    def chart(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Returns the selected candidate's learning curve on its first fold.

        Args:
            board: The run's board, holding the split, metric and budget.
            selected: The selected trial, used to build the model.

        Returns:
            The curve as a record, or None when the budget is spent, the
            fold has too few training rows or too few usable points result.
        """
        if cost.Schedule(board=board).halt(selected, "learning curve"):
            return None
        partition = board.get(profiling.Partition)
        split = partition.split
        template = self.recipe(board, selected)(selected.params)
        metric = partition.metric
        fit_positions, evaluate_positions = split.manifest.folds[0]
        curve = learning_curve.Curve.compute(
            template,
            split.features,
            split.target,
            fit_positions,
            evaluate_positions,
            metric.scorer(
                scmle.evaluation.metrics.Repertoire.positive(
                    split.target,
                    partition.task,
                )
            ),
            metric.maximize,
            lambda: bool(
                cost.Schedule(board=board).halt(selected, "learning curve")
            ),
        )
        return None if curve is None else curve.encode()

    def forecast(
        self,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> dict[str, Any] | None:
        """Per-step errors against baselines, and one row per rolling origin.

        The locked rows give the headline comparison. Each cross-validation
        fold (an origin) refits the selected candidate on its past and scores
        the future that followed.

        Args:
            board: The run's board, holding the split and test rows.
            selected: The selected trial.

        Returns:
            A record with the headline `steps` (None if the test rows were not
            opened), the per-origin `origins` and the `seasonal_period`, or
            None when the time budget is spent.
        """
        if cost.Schedule(board=board).halt(selected, "forecast backtest"):
            return None
        partition = board.get(profiling.Partition)
        split = partition.split
        data = board.services.spec.data
        template = self.recipe(board, selected)(selected.params)
        fitted = []
        for fit_positions, evaluate_positions in split.manifest.folds:
            if cost.Schedule(board=board).halt(selected, "forecast backtest"):
                return None
            fit = numpy.asarray(fit_positions)
            held = numpy.asarray(evaluate_positions)
            model = cast(
                "scmle.contracts.models.Estimator", base.clone(template)
            ).fit(split.features.iloc[fit], split.target.iloc[fit])
            fitted.append(
                (
                    model,
                    split.features.iloc[held],
                    split.target.iloc[held],
                )
            )
        headline = None
        exam = board.get(assessment.Exam)
        if exam.rows is not None:
            features, target = exam.rows
            headline = backtest.Origin(
                estimator=exam.pipeline,
                features=features,
                primary=target,
            ).report(partition.seasonal)
        return {
            "steps": headline,
            "origins": backtest.Origin.table(fitted),
            "seasonal_period": data.period,
        }
