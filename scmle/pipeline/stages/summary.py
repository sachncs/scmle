"""The test scores, diagnostics and evaluation record of the final model."""

from collections.abc import Callable
from typing import Any
from typing import cast

import numpy
import pandas

from scmle.contracts import experiments
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import confidence
from scmle.evaluation import criteria
from scmle.evaluation import diagnostics
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline import suite
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import reporting
from scmle.pipeline.stages import scoring
from scmle.pipeline.stages import selecting
from scmle.runtime import deadline

BASELINE = "dummy"
# Seconds past `diagnostics.MARGIN` times its share before a served
# diagnostic is cut off (`Remote`): a fresh process pays first-call costs
# (lazy imports, warm-up) the in-process cost models never saw, which
# matter for shares of a few milliseconds. Over 45 diagnostics that ended
# by themselves (philippine and semeion at a 30 s budget, idle and under
# 24 busy processes on 12 cores, macOS arm64, 2026-12-04), the largest time
# past the margin was 0.215 s (robustness, under load); this is about three
# times that, as `limits.KILL_SECONDS` is for its measurement.
STALL_SECONDS = 0.65


class Remote:
    """Stands in for a diagnostic whose report is computed by a `Server`.

    `suite.run` schedules it as it would the diagnostic, by its name, tasks
    and cost model; only `compute` runs in the served process, killed once
    the diagnostic has run `diagnostics.MARGIN` times its share plus
    `STALL_SECONDS`. The margin covers the largest measured-over-predicted
    ratio of the cost models (1.46); a diagnostic further past its share is
    not slow but stuck in one unit of work it cannot leave. The kill never
    comes after the suite's end.

    Attributes:
        server: The process holding the evaluation data and diagnostics.
        position: The diagnostic's position in the server's `targets`.
        end: Monotonic time the suite must end by (None = no limit).
    """

    def __init__(
        self,
        server: deadline.Server,
        position: int,
        end: float | None,
    ) -> None:
        """Keeps the server, the diagnostic's position and the suite's end.

        Args:
            server: The process holding the evaluation data and diagnostics.
            position: The diagnostic's position in the server's `targets`.
            end: Monotonic time the suite must end by (None = no limit).
        """
        self.server = server
        self.position = position
        self.end = end

    @property
    def diagnostic(self) -> diagnostics.Diagnostic:
        """The diagnostic it stands in for."""
        return cast(
            "diagnostics.Diagnostic", self.server.targets[self.position]
        )

    @property
    def name(self) -> str:
        """The diagnostic's name."""
        return self.diagnostic.name

    @property
    def tasks(self) -> frozenset[tasks.Task]:
        """The tasks the diagnostic applies to."""
        return self.diagnostic.tasks

    def estimate(self, inputs: diagnostics.Input) -> float:
        """The diagnostic's predicted seconds (`Diagnostic.estimate`).

        Args:
            inputs: The evaluation data.

        Returns:
            The prediction.
        """
        return self.diagnostic.estimate(inputs)

    def least(self, inputs: diagnostics.Input) -> float:
        """The diagnostic's smallest useful seconds (`Diagnostic.least`).

        Args:
            inputs: The evaluation data.

        Returns:
            The prediction.
        """
        return self.diagnostic.least(inputs)

    def compute(self, inputs: diagnostics.Input) -> records.Layout:
        """The report, computed in the served process under a hard deadline.

        Args:
            inputs: The evaluation data with its share's deadline and pace.

        Returns:
            The diagnostic's report; `skipped`, saying why, when it was cut
            off or its process was lost. Computed here, under its
            cooperative deadline only, when the data could not be served.
        """
        if self.server.refused is not None:
            return self.diagnostic.compute(inputs)
        due = self.end
        if inputs.deadline is not None:
            now = diagnostics.Input.clock()
            share = max(inputs.deadline - now, 0.0)
            stuck = now + diagnostics.MARGIN * share + STALL_SECONDS
            due = stuck if due is None else min(due, stuck)
        try:
            return cast(
                "records.Layout",
                self.server.call(
                    self.position,
                    "compute",
                    {"deadline": inputs.deadline, "pace": inputs.pace},
                    due,
                ),
            )
        except deadline.CutError as error:
            # handled: the report says it was cut off; `examine` records it
            return diagnostics.Diagnostic.skipped(str(error))


def sweep(
    inputs: diagnostics.Input,
    lineup: tuple[diagnostics.Diagnostic, ...],
    limit: tuple[float | None, float | None],
    resources: tasks.Resources,
    forgo: Callable[[str, str], None],
) -> dict[str, records.Layout]:
    """Runs the diagnostic suite, each diagnostic under a hard deadline.

    Under hard enforcement the evaluation data is sent once to a served
    process (`deadline.Server`) and every diagnostic's `compute` runs there
    (`Remote`), killed past its deadline, so the suite ends by its end plus
    `limits.SLACK_SECONDS` whatever a diagnostic does. When the data cannot
    be served, or under cooperative enforcement, the suite runs in this
    process under cooperative deadlines only; the former is recorded.

    Args:
        inputs: The fitted model and the evaluation data.
        lineup: The diagnostics to run.
        limit: The suite's allowance in seconds and the monotonic time it
            must end by (either None = no limit), as `suite.run` takes them.
        resources: The run's resource limits (enforcement, memory, CPUs).
        forgo: Records work reduced or skipped (`Journal.forgo`).

    Returns:
        The reports by name, as `suite.run` returns them.
    """
    total, finish = limit
    if resources.enforcement != "hard":
        return suite.run(inputs, lineup, total, finish)
    ends = [
        bound
        for bound in (
            None if total is None else diagnostics.Input.clock() + total,
            finish,
        )
        if bound is not None
    ]
    end = min(ends) if ends else None
    server = deadline.Server(inputs, lineup, resources.memory, resources.cpu)
    try:
        if (end is None or diagnostics.Input.clock() < end) and server.ready(
            end
        ) is not None:
            forgo(
                "hard deadline of the diagnostics",
                f"{server.refused}; they ran in this process, under "
                "cooperative deadlines only",
            )
        remote = tuple(Remote(server, at, end) for at in range(len(lineup)))
        return suite.run(
            inputs,
            cast("tuple[diagnostics.Diagnostic, ...]", remote),
            total,
            finish,
        )
    finally:
        server.stop()


class Summary(reporting.Reporting):
    """The test scores, diagnostic reports and evaluation record.

    Part of `Assessment`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def measure(
        self,
        board: engine.Board,
        pipeline: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> records.Layout:
        """Scores the final pipeline on the test rows and tracks the scores.

        Args:
            board: The run's board.
            pipeline: The final pipeline.
            features: The test features.
            target: The test labels.

        Returns:
            The test metrics.
        """
        selected = products.require(
            board.get(selecting.Choice).selected, "selected"
        )
        partition = board.get(profiling.Partition)
        task = partition.task
        metric = partition.metric
        test_metrics = board.services.catalog.evaluate(
            pipeline, features, target, task
        )
        board.journal.track(
            selected_strategy=selected.strategy,
            selected_model=selected.model,
            metric=metric.name,
            cv_score=selected.score,
            test_metrics=test_metrics,
        )
        return test_metrics

    def examine(
        self,
        board: engine.Board,
        pipeline: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> examination.Readings:
        """Runs the diagnostic suite on the test rows and writes its reports.

        Each diagnostic runs under a hard deadline (`sweep`); one cut off
        there, or skipped for time, is recorded with `forgo`.

        Args:
            board: The run's board.
            pipeline: The final pipeline.
            features: The test features.
            target: The test labels.

        Returns:
            The model's reference scores on the test rows and the
            diagnostic reports.
        """
        partition = board.get(profiling.Partition)
        split, task = partition.split, partition.task
        data = board.services.spec.data
        custody = board.find(exploration.Custody)
        clustered = custody is not None and custody.column is not None
        governor = board.services.governor
        reports = sweep(
            diagnostics.Input(
                estimator=pipeline,
                features=features,
                target=target,
                task=task,
                metric=partition.metric,
                plan=partition.profile.plan,
                seed=board.services.spec.validation.seed,
                groups=(
                    features[data.group]
                    if (split.manifest.strategy == "group" or clustered)
                    and data.group
                    else None
                ),
                temporal=split.manifest.strategy == "temporal",
                reference=split.features,
                sensitive=tuple(data.sensitive),
            ),
            suite.lineup(),
            (
                self.ration(board),
                governor.until("finish") - cost.hold(board),
            ),
            board.services.spec.resources,
            # The journal is looked up only when a note is recorded.
            lambda work, reason: board.journal.forgo(work, reason),  # noqa: PLW0108
        )
        for name, report_body in reports.items():
            board.journal.write(f"diagnostics/{name}.json", report_body)
            if report_body.get("skipped") is True:
                board.journal.forgo(
                    f"diagnostic {name}", report_body.get("reason", "")
                )
            elif report_body.get("truncated"):
                board.journal.forgo(
                    f"diagnostic {name} (cut short)",
                    str(report_body.get("reason", "")),
                )
        return examination.Readings(
            scoring.anchor(pipeline, features, task), reports
        )

    def document(
        self,
        board: engine.Board,
        pipeline: Any,
        rows: tuple[pandas.DataFrame, pandas.Series],
        test_metrics: records.Layout,
        judged: tuple[examination.Pseudolabels, examination.Remedy],
        verdict: records.Layout,
    ) -> records.Layout:
        """Builds the evaluation record, up to the decision it reports.

        Args:
            board: The run's board.
            pipeline: The final pipeline.
            rows: The test features and labels.
            test_metrics: The test metrics.
            judged: The final fit's self-training judgement and the
                group-threshold remedy.
            verdict: The decision threshold (`decision`) and its net benefit
                (`net_benefit`).

        Returns:
            The record's entries from `run_id` to `net_benefit`, in order.
        """
        partition = board.get(profiling.Partition)
        split = partition.split
        choice = board.get(selecting.Choice)
        selected = products.require(choice.selected, "selected")
        task = partition.task
        metric = partition.metric
        features, target = rows
        pseudolabels, remedy = judged
        return {
            "run_id": store.run if (store := board.services.store) else "",
            "task": task.value,
            "metric": metric.name,
            "metric_greater_is_better": metric.maximize,
            "selection_policy": board.services.policy.description,
            "selected_model": selected.model,
            "selected_trial_id": selected.identifier,
            "selected_params": selected.params,
            "selected_strategy": selected.strategy,
            "selected_cv_score": selected.score,
            "selected_cv_std": selected.deviation,
            "fit_health": self.diagnose(board, selected),
            "cv_confidence": self.assure(board),
            "baseline_cv_score": self.baseline(board),
            "test_metrics": test_metrics,
            "weighted_test_metrics": self.weigh(
                board, pipeline, features, target
            ),
            "semi_supervised": pseudolabels.record,
            "fairness_mitigation": remedy.record,
            "execution_backend": board.services.backend.name,
            "pareto_front": choice.front,
            "evaluation_prevalence": {
                "natural": True,
                "note": "resampling strategies change only training folds; "
                "validation and test rows keep their real class mix",
                "strategy": selected.strategy,
            },
            "success_criteria": [
                r.encode()
                for r in criteria.Criterion.check(
                    board.services.spec.problem.criteria,
                    test_metrics,
                    board.services.catalog,
                )
            ],
            "streamed_locked": self.tally(board, pipeline),
            "uplift": self.report(board, pipeline, features, target),
            "n_dev": len(split.features),
            "n_test": len(features),
            "split_fingerprint": split.manifest.fingerprint,
            "split_strategy": split.manifest.strategy,
            **verdict,
        }

    def baseline(self, board: engine.Board) -> Any:
        """The cross-validation score of the `BASELINE` model.

        Args:
            board: The run's board, holding the trials.

        Returns:
            The mean score of the baseline's successful trial, or None
            when it has none.
        """
        found = next(
            (
                t
                for t in board.journal.trials
                if t.model == BASELINE
                and t.status is experiments.Termination.OK
            ),
            None,
        )
        return found.score if found else None

    def assure(self, board: engine.Board) -> Any:
        """The confidence interval of the selected cross-validation score.

        Args:
            board: The run's board, holding the split, trials and selection.

        Returns:
            The interval record of `confidence.Folds.bound`.
        """
        partition = board.get(profiling.Partition)
        split = partition.split
        selected = products.require(
            board.get(selecting.Choice).selected, "selected"
        )
        metric = partition.metric
        return confidence.Folds(
            scores=selected.folds,
            training=float(
                numpy.mean([len(fold[0]) for fold in split.manifest.folds])
            ),
            validation=float(
                numpy.mean([len(fold[1]) for fold in split.manifest.folds])
            ),
            strategy=split.manifest.strategy,
            candidates=[
                trial.folds
                for trial in board.journal.trials
                if trial.status is experiments.Termination.OK
            ],
            greater=metric.maximize,
        ).bound()

    def weigh(
        self,
        board: engine.Board,
        pipeline: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> records.Layout | None:
        """Scores the test rows under the declared row weights.

        Args:
            board: The run's board.
            pipeline: The final pipeline.
            features: The test features.
            target: The test labels.

        Returns:
            The weighted test metrics, or None without a weight column (the
            fairness reweighing column does not count).
        """
        column = board.services.spec.data.weight
        if not column or column == tasks.FAIRNESS_WEIGHT:
            return None
        return board.services.catalog.evaluate(
            pipeline,
            features,
            target,
            board.get(profiling.Partition).task,
            features[column].to_numpy(dtype=float),
        )
