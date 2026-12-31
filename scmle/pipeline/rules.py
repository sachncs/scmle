"""Planning facts, the rule interface and the resource and data rules.

A `Refiner` filters the candidate models and records why. The rules here
look at the specification and the data (memory, budget, streaming,
persistence, cardinality, exclusions); `planner` holds the rest of the chain
and the `Planner` that applies it.
"""

import abc
from collections.abc import Callable
import dataclasses
import logging

from scmle.contracts import data
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks
import scmle.contracts.models
from scmle.models.sklearn import classical
from scmle.pipeline import pricing
from scmle.runtime import budget

logger = logging.getLogger(__name__)

EXPENSIVE_COST = 3
FAST_EXCEPTIONS = frozenset(
    {
        "hist_gradient_boosting",
        "multi_hist_gradient_boosting",
        "ordinal_hist_gradient_boosting",
        "pointwise_ranker",
        "uplift_t_learner",
    }
)
"""Boosted learners cheap enough to keep on a tight budget, one per task."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Situation:
    """Facts available to planning rules.

    Attributes:
        spec: Project specification.
        profile: Dataset profile.
        task: Resolved task type.
        models: Models a human approved, or None for no restriction.
        history: Past runs available for meta-learning.
        cost: The preparation cost model of the data's kind
            (`kinds.Kind.cost`): seconds from rows, columns, classes and
            budget.
    """

    spec: tasks.Config
    profile: data.Portrait
    task: tasks.Task
    models: tuple[str, ...] | None = None
    history: tuple[experiments.Precedent, ...] = ()
    cost: Callable[[int, int, int, float], float] = pricing.Price.estimate

    def shape(self) -> tuple[int, int, int]:
        """Returns the profiled table's shape the cost models read.

        Returns:
            Development rows, feature columns and target classes (0 when the
            profile counts none).
        """
        rows = self.profile.manifest.rows
        columns = len(self.profile.plan.features)
        classes = int(self.profile.summary.get("n_classes", 0) or 0)
        return rows, columns, classes

    def window(self) -> float:
        """Estimates the trial window of a run on the profiled table.

        Returns:
            The budget less the preparation estimate, the post-training
            reserve (`budget.Shape.reservation`) and the holistic suite's
            share of what they and the first honest trial leave
            (`budget.Shape.assure`), never below zero.
        """
        rows, columns, classes = self.shape()
        seconds = self.spec.resources.budget
        table = budget.Shape(
            rows=rows,
            columns=columns,
            classes=classes,
            assured=self.spec.assurance.budget,
        )
        held = sum(table.reservation(seconds).values())
        prepared = self.cost(rows, columns, classes, seconds)
        held += table.assure(seconds - prepared - table.cheapest() - held)
        return max(seconds - prepared - held, 0.0)

    @staticmethod
    def committee(rows: int, columns: int, classes: int) -> int:
        """Fits per default boosted model on a table of `rows` x `columns`.

        `classical.Boosted` averages `Boosted.convene` fits of the labels it
        trains on; a cross-validated trial trains on the `(FOLDS - 1) /
        FOLDS` of the rows outside one fold. The regressor fits once.

        Args:
            rows: Development rows.
            columns: Feature columns.
            classes: Target classes (0 for regression).

        Returns:
            `classical.Boosted.convene` of a fold's fit for a classifier,
            else 1.
        """
        if not classes:
            return 1
        fold = rows * (budget.FOLDS - 1) // budget.FOLDS
        return classical.Boosted.convene(fold, columns, classes)

    def outlasts(self, adapter: scmle.contracts.models.Model) -> bool:
        """Whether a boosted learner's default trial would outlast the window.

        Such a trial is killed when the window closes and leaves no model, so
        on a wide table under a tight budget the cheaper learners run first.

        Args:
            adapter: A candidate.

        Returns:
            True for a learner of `FAST_EXCEPTIONS` whose estimated default
            trial (`budget.Shape.boosted`) is longer than the trial window
            (`window`).
        """
        if adapter.name not in FAST_EXCEPTIONS:
            return False
        rows, columns, classes = self.shape()
        members = self.committee(rows, columns, classes)
        table = budget.Shape(rows=rows, columns=columns, classes=classes)
        return table.boosted(members) > self.window()


class Refiner(abc.ABC):
    """A policy that filters candidates and records its decisions."""

    @abc.abstractmethod
    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Applies the rule.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log to append to.

        Returns:
            The candidates that remain, in the order they will be searched.

        Raises:
            ConfigError: If the rule's input is inconsistent. A rule may also
                raise `BlockedError` when it leaves no workable candidate.
        """


class Memory(Refiner):
    """Rejects models whose estimated training memory exceeds the limit.

    The estimate is `rows x features x 8 bytes x memory_factor`, where the
    factor is each adapter's declared memory characteristic.
    """

    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Drops candidates that would not fit in `resources.memory`.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; a rejection is appended for each model
                dropped.

        Returns:
            The candidates whose estimated training memory is within the limit.
        """
        rows = context.profile.manifest.rows
        width = max(len(context.profile.plan.features), 1)
        limit = context.spec.resources.memory
        base = rows * width * 8 / 1024**3
        kept = []
        for adapter in candidates:
            estimate = base * adapter.capabilities.factor
            if estimate > limit:
                decisions.append(
                    experiments.Decision(
                        technique=adapter.name,
                        action=experiments.Edict.REJECT,
                        reason=(
                            f"estimated training memory {estimate:.2f} GB "
                            f"exceeds the {limit:g} GB limit"
                        ),
                    )
                )
            else:
                kept.append(adapter)
        return kept


class Budget(Refiner):
    """Prefers fast models when the time budget is small."""

    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Drops expensive models and shrinks the search on a tight budget.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; the reduced search and each rejection are
                appended.

        Returns:
            All candidates if the budget is not tight; otherwise those with a
            cost below 3 or listed in `FAST_EXCEPTIONS`, the baselines first,
            then the `FAST_EXCEPTIONS` and then the rest in their order, so a
            trial window that closes early skips a weak model, not the
            boosted learner. A boosted learner that would outlast the whole
            window (`Situation.outlasts`) goes last instead, after the linear
            learners (the trial `budget.Shape.cheapest` bounds) and the rest
            by cost, so the window holds an honest model first.
        """
        if not context.spec.brief:
            return candidates
        search = context.spec.budgeted()
        decisions.append(
            experiments.Decision(
                technique="reduce_search_complexity",
                action=experiments.Edict.INCLUDE,
                reason=(
                    f"time budget < {tasks.FAST_BUDGET_SECONDS}s: tune at most "
                    f"{search.leaders} model(s) with {search.configurations} "
                    "config(s) each and try strategies on at most "
                    f"{context.spec.effective().leaders} model(s)"
                ),
            )
        )
        kept = []
        for adapter in candidates:
            expensive = adapter.capabilities.cost >= EXPENSIVE_COST
            if expensive and adapter.name not in FAST_EXCEPTIONS:
                decisions.append(
                    experiments.Decision(
                        technique=adapter.name,
                        action=experiments.Edict.REJECT,
                        reason=f"time budget < {tasks.FAST_BUDGET_SECONDS}s: "
                        "fast models only",
                    )
                )
            else:
                kept.append(adapter)
        first = [a for a in kept if a.family == "baseline"]
        late = [a for a in kept if context.outlasts(a)]
        first += [
            a for a in kept if a.name in FAST_EXCEPTIONS and a not in late
        ]
        rest = [a for a in kept if a not in first and a not in late]
        if late:
            rest.sort(key=lambda a: (a.family != "linear", a.capabilities.cost))
            decisions.append(
                experiments.Decision(
                    technique="cheapest_learner_first",
                    action=experiments.Edict.INCLUDE,
                    reason=(
                        f"{', '.join(a.name for a in late)} would outlast the "
                        f"{context.window():.1f} s trial window on "
                        f"{len(context.profile.plan.features)} columns; the "
                        "cheaper learners run first"
                    ),
                )
            )
        return first + rest + late


class Streaming(Refiner):
    """Keeps only models that can learn from batches when streaming."""

    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Drops non-incremental models when training on a stream.

        When not streaming, models built only for streaming are dropped instead.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; a rejection is appended for each model
                dropped.

        Returns:
            When streaming, the incremental models and the dummy baseline;
            otherwise the models that are not stream-only.
        """
        if context.spec.data.training != "stream":
            kept = []
            for adapter in candidates:
                if adapter.capabilities.streaming:
                    decisions.append(
                        experiments.Decision(
                            technique=adapter.name,
                            action=experiments.Edict.REJECT,
                            reason="built for data larger than memory; set "
                            "data.memory with training='stream'",
                        )
                    )
                else:
                    kept.append(adapter)
            return kept
        kept = []
        for adapter in candidates:
            if adapter.capabilities.incremental or adapter.name == "dummy":
                kept.append(adapter)
            else:
                decisions.append(
                    experiments.Decision(
                        technique=adapter.name,
                        action=experiments.Edict.REJECT,
                        reason=(
                            "cannot learn incrementally, so it cannot train "
                            "on a stream larger than memory"
                        ),
                    )
                )
        return kept


class Persistence(Refiner):
    """Rejects models that cannot be persisted in a bundle."""

    def apply(
        self,
        context: Situation,  # noqa: ARG002 -- Refiner.apply interface
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Drops adapters whose models are not serializable.

        Args:
            context: Planning facts. Unused.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; a rejection is appended for each model
                dropped.

        Returns:
            The candidates that can be persisted in a bundle.
        """
        kept = []
        for adapter in candidates:
            if adapter.capabilities.serializable:
                kept.append(adapter)
            else:
                decisions.append(
                    experiments.Decision(
                        technique=adapter.name,
                        action=experiments.Edict.REJECT,
                        reason="model cannot be serialized into a bundle",
                    )
                )
        return kept


class Cardinality(Refiner):
    """Plans for categorical features with many levels.

    Native-categorical models are searched first, and regularized target
    encoding is evaluated as a data strategy; neither is assumed to help.
    """

    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Prefers native-categorical models when such features exist.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; records the native-categorical and
                target-encoding decisions.

        Returns:
            The candidates unchanged if there are no high-cardinality features;
            otherwise the same candidates reordered as baselines, native
            categorical models, then the rest.
        """
        wide = context.profile.plan.cardinal
        if not wide:
            return candidates
        native = [
            a
            for a in candidates
            if a.capabilities.categorical
            and a.nominals([0])
            and a.family != "baseline"
            and not (context.spec.brief and context.outlasts(a))
        ]
        if native:
            decisions.append(
                experiments.Decision(
                    technique="native_categorical_boosting",
                    action=experiments.Edict.INCLUDE,
                    reason=(
                        f"{len(wide)} high-cardinality categorical feature(s) "
                        ""
                        f"({', '.join(wide)}); searched first: "
                        + ", ".join(a.name for a in native)
                    ),
                )
            )
        else:
            decisions.append(
                experiments.Decision(
                    technique="native_categorical_boosting",
                    action=experiments.Edict.DEFER,
                    reason="no compatible model handles categoricals natively",
                )
            )
        strategies = context.spec.effective()
        enabled = (
            "target_encoding" in strategies.names and strategies.leaders > 0
        )
        decisions.append(
            experiments.Decision(
                technique="regularized_target_encoding",
                action=experiments.Edict.INCLUDE
                if enabled
                else experiments.Edict.DEFER,
                reason=(
                    "evaluated as the 'target_encoding' strategy on the "
                    "original validation folds"
                    if enabled
                    else "strategy search disabled or 'target_encoding' not "
                    "listed"
                ),
            )
        )
        baselines = [a for a in candidates if a.family == "baseline"]
        rest = [a for a in candidates if a not in baselines + native]
        return baselines + native + rest


class Exclusion(Refiner):
    """Removes the models and families the specification excludes."""

    def apply(
        self,
        context: Situation,
        candidates: list[models.Model],
        decisions: list[experiments.Decision],
    ) -> list[models.Model]:
        """Drops excluded models, recording why.

        Args:
            context: Planning facts.
            candidates: Candidates surviving earlier rules.
            decisions: Decision log; a rejection is appended for each model
                dropped.

        Returns:
            The candidates whose name and family are not excluded.
        """
        spec = context.spec.models
        kept = []
        for adapter in candidates:
            if adapter.name in spec.models:
                reason = "excluded by models.exclude_models"
            elif adapter.family in spec.families:
                reason = f"family '{adapter.family}' is excluded"
            else:
                kept.append(adapter)
                continue
            decisions.append(
                experiments.Decision(
                    technique=adapter.name,
                    action=experiments.Edict.REJECT,
                    reason=reason,
                )
            )
        return kept
