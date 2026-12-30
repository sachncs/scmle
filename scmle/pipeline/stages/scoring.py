"""Scores and the decision threshold of the final evaluation."""

import dataclasses
import logging
from typing import Any

import numpy
import pandas

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.decision import netbenefit
import scmle.decision.threshold
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import selecting
from scmle.preparation import strategies

COVERAGE_LEVELS = (0.5, 0.8, 0.9, 0.95)


MATRIX_DIMENSIONS = 2

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Appraisal:
    """The decision layer of the final evaluation, read from one board.

    Attributes:
        board: The run's board, supplying the charter, the split and the
            selected trial.
    """

    board: engine.Board

    @staticmethod
    def anchor(
        fitted: Any, features: pandas.DataFrame, task: tasks.Task
    ) -> pandas.Series:
        """Returns model outputs on held-out rows, the output-drift reference.

        Args:
            fitted: The final candidate.
            features: Held-out features.
            task: Resolved task type.

        Returns:
            Positive-class probabilities for binary tasks; for every other
            task the predictions, taking the first column if they are
            two-dimensional.
        """
        if task is tasks.Task.BINARY:
            return pandas.Series(
                fitted.predict_proba(features)[:, 1], name="score"
            )
        predicted = numpy.asarray(fitted.predict(features))
        if predicted.ndim == MATRIX_DIMENSIONS:
            predicted = predicted[:, 0]  # The primary target stands for all.
        return pandas.Series(predicted, name="prediction")

    def slicers(self) -> tuple[str, ...]:
        """Returns the slice columns the charter's uncertainty block declares.

        Returns:
            The declared columns; empty if there is no charter or no
            uncertainty block.
        """
        path = self.board.services.spec.charter
        if not path:
            return ()
        block = sealing.File(path=str(path)).read().charter.uncertainty
        return () if block is None else block.slices

    def decisional(self) -> contracts.Charter | None:
        """Returns the charter when it declares a decision layer, else None.

        Returns:
            The charter if it declares both a decision layer and a cost model,
            else None.
        """
        path = self.board.services.spec.charter
        if path is None:
            return None
        charter = sealing.File(path=str(path)).read().charter
        if charter.decision is None or charter.costs is None:
            return None
        return charter

    def appraise(
        self,
        pipeline: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
        decision: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Returns the net benefit of the frozen rule on the locked test set.

        A guard registered with the rule's hash evaluates the band in a single
        call. The band is simultaneous over the chartered range of threshold
        probabilities and clustered by the group column of a grouped split. The
        claim is `useful` or `not_useful_in_range`; it is tiered `attested` when
        every cost came from a person and the rule's own tier is not
        `unverified`, and `unverified` otherwise.

        Args:
            pipeline: The fitted classifier.
            features: The final test rows.
            target: The final test labels.
            decision: The chartered threshold description, or None.

        Returns:
            The net-benefit report with its tier, cost model hash and rule
            hash, or None if the charter has no decision layer and cost model or
            the decision carries no chartered rule.

        Raises:
            ScmleError: If the charter has no cost model; the earlier check of
                `Appraisal.decisional` already returns None then, so this
                guards the type.
        """
        charter = self.decisional()
        if charter is None or decision is None or "f11" not in decision:
            return None
        model = charter.costs
        if model is None:
            raise errors.ScmleError("the charter has no cost model")
        positive = pipeline.classes_[1]
        split = self.board.get(profiling.Partition).split
        clusters = (
            features[self.board.services.spec.data.group]
            if split.manifest.strategy == "group"
            and self.board.services.spec.data.group
            else None
        )
        guard = netbenefit.Examiner(decision["f11"]["rule_hash"])
        report = guard.evaluate(
            decision["f11"]["rule_hash"],
            (target == positive).to_numpy(dtype=float),
            (numpy.asarray(pipeline.predict(features)) == positive).astype(
                float
            ),
            (model.low, model.high),
            clusters=clusters,
            alpha=float(charter.budget.confirmation.alpha),
            replicates=max(charter.budget.permutations, 500),
            seed=charter.seed,
        )
        tier = "unverified" if model.unreviewed else "attested"
        return {
            **report.encode(),
            "tier": "unverified"
            if decision["f11"]["tier"] == "unverified"
            else tier,
            "cost_model_hash": model.digest,
            "rule_hash": decision["f11"]["rule_hash"],
        }

    def choose(self, fitted: Any) -> tuple[Any, records.Layout | None]:
        """Optimizes the binary decision threshold on out-of-fold predictions.

        Only development data is used
        (`scmle.decision.threshold.Chooser.choose`): each validation row is
        scored by a model that never saw it, so the locked test set stays
        untouched.

        Args:
            fitted: The selected candidate, already refit on development data.

        Returns:
            The estimator to evaluate (wrapped with the threshold when one was
            optimized) and a description of the decision. For a task other than
            binary, or with no objective and no chartered decision layer, the
            estimator is returned unchanged with None, as it is (on record) when
            the out-of-fold fits would not end before the packaging reserve. A
            charter's cost model takes precedence over the specification's
            objective and is always applied.
        """
        decision = self.board.services.spec.decision
        partition = self.board.get(profiling.Partition)
        task = partition.task
        chartered = self.decisional()
        if task is not tasks.Task.BINARY or (
            decision.objective == "none" and chartered is None
        ):
            return fitted, None
        split = partition.split
        selected = products.Product.require(
            self.board.get(selecting.Choice).selected, "selected"
        )
        if chartered is None:
            governor = self.board.services.governor
            reason = governor.overdue(
                cost.Schedule.foldcost(selected) * len(split.manifest.folds),
                cost.Schedule(board=self.board).hold(),
            )
            if reason is not None:
                self.board.journal.forgo("decision threshold", reason)
                return fitted, None
        strategy = strategies.Strategy.lookup(selected.strategy)
        adapter = self.board.services.registry.get(selected.model)
        plan = partition.profile.plan
        seed = self.board.services.spec.validation.seed
        chooser = scmle.decision.threshold.Chooser(
            fitted=fitted, charter=chartered, seed=seed
        )
        return chooser.choose(
            lambda: strategy.build(
                plan,
                adapter,
                task,
                seed,
                selected.params,
                featurise=self.board.get(ingestion.Intake).kind.featurise,
            ),
            (split.features, split.target),
            split.manifest.folds,
            decision,
        )
