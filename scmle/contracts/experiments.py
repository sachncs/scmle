"""Experiment plan and trial result contracts."""

from collections.abc import Mapping
import dataclasses
import enum
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import records

logger = logging.getLogger(__name__)

DEFAULT_STRATEGY = "default"


class Termination(enum.StrEnum):
    """Terminal status of a trial."""

    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"
    PRUNED = "pruned"


class Edict(enum.StrEnum):
    """What the planner did with a technique."""

    INCLUDE = "include"
    REJECT = "reject"
    DEFER = "defer"


@dataclasses.dataclass(frozen=True, slots=True)
class Decision:
    """One auditable planner decision.

    Attributes:
        technique: Model or technique the decision is about.
        action: Whether it was included, rejected or deferred.
        reason: Why.
    """

    technique: str
    action: Edict
    reason: str

    def encode(self) -> dict[str, str]:
        """Returns a JSON-serializable mapping."""
        return {
            "technique": self.technique,
            "action": str(self.action),
            "reason": self.reason,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Plan:
    """Declarative, auditable description of the proposed workflow.

    Attributes:
        identifier: Deterministic identifier.
        task: Resolved task type value.
        metric: Primary metric name.
        validation: Resolved split strategy name.
        candidates: Models that will be trained, in execution order.
        budget: Wall-clock optimization budget, in seconds.
        decisions: Included / rejected / deferred techniques with reasons.
        warnings: Risks surfaced during planning.
        migrations: Version steps of the stored plan.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "plan_id": "identifier",
                "validation_strategy": "validation",
                "candidate_models": "candidates",
                "optimization_budget_seconds": "budget",
            }
        ),
    )

    identifier: str
    task: str
    metric: str
    validation: str
    candidates: tuple[str, ...]
    budget: int
    decisions: tuple[Decision, ...] = ()
    warnings: tuple[str, ...] = ()

    def summary(self) -> str:
        """Returns a human-readable multi-line summary."""
        lines = [
            (
                f"Plan {self.identifier}: {self.task}, "
                f"metric={self.metric}, validation={self.validation}, "
                f"budget={self.budget}s"
            ),
            "Candidates: " + ", ".join(self.candidates),
        ]
        lines += [
            f"  [{d.action}] {d.technique}: {d.reason}" for d in self.decisions
        ]
        lines += [f"  WARNING: {warning}" for warning in self.warnings]
        return "\n".join(lines)

    @classmethod
    def decode(cls, record: dict[str, Any]) -> Self:
        """Rebuilds a plan from `encode` output.

        A stored plan of an older schema version is migrated first. Every
        key written by `encode` is required; a missing key raises
        `KeyError`.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version.

        Returns:
            The plan.
        """
        record = records.History(cls.migrations, cls.__name__).load(record)
        return cls(
            identifier=record["identifier"],
            task=record["task"],
            metric=record["metric"],
            validation=record["validation"],
            candidates=tuple(record["candidates"]),
            budget=record["budget"],
            decisions=tuple(
                Decision(d["technique"], Edict(d["action"]), d["reason"])
                for d in record["decisions"]
            ),
            warnings=tuple(record["warnings"]),
        )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping."""
        return {
            "schema_version": records.ORIGIN + len(self.migrations),
            "identifier": self.identifier,
            "task": self.task,
            "metric": self.metric,
            "validation": self.validation,
            "candidates": list(self.candidates),
            "budget": self.budget,
            "decisions": [d.encode() for d in self.decisions],
            "warnings": list(self.warnings),
        }


@dataclasses.dataclass(slots=True)
class Trial:
    """Outcome of evaluating one complete candidate pipeline.

    Attributes:
        identifier: Identifier within the run.
        model: Candidate model name.
        status: Terminal status.
        metric: Metric name the scores refer to.
        score: Mean cross-validation score (natural units).
        deviation: Standard deviation across folds.
        folds: Per-fold scores.
        seconds: Wall-clock cost of fitting and scoring every fold; it ends
            in `products.TIMING`, so a kept product's digest leaves it out.
        error: Failure or skip reason, empty on success.
        failure: The failure's type, message, traceback and causes
            (`errors.Failure.encode`), empty unless the trial raised.
        params: Hyperparameter overrides (empty for default configuration).
        strategy: Data strategy the candidate was built with.
        access: What each fold's fit and scoring actually received:
            per fold, one record for the fit rows and one for the evaluated
            rows, each holding the row count and a digest of the row ids.
            The ledger checks these observations against the split manifest.
        evaluation: How the candidate was evaluated (metric, number
            of folds, seed, whether weights were used), so a trial is
            reproducible from its own record.
        runtime: Runtime requirements of the candidate (Python version and
            the libraries its model needs).
        training: Per-fold scores on the rows each model was fitted on,
            for the fit-health check (a bounded sample of those rows).
        migrations: Version steps of the stored trial. Version 2 writes
            single-word keys (`identifier`, `model`, `score`, `deviation`,
            `folds`, `fit` in seconds, `access`, `evaluation`, `training`);
            version 3 renames `fit` to `seconds`, the names of the fields. A
            trial carries no version key, so `decode` reads every layout.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "trial_id": "identifier",
                "model_name": "model",
                "score_mean": "score",
                "score_std": "deviation",
                "fold_scores": "folds",
                "fit_seconds": "fit",
                "observed_access": "access",
                "evaluation_config": "evaluation",
                "train_scores": "training",
            }
        ),
        records.Migration(renames={"fit": "seconds"}),
    )

    identifier: str
    model: str
    status: Termination
    metric: str = ""
    score: float = float("nan")
    deviation: float = float("nan")
    folds: list[float] = dataclasses.field(default_factory=list)
    seconds: float = 0.0
    error: str = ""
    failure: Mapping[str, object] = dataclasses.field(default_factory=dict)
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    strategy: str = DEFAULT_STRATEGY
    access: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    evaluation: dict[str, Any] = dataclasses.field(default_factory=dict)
    runtime: dict[str, Any] = dataclasses.field(default_factory=dict)
    training: list[float] = dataclasses.field(default_factory=list)

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        `failure` is written as JSON text (empty when there is none), so a
        leaderboard of trials stays a flat table that Parquet can store.
        """
        record = dataclasses.asdict(self)
        record["status"] = str(self.status)
        record["failure"] = (
            json.dumps(dict(self.failure), sort_keys=True)
            if self.failure
            else ""
        )
        return records.History(self.migrations).upgrade(record, records.ORIGIN)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a trial from `encode` output of any version.

        Args:
            record: A stored trial, with the version-1 keys (`trial_id`,
                `model_name`, ...), the version-2 keys (`identifier`,
                `model`, ..., `fit`) or the version-3 keys (`seconds` in
                place of `fit`).

        Returns:
            The trial; `failure` is parsed back from its JSON text.

        Raises:
            InputError: If the record mixes an old key with its new one.
        """
        layout = records.History(cls.migrations, cls.__name__).load(record)
        layout.pop(records.KEY)
        fields = dict(layout)
        failure = fields.get("failure") or {}
        fields["failure"] = (
            json.loads(failure) if isinstance(failure, str) else failure
        )
        fields["status"] = Termination(fields["status"])
        return cls(**fields)


@dataclasses.dataclass(frozen=True, slots=True)
class Precedent:
    """What is remembered about a past run, for meta-learning.

    Attributes:
        run: Run identifier.
        dataset: Dataset identity (content derived).
        digest: Hash of the dataset contents.
        task: Task type value.
        metric: Optimized metric name.
        fingerprint: Numeric dataset fingerprint.
        model: Winning model name.
        strategy: Winning data strategy.
        score: Cross-validation score of the winner.
    """

    run: str
    dataset: str
    digest: str
    task: str
    metric: str
    fingerprint: dict[str, float]
    model: str
    strategy: str
    score: float
