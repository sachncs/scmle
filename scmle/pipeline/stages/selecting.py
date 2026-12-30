"""The selection stage and its Pareto frontier."""

from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import scmle.assurance.framing.claim
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import records
from scmle.data.splitting import splitters
from scmle.evaluation import resources
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline import strategist
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import training
from scmle.preparation import strategies
import scmle.runtime.state

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Choice(products.Kept):
    """The selected trial and the refits made to choose it.

    Attributes:
        selected: The winning trial.
        refits: Candidates refit on the development data, by trial id.
        front: The measured front, when the Pareto option is on.
        ledger: A charter run's confirmation still to open, if any.
        outcomes: The evidence-based decisions so far.
        skipped: The work reduced or skipped for the budget so far.
    """

    selected: experiments.Trial | None
    refits: dict[str, models.Estimator]
    front: list[records.Layout] | None
    ledger: "exploration.Escrow | None"
    outcomes: list[experiments.Decision]
    skipped: list[dict[str, str]]

    def apply(self, board: object) -> None:
        """Sets the decisions on the run's journal and holds the choice.

        Args:
            board: The run's board.

        Raises:
            KindError: If `board` is not a run's board.
        """
        if not isinstance(board, engine.Board):
            raise errors.KindError("a choice applies to a run's board")
        with board.journal.lock:
            board.journal.outcomes = self.outcomes
            board.journal.skipped = self.skipped
        # Named: a slotted dataclass breaks zero-argument super() before 3.14.
        super(Choice, self).apply(board)

    def summary(self) -> object:
        """Every field in its JSON form but the refits.

        A refit is a fitted model with no JSON form, and a cache: the
        final evaluation refits the selected pipeline when it finds none
        (`assessment`). Whether one was made depends on the serving limits
        and on the time left, so it is no part of the digest; naming the
        choice by what it holds keeps it from being digested by pickled
        bytes and lets a keyless resume rebuild it (`rebuild`).

        Returns:
            The fields; the digest leaves out durations and readings.

        Raises:
            KindError: If another field has no JSON form.
        """
        return {
            "selected": products.Canon.describe(self.selected),
            "front": products.Canon.describe(self.front),
            "ledger": products.Canon.describe(self.ledger),
            "outcomes": [d.encode() for d in self.outcomes],
            "skipped": products.Canon.describe(self.skipped),
        }

    def record(self) -> object | None:
        """The JSON form `rebuild` makes the choice again from.

        Returns:
            The selected trial, the front, the decisions and the skipped
            work as their records write them, the refits left out; None
            while a charter run's confirmation is still pending, which
            holds the exploration rows and has no JSON form (the choice is
            then only kept signed, and a keyless resume selects again).
        """
        if self.ledger is not None:
            return None
        return {
            "selected": (
                None if self.selected is None else self.selected.encode()
            ),
            "front": products.Canon.describe(self.front),
            "outcomes": [d.encode() for d in self.outcomes],
            "skipped": self.skipped,
        }

    @classmethod
    def rebuild(cls, record: object) -> Self | None:
        """Makes the choice again from its `record`, unpickling nothing.

        The rebuilt choice holds no refits; the final evaluation fits the
        selected pipeline again.

        Args:
            record: What `record` returned, parsed from JSON.

        Returns:
            The choice, or None when `record` is not one.
        """
        if not isinstance(record, dict):
            return None
        selected = record["selected"]
        front = record["front"]
        return cls(
            selected=(
                None if selected is None else experiments.Trial.decode(selected)
            ),
            refits={},
            front=None if front is None else [dict(row) for row in front],
            ledger=None,
            outcomes=[
                experiments.Decision(
                    technique=d["technique"],
                    action=experiments.Edict(d["action"]),
                    reason=d["reason"],
                )
                for d in record["outcomes"]
            ],
            skipped=[dict(s) for s in record["skipped"]],
        )

    def pin(self, decision: Mapping[str, Any] | None) -> str:
        """Digest of the frozen selection the test set is released for.

        The single release of the locked rows is bound to it (GATE-3), so the
        release cannot serve a different model, setting or threshold.

        Args:
            decision: The chosen decision threshold, or None.

        Returns:
            SHA-256 of the trial id, model, strategy, parameters and
            threshold, as canonical JSON.

        Raises:
            ScmleError: If no trial was selected.
        """
        selected = products.Product.require(self.selected, "selected")
        frozen = {
            "trial": selected.identifier,
            "model": selected.model,
            "strategy": selected.strategy,
            "params": selected.params,
            "decision": decision,
        }
        text = json.dumps(frozen, sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """A candidate refit on the development rows and measured for serving.

    Attributes:
        trial: The trial it came from.
        candidate: The fitted pipeline.
        usage: Its measured size and latency.
        broken: Serving limits it violates.
    """

    trial: experiments.Trial
    candidate: Any
    usage: resources.Usage
    broken: list[str]

    @classmethod
    def measure(
        cls,
        board: engine.Board,
        trial: experiments.Trial,
        limits: resources.Constraints,
    ) -> Self:
        """Refits a trial's pipeline on the development rows and measures it.

        Args:
            board: The run's board, holding the split, task and profile.
            trial: The candidate's trial.
            limits: The serving limits it is checked against.

        Returns:
            The fitted candidate, its usage and the limits it breaks.
        """
        partition = board.get(profiling.Partition)
        split = partition.split
        candidate = strategies.Strategy.lookup(trial.strategy).build(
            partition.profile.plan,
            board.services.registry.get(trial.model),
            partition.task,
            board.services.spec.validation.seed,
            trial.params,
            featurise=board.get(ingestion.Intake).kind.featurise,
        )
        candidate.fit(split.features, split.target)
        usage = resources.Usage.measure(candidate, split.features)
        return cls(
            trial=trial,
            candidate=candidate,
            usage=usage,
            broken=limits.violations(usage),
        )

    def dominates(self, other: "Candidate", sign: float) -> bool:
        """Tells whether this candidate dominates another.

        Args:
            other: The candidate compared with this one.
            sign: 1 if a higher score is better, -1 if a lower score is better.

        Returns:
            Whether this one is at least as good on score, latency and size
            and better on one of them.
        """
        mine = (sign * self.trial.score, self.usage.latency, self.usage.size)
        theirs = (
            sign * other.trial.score,
            other.usage.latency,
            other.usage.size,
        )
        return (
            mine[0] >= theirs[0]
            and mine[1] <= theirs[1]
            and mine[2] <= theirs[2]
            and (
                mine[0] > theirs[0]
                or mine[1] < theirs[1]
                or mine[2] < theirs[2]
            )
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pick:
    """The trial a selection rule chose, before the confirmation opens.

    Attributes:
        trial: The selected trial.
        front: The measured Pareto front, when the choice was made on it.
    """

    trial: experiments.Trial
    front: list[records.Layout] | None = None

    @classmethod
    def announce(
        cls,
        board: engine.Board,
        selected: experiments.Trial,
    ) -> Self:
        """Emits the `selection.frozen` event for the selected trial.

        Args:
            board: The run's board whose journal receives the event.
            selected: The selected trial.

        Returns:
            The selected trial, as picked without a front.
        """
        board.journal.emit(
            "selection.frozen",
            f"{selected.model}/{selected.strategy}",
            (f"trials/{selected.identifier}.json",),
            {
                "trial_id": selected.identifier,
                "params": selected.params,
                "cv_score": selected.score,
            },
        )
        return cls(trial=selected)

    @classmethod
    def frontier(
        cls, rows: list[Candidate], chosen: Candidate, sign: float
    ) -> Self:
        """Picks the chosen candidate with the front of every measured one.

        The front reports score, latency and size of each measured
        candidate and marks which candidates another one dominates.

        Args:
            rows: The measured candidates.
            chosen: The candidate that was selected.
            sign: 1 if a higher score is better, -1 if a lower score is better.

        Returns:
            The chosen trial with one front record per candidate, in order:
            model, strategy, score (as recorded, not sign-adjusted), p95
            latency, size, limit violations, whether another candidate is at
            least as good on all three and better on one, and whether it was
            chosen.
        """
        front: list[records.Layout] = [
            {
                "model": r.trial.model,
                "strategy": r.trial.strategy,
                "score": r.trial.score,
                "p95_latency_ms": r.usage.latency,
                "model_mb": r.usage.size,
                "violations": list(r.broken),
                "dominated": any(o.dominates(r, sign) for o in rows),
                "chosen": r is chosen,
            }
            for r in rows
        ]
        return cls(trial=chosen.trial, front=front)

    def codify(
        self,
        board: engine.Board,
        pending: "exploration.Escrow",
        split: splitters.Split,
        refits: dict[str, models.Estimator],
    ) -> scmle.assurance.framing.claim.Selection:
        """Returns the picked model as the rule the baseline claim is about.

        Args:
            board: The run's board, holding the profile and services.
            pending: The deferred ledger, supplying the view and charter.
            split: The split whose development rows the model is refit on if
                no refit exists.
            refits: The refits so far, by trial id; receives this one.

        Returns:
            The selected model with its positive class (the last class in
            sorted order), the cost model's threshold and a description of how
            it was fitted.
        """
        selected = self.trial
        pipeline = refits.get(selected.identifier)
        partition = board.get(profiling.Partition)
        if pipeline is None:
            pipeline = strategies.Strategy.lookup(selected.strategy).build(
                partition.profile.plan,
                board.services.registry.get(selected.model),
                partition.task,
                board.services.spec.validation.seed,
                selected.params,
                featurise=board.get(ingestion.Intake).kind.featurise,
            )
            pipeline.fit(split.features, split.target)
            refits[selected.identifier] = pipeline
        model = products.Product.require(pending.charter.costs, "cost_model")
        classes = sorted(pending.view.target.dropna().unique(), key=str)
        return scmle.assurance.framing.claim.Selection(
            pipeline=pipeline,
            positive=classes[-1],
            cut=float(model.threshold),
            identity={
                "model": selected.model,
                "strategy": selected.strategy,
                "params": selected.params,
                "trial_id": selected.identifier,
                "split": split.manifest.fingerprint,
                "seed": board.services.spec.validation.seed,
            },
        )


class Selection(interface.Stage):
    """Applies the selection policy and the serving constraints."""

    recorded: ClassVar[str] = "SelectStage"
    requires: ClassVar[tuple[type, ...]] = (training.Training,)
    makes: ClassVar[type[products.Product] | None] = Choice
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.SELECTING
    )

    def describe(self, board: engine.Board) -> str:
        """Names the policy.

        Args:
            board: The run's board, holding the selection policy.

        Returns:
            The selection policy's description.
        """
        return board.services.policy.description

    def limits(self, board: engine.Board) -> resources.Constraints:
        """Builds the serving limits from the specification.

        Args:
            board: The run's board, supplying the selection settings.

        Returns:
            The model-size and latency limits.
        """
        spec = board.services.spec.selection
        return resources.Constraints(
            size=spec.size,
            latency=spec.latency,
            headroom=spec.headroom,
        )

    def balance(
        self,
        board: engine.Board,
        checked: list[experiments.Trial],
        limits: resources.Constraints,
        refits: dict[str, models.Estimator],
    ) -> Pick:
        """Measures every checked candidate and picks from the Pareto front.

        Among candidates that meet the limits and score within
        `pareto_tolerance` of the best, the fastest wins (smaller size breaks
        ties). The whole front is reported so the trade-off is visible.

        Args:
            board: The run's board, holding the split and the profile.
            checked: The best-ranked trials to measure.
            limits: The serving limits.
            refits: Receives the chosen candidate's refit, by trial id.

        Returns:
            The chosen trial and the measured front; without a measured
            candidate, the affordable one and no front.

        Raises:
            BlockedError: If no checked candidate satisfies the limits.
        """
        metric = board.get(profiling.Partition).metric
        sign = 1.0 if metric.maximize else -1.0
        rows = [
            Candidate.measure(board, trial, limits)
            for trial in checked
            if not cost.Schedule(board=board).late(trial)
        ]
        if not rows:
            return Pick.announce(
                board, cost.Schedule(board=board).affordable(checked)
            )
        feasible = [r for r in rows if not r.broken]
        if not feasible:
            raise errors.BlockedError(
                f"none of the top {len(checked)} candidates satisfies the "
                "serving constraints; relax the limits or allow more candidates"
            )
        best = max(sign * r.trial.score for r in feasible)
        near = [
            r
            for r in feasible
            if best - sign * r.trial.score
            <= board.services.spec.selection.slack
        ]
        chosen = min(
            near,
            key=lambda r: (r.usage.latency, r.usage.size),
        )
        trial = chosen.trial
        board.journal.enter(
            f"{trial.model}/{trial.strategy}",
            experiments.Edict.INCLUDE,
            "fastest within "
            f"{board.services.spec.selection.slack} of the "
            f"best score ({chosen.usage.latency:.1f} ms p95)",
        )
        refits[trial.identifier] = chosen.candidate
        Pick.announce(board, trial)
        return Pick.frontier(rows, chosen, sign)

    def execute(self, board: engine.Board) -> Choice:
        """Chooses the model, then opens a deferred confirmation.

        If the confirmation was deferred, it is completed here once the model
        is frozen, unless the coverage claim still waits for calibration.
        Raises `BlockedError` (through `choose`) if no checked candidate
        satisfies the constraints.

        Args:
            board: The run's board, holding any pending ledger.

        Returns:
            The selected trial, the refits made on the way, the front and
            the ledger still pending.
        """
        refits: dict[str, models.Estimator] = {}
        pick = self.choose(board, refits)
        pending = board.get(exploration.Claims).pending
        if pending is not None:
            split = board.get(profiling.Partition).split
            data = board.services.spec.data
            subject = None
            if data.baseline and data.comparator == "selected_model":
                subject = pick.codify(board, pending, split, refits)
            if pending.sealed:
                pending = dataclasses.replace(pending, subject=subject)
            else:
                profiling.Profiling().conclude(board, pending, subject)
                pending = None
        with board.journal.lock:
            return Choice(
                selected=pick.trial,
                refits=refits,
                front=pick.front,
                ledger=pending,
                outcomes=list(board.journal.outcomes),
                skipped=list(board.journal.skipped),
            )

    def choose(
        self,
        board: engine.Board,
        refits: dict[str, models.Estimator],
    ) -> Pick:
        """Chooses the best trial that satisfies the serving constraints.

        Only the trials that earned their place compete
        (`Selection.earn`). Without serving limits and without the Pareto
        option the top-ranked trial whose refit ends in time is taken
        unmeasured (`cost.Schedule.affordable`).
        Candidates whose refit cannot end in time are not measured; if none
        can, the choice falls back to `cost.Schedule.affordable`. With the
        Pareto option the choice is made on the front (`balance`). Otherwise the
        first `max_candidates_checked` in policy order are refit and measured
        on this machine, and the first one within every limit wins.

        Args:
            board: The run's board, holding the trials, split and profile.
            refits: Receives the refit of a measured choice, by trial id.

        Returns:
            The selected trial, with the front when it was chosen on one.

        Raises:
            BlockedError: If no checked candidate satisfies the constraints.
        """
        metric = board.get(profiling.Partition).metric
        earned = self.earn(board, list(board.journal.trials))
        ranked = board.services.policy.rank(
            earned, metric, board.services.registry
        )
        limits = self.limits(board)
        spec = board.services.spec.selection
        if not limits.active and not spec.pareto:
            return Pick.announce(
                board, cost.Schedule(board=board).affordable(ranked)
            )
        checked = ranked[: spec.depth]
        if spec.pareto:
            return self.balance(board, checked, limits, refits)
        measured = 0
        for trial in checked:
            if cost.Schedule(board=board).late(trial):
                continue
            measured += 1
            candidate = self.measure(board, trial, limits)
            if candidate is not None:
                refits[trial.identifier] = candidate
                return Pick.announce(board, trial)
        if not measured:
            return Pick.announce(
                board, cost.Schedule(board=board).affordable(checked)
            )
        raise errors.BlockedError(
            f"none of the top {len(checked)} candidates satisfies the "
            "serving constraints; relax the limits or allow more candidates"
        )

    def measure(
        self,
        board: engine.Board,
        trial: experiments.Trial,
        limits: resources.Constraints,
    ) -> models.Estimator | None:
        """Refits a candidate on the development rows and checks its cost.

        The verdict is entered in the journal: included with its measured
        size and latency, or rejected with the limits it broke.

        Args:
            board: The run's board, holding the split, task and profile.
            trial: The candidate's trial.
            limits: The serving limits.

        Returns:
            The refit when it is within every limit, else None.
        """
        measured = Candidate.measure(board, trial, limits)
        usage = measured.usage
        label = f"{trial.model}/{trial.strategy}"
        if measured.broken:
            board.journal.enter(
                label, experiments.Edict.REJECT, "; ".join(measured.broken)
            )
            return None
        board.journal.enter(
            label,
            experiments.Edict.INCLUDE,
            f"within serving limits ({usage.size:.2f} MB, p95 "
            f"{usage.latency:.1f} ms on {usage.machine})",
        )
        return measured.candidate

    def earn(
        self,
        board: engine.Board,
        trials: list[experiments.Trial],
    ) -> list[experiments.Trial]:
        """Keeps the default pipelines and the variants that beat theirs.

        A variant (a data strategy, tuned hyperparameters or an ensemble) stays
        only when the shared folds make it credibly better than its reference
        (`strategist.Strategist.odds` at least `strategist.CONFIDENCE`): its
        model's default pipeline, or the best default pipeline for an ensemble.
        Each one dropped is rejected on record.

        Args:
            board: The run's board, holding the metric and the journal.
            trials: Every trial of the run.

        Returns:
            The trials that compete, in their order; all of them when there is
            no successful default pipeline or no successful variant.
        """
        metric = board.get(profiling.Partition).metric
        sign = 1 if metric.maximize else -1
        ok = [t for t in trials if t.status is experiments.Termination.OK]
        defaults = {t.model: t for t in ok if strategist.Strategist.plain(t)}
        variants = {id(t) for t in ok if not strategist.Strategist.plain(t)}
        if not defaults or not variants:
            return trials
        best = max(defaults.values(), key=lambda t: sign * t.score)
        needed = strategist.CONFIDENCE
        kept = []
        for trial in trials:
            reference = defaults.get(trial.model, best)
            chance = (
                strategist.Strategist.odds(trial, reference, sign)
                if id(trial) in variants
                else 1.0
            )
            if chance >= needed:
                kept.append(trial)
                continue
            board.journal.enter(
                f"{trial.model}/{trial.strategy}",
                experiments.Edict.REJECT,
                f"{trial.identifier}: cv {metric.name} {trial.score:.4f} vs "
                f"{reference.model} default {reference.score:.4f}; "
                f"probability better {chance:.3f}, needed {needed:.3f}",
            )
        return kept
