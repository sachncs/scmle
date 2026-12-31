"""The training stage."""

import dataclasses
import logging
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline import stacking
from scmle.pipeline import strategist
from scmle.pipeline import trials
from scmle.pipeline import tuning
import scmle.pipeline.journal
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import reservation
import scmle.runtime.limits
import scmle.runtime.state

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Search(products.Kept):
    """The trials of the candidate search and what was decided on the way.

    Attributes:
        trials: The trial results, in order.
        outcomes: The evidence-based decisions so far.
        counter: The trial identifiers handed out.
        skipped: The work reduced or skipped for the budget so far.
    """

    trials: list[experiments.Trial]
    outcomes: list[experiments.Decision]
    counter: int
    skipped: list[dict[str, str]]

    def apply(self, board: object) -> None:
        """Sets the trials and decisions on the run's journal; holds them.

        Args:
            board: The run's board.

        Raises:
            KindError: If `board` is not a run's board.
        """
        if not isinstance(board, engine.Board):
            logger.debug("search refused a %s", type(board).__name__)
            raise errors.KindError("a search applies to a run's board")
        with board.journal.lock:
            board.journal.trials = self.trials
            board.journal.outcomes = self.outcomes
            board.journal.counter = self.counter
            board.journal.skipped = self.skipped
        # Named, not `super()`: a slotted dataclass is a new class, which
        # zero-argument `super()` rejects before Python 3.14.
        products.Kept.apply(self, board)

    def record(self) -> object:
        """The JSON form `rebuild` makes the search again from.

        Returns:
            The trials and decisions as their records write them, the
            counter and the skipped work; no fitted model is held here, so
            a keyless resume restores training without reading a pickle.
        """
        return {
            "trials": [t.encode() for t in self.trials],
            "outcomes": [d.encode() for d in self.outcomes],
            "counter": self.counter,
            "skipped": self.skipped,
        }

    @classmethod
    def rebuild(cls, record: object) -> Self | None:
        """Makes the search again from its `record`, unpickling nothing.

        Args:
            record: What `record` returned, parsed from JSON.

        Returns:
            The search, or None when `record` is not one.
        """
        if not isinstance(record, dict):
            return None
        return cls(
            trials=[experiments.Trial.decode(t) for t in record["trials"]],
            outcomes=[
                experiments.Decision(
                    technique=d["technique"],
                    action=experiments.Edict(d["action"]),
                    reason=d["reason"],
                )
                for d in record["outcomes"]
            ],
            counter=int(record["counter"]),
            skipped=[dict(s) for s in record["skipped"]],
        )

    @classmethod
    def copy(cls, journal: scmle.pipeline.journal.Journal) -> Self:
        """Copies the search out of the run's journal, under its lock.

        Args:
            journal: The journal the trials were transcribed to.

        Returns:
            The search; later stages' entries do not change it.
        """
        with journal.lock:
            return cls(
                trials=list(journal.trials),
                outcomes=list(journal.outcomes),
                counter=journal.counter,
                skipped=list(journal.skipped),
            )


class Training(interface.Stage):
    """Cross-validates every candidate within the time budget."""

    recorded: ClassVar[str] = "TrainStage"
    requires: ClassVar[tuple[type, ...]] = (
        planning.Planning,
        reservation.Reservation,
    )
    makes: ClassVar[type[products.Product] | None] = Search
    state: ClassVar[scmle.runtime.state.Progress] = (
        scmle.runtime.state.Progress.TRAINING
    )

    @staticmethod
    def starved(outcomes: list[experiments.Trial]) -> bool:
        """Whether every trial of a first chunk ended for want of time.

        A trial is starved when it was skipped, or when it failed because the
        trial window closed before it or it was killed at its hard time
        ceiling (`limits.CLOSED`, `limits.CEILING`). A trial that failed for
        any other reason (a crash, a bad input) is not.

        Args:
            outcomes: The first chunk's trial results, at least one.

        Returns:
            True when there is an outcome and every one is starved.
        """
        markers = (scmle.runtime.limits.CLOSED, scmle.runtime.limits.CEILING)
        return bool(outcomes) and all(
            outcome.status is experiments.Termination.SKIPPED
            or (
                outcome.status is experiments.Termination.FAILED
                and any(marker in (outcome.error or "") for marker in markers)
            )
            for outcome in outcomes
        )

    def describe(self, board: engine.Board) -> str:
        """Reports the number of candidates.

        Args:
            board: The run's board, holding the execution plan.

        Returns:
            The candidate count as text.
        """
        plan = products.Product.require(
            board.get(planning.Blueprint).plan, "plan"
        )
        return f"{len(plan.candidates)} candidates"

    def execute(self, board: engine.Board) -> Search:
        """Runs every candidate, then searches strategies, tunes and ensembles.

        Candidates run in chunks of `backend.workers`. The trial window and
        the memory limit are checked before every chunk, and a chunk that
        must not start is recorded as skipped. Results are recorded in
        candidate order regardless of the backend.

        Args:
            board: The run's board, holding the execution plan; its journal
                transcribes the trials as they end.

        Returns:
            The search: a copy of what the journal holds once it is done.

        Raises:
            BlockedError: If the minimum run does not fit at the measured
                preparation seconds (`budget.Reserve.admit`), or preparation
                left no trial window for the first trial; the message names
                the smallest budget that fits.
        """
        governor = board.services.governor
        partition = board.get(profiling.Partition)
        if governor.reserve.shape is None:
            governor.reserve.provision(
                *cost.Schedule(board=board).dimensions(
                    partition.frame, partition.task
                ),
                board.get(ingestion.Intake).kind.cost,
                assured=board.services.spec.assurance.budget,
            )
        # Admission up front used the point estimate of preparation when
        # only its upper bound refused (`Reservation.execute`); now that
        # preparation is measured, the minimum run is checked at the
        # measured seconds before any trial starts (plan/claims/c14.md,
        # fix 1). The first-trial gate below stays as the second stop.
        governor.reserve.admit(board.services.elapsed())
        runner = trials.Runner(
            board, partition, board.get(ingestion.Intake).kind.featurise
        )
        plan = products.Product.require(
            board.get(planning.Blueprint).plan, "plan"
        )
        names = plan.candidates
        for start in range(0, len(names), runner.workers):
            board.services.check()
            chunk = names[start : start + runner.workers]
            ids = board.journal.allocate(len(chunk))
            jobs = [
                trials.Job(trial=identifier, model=name)
                for identifier, name in zip(ids, chunk, strict=True)
            ]
            outcomes = runner.dispatch(jobs, first=start == 0)
            if start == 0 and self.starved(outcomes):
                prepared = board.services.elapsed()
                smallest = governor.reserve.smallest(prepared)
                logger.debug(
                    "no first trial fitted after %.1f s of preparation; the "
                    "smallest budget that fits is about %s s",
                    prepared,
                    smallest,
                )
                raise errors.BlockedError(
                    f"preparation took {prepared:.1f} s and left no time "
                    f"for a first trial ({outcomes[0].error}); the smallest "
                    f"budget that fits is about {smallest} s",
                    {
                        "prepared_seconds": round(prepared, 2),
                        "smallest_budget_seconds": smallest,
                    },
                )
            for outcome in outcomes:
                board.journal.transcribe(outcome)
        strategist.Strategist(board, runner).search(list(board.journal.trials))
        tuning.Tuner(board, runner).tune(list(board.journal.trials))
        stacking.Stacker(board, runner).search(list(board.journal.trials))
        return Search.copy(board.journal)
