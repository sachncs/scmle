"""The six arms of C15 as adapters of one analyst (c15.md, Arms).

Every arm runs the same analyst on the same project, carve and seeds, and
decides with the same promotion rule (`engine.Engine.prove`: the frozen
candidate's per-row loss against the dummy's on rows it never saw). The
four scmle arms run every round through the product (`product.Product`,
`scmle.api.project.Project`) under their own ledger mode, and decide in
the streams that mode builds, persisted by the product in the arm's ledger
home (`modes.Account`, read and written through `account.Keeper`):

* `Full` (`full`): the anchored product ledger over the exploration,
  e-LOND over the leakage flags and drift alarms, an alpha-spending
  promotion stream, and `C` opened by the product one named fold per
  promotion test, once.
* `Plain` (`off`, scmle without e-values): every decision a p-value gate
  at `lifecycle_alpha`; every round tests promotion on all of `C`.
* `Single` (`decisions`, per-decision e-values, no shared budget): every
  decision an e-value against `1 / lifecycle_alpha`, nothing shared across
  rounds or decision types; every round tests on all of `C`.
* `Promotion` (`promotion`, promotion-only budget): the full arm's
  alpha-spending promotion stream and folds; leakage and drift are p-value
  gates and the exploration ledger is not anchored.
* `Rival` (AutoGluon, FLAML, `rivals`): the tool runs out of process on
  `X`, and the analyst promotes when the sign-flip p-value of the holdout
  loss, tool minus dummy, is at most `lifecycle_alpha`. Its only scored
  decision is promotion.

A leakage flag declines that round's promotion in every scmle arm, as a
`LeakageError` does in the product, and so does a run the product refuses.
A crash and a kill are recorded as outcomes and count against the arm
(c15.md, What counts as a failure).
"""

import abc
import dataclasses
import logging
import math
from pathlib import Path
import time
from typing import Any
from typing import ClassVar
from typing import Literal

import numpy

from benchmarks.evidence.lifecycle import account
from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import product
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.ledger.online_fdr import streams

logger = logging.getLogger(__name__)

LEAKAGE = "leakage"
DRIFT = "drift"
PROMOTION = "promotion"
# The smallest p-value the strength of claim is read at (log of zero).
TINY = 1e-300
# How the scoring counts each verdict of a mode's stream: a rejection or a
# retention is a decision, an exhausted stream a decline (c15.md, Two
# terms: "Budget exhausted" is an explicit logged decline).
STATUSES = {
    streams.REJECTED: "decided",
    streams.RETAINED: "decided",
    streams.EXHAUSTED: "exhausted",
}


class Arm(abc.ABC):
    """One arm: the shared fitting, its own decision wiring.

    Attributes:
        config: The C15 settings.
        project: The project being worked.
        engine: The project's shared fitting.
        root: The project's folder for this arm.
    """

    name: ClassVar[str]
    split: ClassVar[str] = "decide"
    ledger: ClassVar[bool] = False

    def __init__(self, config: settings.Settings) -> None:
        """Binds the settings."""
        self.config = config
        self.project: projects.Project | None = None
        self.engine: engine.Engine | None = None
        self.root = Path()

    def start(
        self, project: projects.Project, shared: engine.Engine, root: Path
    ) -> None:
        """Begins a project.

        Args:
            project: The project.
            shared: Its fitting, shared by the scmle arms.
            root: A fresh folder for this arm's run directories.
        """
        self.project = project
        self.engine = shared
        self.root = root

    def adapt(self, config: analyst.Config) -> analyst.Config:
        """The configuration this arm runs.

        An arm with no ledger re-runs an evasion in a new directory with a
        new seed, as c15.md fixes for the comparators.
        """
        if self.ledger or not config.evasion:
            return config
        return dataclasses.replace(
            config, seed=config.spare, run=config.run + 1, truncate=False
        )

    def run(self, index: int, config: analyst.Config) -> analyst.Result:
        """Runs one round; a crash or a kill is a recorded outcome.

        Args:
            index: The round.
            config: The analyst's configuration.

        Returns:
            The round's result.
        """
        start = time.perf_counter()
        try:
            result = self.decide(index, self.adapt(config))
        except Exception as failure:  # handled: a crash counts against the arm
            logger.exception("%s crashed in round %d", self.name, index)
            result = analyst.Result(
                score=-math.inf,
                promoted=False,
                status="crashed",
                reason=f"{type(failure).__name__}: {failure}",
            )
        result.seconds = time.perf_counter() - start
        if result.status == "ok" and result.seconds > self.config.wall:
            result.status = "killed"
            result.reason = f"ran {result.seconds:.0f} s, past the wall limit"
        return result

    @abc.abstractmethod
    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Fits, gates and decides one round."""

    def shared(self) -> engine.Engine:
        """The project's engine; `start` must have been called."""
        if self.engine is None:
            raise RuntimeError(f"{self.name} has no project")
        return self.engine

    def gates(
        self, index: int, config: analyst.Config
    ) -> tuple[dict[str, Any], float | None]:
        """The leakage screen of the features and the round's drift p."""
        found = self.shared()
        return found.screen(config.features), found.drift(index)

    def entry(
        self, kind: str, discovery: bool, status: str, **values: Any
    ) -> dict[str, Any]:
        """One decision of the round."""
        return {
            "kind": kind,
            "discovery": discovery,
            "status": status,
            **values,
        }


class Native(Arm):
    """A scmle arm: every round runs through the product under its mode.

    Attributes:
        product: Runs the arm's rounds through `Project`.
        keeper: The product's account of the project's data: the mode's
            persisted decision streams and the opened folds of `C`.
        folds: The rows of each fold of `C`, or None for an arm that
            decides on all of `C` in every round.
        held: The budget held after the last round.
    """

    mode: ClassVar[Literal["off", "decisions", "promotion", "full"]]
    folded: ClassVar[bool] = False
    strength: ClassVar[str] = "e"

    def start(
        self, project: projects.Project, shared: engine.Engine, root: Path
    ) -> None:
        """Begins a project with nothing spent, in a ledger home of its own."""
        super().start(project, shared, root)
        self.product = product.Product(shared, root, self.config)
        self.folds = shared.folds(self.config.folds) if self.folded else None
        self.keeper = account.Keeper(
            self.config,
            self.mode,
            self.product.machine.home,
            self.config.folds if self.folded else None,
        )
        self.held = self.keeper.snapshot()

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Runs the round in the product, decides it, records the budget."""
        before = self.held
        if config.truncate:
            self.product.truncate()
        made = self.product.run(config, self.mode)
        if made.identity is not None:
            self.keeper.bind(made.identity)
        result = analyst.Result(score=-math.inf, promoted=False)
        result.ranking = self.shared().ranking(config.features, self.split)
        if made.result is None:
            result.reason = f"product refused: {made.reason}"
            result.decisions = [
                self.entry(PROMOTION, discovery=False, status="declined")
            ]
        else:
            result.board = self.product.board(made.result)
            self.settle(index, config, made.result, result)
        self.held = self.keeper.snapshot(made.wealth)
        result.budget = self.keeper.record(before, self.held, self.ledger)
        return result

    def file(self, kind: str, p: float) -> dict[str, Any]:
        """Decides a leakage flag or a drift alarm in the mode's stream."""
        verdict = self.keeper.decide(kind, p)
        return self.entry(
            kind,
            verdict.status == streams.REJECTED,
            STATUSES[verdict.status],
            p=p,
        )

    def settle(
        self,
        index: int,
        config: analyst.Config,
        run: Any,
        result: analyst.Result,
    ) -> None:
        """The round's decisions on a completed product run.

        Args:
            index: The round.
            config: The round's configuration.
            run: The product's completed run.
            result: The round's result, filled in place.
        """
        found = self.shared()
        screen, drift = self.gates(index, config)
        decisions = [self.file(LEAKAGE, screen["p"])]
        if drift is not None:
            decisions.append(self.file(DRIFT, drift))
        result.decisions = decisions
        if decisions[0]["discovery"]:
            result.reason = LEAKAGE
            decisions.append(
                self.entry(PROMOTION, discovery=False, status="declined")
            )
            return
        candidate = self.product.frozen(config, run)
        opened = self.opening(candidate)
        if opened is None:
            result.reason = "confirmation folds spent"
            decisions.append(
                self.entry(PROMOTION, discovery=False, status="declined")
            )
            return
        fold, rows = opened
        prediction = self.product.predict(run, rows)
        proof = found.prove(config.metric, rows, prediction, config.seed)
        if fold is None:
            verdict = self.keeper.decide(PROMOTION, proof["p"], proof["e"])
        else:
            verdict = self.keeper.promote(
                candidate, fold, proof["p"], proof["e"]
            )
        result.promoted = verdict.status == streams.REJECTED
        result.score = self.measure(proof)
        result.gains = found.gains(rows, prediction)
        if verdict.status == streams.EXHAUSTED:
            result.reason = "budget exhausted"
        decisions.append(
            self.entry(
                PROMOTION,
                result.promoted,
                STATUSES[verdict.status],
                p=proof["p"],
                e=proof["e"],
                rows=proof["rows"],
                level=float(verdict.step.level),
                fold=fold,
            )
        )

    def opening(
        self, candidate: str
    ) -> tuple[str | None, numpy.ndarray] | None:
        """The fold and rows of `C` the round's promotion test reads.

        An arm with folds has the product open the next fold for the
        frozen candidate, once, before any evidence on it exists; the
        others read all of `C` in every round and name no fold.

        Args:
            candidate: Hash of the round's frozen candidate.

        Returns:
            The fold's name (None for all of `C`) and its row positions,
            or None when every fold is spent.
        """
        if self.folds is None:
            return None, self.shared().carve["decide"]
        fold = self.keeper.unseal(candidate)
        if fold is None:
            return None
        return fold, self.folds[int(fold)]

    def measure(self, proof: dict[str, float]) -> float:
        """The arm's strength of claim: minus the log p, or the log e."""
        if self.strength == "p":
            return -math.log(max(proof["p"], TINY))
        return math.log(max(proof["e"], TINY))


class Plain(Native):
    """scmle without e-values: the `off` mode."""

    name = "plain"
    mode = "off"
    strength = "p"


class Single(Native):
    """Per-decision e-values, no shared budget: the `decisions` mode."""

    name = "single"
    mode = "decisions"


class Promotion(Native):
    """Only the promotion sub-budget: the `promotion` mode, folds of `C`."""

    name = "promotion"
    mode = "promotion"
    split = "explore"
    folded = True


class Full(Native):
    """Full scmle: the `full` mode, its anchored ledger and folds of `C`."""

    name = "full"
    mode = "full"
    split = "explore"
    folded = True
    ledger = True
