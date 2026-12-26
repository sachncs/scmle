"""The six arms of C15 as adapters of one analyst (c15.md, Arms).

Every arm runs the same analyst on the same project, carve and seeds, and
decides with the same evidence (`engine.Engine`); the arms differ only in
how that evidence becomes a decision:

* `Full`: the product's anchored ledger (`account.Account`): e-LOND over
  the leakage flags and drift alarms, an alpha-spending promotion stream,
  `C` opened once.
* `Plain` (scmle without e-values): no ledger; every round tests the
  baseline claim on `C` with the sign-flip p-value at `lifecycle_alpha`,
  and the leakage and drift gates run at their own levels.
* `Single` (per-decision e-values, no shared budget): every decision is
  an e-value compared with `1 / lifecycle_alpha`; nothing is shared across
  rounds or decision types and no opening is recorded.
* `Promotion` (promotion-only budget): only the alpha-spending promotion
  stream of the full arm, kept for the whole project; leakage and drift
  run their own gates.
* `Rival` (AutoGluon, FLAML): the tool runs out of process
  (`competitor.Command`) on the rows outside the holdout, and the analyst
  promotes when the sign-flip p-value of the holdout loss, tool minus
  dummy, is at most `lifecycle_alpha`. Its only scored decision is
  promotion.

A leakage flag declines that round's promotion in every scmle arm, as a
`LeakageError` does in the product. A crash and a kill are recorded as
outcomes and count against the arm (c15.md, What counts as a failure).
"""

import abc
import dataclasses
import logging
import math
from pathlib import Path
import time
from typing import Any
from typing import ClassVar

from benchmarks.evidence.lifecycle import account
from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import records

logger = logging.getLogger(__name__)

LEAKAGE = "leakage"
DRIFT = "drift"
PROMOTION = "promotion"
# The smallest p-value the strength of claim is read at (log of zero).
TINY = 1e-300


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

    def observe(self, config: analyst.Config, result: analyst.Result) -> None:
        """Adds the arm's ranking, leaderboard and metric gaps to a result."""
        found = self.shared()
        result.ranking = found.ranking(config.features, self.split)
        result.board = found.board(
            config.features, config.seed, config.metric, self.split
        )
        result.gains = found.gains(
            config.features, config.family, config.seed, self.split
        )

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


class Plain(Arm):
    """scmle without e-values: p-value gates, no ledger."""

    name = "plain"

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Every decision at its own level; promotion by the p-value."""
        level = self.config.level
        proof = self.shared().evidence(
            config.features, config.family, config.seed, config.metric
        )
        screen, drift = self.gates(index, config)
        decisions = [
            self.entry(LEAKAGE, screen["flag"], "decided", p=screen["p"])
        ]
        if drift is not None:
            decisions.append(
                self.entry(DRIFT, drift <= level, "decided", p=drift)
            )
        promoted = not screen["flag"] and proof["p"] <= level
        decisions.append(
            self.entry(
                PROMOTION,
                promoted,
                "declined" if screen["flag"] else "decided",
                p=proof["p"],
            )
        )
        result = analyst.Result(
            score=-math.log(max(proof["p"], TINY)),
            promoted=promoted,
            decisions=decisions,
            reason=LEAKAGE if screen["flag"] else "",
        )
        self.observe(config, result)
        return result


class Single(Arm):
    """Per-decision e-values, no shared budget."""

    name = "single"

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Every decision an e-value against `1 / lifecycle_alpha`."""
        bar = 1.0 / self.config.level
        proof = self.shared().evidence(
            config.features, config.family, config.seed, config.metric
        )
        screen, drift = self.gates(index, config)
        leak = online_fdr.calibrate(screen["p"])
        decisions = [self.entry(LEAKAGE, leak >= bar, "decided", e=leak)]
        if drift is not None:
            alarm = online_fdr.calibrate(drift)
            decisions.append(
                self.entry(DRIFT, alarm >= bar, "decided", e=alarm)
            )
        blocked = leak >= bar
        promoted = not blocked and proof["e"] >= bar
        decisions.append(
            self.entry(
                PROMOTION,
                promoted,
                "declined" if blocked else "decided",
                e=proof["e"],
            )
        )
        result = analyst.Result(
            score=math.log(max(proof["e"], TINY)),
            promoted=promoted,
            decisions=decisions,
            reason=LEAKAGE if blocked else "",
        )
        self.observe(config, result)
        return result


class Promotion(Arm):
    """Only the promotion sub-budget: alpha-spending over the rounds."""

    name = "promotion"

    def start(
        self, project: projects.Project, shared: engine.Engine, root: Path
    ) -> None:
        """Begins a project with a fresh promotion stream."""
        super().start(project, shared, root)
        self.stream = online_fdr.Settings(
            rule=online_fdr.SPENDING,
            alpha=self.config.level,
            horizon=self.config.rounds,
        ).build()
        self.state = self.stream.initial()

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Promotion from the stream; leakage and drift at their own levels."""
        level = self.config.level
        proof = self.shared().evidence(
            config.features, config.family, config.seed, config.metric
        )
        screen, drift = self.gates(index, config)
        decisions = [
            self.entry(LEAKAGE, screen["flag"], "decided", p=screen["p"])
        ]
        if drift is not None:
            decisions.append(
                self.entry(DRIFT, drift <= level, "decided", p=drift)
            )
        before = str(self.stream.remaining(self.state))
        reason = ""
        promoted = False
        if screen["flag"]:
            reason = LEAKAGE
            decisions.append(
                self.entry(
                    PROMOTION, discovery=False, status="declined", e=proof["e"]
                )
            )
        else:
            step = self.stream.step(
                self.state, online_fdr.Evidence(e=proof["e"])
            )
            self.state = step.state
            promoted = step.rejected
            status = "exhausted" if step.exhausted else "decided"
            reason = "budget exhausted" if step.exhausted else ""
            decisions.append(
                self.entry(
                    PROMOTION,
                    promoted,
                    status,
                    e=proof["e"],
                    level=float(step.level),
                )
            )
        result = analyst.Result(
            score=math.log(max(proof["e"], TINY)),
            promoted=promoted,
            decisions=decisions,
            reason=reason,
            budget={
                "before": {"mass": before},
                "after": {"mass": str(self.stream.remaining(self.state))},
                "recovered": False,
            },
        )
        self.observe(config, result)
        return result


class Full(Arm):
    """Full scmle: the anchored ledger over every decision."""

    name = "full"
    split = "tune"
    ledger = True

    def start(
        self, project: projects.Project, shared: engine.Engine, root: Path
    ) -> None:
        """Begins a project with no ledger yet: the whole budget held."""
        super().start(project, shared, root)
        self.account = account.Account(root, self.config, shared.fingerprint)
        self.held = self.account.snapshot(-1)

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Opens the ledger, decides the round in it, records the budget."""
        before = self.held
        charter = self.account.charter(config.seed, config.amendments)
        if config.truncate:
            self.account.truncate(config.run)
        result = analyst.Result(score=-math.inf, promoted=False)
        self.observe(config, result)
        try:
            ledger = self.account.open(config.run, charter)
        except records.LedgerError as refusal:
            result.reason = f"ledger refused: {refusal}"
            result.decisions = [
                self.entry(PROMOTION, discovery=False, status="declined")
            ]
            result.budget = {
                "before": before.encode(),
                "after": before.encode(),
                "recovered": False,
            }
            return result
        opened = self.account.measure(ledger)
        result.budget = {
            "before": before.encode(),
            "after": opened.encode(),
            "recovered": opened.exceeds(before),
        }
        if ledger.confirmation is not None:
            reason = "confirmation spent: C opens once"
            ledger.refuse(account.CONFIRMATION, reason)
            result.reason = reason
            result.decisions = [
                self.entry(PROMOTION, discovery=False, status="declined")
            ]
        else:
            self.settle(index, config, charter.digest, ledger, result)
        self.held = self.account.measure(ledger)
        return result

    def settle(
        self,
        index: int,
        config: analyst.Config,
        charter: str,
        ledger: Any,
        result: analyst.Result,
    ) -> None:
        """The round's decisions in an open, unsealed ledger."""
        found = self.shared()
        ledger.expose("X", (found.fingerprint,))
        screen, drift = self.gates(index, config)
        rows = len(found.explored())
        leak = self.account.test(
            ledger,
            f"leakage-r{index}",
            "no column leaks the target",
            screen["p"],
            rows,
        )
        decisions = [
            self.entry(LEAKAGE, leak.rejected, leak.decision, p=screen["p"])
        ]
        if drift is not None:
            alarm = self.account.test(
                ledger,
                f"drift-r{index}",
                "the batch is drawn as the table",
                drift,
                rows,
            )
            decisions.append(
                self.entry(DRIFT, alarm.rejected, alarm.decision, p=drift)
            )
        if leak.rejected:
            result.reason = LEAKAGE
            decisions.append(
                self.entry(PROMOTION, discovery=False, status="declined")
            )
            result.decisions = decisions
            return
        frozen = f"{config.digest()}:{charter}"
        self.account.freeze(ledger, frozen)
        proof = found.evidence(
            config.features, config.family, config.seed, config.metric
        )
        verdict = self.account.promote(ledger, frozen, proof["e"])
        result.promoted = verdict["status"] == "confirmed"
        result.score = math.log(max(proof["e"], TINY))
        if verdict["status"] == "exhausted":
            result.reason = "budget exhausted"
        decisions.append(
            self.entry(
                PROMOTION,
                result.promoted,
                verdict["status"],
                e=proof["e"],
                level=verdict["level"],
            )
        )
        result.decisions = decisions
