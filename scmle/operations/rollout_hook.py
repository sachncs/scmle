"""The decision layer's rollout, run through the lifecycle manager.

`scmle.decision.rollout` decides from an e-process; it knows nothing of
registries. This hook is the one place that joins the two:

* an experiment is started with the level the `budget.Decision` assigns, spent
  whether or not the experiment promotes (the budget after the assignment is
  written to the deployment ledger);
* units are assigned by the salted hash of the rollout plan and every
  assigned batch is written to the deployment ledger with the arm and the
  probability that arm had (the propensity); each decision is written to the
  deployment ledger and to the hash-chained decision log;
* a `promote` decision is a proposal row; the alias moves only through
  `Maintainer.elevate`, which still needs the registry's
  independent signed approval (and the attestation of a guarded registry);
* binding the hook makes the manager's bootstrap rules descriptive
  (`Maintainer.delegate`): `review` and `revertible` no
  longer decide promotion or rollback, and the hook's `review` and
  `revertible` write their results to the decision log as
  `bootstrap_diagnostic` rows with `descriptive: true` and `decides: false`;
* a promoted champion gets its rollback monitor at the rollout plan's
  rollback level (once per champion); a rollback decision is a proposal
  row, and the alias moves back only through
  `Maintainer.revert`.

The statistical guarantees are those of `scmle.decision.rollout`: a false
promotion has probability at most the experiment's level, and the levels sum
to at most `alpha_promote` by the union bound over experiments.
"""

import logging
from typing import Any

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
import pandas

import scmle.assurance.charter.decision
import scmle.assurance.ledger.budget
from scmle.contracts import errors
from scmle.decision import design
from scmle.decision import rollout
from scmle.governance import deployment_ledger
from scmle.governance import registry
from scmle.operations import lifecycle

logger = logging.getLogger(__name__)


class Sentinel:
    """The promoted champion's rollback side of `Hook`.

    A mixin: it promotes after a `promote` decision, feeds the new
    champion's rollback monitor and restores the previous one after a
    rollback decision, through the hook's manager, plan, ledgers and budget.
    """

    manager: lifecycle.Maintainer
    plan: scmle.assurance.charter.decision.Experiment
    ledger: deployment_ledger.Ledger
    budget: scmle.assurance.ledger.budget.Decision
    log: rollout.Journal
    study: str | None
    decision: rollout.Decision | None
    monitor: rollout.Watchdog | None
    champion: str | None

    def promote(
        self,
        approval: registry.Sanction,
        signing_key: str | bytes | None = None,
    ) -> registry.Release:
        """Moves the champion alias after a `promote` decision, with approval.

        Without a valid independent approval the registry refuses with an
        `ArtifactError`, and a guarded registry also needs an attestation.
        After the move the new champion's rollback monitor is started (a
        champion that was already monitored raises `ValueError` at that
        point, after the alias has moved).

        Args:
            approval: The independent approval of the challenger bundle.
            signing_key: Key that verifies the approval.

        Returns:
            The record of the version now champion.

        Raises:
            ScmleError: If the experiment did not end in `promote`.
        """
        if self.decision is None or self.decision.status != rollout.PROMOTE:
            raise errors.ScmleError(
                "the experiment has no promote decision; nothing to promote"
            )
        record = self.manager.elevate(approval, signing_key)
        self.champion = f"{self.manager.model}:v{record.version}"
        budget, level = self.budget.watch(self.champion)
        self.budget = budget
        self.monitor = rollout.Watchdog(
            self.plan.tolerance,
            float(level),
            self.plan.assignment,
            self.plan.low,
            self.plan.high,
        )
        logger.info("promoted %s after a promote decision", self.champion)
        self.log.append(
            "promoted",
            {"champion": self.champion, "rollback_level": str(level)},
        )
        return record

    def watch(self, arm: ArrayLike, outcome: ArrayLike) -> str:
        """Feeds the promoted champion's rollback monitor on fresh traffic.

        Args:
            arm: The arm of each unit (0 or 1).
            outcome: The outcome of each unit.

        Returns:
            The monitor's status, `hold` or `rollback`. Each call that
            returns `rollback`, including repeated ones after the monitor
            has rolled back, records a rollback proposal and decision in the
            ledger and a rollback decision in the decision log.

        Raises:
            ScmleError: If nothing was promoted through this hook.
        """
        if self.monitor is None:
            raise errors.ScmleError("no promoted champion is monitored")
        status = self.monitor.observe(arm, outcome)
        if status == rollout.ROLLBACK:
            logger.info("the rollback monitor of %s decided", self.champion)
            self.ledger.commit(
                deployment_ledger.ROLLBACK_PROPOSAL,
                {
                    "experiment_id": self.study,
                    "model": self.manager.model,
                    "champion": self.champion,
                    "source": "rollback e-process",
                    "units": self.monitor.stopped,
                },
            )
            self.ledger.commit(
                deployment_ledger.ROLLOUT_DECISION,
                {
                    "experiment_id": self.study,
                    "stage": "rollback",
                    "status": status,
                    "units": self.monitor.stopped,
                    "champion": self.champion,
                },
            )
            self.log.append(
                "rollback_decision",
                {"champion": self.champion, "units": self.monitor.stopped},
            )
        return status

    def rewind(
        self,
        approval: registry.Sanction,
        signing_key: str | bytes | None = None,
    ) -> int:
        """Restores the previous champion after a rollback decision.

        Without a valid independent approval the registry refuses with an
        `ArtifactError`, and a guarded registry also needs an attestation.

        Args:
            approval: The independent approval of the restored bundle.
            signing_key: Key that verifies the approval.

        Returns:
            The version number restored as champion.

        Raises:
            ScmleError: If the monitor has not decided a rollback.
        """
        if self.monitor is None or self.monitor.status != rollout.ROLLBACK:
            raise errors.ScmleError(
                "the monitor has no rollback decision; nothing to restore"
            )
        version = self.manager.revert(approval, signing_key)
        logger.info("restored version %d after a rollback decision", version)
        self.log.append("rolled_back", {"restored_version": version})
        return version


class Hook(Sentinel):
    """One model's rollouts under a plan, a budget and a deployment ledger."""

    def __init__(
        self,
        manager: lifecycle.Maintainer,
        plan: scmle.assurance.charter.decision.Experiment,
        ledger: deployment_ledger.Ledger,
        *,
        budget: scmle.assurance.ledger.budget.Decision | None = None,
        log: rollout.Journal | None = None,
    ) -> None:
        """Binds the hook to a manager, a plan and a deployment ledger.

        Also switches the manager to defer promotion and rollback decisions
        to the rollout (`Maintainer.delegate`).

        Args:
            manager: The model's lifecycle manager.
            plan: The pre-registered rollout plan.
            ledger: The deployment ledger the rows are chained in.
            budget: The decision budget so far (the rollout plan's fresh one
                when omitted).
            log: The decision log to continue (a new one when omitted).
        """
        self.manager = manager
        manager.delegate()
        self.plan = plan
        self.ledger = ledger
        self.budget = budget if budget is not None else plan.budget()
        self.log = log if log is not None else rollout.Journal()
        self.experiment: rollout.Rollout | None = None
        self.study: str | None = None
        self.decision: rollout.Decision | None = None
        self.challenger: registry.Release | None = None
        self.monitor: rollout.Watchdog | None = None
        self.champion: str | None = None
        self.units = 0

    def diagnose(self, stage: str, comparison: Any) -> None:
        """Logs a bootstrap result as a descriptive diagnostic.

        Appends a ``bootstrap_diagnostic`` entry to the decision log (not to
        the deployment ledger).

        Args:
            stage: Which review the result belongs to (for example `review` or
                `rollback`).
            comparison: The bootstrap comparison, or None; its decision,
                advantage and interval are recorded when present. It decides
                nothing.
        """
        body: dict[str, Any] = {
            "stage": stage,
            "descriptive": True,
            "decides": False,
        }
        if comparison is not None:
            body.update(
                decision=comparison.decision,
                advantage=comparison.advantage,
                interval=list(comparison.interval),
            )
        self.log.append("bootstrap_diagnostic", body)

    def review(
        self,
        fresh: pandas.DataFrame,
        target: str,
        retrain: bool = True,
        configure: dict[str, Any] | None = None,
    ) -> lifecycle.Verdict:
        """Runs `Maintainer.review` and logs its comparison.

        When a retrain runs, the challenger is staged for the rollout whatever
        its bootstrap comparison says; the comparison, if there is one, goes
        to the decision log as a diagnostic and decides nothing.

        Args:
            fresh: Fresh labelled rows.
            target: Name of the target column.
            retrain: Whether the manager may retrain a challenger.
            configure: Options for the retraining project.

        Returns:
            The lifecycle manager's outcome.
        """
        outcome = self.manager.review(fresh, target, retrain, configure)
        if outcome.comparison is not None:
            self.diagnose("review", outcome.comparison)
        return outcome

    def revertible(
        self,
        fresh: pandas.DataFrame,
        target: str,
        policy: lifecycle.Trigger | None = None,
        approval: registry.Sanction | None = None,
        signing_key: str | bytes | None = None,
    ) -> lifecycle.Outcome:
        """Runs `Maintainer.revertible` as a logged diagnostic.

        Nothing moves, whatever the approval: only `watch` and `rewind`
        take the previous champion back.

        Args:
            fresh: Fresh labelled rows.
            target: Name of the target column.
            policy: The rollback policy, or None for the default.
            approval: A promotion approval, accepted but not acted on here.
            signing_key: Key that verifies the approval.

        Returns:
            The lifecycle manager's rollback outcome.
        """
        outcome = self.manager.revertible(
            fresh, target, policy, approval, signing_key
        )
        if outcome.comparison is not None:
            self.diagnose("rollback", outcome.comparison)
        return outcome

    def started(self) -> rollout.Rollout:
        """Returns the running experiment.

        Returns:
            The experiment started by `start`.

        Raises:
            ScmleError: If none was started.
        """
        if self.experiment is None:
            raise errors.ScmleError("no experiment was started")
        return self.experiment

    def start(self, experiment_id: str) -> float:
        """Starts an experiment of the staged challenger against the champion.

        The level is assigned before any traffic and is spent now. A reused
        or blank id is refused (`ValueError`), an exhausted budget with
        `ExhaustedError`, and a missing staged challenger with
        `ArtifactError`. Any previous decision and the unit count are reset,
        and the start is written to the deployment ledger and the decision
        log.

        Args:
            experiment_id: A new identifier.

        Returns:
            The level assigned from the decision budget.
        """
        challenger = self.manager.registry.resolve(
            self.manager.model, registry.CHALLENGER
        )
        budget, level = self.budget.enroll(experiment_id)
        self.budget = budget
        self.challenger = challenger
        self.study = experiment_id
        self.experiment = rollout.Rollout(
            self.plan, experiment_id, float(level)
        )
        self.decision = None
        self.units = 0
        logger.info("started experiment %s at level %s", experiment_id, level)
        self.ledger.commit(
            deployment_ledger.ROLLOUT_EXPERIMENT,
            {
                "experiment_id": experiment_id,
                "model": self.manager.model,
                "challenger_version": challenger.version,
                "level": str(level),
                "budget": budget.encode(),
            },
        )
        self.log.append(
            "experiment_started",
            {
                "experiment_id": experiment_id,
                "level": str(level),
                "challenger_version": challenger.version,
            },
        )
        return float(level)

    def assign(self, unit_ids: ArrayLike) -> NDArray[numpy.float64]:
        """Assigns units and writes the propensity-logged batch.

        Writes one assignment row to the deployment ledger with the arm of
        each unit and the probability of the arm it got. No experiment
        started raises `ScmleError`.

        Args:
            unit_ids: Identifiers of the randomisation unit.

        Returns:
            1.0 for the challenger and 0.0 for the champion, per unit.
        """
        self.started()
        names = [str(u) for u in numpy.asarray(unit_ids).ravel()]
        arms = design.Allocation(probability=self.plan.assignment).assign(
            names, self.plan.salt
        )
        q = self.plan.assignment
        odds = [q if a else 1.0 - q for a in arms]
        self.ledger.commit(
            deployment_ledger.ROLLOUT_ASSIGNMENT,
            {
                "experiment_id": self.study,
                "first_unit": self.units,
                "units": names,
                "arm": [int(a) for a in arms],
                "probability": odds,
            },
        )
        self.units += len(names)
        return arms

    def observe(
        self,
        arm: ArrayLike,
        primary: ArrayLike,
        guardrails: Any = None,
    ) -> rollout.Decision:
        """Adds a batch of outcomes and records the decision so far.

        Each call writes a rollout decision row to the deployment ledger and
        the decision to the decision log. A `promote` decision also writes a
        proposal row; nothing moves. No experiment started raises
        `ScmleError`.

        Args:
            arm: The arm of each unit (0 or 1).
            primary: The primary outcome of each unit.
            guardrails: Guardrail outcomes, if any.

        Returns:
            The experiment's decision so far.
        """
        experiment = self.started()
        decision = experiment.observe(arm, primary, guardrails)
        self.decision = decision
        body = {
            "experiment_id": self.study,
            "stage": "promotion",
            **decision.encode(),
        }
        self.ledger.commit(deployment_ledger.ROLLOUT_DECISION, body)
        self.log.append("decision", decision.encode())
        if decision.status == rollout.PROMOTE:
            self.ledger.commit(
                deployment_ledger.PROMOTION_PROPOSAL,
                {
                    "experiment_id": self.study,
                    "model": self.manager.model,
                    "version": self.challenger.version
                    if self.challenger
                    else None,
                    "source": "rollout e-process",
                    "level": decision.level,
                },
            )
        return decision
