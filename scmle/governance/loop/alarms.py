"""Alarm decisions: halts, investigations and replaced monitors."""

import logging

from scmle.decision import anytime
from scmle.governance import deployment_ledger
from scmle.governance.loop import contest
from scmle.governance.loop import terms
from scmle.governance.loop import warrant
from scmle.monitoring import sequential_tests

logger = logging.getLogger(__name__)


class Alarms(contest.Contest):
    """What a crossed monitor leads to."""

    def alert(self, batch: int, verified: bool) -> terms.Escalation | None:
        """Acts on the loss alarms (L1, naive) and the selective-risk alarm.

        A naive alarm under an unverified mechanism halts and escalates; an
        L1 alarm writes an alarm row, then a retrain request if
        `warrant.Retraining.refusal` finds none, else an investigation
        escalation with its reason; a selective-risk alarm halts and
        escalates. Each crossed alarm is replaced by a fresh one.

        Args:
            batch: Index of the newest observed batch.
            verified: Whether the label mechanism permits action.

        Returns:
            The newest escalation opened, or None if none was opened.
        """
        newest: terms.Escalation | None = None
        if self.naive_flag and not verified:
            self.naive_flag = False
            self.ledger.commit(
                deployment_ledger.ALARM,
                {
                    "rule": "L1_naive",
                    "reason": terms.HALT_UNVERIFIED,
                    "batch": batch,
                },
            )
            self.suspend(terms.HALT_UNVERIFIED, {"batch": batch})
            newest = (
                self.escalate(
                    "l1_alarm_unverified_label_mechanism",
                    {"batch": batch, "mechanism": self.mechanism.value},
                )
                or newest
            )
        if verified and bool(self.alarm.test.crossed):
            self.ledger.commit(
                deployment_ledger.ALARM,
                {
                    "rule": "L1",
                    "reason": "mean loss above reference plus tolerance",
                    "batch": batch,
                    "e_value": float(self.alarm.test.evidence),
                    "mechanism": self.mechanism.value,
                },
            )
            logger.info("L1 alarm at batch %d", batch)
            reason = warrant.Retraining(policy=self.policy).refusal()
            if reason:
                newest = (
                    self.escalate(
                        "l1_alarm_investigate",
                        {"batch": batch, "reason": reason},
                    )
                    or newest
                )
            else:
                self.refit(batch)
            self.alarm = sequential_tests.Tripwire(
                self.policy.reference,
                self.policy.tolerance,
                self.policy.alarm,
                self.policy.scale,
                self.policy.horizon,
            )
        if verified:
            newest = self.breach(batch) or newest
        return newest

    def breach(self, batch: int) -> terms.Escalation | None:
        """Halts and escalates a crossed selective-risk alarm and replaces it.

        Args:
            batch: Index of the newest observed batch.

        Returns:
            The escalation opened, or None if the alarm has not crossed or an
            identical question is already pending.
        """
        if not bool(self.selective.test.crossed):
            return None
        self.ledger.commit(
            deployment_ledger.ALARM,
            {
                "rule": "selective_risk",
                "reason": terms.HALT_SELECTIVE,
                "batch": batch,
            },
        )
        self.suspend(terms.HALT_SELECTIVE, {"batch": batch})
        opened = self.escalate("halt_selective_risk", {"batch": batch})
        self.selective = sequential_tests.Tripwire(
            self.policy.target,
            0.0,
            self.policy.delta,
            self.policy.scale,
            self.policy.horizon,
        )
        return opened

    def screen(self, batch: int) -> terms.Escalation | None:
        """Escalates a crossed coverage or novelty test and replaces it.

        Args:
            batch: Index of the newest observed batch.

        Returns:
            The newest escalation opened, or None if none was opened.
        """
        newest: terms.Escalation | None = None
        if self.test is not None and bool(self.test.crossed):
            newest = (
                self.escalate("coverage_below_nominal", {"batch": batch})
                or newest
            )
            self.test = sequential_tests.Mixture(
                self.policy.coverage or 0.9,
                anytime.LESS,
                self.policy.alarm,
                horizon=self.policy.horizon,
            )
        if bool(self.novelty.crossed):
            newest = (
                self.escalate(
                    "out_of_support_rate_above_bound", {"batch": batch}
                )
                or newest
            )
            self.novelty = sequential_tests.Mixture(
                min(max(self.policy.novelty, 1e-6), 1 - 1e-6),
                anytime.GREATER,
                self.policy.alarm,
                horizon=self.policy.horizon,
            )
        return newest

    def lapse(self, batch: int) -> terms.Escalation | None:
        """Halts and escalates when a drift monitor has taken its horizon.

        A monitor past its declared horizon refuses observations, so the
        loop would run without that alarm; instead it writes an `alarm` row
        naming the spent monitors, halts (`HALT_HORIZON`) and escalates. A
        person continues by amending the policy (`Loop.amend`, which re-arms
        the monitors) and releasing the halt. Nothing happens while the
        ledger is halted.

        Args:
            batch: Index of the newest observed batch.

        Returns:
            The escalation opened, or None if no monitor is spent or the
            ledger is already halted.
        """
        spent = sorted(n for n, t in self.monitors.items() if t.exhausted)
        if not spent or self.ledger.halted:
            return None
        detail = {
            "batch": batch,
            "monitors": spent,
            "horizon": self.policy.horizon,
        }
        self.ledger.commit(
            deployment_ledger.ALARM,
            {"rule": "horizon", "reason": terms.HALT_HORIZON, **detail},
        )
        self.suspend(terms.HALT_HORIZON, detail)
        return self.escalate("drift_monitor_horizon_reached", detail)
