"""Row kinds, phases, replies and the ledger's error."""

import enum
import logging

from scmle.assurance.ledger import ledger

logger = logging.getLogger(__name__)

FILE_NAME = "deployment_ledger.jsonl"
LEDGER_VERSION = 1
OPEN = "open"
OBSERVE_SUMMARY = "observe_summary"
ALARM = "alarm"
RETRAIN = "retrain"
CHALLENGER_RESULT = "challenger_result"
PROMOTION_PROPOSAL = "promotion_proposal"
ROLLBACK_PROPOSAL = "rollback_proposal"
ESCALATION = "escalation"
ATTESTATION = "attestation"
ATTESTATION_USED = "attestation_used"
HALT = "halt"
INCIDENT = "incident"
AUDIT = "audit"
DEPLOYMENT = "deployment"
ROLLOUT_EXPERIMENT = "rollout_experiment"
ROLLOUT_ASSIGNMENT = "rollout_assignment"
ROLLOUT_DECISION = "rollout_decision"
ENVELOPE = "envelope"
ENVELOPE_USED = "envelope_used"
ENVELOPE_REVOKED = "envelope_revoked"
CONTROLLER = "controller"
ENVELOPE_ACTIONS = ("train_challenger",)
INTENT = "intent"
APPLIED = "applied"
REJECTED = "rejected"
TICK = "tick"
CONTROLLER_PHASES = (INTENT, APPLIED, REJECTED, TICK)
CONTROLLER_INPUTS = ("batch", "labels")
KINDS = (
    OPEN,
    OBSERVE_SUMMARY,
    ALARM,
    RETRAIN,
    CHALLENGER_RESULT,
    PROMOTION_PROPOSAL,
    ROLLBACK_PROPOSAL,
    ESCALATION,
    ATTESTATION,
    ATTESTATION_USED,
    HALT,
    INCIDENT,
    AUDIT,
    DEPLOYMENT,
    ROLLOUT_EXPERIMENT,
    ROLLOUT_ASSIGNMENT,
    ROLLOUT_DECISION,
    ENVELOPE,
    ENVELOPE_USED,
    ENVELOPE_REVOKED,
    CONTROLLER,
)
REGISTERED = "registered"
DECIDED = "decided"
PHASE_OPEN = "open"
PHASE_TIMEOUT = "timeout"
ENTER = "enter"
RELEASE = "release"


class MisuseError(ledger.LedgerError):
    """The deployment ledger was misused or its contents are inconsistent."""


class Reply(enum.StrEnum):
    """What a human reply decides."""

    APPROVE = "approve"
    REJECT = "reject"
    OVERRIDE = "override"
    CANNOT_DECIDE = "cannot_decide"
