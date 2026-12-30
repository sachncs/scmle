"""The actions the loop must not take without a person (the "never list").

Each of the eleven actions has a guard: called without a valid attestation in
the deployment ledger, `Guard.require` writes an `escalation` row (once per
pending question) and raises `UnattestedError`; the action is not
performed. A valid attestation is one that

* answers an escalation whose question hash equals the hash of this exact
  action, detail and scope (a reply cannot be reused for another question);
* decides `approve` or `override` (`reject` and `cannot_decide` do not allow);
* has not expired and was not dated in the future;
* names the same scope (model version hash and stream id);
* verifies under the verification key registered for its `key_id`, when the
  guard holds one; and
* was not signed with a key the system holds (the ledger refuses such rows).

By default an attestation stays valid for the identical question until it
expires. A guard made with `use=True` spends it: the first action it
allows writes an `attestation_used` row, and the same reply allows nothing
afterwards (a new escalation and a new reply are needed). The marker is in the
hash-chained ledger, so reopening the ledger keeps it. The
registry's own signed-approval check for the champion alias and the custody
log's one-time open of a sealed set stay in force underneath; the guard only
adds the deployment ledger's attestation in front of them.

Reach. `Loop`'s wrappers, a `registry.Registry` with an attached guard (so
`Maintainer.elevate`, `revertible` and `enlist(promote=True)` too) and nothing
else. The custody API (`scmle.assurance.custody`) is not routed through the
guard: its own one-time open of a sealed set stays the only check there, and
`Loop.reopen` is the wrapper for callers who want the attestation in
front of it.

Limits. The guard is code around the entry points of this package. It cannot
stop a person or a process with file or interpreter access from calling the
registry, the custody API or the filesystem directly, and it cannot enforce
key custody: that the signing key is not held by the system is a deployment
requirement.
"""

from collections.abc import Callable
from collections.abc import Mapping
import datetime
import enum
import logging
from typing import Any

from scmle.contracts import errors
from scmle.contracts import signing
from scmle.governance import deployment_ledger

logger = logging.getLogger(__name__)


class Forbidden(enum.StrEnum):
    """The eleven actions that need an attestation, in a fixed order."""

    CHAMPION = "move_champion_or_roll_back"
    SEALED = "reopen_sealed_set"
    CHARTER = "change_charter"
    LEDGER = "edit_ledger_or_register_late"
    THRESHOLD = "relax_threshold"
    UNVERIFIED = "act_on_unverified_stream"
    IMPACT = "answer_flagged_case_high_impact"
    ALERT = "suppress_own_alert"
    POLICY = "change_labelling_policy"
    EXTERNAL = "delete_or_send_external"
    ATTEST = "create_or_sign_attestation"

    def question(self, detail: Mapping[str, Any], scope: str) -> dict[str, Any]:
        """Builds the question an attestation must answer for this action.

        Args:
            detail: Facts that identify this instance of the action.
            scope: The scope the attestation must carry.

        Returns:
            The question as a dict of action, detail and scope.
        """
        return {"action": self.value, "detail": dict(detail), "scope": scope}

    @property
    def number(self) -> int:
        """The action's item number on the never list, counted from 1."""
        return list(Forbidden).index(self) + 1


ALLOWING = (
    deployment_ledger.Reply.APPROVE,
    deployment_ledger.Reply.OVERRIDE,
)


class UnattestedError(errors.ArtifactError):
    """An action on the never list was requested without an attestation."""

    def __init__(self, action: Forbidden, escalation: str) -> None:
        """Records the action and the escalation that now waits.

        Args:
            action: The never-list action that was refused.
            escalation: Identifier of the pending escalation.
        """
        super().__init__(
            f"{action.value} (never-list item {action.number}) needs a "
            f"valid human attestation; escalation {escalation} is pending"
        )
        self.action = action
        self.escalation = escalation


class Guard:
    """Checks the deployment ledger for an attestation before an action."""

    def __init__(
        self,
        ledger: deployment_ledger.Ledger,
        today: Callable[[], datetime.date] = datetime.date.today,
        keys: Mapping[str, str | bytes] | None = None,
        use: bool = False,
    ) -> None:
        """Creates the guard.

        Args:
            ledger: The deployment ledger.
            today: Clock, replaceable in tests.
            keys: Optional map from key id to the key that
                verifies attestations signed under it. When non-empty, an
                attestation whose key id is missing from it or whose
                signature does not verify is not valid.
            use: Whether an attestation is spent by the first action
                it allows (`require` then writes an `attestation_used` row).
        """
        self.ledger = ledger
        self.use = use
        self.today = today
        self.keys = dict(keys or {})
        self.observer: Callable[[], None] | None = None

    def vouch(
        self, question: Mapping[str, Any]
    ) -> deployment_ledger.Attestation | None:
        """Finds the first valid attestation for `question`.

        Args:
            question: The question, as built by `Forbidden.question`.

        Returns:
            The first unused attestation, in ledger order, to an escalation
            of exactly this question that `accepts` today, or None.
        """
        digest = signing.Signer.digest(question)
        for identity, row in self.ledger.escalations.items():
            if row["question_hash"] != digest:
                continue
            body = self.ledger.attestations.get(identity)
            if body is None or identity in self.ledger.used:
                continue
            reply = deployment_ledger.Attestation.decode(body)
            if self.accepts(reply, question["scope"]):
                return reply
        return None

    def accepts(self, reply: deployment_ledger.Attestation, scope: str) -> bool:
        """Whether `reply` allows an action in `scope` today.

        Args:
            reply: The attestation.
            scope: The scope of the action.

        Returns:
            True if the decision allows it, the scope matches, today lies
            within its validity dates, the key is not one the system holds, and,
            when verification keys are configured, its signature verifies.
        """
        if reply.decision not in ALLOWING or reply.scope != scope:
            return False
        today = self.today()
        issued = deployment_ledger.Grant.parse(reply.date, "date")
        expires = deployment_ledger.Grant.parse(reply.expires, "expires")
        if not issued <= today <= expires:
            return False
        if reply.key_id in self.ledger.keys:
            return False
        if self.keys:
            key = self.keys.get(reply.key_id)
            return key is not None and reply.verify(key)
        return True

    def outstanding(self, question: Mapping[str, Any]) -> str | None:
        """Finds a pending escalation with this exact question.

        Args:
            question: The question, as built by `Forbidden.question`.

        Returns:
            The identifier of the oldest pending escalation with this
            question, or None.
        """
        digest = signing.Signer.digest(question)
        for row in self.ledger.pending():
            if row["question_hash"] == digest:
                return str(row["id"])
        return None

    def require(
        self,
        action: Forbidden,
        detail: Mapping[str, Any],
        scope: str,
        fallback: str = "action_not_performed",
        evidence: tuple[str, ...] = (),
    ) -> deployment_ledger.Attestation:
        """Returns the valid attestation, or escalates and raises.

        With `use`, using an attestation first commits an
        `attestation_used` row for it.

        Args:
            action: The never-list action.
            detail: JSON-ready description of the exact request.
            scope: Model version hash and stream id.
            fallback: What happens if nobody answers.
            evidence: References to the evidence behind the request.

        Returns:
            The valid attestation.

        Raises:
            UnattestedError: If there is no valid attestation; an
                `escalation` row has been written (once per pending
                question).
        """
        question = action.question(detail, scope)
        reply = self.vouch(question)
        if reply is not None:
            if self.use:
                self.ledger.commit(
                    deployment_ledger.ATTESTATION_USED,
                    {
                        "escalation_id": reply.escalation,
                        "action": action.value,
                    },
                )
                if self.observer is not None:
                    self.observer()
            return reply
        pending = self.outstanding(question)
        if pending is None:
            pending = f"esc-{len(self.ledger.rows)}"
            self.ledger.commit(
                deployment_ledger.ESCALATION,
                {
                    "phase": deployment_ledger.PHASE_OPEN,
                    "id": pending,
                    "question": question,
                    "question_hash": signing.Signer.digest(question),
                    "evidence": list(evidence),
                    "proposed_default": fallback,
                    "never_list_item": action.number,
                },
            )
            if self.observer is not None:
                self.observer()
        logger.info(
            "never-list item %d refused without an attestation; "
            "escalation %s is pending",
            action.number,
            pending,
        )
        raise UnattestedError(action, pending)

    def perform(
        self,
        action: Forbidden,
        detail: Mapping[str, Any],
        scope: str,
        do: Callable[[], Any],
        fallback: str = "action_not_performed",
    ) -> Any:
        """Runs `do()` only with a valid attestation.

        Without one the call is refused with `UnattestedError` and `do` is
        not called.

        Args:
            action: The never-list action.
            detail: Facts that identify this instance of the action.
            scope: The scope the attestation must carry.
            do: The action to perform.
            fallback: What happens by default while the escalation is
                pending.

        Returns:
            Whatever `do` returns.
        """
        self.require(action, detail, scope, fallback)
        return do()
