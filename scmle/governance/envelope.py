"""Authority granted in advance for the actions an unattended loop may take.

The never list (`scmle.governance.never_list`) names eleven actions that need
a person's attestation for each exact request. Everything else the loop does
on its own (observe, mature, step, escalate, propose) needs no authority. One
step in between does: training a challenger, which spends compute and puts a
new candidate in front of the promotion process. An *envelope* is how a person
authorises that step ahead of time:

    guard = Guard(ledger, verification_keys={key_id: key})
    guard.grant(Envelope.create(key, identifier="e1", limits={...}, ...))
    guard.authorize(Action.TRAIN_CHALLENGER, scope, {"batch": 7})
    guard.revoke("e1", "model retired")

What an envelope can and cannot do:

* It can cover only the actions in `Action`. An action on the never
  list cannot be put in one; `Envelope` refuses it when it is built and the
  ledger refuses it when it is read. Promotion and rollback stay behind the
  registry's signed approval and the never-list guard, one person's approval
  for each exact model.
* It has a scope (model version hash and stream id), a first and last day, and
  a use limit per action. A use is chained in the ledger before the action
  runs, so a crash cannot make an action that is not on the record, and the
  ledger itself refuses a use that is unknown, revoked, out of scope, not
  covered or over its limit.
* It is signed with a key the system does not hold. When the guard is given
  the verification keys it checks the signature again at every use; without
  them it relies on the grant row, which was checked when it was written. The
  limit is the one stated for attestations: this is code around the entry
  points of this package, and a process with file access can still write the
  ledger.
* Revoking removes authority only, so anyone may revoke.
"""

from collections.abc import Callable
from collections.abc import Mapping
import datetime
import enum
import logging
from typing import Any

from scmle.contracts import errors
from scmle.governance import deployment_ledger
from scmle.governance import never_list

logger = logging.getLogger(__name__)


class Action(enum.StrEnum):
    """The actions an envelope can authorise."""

    TRAIN_CHALLENGER = "train_challenger"


class RefusedError(errors.ArtifactError):
    """No envelope allows the requested action."""

    def __init__(self, action: str, reason: str) -> None:
        """Builds the error from the refused action and the reason.

        Args:
            action: The refused action.
            reason: Why no envelope allows it.
        """
        super().__init__(f"no envelope allows {action}: {reason}")
        self.action = action
        self.reason = reason


class Guard:
    """Grants, revokes and spends envelopes in the deployment ledger."""

    def __init__(
        self,
        ledger: deployment_ledger.Ledger,
        today: Callable[[], datetime.date] = datetime.date.today,
        keys: Mapping[str, str | bytes] | None = None,
    ) -> None:
        """Creates the guard.

        Args:
            ledger: The deployment ledger.
            today: Clock, replaceable in tests.
            keys: Optional map from key id to the key that
                verifies envelopes signed under it. When given (even empty), a
                grant needs a verifying signature and every use checks it
                again; None relies on the grant row.
        """
        self.ledger = ledger
        self.today = today
        self.keys = None if keys is None else dict(keys)
        self.observer: Callable[[], None] | None = None

    def wrote(self) -> None:
        """Tells the owner of the running state that the ledger moved."""
        if self.observer is not None:
            self.observer()

    def verifies(self, grant: deployment_ledger.Envelope) -> bool:
        """Whether the signature verifies, when keys were supplied.

        Args:
            grant: The envelope whose signature is checked.

        Returns:
            True if no verification keys were supplied, or the grant's key is
            known and its signature verifies.
        """
        if self.keys is None:
            return True
        key = self.keys.get(grant.key_id)
        return key is not None and grant.verify(key)

    def grant(self, envelope: deployment_ledger.Envelope) -> dict[str, Any]:
        """Writes a person's signed envelope to the ledger.

        The ledger refuses a taken identifier or a key the system holds (with
        a `MisuseError`).

        Args:
            envelope: The signed envelope.

        Returns:
            The ledger row that was written.

        Raises:
            RefusedError: If verification keys were supplied and the
                envelope's key id is not among them or its signature does not
                verify.
        """
        if not self.verifies(envelope):
            logger.debug("envelope %s does not verify", envelope.identifier)
            raise RefusedError(
                "grant", "the signature does not verify under a known key"
            )
        row = self.ledger.commit(deployment_ledger.ENVELOPE, envelope.encode())
        logger.info("envelope %s granted", envelope.identifier)
        self.wrote()
        return row

    def revoke(self, envelope_id: str, reason: str) -> dict[str, Any]:
        """Removes an envelope's authority.

        The ledger refuses an unknown or already revoked envelope (with a
        `MisuseError`); no signature is required.

        Args:
            envelope_id: Identifier of the envelope.
            reason: Why it is revoked.

        Returns:
            The ledger row recording the revocation.
        """
        row = self.ledger.commit(
            deployment_ledger.ENVELOPE_REVOKED,
            {"envelope_id": envelope_id, "reason": reason},
        )
        logger.info("envelope %s revoked", envelope_id)
        self.wrote()
        return row

    def remaining(self, envelope_id: str) -> dict[str, int]:
        """Uses left per action; empty for an unknown or revoked envelope.

        Args:
            envelope_id: Identifier of the envelope.

        Returns:
            A mapping from each action the envelope covers to the uses left,
            never below zero.
        """
        grant = self.ledger.envelopes.get(envelope_id)
        if grant is None or envelope_id in self.ledger.revoked:
            return {}
        used = self.ledger.uses[envelope_id]
        return {
            action: max(limit - used.get(action, 0), 0)
            for action, limit in grant["limits"].items()
        }

    def invalidity(self, grant: Mapping[str, Any]) -> str | None:
        """Why an envelope is not valid now, or None if it is.

        Args:
            grant: The envelope's stored record.

        Returns:
            ``not valid today`` outside its dates, ``its signature does not
            verify`` for a bad signature, otherwise None.
        """
        today = self.today()
        issued = deployment_ledger.Grant.parse(grant["date"], "date")
        expires = deployment_ledger.Grant.parse(grant["expires"], "expires")
        if not issued <= today <= expires:
            return "not valid today"
        if not self.verifies(deployment_ledger.Envelope.decode(grant)):
            return "its signature does not verify"
        return None

    def refusal(
        self, identity: str, grant: Mapping[str, Any], action: str, scope: str
    ) -> str | None:
        """Why one envelope does not allow the request, or None if it does.

        Args:
            identity: Identifier of the envelope.
            grant: The envelope's stored record.
            action: The requested action.
            scope: The scope of the request.

        Returns:
            A short reason (revoked, different scope, action not covered, not
            valid today, signature fails, uses spent), or None if the envelope
            allows the request.
        """
        if identity in self.ledger.revoked:
            return "revoked"
        if grant["scope"] != scope:
            return "a different scope"
        if action not in grant["limits"]:
            return f"does not cover {action}"
        invalid = self.invalidity(grant)
        if invalid is not None:
            return invalid
        if self.remaining(identity).get(action, 0) < 1:
            return "its uses are spent"
        return None

    def authorize(
        self,
        action: Action,
        scope: str,
        detail: Mapping[str, Any] | None = None,
    ) -> str:
        """Spends one use of the first envelope that allows the request.

        The use is chained before this returns, so the caller acts only after
        it is on the record.

        Args:
            action: What is about to be done.
            scope: Model version hash and stream id.
            detail: JSON-ready description of the request, kept in the row.

        Returns:
            The id of the envelope that was used.

        Raises:
            RefusedError: If the action is on the never list or no
                envelope allows it; nothing is written.
        """
        if action.value in {item.value for item in never_list.Forbidden}:
            logger.debug("%s is on the never list", action.value)
            raise RefusedError(action.value, "it is on the never list")
        reasons = []
        for identity, grant in self.ledger.envelopes.items():
            reason = self.refusal(identity, grant, action.value, scope)
            if reason is None:
                self.ledger.commit(
                    deployment_ledger.ENVELOPE_USED,
                    {
                        "envelope_id": identity,
                        "action": action.value,
                        "scope": scope,
                        "date": self.today().isoformat(),
                        "detail": dict(detail or {}),
                    },
                )
                logger.info("envelope %s spent on %s", identity, action.value)
                self.wrote()
                return identity
            reasons.append(f"{identity}: {reason}")
        logger.debug("no envelope allows %s", action.value)
        raise RefusedError(
            action.value, "; ".join(reasons) or "no envelope was granted"
        )
