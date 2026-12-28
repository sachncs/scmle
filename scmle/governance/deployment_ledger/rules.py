"""The replayed state of a ledger and the state machine of each row kind.

Each row kind with rules is a `Rule` subclass registered under its kind; a
kind whose rows move through phases is a `Phased` subclass whose phase
subclasses are registered under their phase. A kind with no subclass is
chained as it is.
"""

from collections.abc import Mapping
from fractions import Fraction
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar

from scmle.assurance.ledger import ledger
from scmle.contracts import signing
from scmle.governance.deployment_ledger import grants
from scmle.governance.deployment_ledger import kinds
from scmle.monitoring import spending

logger = logging.getLogger(__name__)


class State:
    """A ledger's replayed state: what its rows have established so far."""

    def __init__(self, path: Path | None) -> None:
        """Creates an empty, unopened ledger; use `create` or `load`.

        Args:
            path: File to persist rows to, or None for an in-memory ledger.
        """
        self.path = path
        self.rows: list[dict[str, Any]] = []
        self.header: dict[str, Any] = {}
        self.keys: frozenset[str] = frozenset()
        self.escalations: dict[str, dict[str, Any]] = {}
        self.closed: dict[str, str] = {}
        self.attestations: dict[str, dict[str, Any]] = {}
        self.used: dict[str, dict[str, Any]] = {}
        self.promotion: spending.Sequence | None = None
        self.registered: list[str] = []
        self.decided: dict[str, dict[str, Any]] = {}
        self.halted = False
        self.experiments: dict[str, dict[str, Any]] = {}
        self.envelopes: dict[str, dict[str, Any]] = {}
        self.uses: dict[str, dict[str, int]] = {}
        self.revoked: dict[str, dict[str, Any]] = {}
        self.intents: dict[str, dict[str, Any]] = {}
        self.consumed: dict[str, dict[str, Any]] = {}
        self.rejected: dict[str, dict[str, Any]] = {}

    @property
    def head(self) -> str:
        """Hash of the last row (genesis for an empty ledger)."""
        return str(self.rows[-1]["hash"]) if self.rows else ledger.GENESIS

    def sequence(self) -> spending.Sequence:
        """The alpha-spending sequence, which exists once `open` is in.

        Returns:
            The alpha-spending sequence of challengers.

        Raises:
            MisuseError: If there is no `open` row yet.
        """
        if self.promotion is None:
            raise kinds.MisuseError("ledger has no open row")
        return self.promotion

    def pending(self) -> list[dict[str, Any]]:
        """Lists the escalations with no reply and no timeout, oldest first.

        Returns:
            The bodies of the escalation rows that opened them (not the whole
            chained rows) and have no reply and no timeout, oldest first.
        """
        return [
            row
            for identity, row in self.escalations.items()
            if identity not in self.closed
        ]


class Rule:
    """The rules one row kind is checked and applied by.

    The base class is the rule of a kind without a state machine: its rows
    are chained as they are.

    Attributes:
        registry: The rule class of each kind that has one.
    """

    registry: ClassVar[dict[str, type["Rule"]]] = {}

    def __init_subclass__(
        cls, *, kind: str | None = None, **kwargs: Any
    ) -> None:
        """Registers a subclass under the row kind it rules.

        Args:
            kind: The row kind, or None for a subclass that rules no kind of
                its own (a phase of a kind, or a shared base).
            **kwargs: Passed on to the next class in the hierarchy.
        """
        super().__init_subclass__(**kwargs)
        if kind is not None:
            Rule.registry[kind] = cls

    @classmethod
    def find(cls, kind: str, body: Mapping[str, Any]) -> "Rule":
        """The rule a row of `kind` with `body` is applied by.

        Args:
            kind: The row kind.
            body: The row content.

        Returns:
            The registered rule of the kind (of the row's phase, for a kind
            with phases), or the base rule that accepts the row as it is.
        """
        return cls.registry.get(kind, Rule).pick(body)

    @classmethod
    def pick(
        cls,
        body: Mapping[str, Any],  # noqa: ARG003 -- Phased.pick reads it
    ) -> "Rule":
        """The rule for a row of this kind.

        Args:
            body: The row content; not read here.

        Returns:
            An instance of this rule.
        """
        return cls()

    def apply(  # handled: accepting is the default a subclass overrides
        self,
        state: State,
        body: Mapping[str, Any],
    ) -> None:
        """Checks a row and applies it to `state`; here, accepts it.

        Args:
            state: The ledger's replayed state.
            body: The row content; not interpreted here.
        """


class Phased(Rule):
    """A kind whose rows move through phases, each with its own rule.

    Attributes:
        phases: The rule class of each phase of the kind.
        refusal: The refusal of a phase the kind does not have.
    """

    phases: ClassVar[dict[str, type[Rule]]]
    refusal: ClassVar[str]

    def __init_subclass__(
        cls,
        *,
        kind: str | None = None,
        phase: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Registers a kind with phases, or a phase under its kind.

        Args:
            kind: The row kind, for the class ruling a kind.
            phase: The phase, for a class ruling one phase of its kind.
            **kwargs: Passed on to the next class in the hierarchy.
        """
        super().__init_subclass__(kind=kind, **kwargs)
        if kind is not None:
            cls.phases = {}
        if phase is not None:
            cls.phases[phase] = cls

    @classmethod
    def pick(cls, body: Mapping[str, Any]) -> "Rule":
        """The rule of the row's phase.

        Args:
            body: The row content, with its `phase`.

        Returns:
            An instance of the phase's rule.

        Raises:
            MisuseError: If the kind has no such phase.
        """
        phase = body["phase"]
        for name, rule in cls.phases.items():
            if name == phase:
                return rule()
        raise kinds.MisuseError(cls.refusal)


class Opening(Rule, kind=kinds.OPEN):
    """The `open` row: the header and the alpha-spending sequence."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Reads the header and builds the alpha-spending sequence.

        The sequence spends ``alpha_promo`` over the declared ``horizon`` of
        challengers (``alpha_promo / horizon`` each); an `open` row without
        a ``horizon`` declared none, and the open-ended
        ``alpha_promo / (j (j + 1))`` applies.

        Args:
            state: The ledger's replayed state.
            body: The `open` row content.

        Raises:
            MisuseError: If the ledger version is unsupported, the
                policy does not match its hash, or the horizon is not a
                positive integer (the last through `ingest`).
        """
        if body["ledger_version"] != kinds.LEDGER_VERSION:
            raise kinds.MisuseError("unsupported ledger version")
        if body["policy_hash"] != signing.Signer.digest(body["policy"]):
            raise kinds.MisuseError("policy does not match its hash")
        state.header = dict(body)
        state.keys = frozenset(body["system_keys"])
        state.promotion = spending.Sequence(
            body["alpha_promo"], body.get("horizon")
        )


class Challenge(Phased, kind=kinds.CHALLENGER_RESULT):
    """A challenger's result: registered first, then decided."""

    refusal = "phase must be registered or decided"


class Registration(Challenge, phase=kinds.REGISTERED):
    """A challenger registered before it is scored."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Registers a challenger once, in the alpha-spending sequence.

        Args:
            state: The ledger's replayed state.
            body: The challenger-result row content.

        Raises:
            MisuseError: If the challenger is already registered.
        """
        name = str(body["name"])
        sequence = state.sequence()
        if name in state.registered:
            raise kinds.MisuseError(f"{name!r} is already registered")
        sequence.register(name)
        state.registered.append(name)


class Decision(Challenge, phase=kinds.DECIDED):
    """A challenger's decision, replayed from its e-value."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Replays the alpha-spending step and compares it with the row.

        Args:
            state: The ledger's replayed state.
            body: The challenger-result row content.

        Raises:
            MisuseError: If the decision names an unregistered challenger,
                one already decided or one that is not next in registration
                order, or the e-value is invalid, or the replay of the
                alpha-spending step differs from what was recorded.
        """
        name = str(body["name"])
        sequence = state.sequence()
        if name not in state.registered:
            raise kinds.MisuseError(
                f"{name!r} was not registered before it was scored"
            )
        try:
            step = sequence.decide(name, float(body["e_value"]))
        except ValueError as error:
            raise kinds.MisuseError(str(error)) from error
        recorded = (body["level"], body["rejected"], body["wealth_after"])
        replayed = (str(step.level), step.rejected, str(step.wealth_after))
        if recorded != replayed:
            raise kinds.MisuseError(
                f"replay of alpha-spending differs for {name!r}: recorded "
                f"{recorded}, replayed {replayed}"
            )
        state.decided[name] = dict(body)


class Escalation(Phased, kind=kinds.ESCALATION):
    """An escalation: opened, then closed by a reply or a timeout."""

    refusal = "phase must be open or timeout"


class Question(Escalation, phase=kinds.PHASE_OPEN):
    """The opening of an escalation, with its full question."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Opens an escalation.

        Args:
            state: The ledger's replayed state.
            body: The escalation row content.

        Raises:
            MisuseError: If the question does not match its hash, the id is
                not ``esc-`` followed by its row number or the row lacks
                evidence or a proposed default.
        """
        if body["question_hash"] != signing.Signer.digest(body["question"]):
            raise kinds.MisuseError(
                "escalation question does not match its hash"
            )
        if body["id"] != f"esc-{len(state.rows)}":
            raise kinds.MisuseError("escalation id is not its row")
        for name in ("evidence", "proposed_default"):
            if name not in body:
                raise kinds.MisuseError(f"escalation needs {name}")
        state.escalations[body["id"]] = dict(body)


class Timeout(Escalation, phase=kinds.PHASE_TIMEOUT):
    """The closing of an escalation with its safe default."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Closes a pending escalation with the safe default.

        Args:
            state: The ledger's replayed state.
            body: The escalation row content.

        Raises:
            MisuseError: If the escalation is not pending.
        """
        identity = body["id"]
        if identity not in state.escalations or identity in state.closed:
            raise kinds.MisuseError(f"{identity!r} is not pending")
        state.closed[identity] = kinds.PHASE_TIMEOUT


class Answer(Rule, kind=kinds.ATTESTATION):
    """A signed reply closing one pending escalation."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Binds a reply to one pending escalation and its question hash.

        Args:
            state: The ledger's replayed state.
            body: The attestation row content.

        Raises:
            MisuseError: If the row is not a valid reply, it answers
                no escalation, the escalation is already closed, the reply is
                bound to a different question, or it is signed with a key
                the system holds. The signature and expiry are not checked.
        """
        reply = grants.Attestation.decode(body)
        escalation = state.escalations.get(reply.escalation)
        if escalation is None:
            raise kinds.MisuseError("attestation answers no escalation")
        if reply.escalation in state.closed:
            raise kinds.MisuseError("escalation is already closed")
        if reply.digests["question"] != escalation["question_hash"]:
            raise kinds.MisuseError(
                "attestation is bound to a different question"
            )
        if reply.key_id in state.keys:
            raise kinds.MisuseError(
                "attestation is signed with a key the system holds"
            )
        state.closed[reply.escalation] = kinds.ATTESTATION
        state.attestations[reply.escalation] = dict(body)


class Spend(Rule, kind=kinds.ATTESTATION_USED):
    """The single use of an answered escalation's attestation."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Marks an answered escalation's attestation as spent, once.

        Args:
            state: The ledger's replayed state.
            body: The attestation-used row content.

        Raises:
            MisuseError: If the attestation was not recorded or is
                already spent.
        """
        identity = str(body["escalation_id"])
        if identity not in state.attestations:
            raise kinds.MisuseError(
                "an attestation can only be spent after it was recorded"
            )
        if identity in state.used:
            raise kinds.MisuseError("the attestation is already spent")
        state.used[identity] = dict(body)


class Halt(Phased, kind=kinds.HALT):
    """The halted state: entered, then released."""

    refusal = "phase must be enter or release"


class Enter(Halt, phase=kinds.ENTER):
    """Entering the halted state."""

    def apply(
        self,
        state: State,
        body: Mapping[str, Any],  # noqa: ARG002 -- Rule.apply
    ) -> None:
        """Enters the halted state.

        Args:
            state: The ledger's replayed state.
            body: The halt row content; not examined further.
        """
        state.halted = True


class Release(Halt, phase=kinds.RELEASE):
    """Leaving the halted state on a passing recalibration."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Leaves the halted state.

        Args:
            state: The ledger's replayed state.
            body: The halt row content.

        Raises:
            MisuseError: If there is no halt or the row has no recalibration
                entry (its content is not examined).
        """
        if not state.halted:
            raise kinds.MisuseError("release without a halt")
        if not body.get("recalibration"):
            raise kinds.MisuseError(
                "a halt is released only on a passing recalibration"
            )
        state.halted = False


class Issue(Rule, kind=kinds.ENVELOPE):
    """A granted envelope, recorded once."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Records a granted envelope once, never under a system key.

        Args:
            state: The ledger's replayed state.
            body: The envelope row content.

        Raises:
            MisuseError: If the row is not a valid envelope, the
                envelope was already granted, or it is signed with a key the
                system holds. The signature and expiry are not checked.
        """
        grant = grants.Envelope.decode(body)
        if grant.identifier in state.envelopes:
            raise kinds.MisuseError(
                f"envelope {grant.identifier!r} was already granted"
            )
        if grant.key_id in state.keys:
            raise kinds.MisuseError(
                "envelope is signed with a key the system holds"
            )
        state.envelopes[grant.identifier] = grant.encode()
        state.uses[grant.identifier] = {}


class Use(Rule, kind=kinds.ENVELOPE_USED):
    """One use of an envelope, counted against its limit."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Counts one use, refusing what the envelope does not allow.

        The envelope's expiry is not checked here.

        Args:
            state: The ledger's replayed state.
            body: The envelope-use row content.

        Raises:
            MisuseError: If the envelope is unknown or revoked, does
                not cover the action, the scope differs or its uses are spent.
        """
        identity = str(body["envelope_id"])
        action = str(body["action"])
        grant = state.envelopes.get(identity)
        if grant is None:
            raise kinds.MisuseError(f"envelope {identity!r} is unknown")
        if identity in state.revoked:
            raise kinds.MisuseError(f"envelope {identity!r} was revoked")
        limit = grant["limits"].get(action)
        if limit is None:
            raise kinds.MisuseError(
                f"envelope {identity!r} does not cover {action!r}"
            )
        if body["scope"] != grant["scope"]:
            raise kinds.MisuseError("use is outside the envelope's scope")
        used = state.uses[identity].get(action, 0)
        if used >= limit:
            raise kinds.MisuseError(
                f"envelope {identity!r} has spent its {limit} use(s) of "
                f"{action!r}"
            )
        state.uses[identity][action] = used + 1


class Revocation(Rule, kind=kinds.ENVELOPE_REVOKED):
    """The removal of an envelope's authority."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Removes an envelope's authority, once.

        Args:
            state: The ledger's replayed state.
            body: The revocation row content.

        Raises:
            MisuseError: If the envelope is unknown or already
                revoked.
        """
        identity = str(body["envelope_id"])
        if identity not in state.envelopes:
            raise kinds.MisuseError(f"envelope {identity!r} is unknown")
        if identity in state.revoked:
            raise kinds.MisuseError(f"envelope {identity!r} is revoked")
        state.revoked[identity] = dict(body)


class Controller(Phased, kind=kinds.CONTROLLER):
    """The controller's journal: each input digest is applied once."""

    refusal = f"controller phase must be one of {list(kinds.CONTROLLER_PHASES)}"

    def admit(self, state: State, body: Mapping[str, Any]) -> str:
        """Checks the input a journal row names.

        Args:
            state: The ledger's replayed state.
            body: The controller row content.

        Returns:
            The input's digest.

        Raises:
            MisuseError: If the input kind is not allowed or the input was
                already applied.
        """
        digest = str(body["digest"])
        if body["what"] not in kinds.CONTROLLER_INPUTS:
            raise kinds.MisuseError(
                "controller input must be one of "
                f"{list(kinds.CONTROLLER_INPUTS)}"
            )
        if digest in state.consumed:
            raise kinds.MisuseError(f"input {digest[:12]} was applied")
        return digest


class Intent(Controller, phase=kinds.INTENT):
    """The intent to apply an input, written before it is applied."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Records the intent to apply an input, once.

        Args:
            state: The ledger's replayed state.
            body: The controller row content.

        Raises:
            MisuseError: If the input is refused or already has an intent.
        """
        digest = self.admit(state, body)
        if digest in state.intents:
            raise kinds.MisuseError(
                f"input {digest[:12]} already has an intent"
            )
        state.intents[digest] = dict(body)


class Application(Controller, phase=kinds.APPLIED):
    """An input applied after its intent."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Records that an input was applied.

        Args:
            state: The ledger's replayed state.
            body: The controller row content.

        Raises:
            MisuseError: If the input is refused or has no intent.
        """
        digest = self.admit(state, body)
        if digest not in state.intents:
            raise kinds.MisuseError(
                f"input {digest[:12]} was applied without an intent"
            )
        state.consumed[digest] = dict(body)


class Rejection(Controller, phase=kinds.REJECTED):
    """An input the controller refused."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Records a refused input.

        Args:
            state: The ledger's replayed state.
            body: The controller row content.

        Raises:
            MisuseError: If the input is refused.
        """
        state.rejected[self.admit(state, body)] = dict(body)


class Tick(Controller, phase=kinds.TICK):
    """One controller tick, accepted without any check."""

    def apply(  # handled: a tick is chained and changes nothing
        self,
        state: State,
        body: Mapping[str, Any],
    ) -> None:
        """Accepts a tick; it changes nothing.

        Args:
            state: The ledger's replayed state.
            body: The controller row content; not examined.
        """


class Experiment(Rule, kind=kinds.ROLLOUT_EXPERIMENT):
    """A rollout experiment, started once."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Starts an experiment once, at a level strictly between 0 and 1.

        Args:
            state: The ledger's replayed state.
            body: The experiment row content.

        Raises:
            MisuseError: If the experiment already started or its
                level is not in (0, 1).
        """
        name = str(body["experiment_id"])
        if name in state.experiments:
            raise kinds.MisuseError(f"experiment {name!r} already started")
        if not 0 < float(Fraction(body["level"])) < 1:
            raise kinds.MisuseError("an experiment level lies in (0, 1)")
        state.experiments[name] = dict(body)


class Assignment(Rule, kind=kinds.ROLLOUT_ASSIGNMENT):
    """A batch of propensity-logged assignments of a started experiment."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Checks a batch of propensity-logged assignments.

        Args:
            state: The ledger's replayed state.
            body: The assignment row content.

        Raises:
            MisuseError: If the experiment was not started, the lists
                differ in length, an arm is not 0 or 1, or a probability is not
                strictly in (0, 1).
        """
        name = str(body["experiment_id"])
        if name not in state.experiments:
            raise kinds.MisuseError(
                f"assignment for {name!r}, which was not started"
            )
        units, arms, odds = body["units"], body["arm"], body["probability"]
        if not len(units) == len(arms) == len(odds):
            raise kinds.MisuseError("assignment lists differ in length")
        if any(a not in (0, 1) for a in arms) or any(
            not 0 < float(p) < 1 for p in odds
        ):
            raise kinds.MisuseError(
                "arms are 0 or 1 and probabilities lie strictly in (0, 1)"
            )


class Verdict(Rule, kind=kinds.ROLLOUT_DECISION):
    """A rollout decision, which names a started experiment."""

    def apply(self, state: State, body: Mapping[str, Any]) -> None:
        """Requires the experiment a rollout decision names to have started.

        Nothing is recorded; a rollback decision also names its experiment.

        Args:
            state: The ledger's replayed state.
            body: The decision row content.

        Raises:
            MisuseError: If the experiment was not started.
        """
        name = str(body["experiment_id"])
        if name not in state.experiments:
            raise kinds.MisuseError(
                f"decision for {name!r}, which was not started"
            )
