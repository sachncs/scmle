"""Durable, auditable incident state transitions for ML operations."""

import abc
from collections.abc import Mapping
import dataclasses
import enum
import hashlib
import json
import logging
import os
import pathlib
from typing import Any
from typing import ClassVar

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import records
from scmle.monitoring import slo
import scmle.monitoring.observability

logger = logging.getLogger(__name__)


class Phase(enum.StrEnum):
    """States an operator can record for an SLO incident.

    Attributes:
        OPEN: Opened, nobody has taken it yet.
        ACKNOWLEDGED: An operator took it.
        RESOLVED: Resolved with evidence.
    """

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


class Stage(abc.ABC):
    """What one phase of an incident requires and what it follows.

    Each subclass is one phase; defining it registers it, so a phase's
    checks are an override rather than a branch on the status.

    Attributes:
        phase: The phase the subclass stands for.
        event: Journal event type that records entering the phase.
        previous: The phase it follows, or None for the first.
        registry: Subclass by phase.
    """

    phase: ClassVar[Phase]
    event: ClassVar[str]
    previous: ClassVar[Phase | None]
    registry: ClassVar[dict[Phase, type["Stage"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a phase subclass under its phase.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Stage.registry[cls.phase] = cls

    @classmethod
    def of(cls, phase: Phase) -> type["Stage"]:
        """Returns the subclass of a phase.

        Args:
            phase: The phase.

        Returns:
            The registered subclass.
        """
        return cls.registry[phase]

    @classmethod
    def named(cls, event: str) -> type["Stage"] | None:
        """Returns the subclass whose journal event type is `event`.

        Args:
            event: A journal event type.

        Returns:
            The subclass, or None for an unknown event type.
        """
        return next(
            (stage for stage in cls.registry.values() if stage.event == event),
            None,
        )

    @classmethod
    @abc.abstractmethod
    def check(cls, incident: "Incident") -> None:
        """Checks that the incident's fields fit this phase.

        Args:
            incident: An incident in this phase.

        Raises:
            InputError: If a field the phase requires or forbids is wrong.
        """

    @classmethod
    @abc.abstractmethod
    def since(cls, incident: "Incident") -> str | None:
        """Returns when the incident entered this phase.

        Args:
            incident: An incident in this phase.

        Returns:
            The timestamp of entering the phase, or None if it is missing.
        """


class Open(Stage):
    """An opened incident nobody has taken yet."""

    phase = Phase.OPEN
    event = "opened"
    previous = None

    @classmethod
    def check(cls, incident: "Incident") -> None:
        """Refuses an acknowledgement on an open incident.

        Args:
            incident: An open incident.

        Raises:
            InputError: If the incident carries an acknowledgement.
        """
        if incident.acknowledged:
            raise errors.InputError(
                "open incidents must not have acknowledgement"
            )

    @classmethod
    def since(cls, incident: "Incident") -> str | None:
        """Returns the opening time.

        Args:
            incident: An open incident.

        Returns:
            When it was opened.
        """
        return incident.opened


class Acknowledged(Stage):
    """An incident an operator took."""

    phase = Phase.ACKNOWLEDGED
    event = "acknowledged"
    previous = Phase.OPEN

    @classmethod
    def check(cls, incident: "Incident") -> None:
        """Requires the acknowledgement.

        Args:
            incident: An acknowledged incident.

        Raises:
            InputError: If the incident has no acknowledgement time.
        """
        if not incident.acknowledged:
            raise errors.InputError(
                "acknowledged incidents require acknowledgement"
            )

    @classmethod
    def since(cls, incident: "Incident") -> str | None:
        """Returns the acknowledgement time.

        Args:
            incident: An acknowledged incident.

        Returns:
            When it was acknowledged, or None.
        """
        return incident.acknowledged


class Resolved(Stage):
    """An incident resolved with evidence."""

    phase = Phase.RESOLVED
    event = "resolved"
    previous = Phase.ACKNOWLEDGED

    @classmethod
    def check(cls, incident: "Incident") -> None:
        """Requires the resolution.

        Args:
            incident: A resolved incident.

        Raises:
            InputError: If the incident has no resolution time.
        """
        if not incident.resolved:
            raise errors.InputError("resolved incidents require resolution")

    @classmethod
    def since(cls, incident: "Incident") -> str | None:
        """Returns the resolution time.

        Args:
            incident: A resolved incident.

        Returns:
            When it was resolved, or None.
        """
        return incident.resolved


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Incident:
    """Current operator-facing state of one SLO incident.

    Attributes:
        identifier: Identity of the incident.
        target: Name of the SLO target.
        status: Current state.
        opened: Time it was opened.
        observed: Time of the SLO evaluation that caused it.
        owner: Who answers for the target.
        runbook: Where the response procedure is described.
        route: Where alerts go.
        reason: Why the SLO needs an incident.
        run: Serving run the incident concerns.
        rollback: Where to roll back to.
        acknowledged: Time it was acknowledged, if it was.
        acknowledger: Who acknowledged it.
        resolved: Time it was resolved, if it was.
        resolver: Who resolved it.
        resolution: How it was resolved.
        digests: `evidence`, the digest of the resolution evidence, or None.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    identifier: str
    target: str
    status: Phase
    opened: str
    observed: str
    owner: str
    runbook: str
    route: str
    reason: str
    run: str
    rollback: str
    acknowledged: str | None = None
    acknowledger: str | None = None
    resolved: str | None = None
    resolver: str | None = None
    resolution: str | None = None
    digests: Mapping[str, str | None] = dataclasses.field(
        default_factory=lambda: {"evidence": None}
    )

    def __post_init__(self) -> None:
        """Validates the state record before it enters the journal.

        Raises:
            ValueError: If a required text field is blank, a timestamp is not
                ISO-8601 with timezone, or the acknowledgement and resolution
                fields do not fit the status.
        """
        for attribute in (
            "identifier",
            "target",
            "opened",
            "observed",
            "owner",
            "runbook",
            "route",
            "reason",
            "run",
            "rollback",
        ):
            slo.Slo.require(getattr(self, attribute), attribute)
        status: Any = self.status  # may be text from a persisted record
        if not isinstance(status, Phase):
            object.__setattr__(self, "status", Phase(status))
        parse = scmle.monitoring.observability.Evaluation.parse
        parse(self.opened, "opened")
        parse(self.observed, "observed")
        if self.acknowledged is not None:
            parse(self.acknowledged, "acknowledged")
            slo.Slo.require(self.acknowledger or "", "acknowledger")
        if self.resolved is not None:
            parse(self.resolved, "resolved")
            slo.Slo.require(self.resolver or "", "resolver")
            slo.Slo.require(self.resolution or "", "resolution")
            slo.Slo.require(
                self.digests.get("evidence") or "", "digests.evidence"
            )
        Stage.of(self.status).check(self)

    def encode(self) -> dict[str, Any]:
        """Returns deterministic incident evidence at the current version.

        Returns:
            A dict of all fields, with the status as its value, and the
            `schema_version`.
        """
        record = dataclasses.asdict(self)
        record["status"] = self.status.value
        record["digests"] = dict(self.digests)
        return {records.KEY: self.current, **record}

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Incident":
        """Rebuilds an incident from a journal snapshot.

        Journal rows are verified as stored (`Incidents.read`) before
        they are rebuilt.

        Args:
            record: A dict produced by `encode`.

        Returns:
            The incident.

        Raises:
            ValueError: If the version is not a positive integer or is newer
                than this build.
        """
        values = records.Version(cls.current, "incident").load(record)
        digests = values.get("digests")
        return cls(
            identifier=str(values["identifier"]),
            target=str(values["target"]),
            status=Phase(values["status"]),
            opened=str(values["opened"]),
            observed=str(values["observed"]),
            owner=str(values["owner"]),
            runbook=str(values["runbook"]),
            route=str(values["route"]),
            reason=str(values["reason"]),
            run=str(values["run"]),
            rollback=str(values["rollback"]),
            acknowledged=values.get("acknowledged"),
            acknowledger=values.get("acknowledger"),
            resolved=values.get("resolved"),
            resolver=values.get("resolver"),
            resolution=values.get("resolution"),
            digests={
                "evidence": (
                    digests.get("evidence")
                    if isinstance(digests, Mapping)
                    else None
                )
            },
        )

    def proceed(self, previous: "Incident") -> None:
        """Checks that this state continues the previous state of the incident.

        Args:
            previous: The incident as recorded by the previous journal event.

        Raises:
            ValueError: If the opening time changed, a timestamp needed for the
                comparison is missing, or the transition is dated before the
                previous state.
        """
        if self.opened != previous.opened:
            raise errors.InputError("incident journal identity changed")
        moved = Stage.of(self.status).since(self)
        before = Stage.of(previous.status).since(previous)
        if moved is None or before is None:
            raise errors.InputError("incident journal timestamps are invalid")
        parse = scmle.monitoring.observability.Evaluation.parse
        if parse(moved, "incident.transition_at") < parse(
            before, "incident.previous_at"
        ):
            raise errors.InputError("incident journal timestamps are invalid")


class Incidents:
    """Append-only incident workflow with idempotent transitions.

    Attributes:
        path: The JSONL event journal.
        lock: Serializes transitions per journal.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        """Initializes a workflow backed by a JSONL event journal.

        Transitions are serialized per journal file within this process.

        Args:
            path: The journal file.
        """
        self.path = pathlib.Path(path)
        self.lock = durability.disk.latch(self.path)

    @staticmethod
    def digest(event: Mapping[str, Any]) -> str:
        """Hashes a journal event without trusting its stored digest.

        Args:
            event: A journal event.

        Returns:
            The hex SHA-256 of the event's other fields.
        """
        payload = {
            key: value for key, value in event.items() if key != "event_digest"
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def read(self) -> tuple[dict[str, Any], ...]:
        """Reads and verifies the complete journal, failing closed on tamper.

        Returns:
            The events in journal order; empty if there is no journal.

        Raises:
            ValueError: If an event is not an object, the hash chain or an event
                digest is invalid, an event type does not match its status, a
                transition is out of order, an incident's identity changes, or
                timestamps go backwards.
        """
        with self.lock:
            if not self.path.exists():
                return ()
            events: list[dict[str, Any]] = []
            chain = ""
            statuses: dict[str, Phase] = {}
            latest: dict[str, Incident] = {}
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise errors.InputError(
                        "incident journal events must be objects"
                    )
                if record.get("previous_digest") != chain:
                    raise errors.InputError("incident journal chain is invalid")
                if record.get("event_digest") != self.digest(record):
                    raise errors.InputError(
                        "incident journal event digest is invalid"
                    )
                incident = Incident.decode(record["incident"])
                stage = Stage.named(str(record.get("event_type", "")))
                if stage is None or incident.status is not stage.phase:
                    raise errors.InputError(
                        "incident journal event type is invalid"
                    )
                status = statuses.get(incident.identifier)
                if status is not stage.previous:
                    raise errors.InputError(
                        "incident journal transition is invalid"
                    )
                if status is not None:
                    incident.proceed(latest[incident.identifier])
                statuses[incident.identifier] = incident.status
                latest[incident.identifier] = incident
                events.append(record)
                chain = str(record["event_digest"])
            return tuple(events)

    def records(self) -> tuple[Incident, ...]:
        """Returns the latest state for every incident in journal order.

        Returns:
            One incident per identity, in the order first opened.
        """
        with self.lock:
            latest: dict[str, Incident] = {}
            for record in self.read():
                incident = Incident.decode(record["incident"])
                latest[incident.identifier] = incident
            return tuple(latest.values())

    def open(
        self,
        evaluation: slo.Assessment,
        *,
        opened_at: str,
        run_id: str,
        rollback_target: str,
    ) -> Incident:
        """Open or return the existing incident for an SLO evaluation.

        Args:
            evaluation: The SLO evaluation that needs an incident.
            opened_at: Time of opening, an ISO-8601 timestamp with timezone.
            run_id: Serving run the incident concerns.
            rollback_target: Where to roll back to.

        Returns:
            The incident, which is the existing one if this evaluation window
            already opened one.

        Raises:
            TypeError: If `evaluation` is not an `Assessment`.
            ValueError: If the SLO passed, so no incident is required.
        """
        with self.lock:
            if not isinstance(evaluation, slo.Assessment):
                raise errors.KindError("evaluation must be Assessment")
            if not evaluation.required:
                raise errors.InputError("a passing SLO cannot open an incident")
            scmle.monitoring.observability.Evaluation.parse(
                opened_at, "opened_at"
            )
            slo.Slo.require(run_id, "run_id")
            slo.Slo.require(rollback_target, "rollback_target")
            identity = evaluation.target.identify(evaluation.observed)
            current = {record.identifier: record for record in self.records()}
            if identity in current:
                return current[identity]
            incident = Incident(
                identifier=identity,
                target=evaluation.target.name,
                status=Phase.OPEN,
                opened=opened_at,
                observed=evaluation.observed,
                owner=evaluation.target.owner,
                runbook=evaluation.target.runbook,
                route=evaluation.target.route,
                reason=evaluation.reason,
                run=run_id,
                rollback=rollback_target,
            )
            self.log(Open.event, incident)
            logger.info("incident opened for SLO %s", incident.target)
            return incident

    def acknowledge(
        self,
        identity: str,
        *,
        actor: str,
        acknowledged_at: str,
    ) -> Incident:
        """Acknowledge an open incident exactly once.

        Args:
            identity: Identity of the incident.
            actor: Who acknowledges.
            acknowledged_at: Time, an ISO-8601 timestamp with timezone.

        Returns:
            The acknowledged incident; the existing one if it already was.

        Raises:
            ValueError: If the incident is resolved, or the acknowledgement
                precedes the opening.
        """
        with self.lock:
            incident = self.require(identity)
            if incident.status is Phase.ACKNOWLEDGED:
                return incident
            if incident.status is not Phase.OPEN:
                raise errors.InputError(
                    "only open incidents can be acknowledged"
                )
            slo.Slo.require(actor, "actor")
            parse = scmle.monitoring.observability.Evaluation.parse
            timestamp = parse(acknowledged_at, "acknowledged_at")
            if timestamp < parse(incident.opened, "opened"):
                raise errors.InputError(
                    "acknowledgement cannot precede opening"
                )
            updated = dataclasses.replace(
                incident,
                status=Phase.ACKNOWLEDGED,
                acknowledged=acknowledged_at,
                acknowledger=actor,
            )
            self.log(Acknowledged.event, updated)
            logger.info("incident acknowledged for SLO %s", updated.target)
            return updated

    def resolve(
        self,
        identity: str,
        *,
        actor: str,
        resolved_at: str,
        resolution: str,
        evidence_digest: str,
    ) -> Incident:
        """Resolves an acknowledged incident with evidence.

        Args:
            identity: Identity of the incident.
            actor: Who resolves.
            resolved_at: Time, an ISO-8601 timestamp with timezone.
            resolution: How it was resolved.
            evidence_digest: Digest of the evidence.

        Returns:
            The resolved incident; the existing one if it already was.

        Raises:
            ValueError: If the incident is not acknowledged, or the resolution
                precedes the acknowledgement.
        """
        with self.lock:
            incident = self.require(identity)
            if incident.status is Phase.RESOLVED:
                return incident
            if incident.status is not Phase.ACKNOWLEDGED:
                raise errors.InputError(
                    "only acknowledged incidents can be resolved"
                )
            slo.Slo.require(actor, "actor")
            slo.Slo.require(resolution, "resolution")
            slo.Slo.require(evidence_digest, "evidence_digest")
            parse = scmle.monitoring.observability.Evaluation.parse
            timestamp = parse(resolved_at, "resolved_at")
            if timestamp < parse(incident.acknowledged or "", "acknowledged"):
                raise errors.InputError(
                    "resolution cannot precede acknowledgement"
                )
            updated = dataclasses.replace(
                incident,
                status=Phase.RESOLVED,
                resolved=resolved_at,
                resolver=actor,
                resolution=resolution,
                digests={"evidence": evidence_digest},
            )
            self.log(Resolved.event, updated)
            logger.info("incident resolved for SLO %s", updated.target)
            return updated

    def require(self, identity: str) -> Incident:
        """Returns the incident with the given identity.

        A blank or non-string identity raises ValueError from `require`.

        Args:
            identity: Identity of the incident.

        Returns:
            The incident.

        Raises:
            KeyError: If no incident has that identity.
        """
        slo.Slo.require(identity, "identifier")
        for record in self.records():
            if record.identifier == identity:
                return record
        raise KeyError(f"unknown incident '{identity}'")

    def log(self, event: str, incident: Incident) -> None:
        """Appends one chained state snapshot durably.

        Args:
            event: `opened`, `acknowledged` or `resolved`.
            incident: The incident state to record.
        """
        with self.lock:
            slo.Slo.require(event, "event_type")
            existing = self.read()
            chain = str(existing[-1]["event_digest"]) if existing else ""
            record: dict[str, Any] = {
                "event_type": event,
                "incident": incident.encode(),
                "previous_digest": chain,
            }
            record["event_digest"] = self.digest(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":"))
                    + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
            durability.disk.flush(self.path.parent)


__all__ = [
    "Acknowledged",
    "Incident",
    "Incidents",
    "Open",
    "Phase",
    "Resolved",
    "Stage",
]
