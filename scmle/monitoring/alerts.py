"""Idempotent alert delivery for SLO and incident workflows."""

import abc
from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import http
import json
import logging
import os
from pathlib import Path
import time
from typing import Any
from typing import ClassVar
from urllib import parse
import urllib.error
import urllib.request

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)


class DeliveryError(RuntimeError):
    """A sink could not deliver an alert after its bounded retry budget."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Alert:
    """One operator-facing alert bound to evidence.

    Attributes:
        identifier: Deterministic identity of the alert.
        route: Name of the route (sink) it goes to.
        severity: Severity label.
        title: Short title.
        details: Further JSON-compatible facts.
        digest: Digest of the evidence the alert is bound to.
        created: ISO-8601 creation time.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {"alert_id": "identifier", "created_at": "created"},
        groups={"digests": {"evidence_digest": "evidence"}},
    )

    identifier: str
    route: str
    severity: str
    title: str
    details: Mapping[str, Any]
    digest: str
    created: str

    def __post_init__(self) -> None:
        """Validates identity, route, and timestamp fields.

        Raises:
            ValueError: If a text field is blank or `created` is not
                ISO-8601.
            TypeError: If `details` is not a mapping.
        """
        for name in (
            "identifier",
            "route",
            "severity",
            "title",
            "digest",
            "created",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise errors.InputError(f"{name} must not be empty")
        try:
            datetime.datetime.fromisoformat(self.created)
        except ValueError as error:
            raise errors.InputError("created must be ISO-8601") from error
        if not isinstance(self.details, Mapping):
            raise errors.KindError("details must be a mapping")
        object.__setattr__(self, "details", dict(self.details))

    def encode(self) -> dict[str, object]:
        """Returns JSON-native alert evidence.

        Returns:
            A dict of all fields.
        """
        return self.spelling.write(
            {
                "alert_id": self.identifier,
                "route": self.route,
                "severity": self.severity,
                "title": self.title,
                "details": dict(self.details),
                "evidence_digest": self.digest,
                "created_at": self.created,
            }
        )

    @classmethod
    def assemble(
        cls,
        route: str,
        severity: str,
        title: str,
        details: Mapping[str, Any],
        evidence: Mapping[str, Any],
        created_at: str,
    ) -> "Alert":
        """Builds a deterministic ID from the complete alert evidence.

        Args:
            route: Name of the route the alert goes to.
            severity: Severity label.
            title: Short title.
            details: Further JSON-compatible facts.
            evidence: The evidence, digested into the alert.
            created_at: ISO-8601 creation time.

        Returns:
            The alert, whose ID is the digest of the route, severity, title,
            details and evidence digest, so the same evidence gives the same ID.
        """
        encoded_evidence = json.dumps(
            evidence, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        evidence_digest = hashlib.sha256(encoded_evidence).hexdigest()
        # The identity fields in their stored layout.
        identity = json.dumps(
            {
                "route": route,
                "severity": severity,
                "title": title,
                "details": dict(details),
                "digests": {"evidence": evidence_digest},
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        alert_id = hashlib.sha256(identity).hexdigest()
        return cls(
            identifier=alert_id,
            route=route,
            severity=severity,
            title=title,
            details=details,
            digest=evidence_digest,
            created=created_at,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Delivery:
    """Auditable outcome of one sink delivery attempt.

    Attributes:
        alert: The alert delivered.
        route: Its route.
        status: `delivered`, `failed` or `deduplicated`.
        attempts: Delivery attempts made.
        reason: One sentence explaining the status.
        observed: ISO-8601 time of the outcome.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"alert_id": "alert", "observed_at": "observed"}
    )

    alert: str
    route: str
    status: str
    attempts: int
    reason: str
    observed: str

    def __post_init__(self) -> None:
        """Validates delivery state.

        Raises:
            ValueError: If the status is unsupported, `attempts` is negative or
                the reason is blank.
        """
        if self.status not in {"delivered", "failed", "deduplicated"}:
            raise errors.InputError("unsupported alert delivery status")
        if self.attempts < 0:
            raise errors.InputError("attempts must not be negative")
        if not self.reason.strip():
            raise errors.InputError("reason must not be empty")

    def encode(self) -> dict[str, object]:
        """Returns JSON-native delivery evidence.

        Returns:
            A dict of all fields, with the written keys.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def stamp(
        cls, alert: Alert, status: str, attempts: int, reason: str
    ) -> "Delivery":
        """Builds the outcome of delivering an alert, observed now.

        Args:
            alert: The alert.
            status: `delivered`, `failed` or `deduplicated`.
            attempts: Delivery attempts made.
            reason: One sentence explaining the status.

        Returns:
            The outcome, stamped with the current UTC time.
        """
        return cls(
            alert=alert.identifier,
            route=alert.route,
            status=status,
            attempts=attempts,
            reason=reason,
            observed=datetime.datetime.now(datetime.UTC).isoformat(),
        )


class Sink(abc.ABC):
    """Polymorphic destination for one alert route."""

    @abc.abstractmethod
    def deliver(self, alert: Alert) -> Delivery:
        """Delivers an alert and returns a bounded outcome.

        Args:
            alert: The alert.

        Returns:
            The outcome of the delivery.
        """


class Jsonl(Sink):
    """Append-only local sink for operator pickup and test evidence.

    Attributes:
        path: The journal file.
    """

    def __init__(self, path: str | Path) -> None:
        """Binds a local alert journal.

        Args:
            path: The journal file; its directory is created on delivery.
        """
        self.path = Path(path)

    def deliver(self, alert: Alert) -> Delivery:
        """Appends one alert record and flushes it durably.

        Args:
            alert: The alert.

        Returns:
            A `delivered` outcome after one attempt.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        delivered_at = datetime.datetime.now(datetime.UTC).isoformat()
        record = {
            "type": "alert",
            "alert": alert.encode(),
            "delivered_at": delivered_at,
        }
        with durability.disk.latch(self.path):
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            durability.disk.flush(self.path.parent)
        return Delivery(
            alert=alert.identifier,
            route=alert.route,
            status="delivered",
            attempts=1,
            reason="local journal append committed",
            observed=delivered_at,
        )


class Pager(Sink):
    """Deliver JSON alerts to an HTTPS-compatible pager or incident gateway.

    Attributes:
        url: Webhook URL.
        token: Bearer token sent with each request, if any.
        timeout: Seconds to wait for each request.
        attempts: Most delivery attempts.
        backoff: Base delay between attempts.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 5.0,
        attempts: int = 3,
        backoff: float = 0.1,
        loopback: bool = False,
    ) -> None:
        """Validates the bounded webhook delivery policy.

        Args:
            url: Webhook URL; must be HTTPS.
            token: Bearer token to send, or None.
            timeout: Seconds to wait for each request.
            attempts: Most delivery attempts.
            backoff: Base delay between attempts; the wait grows with
                the attempt number and is capped at one second.
            loopback: Allow plain HTTP to a loopback host.

        Raises:
            ValueError: If the URL is not HTTPS (or allowed loopback HTTP), the
                timeout is not positive, `attempts` is below 1 or the
                backoff is negative.
        """
        parsed = parse.urlparse(url)
        if parsed.scheme != "https":
            local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            if not (loopback and parsed.scheme == "http" and local):
                raise errors.InputError("webhook URL must use HTTPS")
        if timeout <= 0 or attempts < 1 or backoff < 0:
            raise errors.InputError(
                "webhook retry and timeout bounds are invalid"
            )
        self.url = url
        self.token = token
        self.timeout = timeout
        self.attempts = attempts
        self.backoff = backoff

    def deliver(self, alert: Alert) -> Delivery:
        """POST an alert with bounded retries and no false success.

        Args:
            alert: The alert.

        Returns:
            A `delivered` outcome if some attempt gets an HTTP 2xx answer.

        Raises:
            DeliveryError: If no attempt succeeds within `attempts`.
        """
        body = json.dumps(alert.encode(), sort_keys=True).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        reason = "webhook did not respond"
        for attempt in range(1, self.attempts + 1):
            request = urllib.request.Request(  # noqa: S310 -- the scheme is validated in the constructor
                self.url, data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(  # noqa: S310 -- the scheme is validated in the constructor
                    request,
                    timeout=self.timeout,  # nosec B310 - URL scheme is validated in the constructor.
                ) as response:
                    status = int(response.status)
                    if (
                        http.HTTPStatus.OK
                        <= status
                        < http.HTTPStatus.MULTIPLE_CHOICES
                    ):
                        return Delivery.stamp(
                            alert,
                            "delivered",
                            attempt,
                            f"webhook returned HTTP {status}",
                        )
                    reason = f"webhook returned HTTP {status}"
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
            ) as error:
                # handled: failure kept as reason; DeliveryError after
                # retries
                reason = f"webhook delivery failed: {type(error).__name__}"
                logger.warning(
                    "webhook attempt %d failed: %s",
                    attempt,
                    type(error).__name__,
                )
            if attempt < self.attempts and self.backoff:
                time.sleep(min(self.backoff * attempt, 1.0))
        raise DeliveryError(
            f"alert {alert.identifier} was not delivered after "
            f"{self.attempts} attempts: {reason}"
        )


class Dispatcher:
    """Routes alerts once and persists delivery outcomes for replay safety.

    Attributes:
        sinks: Sink by route name.
        journal: The delivery journal file.
        lock: Serializes dispatching per journal.
    """

    def __init__(self, sinks: Mapping[str, Sink], journal: str | Path) -> None:
        """Binds routes and an append-only delivery journal.

        Args:
            sinks: Sink by route name.
            journal: The delivery journal file.

        Raises:
            ValueError: If there are no sinks or a route name is blank.
        """
        if not sinks:
            raise errors.InputError("at least one alert sink is required")
        if any(not route.strip() for route in sinks):
            raise errors.InputError("alert routes must not be empty")
        self.sinks = dict(sinks)
        self.journal = Path(journal)
        self.lock = durability.disk.latch(self.journal)

    def dispatch(self, alert: Alert) -> Delivery:
        """Delivers an alert unless a successful delivery is already journaled.

        The journal check, the delivery and the journal write are one step per
        journal within this process, so concurrent threads cannot both send the
        same alert.

        Args:
            alert: The alert.

        Returns:
            The delivery outcome: `deduplicated` if a `delivered` record for
            the alert is already in the journal, `failed` if the route has no
            sink or the sink raised `DeliveryError`, otherwise the
            outcome the sink returned.
        """
        with self.lock:
            return self.relay(alert)

    def relay(self, alert: Alert) -> Delivery:
        """Dispatches one alert while the caller holds the journal lock.

        Args:
            alert: The alert.

        Returns:
            The delivery outcome, which is also appended to the journal unless
            the alert was deduplicated.
        """
        previous = self.delivered()
        if alert.identifier in previous:
            logger.info("alert already delivered; deduplicated")
            return Delivery.stamp(
                alert, "deduplicated", 0, "successful delivery already recorded"
            )
        sink = self.sinks.get(alert.route)
        if sink is None:
            delivery = Delivery.stamp(
                alert, "failed", 0, "no sink is configured for the alert route"
            )
        else:
            try:
                delivery = sink.deliver(alert)
            except DeliveryError as error:
                # handled: delivery error becomes journaled 'failed'
                # Delivery
                delivery = Delivery.stamp(alert, "failed", 0, str(error))
        self.append(alert, delivery)
        logger.info("alert delivery %s", delivery.status)
        return delivery

    def delivered(self) -> set[str]:
        """Returns alert IDs with a durable successful delivery record.

        Returns:
            The IDs of alerts whose journal record has status `delivered`; empty
            if there is no journal.
        """
        if not self.journal.exists():
            return set()
        successful: set[str] = set()
        for line in self.journal.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("delivery", {}).get("status") == "delivered":
                successful.add(str(record["alert"]["identifier"]))
        return successful

    def append(self, alert: Alert, delivery: Delivery) -> None:
        """Persists one alert and its delivery outcome durably.

        Args:
            alert: The alert.
            delivery: Its delivery outcome.
        """
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        record = {"alert": alert.encode(), "delivery": delivery.encode()}
        with self.lock:
            with self.journal.open(
                "a", encoding="utf-8", newline="\n"
            ) as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            durability.disk.flush(self.journal.parent)


__all__ = [
    "Alert",
    "Delivery",
    "DeliveryError",
    "Dispatcher",
    "Jsonl",
    "Pager",
    "Sink",
]
