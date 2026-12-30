"""Pager and ticket webhooks: signed payloads, bounded retry, injected send.

A `Sender` posts one JSON document. The body is signed with
HMAC-SHA256 over ``"<timestamp>.<body>"`` and sent as
``X-Scmle-Signature: sha256=<hex>`` beside ``X-Scmle-Timestamp``, so a
receiver can reject a forged or replayed payload (`Signature.verify`). One
idempotency key is used for every attempt of a notification, so a retry after
a timeout does not page twice.

Delivery goes through a ``transport`` callable that takes a `Request` and
returns the HTTP status or raises ``OSError``. Tests pass a recorder; the
default sends over HTTPS with the standard library. 5xx, 429 and transport
errors are retried up to ``max_attempts`` with exponential backoff; other 4xx
are final. The outcome is returned, never swallowed: a failed page is a
`Delivery` with ``delivered=False``.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import http
import json
import logging
import math
import time
from typing import Any
from typing import ClassVar
import urllib.error
import urllib.parse
import urllib.request

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Scmle-Signature"
TIMESTAMP_HEADER = "X-Scmle-Timestamp"
IDEMPOTENCY_HEADER = "X-Scmle-Idempotency-Key"
KINDS = ("pager", "ticket")
SEVERITIES = ("info", "warning", "critical")
RETRY_STATUSES = frozenset({408, 425, 429})
MAX_BODY_BYTES = 64 * 1024


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """One POST to send."""

    url: str
    headers: Mapping[str, str]
    body: bytes


Transport = Callable[[Request], int]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Delivery:
    """The outcome of one notification.

    Attributes:
        kind: ``pager`` or ``ticket``.
        delivered: Whether a 2xx answer was received.
        attempts: Sends made.
        code: Last status (None if the last attempt raised).
        reason: Short text for the outcome (``delivered``, ``HTTP <status>``,
            the name of the transport error, or that no sender was
            configured), with the attempt count added after a final failure
            that used every attempt; never a credential.
        idempotency: The key sent on every attempt; empty if no sender
            was configured.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"http_status": "code", "idempotency_key": "idempotency"}
    )

    kind: str
    delivered: bool
    attempts: int
    code: int | None
    reason: str
    idempotency: str

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The delivery's fields as a dict, with the written keys.
        """
        return self.spelling.write(dataclasses.asdict(self))


class Signature:
    """HMAC-SHA256 signatures under one secret shared with the receiver."""

    def __init__(self, secret: str | bytes) -> None:
        """Holds the secret.

        Args:
            secret: The shared secret.

        Raises:
            ValueError: If the secret is empty.
        """
        if not secret:
            raise errors.InputError("a signing secret is required")
        self.key = secret.encode() if isinstance(secret, str) else secret

    def sign(self, timestamp: str, body: bytes) -> str:
        """``sha256=<hex>`` over ``<timestamp>.<body>``.

        Args:
            timestamp: The timestamp sent in the timestamp header.
            body: The request body.

        Returns:
            The HMAC-SHA256 of the timestamp, a dot and the body, prefixed
            with ``sha256=``.
        """
        mac = hmac.new(
            self.key, timestamp.encode() + b"." + body, hashlib.sha256
        )
        return "sha256=" + mac.hexdigest()

    def verify(
        self,
        headers: Mapping[str, str],
        body: bytes,
        now: float,
        tolerance: float = 300.0,
    ) -> bool:
        """What a receiver checks: a valid signature on a recent timestamp.

        Args:
            headers: The request headers; the timestamp and signature are
                looked up under their exact header names.
            body: The request body.
            now: The receiver's current time, in seconds.
            tolerance: Largest accepted distance in seconds between
                `now` and the timestamp, in the past or the future.

        Returns:
            True if the timestamp parses as a number within the tolerance of
            `now` and the signature matches; False if the timestamp is
            missing, not a finite number or too far from `now`, or the
            signature differs.
        """
        timestamp = headers.get(TIMESTAMP_HEADER, "")
        given = headers.get(SIGNATURE_HEADER, "")
        try:
            age = abs(now - float(timestamp))
        except ValueError:
            # handled: documented False for non-numeric timestamp
            logger.debug("refused a webhook with a non-numeric timestamp")
            return False
        if not math.isfinite(age) or age > tolerance:
            logger.debug("refused a webhook with a stale timestamp")
            return False
        return hmac.compare_digest(
            given.encode("utf-8"),
            self.sign(timestamp, body).encode("ascii"),
        )


class Courier:
    """A transport that POSTs over HTTPS with the standard library."""

    def __init__(self, timeout: float = 5.0) -> None:
        """Sets the timeout.

        Args:
            timeout: Timeout of each request, in seconds.
        """
        self.timeout = timeout

    def __call__(self, request: Request) -> int:
        """Sends a request.

        Args:
            request: The POST to send.

        Returns:
            The HTTP status code, including error codes.

        Raises:
            ValueError: For a URL that is not HTTPS.
            OSError: When the connection fails.
        """
        parsed = urllib.parse.urlparse(request.url)
        if parsed.scheme != "https":
            raise errors.InputError("webhook URL must use HTTPS")
        outgoing = urllib.request.Request(  # noqa: S310 -- the scheme was checked to be https above
            request.url,
            data=request.body,
            headers=dict(request.headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(  # noqa: S310 -- the scheme was checked to be https above  # nosec B310
                outgoing, timeout=self.timeout
            ) as reply:
                return int(reply.status)
        except urllib.error.HTTPError as error:
            # handled: HTTP status returned
            return int(error.code)
        except urllib.error.URLError as error:
            raise OSError(str(error.reason)) from error


class Sender:
    """Sends signed notifications of one kind to one endpoint."""

    def __init__(
        self,
        kind: str,
        url: str,
        secret: str | bytes,
        transport: Transport | None = None,
        *,
        attempts: int = 3,
        backoff: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Creates a sender.

        Args:
            kind: ``pager`` or ``ticket``.
            url: HTTPS endpoint (the default transport refuses others).
            secret: HMAC key shared with the receiver.
            transport: Sends a `Request`; default is HTTPS.
            attempts: Total sends allowed, at least one.
            backoff: First wait; doubled after each failure.
            sleep: Waits between attempts.
            clock: Epoch seconds, for the timestamp header.

        Raises:
            ValueError: For an unknown kind, an empty secret or bad bounds.
        """
        if kind not in KINDS:
            raise errors.InputError(f"kind must be one of {KINDS}")
        self.signature = Signature(secret)
        if attempts < 1 or backoff < 0:
            raise errors.InputError("attempts >= 1 and backoff >= 0 required")
        self.kind = kind
        self.url = url
        self.transport = transport or Courier()
        self.attempts = attempts
        self.backoff = backoff
        self.sleep = sleep
        self.clock = clock

    def payload(self, notification: Mapping[str, Any]) -> bytes:
        """Builds the canonical JSON body of a notification.

        Args:
            notification: The notification, which must carry a known
                ``severity`` and be JSON-serialisable. A ``kind`` entry in it
                is ignored: the body always carries this sender's kind.

        Returns:
            The compact, key-sorted JSON of the notification with a ``kind``
            entry holding this sender's kind, as ASCII-only UTF-8 bytes.

        Raises:
            ValueError: If the severity is unknown or the body is larger than
                64 KiB.
            TypeError: If the notification cannot be serialised to JSON.
        """
        severity = notification.get("severity", "")
        if severity not in SEVERITIES:
            raise errors.InputError(f"severity must be one of {SEVERITIES}")
        body = json.dumps(
            {**notification, "kind": self.kind},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(body) > MAX_BODY_BYTES:
            raise errors.InputError("notification is too large")
        return body

    def seal(self, body: bytes, key: str) -> Request:
        """Stamps and signs one attempt.

        Args:
            body: The request body.
            key: The idempotency key.

        Returns:
            The POST with the current timestamp, its signature and the key.
        """
        stamp = f"{self.clock():.3f}"
        return Request(
            url=self.url,
            headers={
                "Content-Type": "application/json",
                TIMESTAMP_HEADER: stamp,
                SIGNATURE_HEADER: self.signature.sign(stamp, body),
                IDEMPOTENCY_HEADER: key,
            },
            body=body,
        )

    def send(self, notification: Mapping[str, Any]) -> Delivery:
        """Posts the notification, retrying what is worth retrying.

        Retries 5xx, 408, 425 and 429 statuses and transport errors up to
        ``attempts`` sends in all, waiting ``backoff`` doubled
        after each failure between sends. Any other non-2xx status ends the
        attempts at once. Each attempt is stamped and signed afresh; the
        idempotency key is a digest of the kind and body, so it is the same
        for every attempt and for any identical notification.

        Args:
            notification: The notification to post.

        Returns:
            The delivery record: whether it was delivered (a 2xx status), the
            number of attempts, the last status and the idempotency key.

        Raises:
            ValueError: If the payload is invalid (see `payload`) or the
                default transport is given a URL that is not HTTPS. Nothing
                has been sent for a payload error.
            TypeError: If the notification cannot be serialised to JSON.
        """
        body = self.payload(notification)
        key = hashlib.sha256(self.kind.encode() + b"|" + body).hexdigest()[:32]
        status: int | None = None
        reason = "not sent"
        for attempt in range(1, self.attempts + 1):
            try:
                status = self.transport(self.seal(body, key))
            except OSError as error:
                # handled: recorded as transport error reason
                status = None
                reason = f"transport error: {type(error).__name__}"
            else:
                if (
                    http.HTTPStatus.OK
                    <= status
                    < http.HTTPStatus.MULTIPLE_CHOICES
                ):
                    return Delivery(
                        kind=self.kind,
                        delivered=True,
                        attempts=attempt,
                        code=status,
                        reason="delivered",
                        idempotency=key,
                    )
                reason = f"HTTP {status}"
                final = (
                    status < http.HTTPStatus.INTERNAL_SERVER_ERROR
                    and status not in RETRY_STATUSES
                )
                if final:
                    return Delivery(
                        kind=self.kind,
                        delivered=False,
                        attempts=attempt,
                        code=status,
                        reason=reason,
                        idempotency=key,
                    )
            if attempt < self.attempts:
                self.sleep(self.backoff * 2 ** (attempt - 1))
        logger.warning(
            "a %s notification was not delivered after %d attempts",
            self.kind,
            self.attempts,
        )
        return Delivery(
            kind=self.kind,
            delivered=False,
            attempts=self.attempts,
            code=status,
            reason=f"{reason} after {self.attempts} attempts",
            idempotency=key,
        )


class Notifier:
    """Routes a notification to the senders its severity calls for."""

    def __init__(
        self,
        pager: Sender | None = None,
        ticket: Sender | None = None,
    ) -> None:
        """Takes the two senders; either may be absent.

        Args:
            pager: Sender for pages, or None.
            ticket: Sender for tickets, or None.
        """
        self.senders = {"pager": pager, "ticket": ticket}

    def notify(self, notification: Mapping[str, Any]) -> list[Delivery]:
        """Sends to the senders the severity calls for.

        Critical pages and files a ticket, warning files a ticket, and info
        or an unrecognised severity sends nothing. A missing sender is
        reported as an undelivered notification, not skipped silently.

        Args:
            notification: The notification, with its ``severity``.

        Returns:
            One delivery record for each sender the severity calls for, the
            pager first; empty if none is called for.

        Raises:
            ValueError: If a sender's body would be larger than 64 KiB.
        """
        severity = notification.get("severity", "")
        wanted = {
            "critical": ("pager", "ticket"),
            "warning": ("ticket",),
        }.get(severity, ())
        results = []
        for kind in wanted:
            sender = self.senders[kind]
            if sender is None:
                results.append(
                    Delivery(
                        kind=kind,
                        delivered=False,
                        attempts=0,
                        code=None,
                        reason="no sender configured",
                        idempotency="",
                    )
                )
            else:
                results.append(sender.send(notification))
        return results
