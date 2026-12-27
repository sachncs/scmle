"""Controlled retries: a bounded number of attempts with exponential backoff.

The policy is data (attempts, first delay, factor, ceiling) and the delays
are a pure function of it, with no random jitter, so a retry schedule is
reproducible and testable. Sleeping and the decision of what counts as
transient are injected.
"""

import abc
from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import errno
import logging
import math
import time
from typing import Any
from typing import ClassVar
from typing import TypeVar
import urllib.error

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)
T = TypeVar("T")
# Error numbers of failures that pass: the resource is busy, the call was
# interrupted, or the network dropped or timed out. Missing files, denied
# permissions and a full disk are not here: retrying cannot fix them.
PASSING = frozenset(
    code
    for code in (
        getattr(errno, name, None)
        for name in (
            "EAGAIN",
            "EWOULDBLOCK",
            "EBUSY",
            "EINTR",
            "ETIMEDOUT",
            "ECONNRESET",
            "ECONNABORTED",
            "EPIPE",
            "ENETDOWN",
            "ENETUNREACH",
            "ENETRESET",
            "EHOSTUNREACH",
        )
    )
    if code is not None
)
# Windows sharing and lock violations: another process holds the file.
SHARING = frozenset({32, 33})
# HTTP statuses a client may retry: throttling and server-side failures.
RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})


class TransientError(errors.ScmleError):
    """A failure that may succeed if tried again (throttling, timeout)."""

    category = "transient"


class RetryError(errors.ScmleError):
    """Every attempt failed.

    Attributes:
        attempts: How many attempts were made.
    """

    category = "retry_exhausted"

    def __init__(self, attempts: int, message: str) -> None:
        """Initializes the error.

        Args:
            attempts: Attempts made.
            message: Description of the last failure.
        """
        super().__init__(message, {"attempts": attempts})
        self.attempts = attempts


class Transience(abc.ABC):
    """How one family of failures is judged: may the same call succeed later.

    Each subclass names the exception types it judges in `kinds` and is
    registered for them as it is defined; `judge` asks the subclass
    registered for the nearest type in the failure's method resolution
    order. Foreign exceptions (`OSError`, `urllib.error.HTTPError`) cannot
    take an overridden method, so they are judged through this registry.

    Attributes:
        kinds: The exception types this subclass judges.
        registry: The judge registered for each exception type.
    """

    kinds: ClassVar[tuple[type[BaseException], ...]] = ()
    registry: ClassVar[dict[type[BaseException], "Transience"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass for each of its exception types.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for kind in cls.kinds:
            Transience.registry[kind] = cls()

    @abc.abstractmethod
    def passes(self, error: BaseException) -> bool:
        """Whether this failure may succeed if the same call is made again.

        Args:
            error: A failure of one of `kinds`.

        Returns:
            True when retrying may help.
        """

    @classmethod
    def judge(cls, error: BaseException) -> bool:
        """Whether a failure may succeed if the same call is made again.

        The default classification for `Retries.call` (ERR-6: before it,
        only `TransientError`, which nothing raised, was retried).

        Args:
            error: The failure.

        Returns:
            True for `TransientError`, timeouts, dropped connections, an
            `OSError` whose errno passes (`PASSING`) or that is a Windows
            sharing violation, and an HTTP error with a retryable status;
            False for anything else, including missing files and denied
            permissions.
        """
        for kind in type(error).__mro__:
            found = cls.registry.get(kind)
            if found is not None:
                logger.debug(
                    "judging %s as %s", kind.__name__, type(found).__name__
                )
                return found.passes(error)
        return False


class Declared(Transience):
    """Failures transient by their type: timeouts and dropped connections."""

    kinds = (TransientError, TimeoutError, ConnectionError)

    def passes(self, error: BaseException) -> bool:  # noqa: ARG002 -- Transience.passes interface
        """Passes every failure of these types.

        Args:
            error: The failure; its type alone decides.

        Returns:
            True.
        """
        return True


class Status(Transience):
    """HTTP errors, transient when the status is throttling or a 5xx."""

    kinds = (urllib.error.HTTPError,)

    def passes(self, error: BaseException) -> bool:
        """Passes a retryable status (`RETRYABLE`).

        Args:
            error: An `urllib.error.HTTPError`.

        Returns:
            True when its status is in `RETRYABLE`.
        """
        return getattr(error, "code", None) in RETRYABLE


class Address(Transience):
    """URL errors, transient when the cause was a timeout or a drop."""

    kinds = (urllib.error.URLError,)

    def passes(self, error: BaseException) -> bool:
        """Passes a URL error caused by a timeout or a dropped connection.

        Args:
            error: An `urllib.error.URLError`.

        Returns:
            True when its reason is a timeout or a connection error.
        """
        return isinstance(
            getattr(error, "reason", None), (TimeoutError, ConnectionError)
        )


class System(Transience):
    """Operating-system errors, transient by their error number."""

    kinds = (OSError,)

    def passes(self, error: BaseException) -> bool:
        """Passes a busy, interrupted or dropped call, or a sharing violation.

        Args:
            error: An `OSError`.

        Returns:
            True when its errno is in `PASSING` or its Windows error is a
            sharing or lock violation (`SHARING`).
        """
        return (
            getattr(error, "errno", None) in PASSING
            or getattr(error, "winerror", None) in SHARING
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Retries:
    """How often and how patiently an operation is retried.

    Attributes:
        attempts: Total attempts including the first (at least 1).
        base_delay_seconds: Wait after the first failure.
        factor: Growth of the wait per failure (at least 1).
        max_delay_seconds: Ceiling of one wait.
        KEYS: Version-1 keys to the written ones (`attempts`,
            `delays.base`, `delays.cap`, in seconds); `downgrade` restores
            version 1.
    """

    KEYS: ClassVar[records.Migration] = records.Nested(
        {"max_attempts": "attempts"},
        groups={
            "delays": {
                "base_delay_seconds": "base",
                "max_delay_seconds": "cap",
            }
        },
    )

    attempts: int = 3
    base_delay_seconds: float = 0.5
    factor: float = 2.0
    max_delay_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Validates the policy.

        Raises:
            ConfigError: If a value is out of range.
        """
        if self.attempts < 1:
            raise errors.ConfigError("max_attempts must be at least 1")
        for name in ("base_delay_seconds", "factor", "max_delay_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise errors.ConfigError(f"{name} must be finite and >= 0")
        if self.factor < 1:
            raise errors.ConfigError("factor must be at least 1")

    def delay(self, failures: int) -> float:
        """Returns the wait after `failures` failed attempts (1 for the first).

        Args:
            failures: Number of failed attempts so far; at least 1.

        Returns:
            The wait in seconds: the base delay grown by the factor for each
            earlier failure, capped at the maximum delay.
        """
        wait = self.base_delay_seconds * self.factor ** (failures - 1)
        return min(wait, self.max_delay_seconds)

    def delays(self) -> list[float]:
        """Returns the waits between all attempts, in order.

        Returns:
            The waits in seconds between consecutive attempts, in order; one
            fewer than the maximum number of attempts.
        """
        return [self.delay(n) for n in range(1, self.attempts)]

    def encode(self) -> dict[str, float | int]:
        """Returns the JSON-ready form.

        Returns:
            The policy under its written keys: `attempts`, `factor` and the
            waits under `delays`.
        """
        return self.KEYS.upgrade(dataclasses.asdict(self))

    @classmethod
    def decode(cls, stored: Mapping[str, Any]) -> "Retries":
        """Reads a stored policy in either layout.

        Args:
            stored: A policy from `encode`, or one with the version-1 field
                names.

        Returns:
            The policy.

        Raises:
            InputError: If the record mixes an old key with its new one.
        """
        fields = {field.name for field in dataclasses.fields(cls)}
        layout = dict(stored)
        if set(layout) - fields:
            layout = cls.KEYS.downgrade(layout)
        if "max_attempts" in layout:
            layout["attempts"] = layout.pop("max_attempts")
        return cls(**layout)

    def anchor(self) -> dict[str, float | int]:
        """Returns the policy under its version-1 field names.

        Returns:
            The fields as version 1 named them (`max_attempts`,
            `base_delay_seconds`, `factor`, `max_delay_seconds`), the
            layout that digests of recorded definitions name.
        """
        layout: dict[str, float | int] = dataclasses.asdict(self)
        layout["max_attempts"] = layout.pop("attempts")
        return layout

    def call(
        self,
        operation: Callable[[], T],
        *,
        judge: Callable[[Exception], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> T:
        """Runs `operation`, retrying transient failures under this policy.

        Args:
            operation: Zero-argument callable.
            judge: Whether an exception may be retried; anything else
                propagates at once. By default `Transience.judge`.
            sleep: Called with each wait in seconds between attempts, not
                after the last one.

        Returns:
            The operation's result.

        Raises:
            RetryError: If every attempt failed with a transient error.
        """
        last: Exception | None = None
        verdict = judge or Transience.judge
        for attempt in range(1, self.attempts + 1):
            try:
                return operation()
            except Exception as error:
                if not verdict(error):
                    raise
                last = error
                logger.warning(
                    "attempt %d of %d failed transiently: %r",
                    attempt,
                    self.attempts,
                    error,
                )
                if attempt < self.attempts:
                    sleep(self.delay(attempt))
        logger.error("all %d attempts failed", self.attempts)
        raise RetryError(
            self.attempts,
            f"{self.attempts} attempts failed; last: {last!r}",
        ) from last
