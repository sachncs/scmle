"""A store decorator that retries transient failures under a policy.

`Retrier` wraps any `objectstore.Depot`; only `TransientError` (throttling,
timeouts, 5xx) is retried, every other failure propagates at once.
"""

from collections.abc import Callable
import logging
import time
from typing import TypeVar

from scmle.runtime import retry
from scmle.storage import objectstore

logger = logging.getLogger(__name__)

T = TypeVar("T")


class Retrier(objectstore.Depot):
    """Wraps a store so transient failures are retried under a policy.

    Attributes:
        inner: The wrapped store.
        policy: Attempts and backoff.
        sleep: Waits between attempts.
    """

    def __init__(
        self,
        inner: objectstore.Depot,
        policy: retry.Retries,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initializes the wrapper.

        Args:
            inner: The store to protect.
            policy: Attempts and backoff.
            sleep: Waits between attempts.
        """
        super().__init__(inner.location)
        self.scheme = inner.scheme
        self.inner = inner
        self.policy = policy
        self.sleep = sleep

    def run(self, operation: Callable[[], T]) -> T:
        """Runs one operation under the policy.

        Only transient errors are retried; any other error propagates at
        once, and when every attempt fails with a transient error
        `RetryError` propagates.

        Args:
            operation: Zero-argument callable that does the store call.

        Returns:
            Whatever the operation returned on the attempt that succeeded.
        """
        return self.policy.call(operation, sleep=self.sleep)

    def put(
        self,
        key: str,
        data: bytes,
        *,
        exclusive: bool = False,
        expected: str | None = None,
    ) -> objectstore.Metadata:
        """See `Depot.put`.

        A conditional put whose first try landed but was reported as a
        timeout fails on the retry with `ExistsError` or
        `ConflictError`; that is reported as it is, not hidden.

        Args:
            key: The object key.
            data: The content to store.
            exclusive: Create the object only if none exists.
            expected: Replace only if the current version is this one.

        Returns:
            The metadata of the stored object.
        """
        return self.run(
            lambda: self.inner.put(
                key, data, exclusive=exclusive, expected=expected
            )
        )

    def get(self, key: str) -> tuple[bytes, objectstore.Metadata]:
        """Reads an object, retrying transient failures.

        Args:
            key: The object key.

        Returns:
            The content and metadata, as from `Depot.get`.
        """
        return self.run(lambda: self.inner.get(key))

    def head(self, key: str) -> objectstore.Metadata:
        """Reads an object's metadata, retrying transient failures.

        Args:
            key: The object key.

        Returns:
            The metadata, as from `Depot.head`.
        """
        return self.run(lambda: self.inner.head(key))

    def catalog(self, prefix: str = "") -> list[objectstore.Metadata]:
        """Lists objects under a prefix, retrying transient failures.

        Args:
            prefix: Key prefix; empty for every object.

        Returns:
            The metadata, as from `Depot.catalog`.
        """
        return self.run(lambda: self.inner.catalog(prefix))

    def delete(self, key: str, *, expected: str | None = None) -> None:
        """Removes an object, retrying transient failures.

        Args:
            key: The object key.
            expected: Remove only if the current version is this one.
        """
        self.run(lambda: self.inner.delete(key, expected=expected))
