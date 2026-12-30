"""The control plane a release talks to, and how it waits for confirmation.

A `Platform` is the thin interface the registry's promotion, staged
traffic allocation and rollback go through. An implementation knows one
platform (or is a test double); it can read what runs
(`observe`), start a new revision of an image digest (`deploy`) and send
traffic to revisions (`route`). It never decides anything and never
touches the registry.

The registry changes only after `Platform.confirm` sees the platform report
what was asked for: the revision exists, runs the expected image digest, is
ready and holds the requested share of traffic. A platform that does not
confirm in time is treated as not having done it.
"""

import abc
from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import time

from scmle.contracts import errors
from scmle.deploy import observation

logger = logging.getLogger(__name__)


class UnconfirmedError(errors.ScmleError):
    """The platform did not report what a request asked for in time."""

    category = "runtime"


class Unsupported(errors.ScmleError):
    """The platform cannot do what was asked (for example split traffic)."""

    category = "runtime"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Polling:
    """How long to wait for the platform to settle.

    Attributes:
        attempts: Reads of the platform before giving up.
        delay: Seconds between reads.
        sleep: The wait function (replaced in tests).
    """

    attempts: int = 30
    delay: float = 10.0
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        """Validates the policy.

        Raises:
            ConfigError: If `attempts` is below 1 or `delay` is negative.
        """
        if self.attempts < 1:
            raise errors.ConfigError("attempts must be at least 1")
        if self.delay < 0:
            raise errors.ConfigError("delay must not be negative")


class Platform(abc.ABC):
    """What a release needs from a platform; nothing provider-specific else.

    Attributes:
        provider: Name of the platform.
    """

    provider: str = ""

    @abc.abstractmethod
    def observe(self) -> observation.Observation:
        """Reads what is running and how traffic is split.

        Returns:
            The platform's current state.
        """

    @abc.abstractmethod
    def deploy(self, image_digest: str) -> str:
        """Starts a revision of the image and returns its identifier.

        A platform that can hold a revision without traffic does so; one that
        cannot (a rolling update) sends it all the traffic, which is why the
        caller confirms and can restore the previous revision.

        Args:
            image_digest: Digest of the image to run, as `sha256:<hex>`.

        Returns:
            The identifier of the new revision.
        """

    @abc.abstractmethod
    def route(self, allocation: Mapping[str, int]) -> None:
        """Requests a split (revision to percent, summing to 100).

        Args:
            allocation: Percent of traffic per revision identifier.

        Raises:
            Unsupported: If the platform cannot make that split.
        """

    def confirm(
        self,
        check: Callable[[observation.Observation], list[str]],
        policy: Polling | None = None,
    ) -> observation.Observation:
        """Reads the platform until ``check`` finds nothing wrong.

        An observation that cannot be read counts as a failed attempt.

        Args:
            check: Returns the reasons an observation is not yet what was
                asked; an empty list means it is.
            policy: Attempts and delay; the defaults of `Polling` if None.

        Returns:
            The confirming observation.

        Raises:
            UnconfirmedError: If the last read still differs, with its
                reasons.
        """
        policy = policy or Polling()
        reasons: list[str] = []
        for attempt in range(policy.attempts):
            if attempt:
                policy.sleep(policy.delay)
            try:
                seen = self.observe()
            except errors.ArtifactError as error:
                # handled: kept as a reason; raised after the last attempt
                reasons = [f"the platform's state cannot be read yet: {error}"]
                continue
            reasons = check(seen)
            if not reasons:
                return seen
        logger.warning(
            "the platform did not confirm after %d reads", policy.attempts
        )
        raise UnconfirmedError(
            "the platform did not confirm: " + "; ".join(reasons),
            {"reasons": reasons},
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Expectation:
    """A `Platform.confirm` check for one revision.

    Attributes:
        revision: Identifier of the revision expected.
        digest: Image digest the revision must run.
        percent: Share of traffic the revision must hold.
    """

    revision: str
    digest: str
    percent: int

    def __call__(self, seen: observation.Observation) -> list[str]:
        """Compares one observation with the expectation.

        Args:
            seen: The observation to check.

        Returns:
            The reasons the observation does not show the revision running
            the digest at the percent of the traffic with the service ready;
            empty if it does.
        """
        revision = self.revision
        reasons = []
        digest = seen.distill(revision)
        if digest is None:
            reasons.append(f"revision {revision} is not reported")
        elif digest != self.digest:
            reasons.append(f"revision {revision} runs {digest}")
        if seen.portion(revision) != self.percent:
            reasons.append(
                f"revision {revision} holds {seen.portion(revision)}% "
                f"of traffic, not {self.percent}%"
            )
        if not seen.ready:
            reasons.append("the platform does not report the service ready")
        return reasons
