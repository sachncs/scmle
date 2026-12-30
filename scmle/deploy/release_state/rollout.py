"""Talking to the platform: moving traffic and confirming each move."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import NoReturn

from scmle.contracts import errors
from scmle.deploy import control
from scmle.deploy import observation
from scmle.deploy.release_state import records
from scmle.deploy.release_state import status

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Presence:
    """A `confirm` check that a revision exists and runs a digest.

    The check ignores the share of traffic and readiness.

    Attributes:
        revision: Revision name expected on the platform.
        digest: Image digest the revision must run.
    """

    revision: str
    digest: str

    def __call__(self, seen: observation.Observation) -> list[str]:
        """Checks a platform observation.

        Args:
            seen: What the platform reports.

        Returns:
            The reasons the check fails; empty if the revision is reported
            and runs the digest.
        """
        found = seen.distill(self.revision)
        if found is None:
            return [f"revision {self.revision} is not reported"]
        if found != self.digest:
            return [f"revision {self.revision} runs {found}"]
        return []


class Rollout(records.Records):
    """Traffic moves on the platform, each confirmed before it counts."""

    def restore(
        self, plane: control.Platform, previous: dict[str, Any] | None
    ) -> bool | None:
        """Puts the previous revision back and confirms it (best effort).

        Args:
            plane: The platform.
            previous: The record of the revision to restore, or None.

        Returns:
            None if there is nothing to restore, True if the previous revision
            was restored and confirmed with all traffic, False if the platform
            did not confirm it.
        """
        if previous is None:
            return None
        try:
            plane.route({previous["revision"]: status.FULL_ROLLOUT})
            plane.confirm(
                control.Expectation(
                    revision=previous["revision"],
                    digest=previous["image_digest"],
                    percent=status.FULL_ROLLOUT,
                ),
                self.policy,
            )
        except (
            control.UnconfirmedError,
            control.Unsupported,
            errors.ScmleError,
        ):
            # handled: documented False: platform did not confirm
            logger.warning("the platform did not confirm the restored revision")
            return False
        logger.info("restored the previous revision")
        return True

    @staticmethod
    def halt(percent: int, reasons: Sequence[str]) -> NoReturn:
        """Stops a rollout because the health check objected.

        Args:
            percent: The traffic share at which the check objected.
            reasons: What the health check reported.

        Raises:
            UnconfirmedError: Always.
        """
        logger.info("health stopped the rollout at %d%%", percent)
        raise control.UnconfirmedError(
            f"health stopped the rollout at {percent}%: " + "; ".join(reasons)
        )

    @staticmethod
    def predecessor(
        previous: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        """Returns the previous revision a staged rollout splits traffic with.

        Args:
            previous: What the registry records as running, or None.

        Returns:
            `previous`, unchanged.

        Raises:
            ConfigError: If there is no previous revision.
        """
        if previous is None:
            logger.debug("refused a staged rollout with no previous revision")
            raise errors.ConfigError(
                "a staged rollout needs a previous revision"
            )
        return previous

    def shift(
        self,
        plane: control.Platform,
        revision: str,
        image_digest: str,
        steps: tuple[int, ...],
        health: status.Health | None,
        previous: Mapping[str, Any] | None,
    ) -> None:
        """Moves traffic to the revision step by step, confirming each step.

        Args:
            plane: The platform.
            revision: The deployed revision.
            image_digest: Digest the revision must run.
            steps: Traffic shares, in percent, ending in 100.
            health: Called after each step; reasons stop the rollout.
            previous: The revision a share below 100 splits traffic with.

        Raises:
            ConfigError: If a share below 100 has no previous revision.
            UnconfirmedError: If the platform does not confirm a step or the
                health check objects.
        """
        for percent in steps:
            allocation = {revision: percent}
            if percent < status.FULL_ROLLOUT:
                allocation[self.predecessor(previous)["revision"]] = (
                    status.FULL_ROLLOUT - percent
                )
            plane.route(allocation)
            seen = plane.confirm(
                control.Expectation(
                    revision=revision, digest=image_digest, percent=percent
                ),
                self.policy,
            )
            if health is not None:
                stop = health(seen, percent)
                if stop:
                    self.halt(percent, stop)
            logger.info("the platform confirmed %d%% of traffic", percent)
