"""What a platform says is running, in one shape for every provider.

`Observation` is the answer an adapter (or a test double)
gives to "what is serving traffic right now?": the revision, the image
digest, whether it is ready and how traffic is split between revisions. The
registry, the reconcile command and the promotion gate compare against this
and nothing else; none of them reads a provider response directly.
"""

import dataclasses
import logging
import re
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import records
from scmle.deploy import contract

logger = logging.getLogger(__name__)

REVISION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}")
FULL_TRAFFIC = 100  # traffic shares are percentages that sum to this


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Traffic:
    """The share of traffic one revision receives.

    Attributes:
        revision: Revision identifier.
        percent: Share of traffic from 0 to 100.
    """

    revision: str
    percent: int

    def __post_init__(self) -> None:
        """Validates the share.

        Raises:
            ConfigError: If the revision identifier is malformed or the percent
                is not an integer from 0 to 100.
        """
        if REVISION_PATTERN.fullmatch(self.revision) is None:
            raise errors.ConfigError(f"bad revision {self.revision!r}")
        if (
            isinstance(self.percent, bool)
            or not 0 <= self.percent <= FULL_TRAFFIC
        ):
            raise errors.ConfigError("percent must be between 0 and 100")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """The running state of one service.

    Attributes:
        provider: The name of the platform the adapter reads.
        service: The service name or ARN.
        revision: The revision that holds most traffic (the primary).
        image_digest: Digest of the image the primary revision runs.
        ready: Whether the platform reports the service healthy and settled.
        traffic: Revisions and their shares; the shares sum to 100.
        observed: UTC time of the read.
        revisions: Image digest of every revision the response named.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {"observed_at": "observed"},
        groups={"digests": {"image_digest": "image"}},
    )

    provider: str
    service: str
    revision: str
    image_digest: str
    ready: bool
    traffic: tuple[Traffic, ...]
    observed: str
    revisions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Validates digests and the traffic split.

        Raises:
            ConfigError: If the revision identifier is malformed or the traffic
                shares do not sum to 100; a malformed image digest is refused
                with the same error.
        """
        if REVISION_PATTERN.fullmatch(self.revision) is None:
            raise errors.ConfigError(f"bad revision {self.revision!r}")
        contract.Field(
            value=self.image_digest, name="observation.image_digest"
        ).digest()
        if sum(item.percent for item in self.traffic) != FULL_TRAFFIC:
            raise errors.ConfigError("traffic shares must sum to 100")

    def distill(self, revision: str) -> str | None:
        """Looks up the image digest of a revision.

        Args:
            revision: Revision identifier.

        Returns:
            The digest the response named for the revision; the primary's digest
            if it is the primary revision; None if the revision is unknown.
        """
        for name, digest in self.revisions:
            if name == revision:
                return digest
        return self.image_digest if revision == self.revision else None

    def portion(self, revision: str) -> int:
        """Sums the traffic a revision holds.

        Args:
            revision: Revision identifier.

        Returns:
            Percent of traffic the revision holds; 0 if it is not in the split.
        """
        return sum(t.percent for t in self.traffic if t.revision == revision)

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record.

        Returns:
            A dict of all fields, with traffic as a list of dicts and revisions
            as a list of pairs.
        """
        return self.spelling.write(
            {
                "provider": self.provider,
                "service": self.service,
                "revision": self.revision,
                "image_digest": self.image_digest,
                "ready": self.ready,
                "traffic": [dataclasses.asdict(t) for t in self.traffic],
                "revisions": [list(item) for item in self.revisions],
                "observed_at": self.observed,
            }
        )
