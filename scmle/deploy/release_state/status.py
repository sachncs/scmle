"""Release states, their transitions and the records a release returns."""

from collections.abc import Callable
import dataclasses
import enum
import logging
from typing import Any

from scmle.contracts import errors
from scmle.deploy import observation

logger = logging.getLogger(__name__)

STATE_FILE = "release_state.json"
STATE_FORMAT = 1
PRODUCTION_ENVIRONMENT = "production"
FULL_ROLLOUT = 100  # percent of traffic when a revision serves everything


class State(enum.StrEnum):
    """Where a registered version stands in its release."""

    CANDIDATE = "candidate"
    CHALLENGER = "challenger"
    APPROVED = "approved"
    PRODUCTION = "production"
    RETIRED = "retired"


ALLOWED: dict[State, frozenset[State]] = {
    State.CANDIDATE: frozenset(
        {State.CHALLENGER, State.APPROVED, State.RETIRED}
    ),
    State.CHALLENGER: frozenset({State.APPROVED, State.RETIRED}),
    State.APPROVED: frozenset({State.PRODUCTION, State.RETIRED}),
    State.PRODUCTION: frozenset({State.RETIRED}),
    State.RETIRED: frozenset({State.PRODUCTION}),
}
"""Transitions. Into ``production`` only `promote` and `rollback` move."""
MANUAL = frozenset(
    {
        State.CHALLENGER,
        State.RETIRED,
    }
)
"""States `transition` may set by hand (``approved`` needs `approve`)."""


class DisagreementError(errors.ScmleError):
    """The registry's claim and the platform's report differ."""

    category = "runtime"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One disagreement between the registry, the ledger and the runtime.

    Attributes:
        kind: The finding kind (for example ``revision_mismatch``).
        detail: What disagrees, in words.
    """

    __module__ = "scmle.deploy.release_state"  # pinned signatures name it

    kind: str
    detail: str

    def encode(self) -> dict[str, str]:
        """Returns a JSON-ready record.

        Returns:
            The kind and the detail, by field name.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reconciliation:
    """The result of comparing records with a platform observation.

    Attributes:
        model: Model name.
        environment: Environment name.
        findings: Every disagreement found; empty when all agree.
    """

    model: str
    environment: str
    findings: tuple[Finding, ...]

    @property
    def consistent(self) -> bool:
        """Whether registry, ledger and runtime agree.

        Returns:
            True when there is no finding.
        """
        return not self.findings

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            The model, environment, whether they agree and every finding.
        """
        return {
            "model": self.model,
            "environment": self.environment,
            "consistent": self.consistent,
            "findings": [item.encode() for item in self.findings],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """What a promotion or rollback did.

    Attributes:
        done: Whether the platform confirmed and the registry changed.
        reasons: Why not, when it was not done.
        restored: Whether the previous revision was confirmed back in place
            after a failed attempt (None when there was nothing to restore).
        version: The version now serving, if the call succeeded.
        revision: The revision now holding all traffic, if the call
            succeeded.
    """

    __module__ = "scmle.deploy.release_state"  # pinned signatures name it

    done: bool
    reasons: tuple[str, ...]
    restored: bool | None = None
    version: int | None = None
    revision: str | None = None

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            Every field, by name, with the reasons as a list.
        """
        return {
            "done": self.done,
            "reasons": list(self.reasons),
            "restored": self.restored,
            "version": self.version,
            "revision": self.revision,
        }


Health = Callable[[observation.Observation, int], list[str]]
"""``health(observation, percent)`` returns reasons to stop a rollout."""
