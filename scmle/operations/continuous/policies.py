"""The retraining policy: when retraining is recommended or triggered."""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import records
from scmle.operations import signals

logger = logging.getLogger(__name__)

RECOMMEND = "recommend"
TRIGGER = "trigger"
RETRAIN_QUESTION = "retrain_recommendation"
DEFAULT_IF_UNANSWERED = "no_retrain"
DATA_FAULTS = frozenset(
    {"invalid_request_rate", "feature_missing_increase", "unseen_category_rate"}
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Policy:
    """When retraining is recommended; `Trigger` also starts a challenger.

    A *primary* reason is needed: a windowed loss above the reference plus
    tolerance with at least ``outcomes`` outcomes, an L1 alarm of the loop,
    or a model older than ``staleness``. Input drift supports a primary
    reason and is never enough alone. Retraining is held back while an
    infrastructure fault or a data-quality fault is open, because both would
    teach the next model the fault, and during ``cooldown`` after the
    last proposal.

    This class is the ``recommend`` mode: a proposal waits for a person's
    approval before any challenger is trained.

    Attributes:
        mode: The mode's name, ``recommend`` here.
        outcomes: Fewest arrived outcomes behind a performance reason.
        staleness: Age that alone justifies a proposal, or None.
        cooldown: Batches between proposals.
    """

    __module__ = "scmle.operations.continuous"

    mode: ClassVar[str] = RECOMMEND

    outcomes: int = 100
    staleness: float | None = None
    cooldown: int = 20

    def __post_init__(self) -> None:
        """Validates the bounds.

        Raises:
            InputError: If the minimum outcomes is below one, the cooldown is
                negative, or the maximum age is not positive.
        """
        if self.outcomes < 1 or self.cooldown < 0:
            logger.debug("retraining policy refused: bad outcomes or cooldown")
            raise errors.InputError("outcomes >= 1 and cooldown >= 0")
        if self.staleness is not None and self.staleness <= 0:
            logger.debug("retraining policy refused: staleness not positive")
            raise errors.InputError("staleness must be positive")

    def challenger(
        self,
        train: Callable[[Sequence[str]], str | None],
        reasons: Sequence[str],
    ) -> str | None:
        """The challenger a proposal starts at once: none, in this mode.

        Args:
            train: Trains and registers a challenger for the given reasons.
            reasons: Why retraining was proposed.

        Returns:
            None; a challenger waits for an approving reply.
        """
        del train, reasons
        return None

    def decide(
        self,
        rows: Sequence[signals.Signal],
        alarm: bool,
        age: float | None,
        since: int | None,
    ) -> tuple[list[str], list[str], str | None]:
        """The pure part of the policy.

        Args:
            rows: The current window's signals.
            alarm: Whether the loop's alarm fired since the last proposal.
            age: Age of the model in days, or None.
            since: Batches since the last proposal, or None if there was
                none.

        Returns:
            Primary reasons, supporting reasons and the reason for holding
            back (None if nothing holds a proposal back).
        """
        found = {row.name: row for row in rows}
        primary: list[str] = []
        support: list[str] = []
        loss = found.get("windowed_loss")
        if loss is not None and loss.breached and loss.samples >= self.outcomes:
            primary.append(
                f"windowed loss {loss.value:.3f} is above "
                f"{loss.threshold:.3f} over {loss.samples} outcomes"
            )
        if alarm:
            primary.append("the loop's L1 alarm fired")
        if (
            self.staleness is not None
            and age is not None
            and (age > self.staleness)
        ):
            primary.append(f"the model is {age:.0f} days old")
        psi = found.get("feature_psi_max")
        if psi is not None and psi.breached:
            support.append("input drift is above its threshold")
        return primary, support, self.withhold(rows, since)

    def withhold(
        self, rows: Sequence[signals.Signal], since: int | None
    ) -> str | None:
        """Why a proposal is held back, if it is.

        Args:
            rows: The current window's signals.
            since: Batches since the last proposal, or None if there was
                none.

        Returns:
            The reason: an open infrastructure fault, an open data-quality
            fault or the cooldown; None if nothing holds a proposal back.
        """
        infra = [
            r.name
            for r in rows
            if r.breached and r.category.value == "infrastructure"
        ]
        data = [r.name for r in rows if r.breached and r.name in DATA_FAULTS]
        if infra:
            return "an infrastructure fault is open: " + ", ".join(infra)
        if data:
            return "a data-quality fault is open: " + ", ".join(data)
        if since is not None and since < self.cooldown:
            return (
                f"the last proposal was {since} batches ago "
                f"(cooldown {self.cooldown})"
            )
        return None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trigger(Policy):
    """The ``trigger`` mode: a proposal also trains a challenger at once.

    The challenger still has to win the loop's e-process, pass the gate and
    be approved before it serves.

    Attributes:
        mode: The mode's name, ``trigger``.
    """

    __module__ = "scmle.operations.continuous"

    mode: ClassVar[str] = TRIGGER

    def challenger(
        self,
        train: Callable[[Sequence[str]], str | None],
        reasons: Sequence[str],
    ) -> str | None:
        """Trains a challenger at once.

        Args:
            train: Trains and registers a challenger for the given reasons.
            reasons: Why retraining was proposed.

        Returns:
            The challenger's name, or None if `train` started none.
        """
        return train(reasons)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """What the policy decided for one review.

    Attributes:
        action: ``none``, ``recommend`` or ``trigger``.
        reasons: Primary and supporting reasons.
        withheld: Why a proposal was not made though a reason existed.
        escalation: The pending escalation carrying the question.
        challenger: Name of the challenger a trigger started.
        retrain: Copied from the loop policy, for the record.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    __module__ = "scmle.operations.continuous"

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "held_back": "withheld",
            "escalation_id": "escalation",
            "alarm_gates_retrain": "retrain",
        }
    )

    action: str
    reasons: tuple[str, ...]
    withheld: str | None
    escalation: str | None
    challenger: str | None
    retrain: bool

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The decision's fields as a dict, with the written keys.
        """
        return self.spelling.write(dataclasses.asdict(self))
