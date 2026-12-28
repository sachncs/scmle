"""Alpha-spending promotion of challengers at a lifetime family-wise level.

The drift monitors of `sequential_tests` each bound their own false alarms;
promotion needs one bound over every challenger a deployment will see, so it
spends a fixed level across them in registration order.
"""

from fractions import Fraction
import logging

from scmle.assurance.ledger import online_fdr
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Sequence:
    """Alpha-spending across challengers, decided in registration order.

    Challenger ``j`` gets the level ``alpha * gamma_j``, fixed before it is
    scored and independent of every earlier decision, and is promoted when
    its final e-value is at least ``1 / (alpha gamma_j)``. By Markov's
    inequality and the union bound the probability of any false promotion
    over the stream's lifetime is at most ``alpha`` under arbitrary
    dependence, provided every challenger that is no better has an e-value
    with ``E[e] <= 1``. Unlike e-LOND, a promotion never raises a later
    level, so true promotions cannot loosen the family-wise guarantee
    (risk 4.1 of plan/research/related_work.md). ``gamma`` is derived from the
    declared horizon (``gamma_j = 1 / H``; see `online_fdr.Discount`); a
    challenger past it is refused with a logged "budget exhausted". A
    challenger is registered before it is scored and decisions are taken in
    registration order, so the order never depends on the evidence.

    Attributes:
        config: The online rule configuration (`alpha-spending`).
        rule: The alpha-spending rule.
        state: The rule's current state.
        names: Registered challengers, in registration order.
        decisions: The step taken for each decided challenger.
    """

    def __init__(
        self, alpha: Fraction | float | str, horizon: int | None = None
    ) -> None:
        """Creates the sequence at family-wise level `alpha`.

        Args:
            alpha: The probability of any false promotion.
            horizon: Declared number of challengers, or None for the
                open-ended ``gamma_j = 1 / (j (j + 1))``.
        """
        config = online_fdr.Settings(
            rule=online_fdr.SPENDING,
            alpha=Fraction(alpha).limit_denominator(),
            horizon=horizon,
        )
        self.config = config
        self.rule = config.build()
        self.state = online_fdr.State()
        self.names: list[str] = []
        self.decisions: dict[str, online_fdr.Step] = {}

    def register(self, name: str) -> int:
        """Registers a challenger before it is scored.

        Args:
            name: Name of the challenger.

        Returns:
            Its index in the registration order, from 1.

        Raises:
            ValueError: If the challenger is already registered.
        """
        if name in self.names:
            raise errors.InputError(
                f"challenger {name!r} is already registered"
            )
        self.names.append(name)
        return len(self.names)

    def decide(self, name: str, evidence: float) -> online_fdr.Step:
        """Decides the next undecided challenger with its final e-value.

        Args:
            name: Name of the challenger.
            evidence: Its final e-value.

        Returns:
            The rule's step, which carries the decision; a challenger past
            the horizon is marked `exhausted` and the refusal is logged.

        Raises:
            ValueError: If `name` is unregistered, decided, or not next.
        """
        if name not in self.names:
            raise errors.InputError(f"challenger {name!r} was not registered")
        if name in self.decisions:
            raise errors.InputError(f"challenger {name!r} is already decided")
        pending = [n for n in self.names if n not in self.decisions]
        if pending[0] != name:
            raise errors.InputError(
                f"decisions follow registration order; {pending[0]!r} is next"
            )
        step = self.rule.step(self.state, online_fdr.Evidence(e=evidence))
        self.state = step.state
        self.decisions[name] = step
        if step.exhausted:
            logger.warning(
                "challenger %r refused: the promotion budget is exhausted",
                name,
            )
        return step

    @property
    def wealth(self) -> Fraction:
        """The promotion level not yet assigned to a challenger."""
        return self.rule.remaining(self.state)
