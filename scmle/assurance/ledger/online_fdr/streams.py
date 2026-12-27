"""Separate error budgets for promotion and for every other decision.

A project's decisions are of several kinds: a dataset accepted as sound, a
leak flagged, a feature kept, a model promoted. Sharing one e-LOND stream
between them breaks the promotion guarantee: after a true discovery of
another kind the e-LOND level ``alpha gamma_t (|R_{t-1}| + 1)`` grows, the
next promotion test inherits the larger level, and ``FDR <= alpha`` no
longer bounds P(false promotion) (risk 4.1 of
plan/research/related_work.md). `Allocation` therefore routes promotion
decisions to their own alpha-spending stream, whose level never depends on
earlier rejections, and every other decision to an FDR stream (e-LOND or
online e-BH). It reports both accountings separately:

* discovery stream: ``FDR <= alpha_discovery`` over non-promotion decisions;
* promotion stream: ``P(any false promotion) <= alpha_promotion`` over the
  project's lifetime (FWER), under arbitrary dependence.

Each stream derives ``gamma`` from its own declared horizon (see
`tester.Discount`), and a decision that its stream can no longer fund is
refused with an explicit, logged "budget exhausted" verdict.
"""

from collections.abc import Mapping
import dataclasses
from fractions import Fraction
import logging
from typing import Any
from typing import Self

from scmle.assurance.ledger.online_fdr import settings
from scmle.assurance.ledger.online_fdr import tester
from scmle.contracts import errors

logger = logging.getLogger(__name__)

PROMOTION = "promotion"
DISCOVERY = "discovery"
REJECTED = "rejected"
RETAINED = "retained"
EXHAUSTED = "exhausted"
DISCOVERY_RULES = (tester.ELOND, tester.EBH)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """The outcome of one routed decision.

    Attributes:
        kind: The decision kind it was filed under.
        stream: `promotion` or `discovery`.
        index: Its 1-based position within its stream.
        status: `rejected`, `retained` or `exhausted` (refused because the
            stream had no level left; never a silent retention).
        step: The rule's step.
    """

    kind: str
    stream: str
    index: int
    status: str
    step: tester.Step


class Allocation:
    """Two error budgets: FWER for promotion, FDR for everything else.

    Attributes:
        discovery: Settings of the FDR stream (`e-lond` or `e-bh`).
        promotion: Settings of the promotion stream (`alpha-spending`).
        rules: The built rule of each stream, by stream name.
        states: The current state of each stream, by stream name.
    """

    def __init__(
        self, discovery: settings.Settings, promotion: settings.Settings
    ) -> None:
        """Creates both streams.

        Args:
            discovery: The FDR stream's rule; it must be an e-value FDR rule
                (`e-lond` or `e-bh`).
            promotion: The promotion stream's rule; it must be
                `alpha-spending`, whose level no rejection can raise.

        Raises:
            ValueError: If either rule is not of the required kind.
        """
        if discovery.rule not in DISCOVERY_RULES:
            raise errors.InputError(
                f"the discovery stream must use one of {DISCOVERY_RULES}"
            )
        if promotion.rule != tester.SPENDING:
            raise errors.InputError(
                f"the promotion stream must use {tester.SPENDING}"
            )
        self.discovery = discovery
        self.promotion = promotion
        self.rules: dict[str, tester.Tester] = {
            DISCOVERY: discovery.build(),
            PROMOTION: promotion.build(),
        }
        self.states: dict[str, tester.State] = {
            name: tester.State() for name in self.rules
        }

    @classmethod
    def declare(
        cls,
        alpha_discovery: Any,
        alpha_promotion: Any,
        decisions: int | None,
        promotions: int | None,
        rule: str = tester.ELOND,
    ) -> Self:
        """Builds both streams from their levels and declared horizons.

        Args:
            alpha_discovery: FDR level of the non-promotion decisions.
            alpha_promotion: FWER level of the promotion decisions.
            decisions: Declared number of non-promotion decisions, or None
                for the open-ended discount sequence.
            promotions: Declared number of promotion decisions, or None.
            rule: `e-lond` or `e-bh` for the discovery stream.

        Returns:
            The allocation, with ``gamma`` of each stream derived from its
            horizon (``gamma_j = 1 / H``).
        """
        return cls(
            settings.Settings(
                rule=rule,
                alpha=tester.Tester.rational(
                    alpha_discovery, "alpha_discovery"
                ),
                horizon=decisions,
            ),
            settings.Settings(
                rule=tester.SPENDING,
                alpha=tester.Tester.rational(
                    alpha_promotion, "alpha_promotion"
                ),
                horizon=promotions,
            ),
        )

    def route(self, kind: str) -> str:
        """Names the stream a decision kind belongs to.

        Args:
            kind: The decision kind.

        Returns:
            `promotion` for promotion decisions, `discovery` otherwise.
        """
        return PROMOTION if kind == PROMOTION else DISCOVERY

    def decide(self, kind: str, evidence: tester.Evidence) -> Verdict:
        """Decides one decision in its own stream.

        Args:
            kind: The decision kind (`promotion` or any other).
            evidence: Its e-value (or a p-value to calibrate).

        Returns:
            The verdict. A decision the stream cannot fund is `exhausted`
            and logged; it still takes its place in the stream.
        """
        stream = self.route(kind)
        step = self.rules[stream].step(self.states[stream], evidence)
        self.states[stream] = step.state
        if step.exhausted:
            status = EXHAUSTED
            logger.warning(
                "%s decision refused: the %s budget is exhausted "
                "(decision %d of a declared horizon of %s)",
                kind,
                stream,
                step.state.tests,
                self.rules[stream].discount.horizon,
            )
        elif step.rejected:
            status = REJECTED
        else:
            status = RETAINED
        logger.info(
            "%s decision %d in the %s stream: %s at level %s",
            kind,
            step.state.tests,
            stream,
            status,
            step.level,
        )
        return Verdict(
            kind=kind,
            stream=stream,
            index=step.state.tests,
            status=status,
            step=step,
        )

    def remaining(self) -> dict[str, Fraction]:
        """Gives the budget left in each stream.

        Returns:
            The share of each stream's level not yet assigned, by stream.
        """
        return {
            name: rule.remaining(self.states[name])
            for name, rule in self.rules.items()
        }

    def accounting(self) -> dict[str, dict[str, Any]]:
        """Reports the FDR and the FWER accounting separately.

        Returns:
            For each stream: the error rate it controls (`FDR` or `FWER`),
            its rule, level, ``gamma`` metadata (declared horizon and
            derivation), decisions taken, rejections, remaining budget as a
            ``"p/q"`` string and whether the next decision would be refused.
        """
        report: dict[str, dict[str, Any]] = {}
        for name, rule in self.rules.items():
            state = self.states[name]
            report[name] = {
                "error_rate": "FWER" if name == PROMOTION else "FDR",
                "rule": rule.name,
                "alpha": str(rule.alpha),
                "gamma": rule.discount.describe(),
                "decisions": state.tests,
                "rejections": len(state.rejections),
                "remaining": str(rule.remaining(state)),
                "exhausted": rule.exhausted(state),
            }
        return report

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready settings of both streams.

        Returns:
            The `Settings.encode` record of each stream, which carries its
            declared horizon.
        """
        return {
            DISCOVERY: self.discovery.encode(),
            PROMOTION: self.promotion.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a fresh allocation from `encode`.

        Args:
            record: A mapping as written by `encode`.

        Returns:
            The allocation, with both streams at their initial state.

        Raises:
            ValueError: If the record has unexpected or missing streams.
        """
        if set(record) != {DISCOVERY, PROMOTION}:
            raise errors.InputError("unexpected or missing streams")
        return cls(
            settings.Settings.decode(record[DISCOVERY]),
            settings.Settings.decode(record[PROMOTION]),
        )
