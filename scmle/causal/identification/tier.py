"""The tier of a causal claim as a pure function of its reports.

The three tiers read as follows for a causal claim:

* `confirmed` needs all five conditions: (1) the estimate and interval were
  computed on `C`, opened once; (2) every design diagnostic of the strategy
  passed at a certified threshold; (3) the pre-registered falsification
  battery ran and passed, with at least one negative control declared;
  (4) the estimate replicated in at least two strata with one sign and no
  heterogeneity; (5) the sensitivity gate holds at the declared strength.
  Each gate and the strategy's interval must also have a current passing
  certificate; an uncertified gate is descriptive and cannot count.
* `attested` means every assumption the strategy needs is declared with a
  named attestor and the design diagnostics passed, but a condition for
  `confirmed` is missing or cannot be met (no negative control, one treated
  unit, a weak instrument, strata disagree, sensitivity fails or was not
  declared, an uncertified gate).
* `unverified` means an assumption lacks a named attestor, a design
  diagnostic failed, or a falsification test rejected: a rejected control is
  evidence against the attested assumptions, so the claim does not keep
  `attested`.

`confirmed` says: under the attested assumptions the interval has its
nominal coverage (measured at finite `n` in the certificate), and the
battery would have flagged a violation of at least the certified `delta_min`
and did not. It does not say the assumptions are true. A violation the
negative controls do not share passes undetected, and the held-out set alone
never yields `confirmed`.
"""

from collections.abc import Collection
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

from scmle.contracts import qualification

logger = logging.getLogger(__name__)

NOT_IDENTIFIED = "not_identified"
CONDITIONS = (
    "estimated_on_c",
    "design_diagnostics",
    "falsification_battery",
    "replication",
    "sensitivity",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Inputs:
    """Facts about a causal run, copied from its report files.

    Attributes:
        identified: The selector found an eligible strategy.
        needed: Assumptions the strategy needs.
        attestors: Assumption to the named attestor (empty text is none).
        confirmatory: The estimate used `C`, opened once.
        sound: Every design diagnostic passed its threshold.
        gates: Certificate gates the design diagnostics rest on.
        interval: Certificate gate of the strategy's interval.
        ran: At least one falsification test ran.
        passed: No test was rejected at `alpha_falsify`.
        negative: The charter declared a negative control.
        gate: Certificate gate of the battery.
        replicated: Two or more strata with one sign, no
            heterogeneity; None when not run.
        holds: The sensitivity gate holds; None when it was not
            declared or could not run.
        sensitivity: Certificate gate of the sensitivity analysis, or
            None when the strategy needs none.
        unit: One treated unit (nothing to hold out).
        instrument: The first stage failed its threshold.
        certified: Gates with a current passing certificate.
        checked: The back-door adjustment set was verified against
            a declared DAG (True for strategies that have no such set).
    """

    identified: bool
    needed: tuple[str, ...]
    attestors: Mapping[str, str]
    confirmatory: bool
    sound: bool
    gates: tuple[str, ...]
    interval: str
    ran: bool
    passed: bool
    negative: bool
    gate: str
    replicated: bool | None
    holds: bool | None
    sensitivity: str | None
    unit: bool
    instrument: bool
    certified: Collection[str]
    checked: bool = True

    def assess(self, certified: Collection[str]) -> dict[str, bool]:
        """Evaluates the five conditions of the tier rule.

        Args:
            certified: The gates that carry a passing certificate.

        Returns:
            Whether each of the five conditions holds.
        """
        covered = all(g in certified for g in self.gates)
        return {
            "estimated_on_c": self.confirmatory and not self.unit,
            "design_diagnostics": self.sound
            and self.checked
            and covered
            and self.interval in certified
            and not self.instrument,
            "falsification_battery": self.ran
            and self.passed
            and self.negative
            and self.gate in certified,
            "replication": bool(self.replicated),
            "sensitivity": bool(self.holds)
            and (self.sensitivity is None or self.sensitivity in certified),
        }

    def shortfalls(
        self, conditions: Mapping[str, bool], certified: Collection[str]
    ) -> list[str]:
        """Lists why the design conditions fall short of `confirmed`.

        Args:
            conditions: Whether each of the five conditions holds.
            certified: The gates that carry a passing certificate.

        Returns:
            The reasons for the use of `C`, a weak instrument, an unchecked
            adjustment set and a design gate without a certificate, in that
            order.
        """
        reasons: list[str] = []
        if not conditions["estimated_on_c"]:
            reasons.append(
                "one treated unit: nothing to hold out"
                if self.unit
                else "the estimate did not use C"
            )
        if self.instrument:
            reasons.append("weak instrument: only the robust interval is valid")
        if not self.checked:
            reasons.append(
                "the adjustment set is an unchecked attestation (no declared "
                "DAG confirms it)"
            )
        covered = all(g in certified for g in self.gates)
        if not covered or self.interval not in certified:
            reasons.append("a design gate has no passing certificate")
        return reasons

    def diagnose(
        self, conditions: Mapping[str, bool], certified: Collection[str]
    ) -> list[str]:
        """Lists why the falsification, replication and sensitivity fall short.

        Args:
            conditions: Whether each of the five conditions holds.
            certified: The gates that carry a passing certificate.

        Returns:
            The reasons for the negative control and battery, the replication
            and the sensitivity analysis, in that order.
        """
        reasons: list[str] = []
        if not self.ran or not self.negative:
            reasons.append("no negative control ran")
        elif self.gate not in certified:
            reasons.append("the battery has no passing certificate")
        if self.replicated is None:
            reasons.append("replication did not run (fewer than two strata)")
        elif not self.replicated:
            reasons.append("strata disagree or are heterogeneous")
        if self.holds is None:
            reasons.append("no sensitivity analysis was declared or possible")
        elif not self.holds:
            reasons.append(
                "the sensitivity gate failed at the declared strength"
            )
        elif conditions["sensitivity"] is False:
            reasons.append(
                "the sensitivity analysis has no passing certificate"
            )
        return reasons


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assignment:
    """The tier, the five conditions and the reasons for any shortfall.

    Attributes:
        tier: A `Tier`, or None when the claim is `not_identified`.
        status: `identified` or `not_identified`.
        conditions: The five conditions for `confirmed`.
        reasons: Why the tier is not higher.
        action: The decision-map action implied (`refuse_claim`,
            `downgrade_tier` or an empty string).
    """

    tier: qualification.Tier | None
    status: str
    conditions: dict[str, bool]
    reasons: tuple[str, ...]
    action: str

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping with the tier value (None when not identified), the
            status, the conditions, the reasons and the action.
        """
        return {
            "tier": None if self.tier is None else self.tier.value,
            "status": self.status,
            "conditions": dict(self.conditions),
            "reasons": list(self.reasons),
            "action": self.action,
        }

    @classmethod
    def decide(cls, facts: Inputs) -> "Assignment":
        """Applies the tier rule.

        Args:
            facts: The facts about the run, copied from its report files.

        Returns:
            The tier decision: `not_identified` with no tier when no strategy
            was eligible; `unverified` when an assumption lacks a named
            attestor, a design diagnostic failed or a falsification test
            rejected; `confirmed` when all five conditions hold; otherwise
            `attested`. For `attested` the reasons list every shortfall; for
            `unverified` they list only the failures that caused it; they are
            empty for `confirmed`.
        """
        if not facts.identified:
            logger.info("tier: no eligible strategy, the claim is refused")
            return cls(
                tier=None,
                status=NOT_IDENTIFIED,
                conditions=dict.fromkeys(CONDITIONS, False),
                reasons=("no eligible identification strategy",),
                action="refuse_claim",
            )
        certified = set(facts.certified)
        unnamed = [
            a for a in facts.needed if not facts.attestors.get(a, "").strip()
        ]
        conditions = facts.assess(certified)
        reasons: list[str] = []
        if unnamed:
            reasons.append("no named attestor for: " + ", ".join(unnamed))
        if not facts.sound:
            reasons.append("a design diagnostic failed")
        if facts.ran and not facts.passed:
            reasons.append("a falsification test rejected")
        if reasons:
            logger.info("tier: unverified with %d failures", len(reasons))
            return cls(
                tier=qualification.Tier.UNVERIFIED,
                status="identified",
                conditions=conditions,
                reasons=tuple(reasons),
                action="downgrade_tier",
            )
        reasons.extend(facts.shortfalls(conditions, certified))
        reasons.extend(facts.diagnose(conditions, certified))
        if all(conditions.values()):
            logger.info("tier: confirmed")
            return cls(
                tier=qualification.Tier.CONFIRMED,
                status="identified",
                conditions=conditions,
                reasons=(),
                action="",
            )
        logger.info("tier: attested with %d shortfalls", len(reasons))
        return cls(
            tier=qualification.Tier.ATTESTED,
            status="identified",
            conditions=conditions,
            reasons=tuple(reasons),
            action="downgrade_tier",
        )
