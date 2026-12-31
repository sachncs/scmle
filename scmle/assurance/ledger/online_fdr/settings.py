"""The serializable choice of an online rule, and a replay from the start."""

from collections.abc import Mapping
import dataclasses
from fractions import Fraction
import logging
from typing import Any
from typing import Self

from scmle.assurance.ledger import budget
from scmle.assurance.ledger.online_fdr import rules
from scmle.assurance.ledger.online_fdr import tester
from scmle.contracts import errors

logger = logging.getLogger(__name__)

REGISTERED = (rules,)
"""Modules imported for their side effect: defining the rules registers them
in `Tester.kinds`."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """Serializable choice of rule and parameters.

    Attributes:
        rule: `e-lond`, `e-bh`, `alpha-spending`, `lord++` or `saffron`
            (`tester.RULE_NAMES`), or `unadjusted` or `e-value`, the rules
            of one decision at a time (`tester.DECISION_RULES`).
        alpha: Target error level (the exploration wealth of the budget).
        horizon: The declared decision horizon ``H`` from which ``gamma`` is
            derived (``gamma_j = 1 / H``, see `tester.Discount`), or None
            for ``1 / (j (j + 1))``. `encode` writes it, so the ledger's
            `open` row records it.
        w0: Initial wealth of LORD++/SAFFRON (None means ``alpha / 2``).
        lam: SAFFRON candidate threshold.
        kappa: Calibrator parameter of the e-value rules.
    """

    rule: str
    alpha: Fraction
    horizon: int | None = None
    w0: Fraction | None = None
    lam: Fraction = tester.DEFAULT_LAMBDA
    kappa: float = tester.DEFAULT_KAPPA

    def __post_init__(self) -> None:
        """Validates by building the rule.

        A rule name or parameter that `build` refuses raises the same
        `ValueError` here.
        """
        self.build()

    def build(self) -> tester.Tester:
        """Builds the rule this configuration describes.

        Returns:
            The rule object, with the discount sequence and parameters of
            this configuration.

        Raises:
            ValueError: On an unknown rule or invalid parameters.
        """
        kind = tester.Tester.kinds.get(self.rule)
        if kind is None:
            logger.debug("unknown online rule %r", self.rule)
            raise errors.InputError(
                "rule must be one of "
                f"{tester.RULE_NAMES + tester.DECISION_RULES}"
            )
        return kind.configure(self, tester.Discount(horizon=self.horizon))

    def replay(self, evidence: list[tester.Evidence]) -> list[tester.Step]:
        """Runs the rule over a fixed evidence sequence from the start.

        Args:
            evidence: One item per hypothesis, in order.

        Returns:
            One step per hypothesis.
        """
        rule = self.build()
        state = tester.State()
        steps: list[tester.Step] = []
        for item in evidence:
            step = rule.step(state, item)
            steps.append(step)
            state = step.state
        return steps

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every parameter, with fractions written as
            ``"p/q"`` strings (``alpha``, ``w0``, ``lambda``), the SAFFRON
            threshold stored under ``lambda`` and ``horizon`` and ``kappa``
            unchanged.
        """
        return {
            "rule": self.rule,
            "alpha": str(self.alpha),
            "horizon": self.horizon,
            "w0": None if self.w0 is None else str(self.w0),
            "lambda": str(self.lam),
            "kappa": self.kappa,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the configuration, rejecting unknown or missing fields.

        Args:
            record: A mapping as written by `encode`.

        Returns:
            The configuration described by the record.

        Raises:
            ValueError: If the record has unexpected or missing fields. A
                fraction that does not parse, an unknown rule or an invalid
                parameter is also refused with a `ValueError`.
        """
        names = {"rule", "alpha", "horizon", "w0", "lambda", "kappa"}
        if set(record) != names:
            raise errors.InputError("unexpected or missing rule fields")
        w0 = record["w0"]
        return cls(
            rule=record["rule"],
            alpha=budget.Amount(name="alpha").parse(record["alpha"]),
            horizon=record["horizon"],
            w0=None if w0 is None else budget.Amount(name="w0").parse(w0),
            lam=budget.Amount(name="lambda").parse(record["lambda"]),
            kappa=record["kappa"],
        )
