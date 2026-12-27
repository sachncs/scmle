"""The serializable choice of an online rule, and a replay from the start."""

from collections.abc import Mapping
import dataclasses
from fractions import Fraction
from typing import Any
from typing import Self

from scmle.assurance.ledger import budget
from scmle.assurance.ledger.online_fdr import rules
from scmle.assurance.ledger.online_fdr import tester
from scmle.contracts import errors

# Every rule a configuration may name, by name: the online FDR and FWER rules
# (`tester.RULE_NAMES`) and the rules of one decision at a time
# (`tester.DECISION_RULES`). Each builds itself from the settings
# (`configure`), so a new rule needs no new branch here.
KINDS: Mapping[str, Any] = {
    kind.name: kind
    for kind in (
        rules.Lond,
        rules.Lord,
        rules.Saffron,
        rules.Ebh,
        rules.Spending,
        rules.Unadjusted,
        rules.Separate,
    )
}


@dataclasses.dataclass(frozen=True, slots=True)
class Settings:
    """Serializable choice of rule and parameters.

    Attributes:
        rule: `e-lond`, `e-bh`, `alpha-spending`, `lord++` or `saffron`
            (`tester.RULE_NAMES`), or `unadjusted` or `e-value`, the rules
            of one decision at a time (`tester.DECISION_RULES`).
        alpha: Target error level (the exploration wealth of the budget).
        horizon: The declared decision horizon ``H`` from which ``gamma`` is
            derived (``gamma_j = 1 / H``, see `tester.Discount`), or None
            for ``1 / (j (j + 1))``. `to_dict` writes it, so the ledger's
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
        kind = KINDS.get(self.rule)
        if kind is None:
            raise errors.InputError(f"rule must be one of {tuple(KINDS)}")
        return kind.configure(self, tester.Discount(self.horizon))

    def to_dict(self) -> dict[str, Any]:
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
    def from_dict(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the configuration, rejecting unknown or missing fields.

        Args:
            record: A mapping as written by `to_dict`.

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
            alpha=budget.parse(record["alpha"], "alpha"),
            horizon=record["horizon"],
            w0=None if w0 is None else budget.parse(w0, "w0"),
            lam=budget.parse(record["lambda"], "lambda"),
            kappa=record["kappa"],
        )


def replay(
    config: Settings, evidence: list[tester.Evidence]
) -> list[tester.Step]:
    """Runs a rule over a fixed evidence sequence from the start.

    Args:
        config: The rule and its parameters.
        evidence: One item per hypothesis, in order.

    Returns:
        One step per hypothesis.
    """
    rule = config.build()
    state = rule.initial()
    steps: list[tester.Step] = []
    for item in evidence:
        step = rule.step(state, item)
        steps.append(step)
        state = step.state
    return steps
