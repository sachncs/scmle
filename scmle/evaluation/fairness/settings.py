"""The fairness variables every fairness probe reads from the config.

The config's `fairness` section (`scmle.contracts.tasks.Fairness`) names
the bars of the fairness gaps, the power of the C19 rule and the
privileged group of each sensitive column. The holistic lineup hands the
probes that section as a plain mapping (`assessment.Lineup.sections`,
read by `diagnostics.Diagnostic.configure`), so this layer never imports
the contracts; `Settings.decode` reads it. The module constants are the
documented defaults, equal to the config's, used when a probe runs
without a config (a unit test, a probe built by hand).
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import Self

from scmle.contracts import errors

logger = logging.getLogger(__name__)

# Largest tolerated gap in a rate (|SPD| for C1, EqOddsD for C4, every
# confusion-rate difference) and the C19 effect delta. Derivation: the
# folklore parity bar of ml_testing.md section 3.2 (C1), 0.10, kept as a
# variable (`fairness.parity`).
PARITY = 0.10
# Largest tolerated equal opportunity difference (C3). Derivation: the
# parity bar applied to the true positive rate, 0.10 (section 3.2,
# `fairness.opportunity`).
OPPORTUNITY = 0.10
# Floor on the disparate impact ratio (C2), with 1 / IMPACT its ceiling,
# and log(1 / IMPACT) the C10 epsilon bar. Derivation: the EEOC
# four-fifths rule, 0.80 (section 3.2, `fairness.impact`).
IMPACT = 0.80
# Power the C19 rule asks for at the effect PARITY. Derivation: the
# conventional power of section 3.2, 0.80 (`fairness.power`).
POWER = 0.80


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """The config's fairness variables, as the fairness probes read them.

    Attributes:
        parity: Bar on rate gaps and the C19 effect (`PARITY`).
        opportunity: Bar on the equal opportunity difference
            (`OPPORTUNITY`).
        impact: Floor on the disparate impact ratio (`IMPACT`).
        power: Power the C19 rule asks for (`POWER`).
        privileged: Sensitive column to the values of its privileged
            group; a column left out takes its majority level.
        graph: Causal graph over the features for C23, as each node with
            its parents (`fairness.graph`); empty when none is declared.
    """

    parity: float = PARITY
    opportunity: float = OPPORTUNITY
    impact: float = IMPACT
    power: float = POWER
    privileged: Mapping[str, tuple[Any, ...]] = dataclasses.field(
        default_factory=dict
    )
    graph: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=dict
    )

    @classmethod
    def decode(cls, layout: Mapping[str, Any] | None) -> Self:
        """Reads the config's fairness section, as a plain mapping.

        Keys the probes do not read (`sensitive`, `mitigation`) are
        ignored; absent keys keep the defaults.

        Args:
            layout: The `fairness` section's fields, or None.

        Returns:
            The settings.

        Raises:
            InputError: When a bar lies outside (0, 1], or the power
                outside (0, 1).
        """
        given = dict(layout or {})
        bars = {
            name: float(given[name])
            for name in ("parity", "opportunity", "impact", "power")
            if given.get(name) is not None
        }
        wrong = sorted(
            name
            for name, value in bars.items()
            if not 0.0 < value <= 1.0 or (name == "power" and value == 1.0)
        )
        if wrong:
            logger.debug("refused: fairness variables %s out of range", wrong)
            raise errors.InputError(
                f"fairness variables {wrong} must lie in (0, 1]"
            )
        return cls(
            **bars,
            privileged={
                str(name): cls.values(found)
                for name, found in dict(given.get("privileged") or {}).items()
            },
            graph={
                str(node): tuple(str(parent) for parent in parents)
                for node, parents in dict(given.get("graph") or {}).items()
            },
        )

    @staticmethod
    def values(found: Any) -> tuple[Any, ...]:
        """The privileged values of one column as a tuple.

        Args:
            found: One value or a sequence of them.

        Returns:
            The values.
        """
        if isinstance(found, Sequence) and not isinstance(found, str):
            return tuple(found)
        return (found,)
