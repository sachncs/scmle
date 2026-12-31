"""The fairness section: the groups the audit compares and its gates.

Every fairness metric and mitigation is AIF360's (owner decision of
2026-12-31); this section declares what they act on and the variables of
the fairness gate (plan/research/ml_testing.md sections 2.3 and 3.2). Keys
of the retired `Parity` section and its in-house mitigation names are
refused, never migrated.
"""

import logging
from typing import ClassVar
from typing import Self

import pydantic

from scmle.contracts import errors
from scmle.contracts.tasks import sections

logger = logging.getLogger(__name__)


class Fairness(sections.Section):
    """The groups of people the fairness audit compares, and its gates.

    Every fairness metric and mitigation comes from AIF360; this section
    only declares what they act on and the variables of the fairness gate
    (plan/research/ml_testing.md sections 2.3 and 3.2).

    Attributes:
        sensitive: Columns describing groups of people (for example sex or
            age band). They are not hidden from the model unless also
            excluded; the fairness audit compares outcomes across them, and
            without them every fairness cell is `not_assessable`.
        privileged: Sensitive column to the values of its privileged group.
            A sensitive column left out takes its majority group, and the
            audit records that default.
        mitigation: The AIF360 mitigation to apply by its class name (for
            example `Reweighing` or `RejectOptionClassification`), or None
            for none. The remedy stage validates the name against what it
            can run.
        parity: Bar on the interval's lower bound of |SPD| (C1) and of the
            equalized odds difference (C4). Derivation: 0.10, the
            conventional tolerance of section 3.2, kept as a variable.
        opportunity: Bar on the interval's lower bound of the equal
            opportunity difference (C3). Derivation: 0.10, as `parity`
            (section 3.2).
        impact: Floor on the interval's upper bound of the disparate impact
            ratio (C2); 1 / `impact` is its ceiling. Derivation: the EEOC
            four-fifths rule, 0.80 (section 3.2).
        power: Power a group must reach to detect a gap of `parity`; a
            smaller group is `not_assessable` (C19). Derivation: 0.80, the
            conventional power of section 3.2.
        graph: Causal graph over the features for counterfactual fairness
            (C23), as each node with the list of its parents; empty when
            none is declared, and C23 is then unassessable.
    """

    closed: ClassVar[bool] = True
    retired: ClassVar[dict[str, str]] = {
        "column": "fairness.sensitive",
        "criterion": "fairness.parity and fairness.opportunity",
        "trigger": "fairness.parity",
        "trigger_gap": "fairness.parity",
        "reduction": "fairness.mitigation",
        "min_reduction": "fairness.mitigation",
        "cost": "fairness.mitigation",
        "max_accuracy_cost": "fairness.mitigation",
    }
    replaced: ClassVar[dict[str, str]] = {
        "none": "None (null)",
        "group_thresholds": "RejectOptionClassification",
        "reweighing": "Reweighing",
    }

    sensitive: list[str] = pydantic.Field(default_factory=list)
    privileged: dict[str, list[str | int | float | bool]] = pydantic.Field(
        default_factory=dict
    )
    mitigation: str | None = None
    parity: float = pydantic.Field(default=0.10, gt=0.0, lt=1.0)
    opportunity: float = pydantic.Field(default=0.10, gt=0.0, lt=1.0)
    impact: float = pydantic.Field(default=0.80, gt=0.0, le=1.0)
    power: float = pydantic.Field(default=0.80, gt=0.0, lt=1.0)
    graph: dict[str, list[str]] = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("mitigation")
    @classmethod
    def named(cls, value: str | None) -> str | None:
        """Refuses a blank name and the retired in-house mitigation names.

        Args:
            value: The declared mitigation, or None.

        Returns:
            The value unchanged.

        Raises:
            InputError: If it is blank, or a retired name (naming the value
                that replaced it).
        """
        if value is None:
            return value
        if value in cls.replaced:
            logger.debug("refused a retired mitigation name")
            raise errors.InputError(
                f"fairness.mitigation '{value}' is refused, not migrated; "
                f"use {cls.replaced[value]}"
            )
        if not value.strip():
            logger.debug("refused a blank mitigation name")
            raise errors.InputError(
                "fairness.mitigation must name an AIF360 mitigation or be None"
            )
        return value

    @pydantic.model_validator(mode="after")
    def declared(self) -> Self:
        """Checks the privileged groups and mitigation against the columns.

        Returns:
            The section, unchanged.

        Raises:
            InputError: If a column repeats, a privileged group names a
                column that is not sensitive or lists no value, or a
                mitigation is set without a sensitive column.
        """
        if len(set(self.sensitive)) != len(self.sensitive):
            raise errors.InputError(
                "fairness.sensitive must not repeat a column"
            )
        stray = sorted(set(self.privileged) - set(self.sensitive))
        if stray:
            raise errors.InputError(
                f"fairness.privileged names columns {stray} that are not "
                "in fairness.sensitive"
            )
        empty = sorted(
            name for name, values in self.privileged.items() if not values
        )
        if empty:
            raise errors.InputError(
                f"fairness.privileged lists no value for {empty}"
            )
        if self.mitigation is not None and not self.sensitive:
            raise errors.InputError(
                "fairness.mitigation needs a column in fairness.sensitive"
            )
        return self
