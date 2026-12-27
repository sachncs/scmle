"""The decision block of the charter (format 5).

Everything here is optional: a charter without a `Layer` runs as it
always did and makes no decision claim. The costs of acting are not repeated
here; they stay in the charter's `costs`, which a decision layer
requires. What this block adds is how the cost model is used (baselines,
calibration level, off-policy gates), which fairness constraints are
declared, and the rollout design with its error levels.

Costs, margins and propensities are inputs, never findings: the instrument
tiers a decision claim `attested` at best when they come from a person.
"""

from collections.abc import Mapping
import dataclasses
from fractions import Fraction
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import scmle.assurance.ledger.budget
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

BASELINES = ("treat_none", "treat_all", "incumbent")
CRITERIA = (
    "demographic_parity",
    "equal_opportunity",
    "equalized_odds",
    "predictive_parity",
)
MECHANISMS = ("group_thresholds", "reweighing")
DEFAULT_CALIBRATION_LEVEL = 0.01
DEFAULT_ESS_FLOOR = 0.2
DEFAULT_MIN_GROUP = 50
HIGHER = "higher"
LOWER = "lower"
DIRECTIONS = (HIGHER, LOWER)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Share:
    """Checks a named number that must lie strictly between 0 and 1.

    Attributes:
        name: The field name used in the error message.
    """

    name: str

    def check(self, value: Any) -> float:
        """Returns `value` as a float strictly inside (0, 1).

        Args:
            value: The candidate number.

        Returns:
            `value` as a float.

        Raises:
            InputError: If `value` is not a finite int or float (a bool is
                rejected) or is outside the open interval (0, 1).
        """
        number = qualification.Field(name=self.name).finite(value)
        if not 0 < number < 1:
            logger.debug("field %s outside (0, 1)", self.name)
            raise errors.InputError(
                f"{self.name} must be strictly between 0 and 1"
            )
        return number


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gates:
    """Declared gates of off-policy evaluation, fixed before the outcome.

    Attributes:
        clip: Largest importance weight; larger ones are clipped. None
            leaves the weights as they are.
        propensity: Smallest behaviour probability on which the target
            policy may put mass; below it the value is not identified.
        ess: Floor of the Kish effective sample size (ESS) over `n`.
        penalty: Per-row penalty for each treated unit in policy fitting.
    """

    current: ClassVar[int] = 2

    clip: float | None = None
    propensity: float = 0.01
    ess: float = DEFAULT_ESS_FLOOR
    penalty: float = 0.0

    def __post_init__(self) -> None:
        """Validates the rules.

        Raises:
            ValueError: If `clip` is set and is not a finite number of at
                least 1, `propensity` or `ess` is not strictly in (0, 1), or
                `penalty` is not finite or is negative.
        """
        clip = qualification.Field(name="clip")
        if self.clip is not None and clip.positive(self.clip) < 1:
            raise errors.InputError("clip must be at least 1")
        Share(name="propensity").check(self.propensity)
        Share(name="ess").check(self.ess)
        if qualification.Field(name="penalty").finite(self.penalty) < 0:
            raise errors.InputError("penalty must be non-negative")

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the rules from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt rules.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Policy:
    """How the chartered cost model is used to decide.

    Attributes:
        unit: Unit of the costs (for example "EUR per case").
        baselines: Rules the model must beat over the cost-ratio range.
        cost: Cost per treated unit for causal policies, or None.
        calibration: Level of the calibration check on development data.
        gates: Gates for off-policy evaluation.
    """

    current: ClassVar[int] = 2

    unit: str
    baselines: tuple[str, ...] = BASELINES
    cost: float | None = None
    calibration: float = DEFAULT_CALIBRATION_LEVEL
    gates: Gates = dataclasses.field(default_factory=Gates)

    def __post_init__(self) -> None:
        """Validates the model.

        Raises:
            ValueError: If `unit` is blank, `baselines` is not a tuple, is
                empty, has a repeat or names a rule outside `BASELINES`,
                `cost` is set but not finite, or `calibration` is not
                strictly in (0, 1).
        """
        qualification.Field(name="unit").require(self.unit)
        qualification.Field(name="baselines").tupled(self.baselines)
        if not self.baselines or len(set(self.baselines)) != len(
            self.baselines
        ):
            raise errors.InputError("baselines must be non-empty and distinct")
        for name in self.baselines:
            if name not in BASELINES:
                raise errors.InputError(f"unknown baseline {name!r}")
        if self.cost is not None:
            qualification.Field(name="cost").finite(self.cost)
        Share(name="calibration").check(self.calibration)

    def encode(self) -> dict[str, Any]:
        """Serializes the model.

        Returns:
            A JSON-ready dict of the fields, with `baselines` as a list and
            `gates` as a nested dict.
        """
        return {
            "unit": self.unit,
            "baselines": list(self.baselines),
            "cost": self.cost,
            "calibration": self.calibration,
            "gates": self.gates.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the model from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt model.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            unit=record["unit"],
            baselines=tuple(record["baselines"]),
            cost=record["cost"],
            calibration=record["calibration"],
            gates=Gates.decode(record["gates"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Constraint:
    """A fairness constraint on the frozen rule; explicit, never a default.

    Attributes:
        attribute: Column that defines the groups.
        criterion: One of `CRITERIA`.
        gap: Largest allowed gap between groups, in (0, 1).
        mechanism: One of `MECHANISMS`.
        attestation: Who attests that the mechanism is permitted (group
            thresholds are a legal and policy question the instrument does
            not decide); required for `group_thresholds`.
        minimum: Rows below which a group is `not_assessable`.
    """

    current: ClassVar[int] = 2

    attribute: str
    criterion: str
    gap: float
    mechanism: str
    attestation: str | None = None
    minimum: int = DEFAULT_MIN_GROUP

    def __post_init__(self) -> None:
        """Validates the constraint.

        Raises:
            ValueError: If `attribute` is blank, `criterion` is not in
                `CRITERIA`, `gap` is not strictly in (0, 1), `mechanism` is
                not in `MECHANISMS`, `group_thresholds` is chosen without a
                non-blank `attestation`, or `minimum` is not an integer of
                at least 2.
        """
        qualification.Field(name="attribute").require(self.attribute)
        if self.criterion not in CRITERIA:
            raise errors.InputError(f"unknown criterion {self.criterion!r}")
        Share(name="gap").check(self.gap)
        if self.mechanism not in MECHANISMS:
            raise errors.InputError(f"unknown mechanism {self.mechanism!r}")
        if self.mechanism == "group_thresholds" and not (
            self.attestation and self.attestation.strip()
        ):
            raise errors.InputError(
                "group thresholds need an attestation that they are permitted"
            )
        qualification.Field(name="minimum").count(self.minimum, minimum=2)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the constraint from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt constraint.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Guardrail:
    """A metric that must not get worse by more than a margin.

    Attributes:
        name: The metric.
        margin: Largest tolerated harm (challenger minus champion in the
            harmful direction), in the metric's units; the null is that the
            harm is at least the margin.
        low: Smallest value the metric can take.
        high: Largest value it can take.
        direction: The harmful direction, `higher` (a larger value is
            worse) or `lower`.
    """

    current: ClassVar[int] = 2

    name: str
    margin: float
    low: float = 0.0
    high: float = 1.0
    direction: str = HIGHER

    def __post_init__(self) -> None:
        """Validates the guardrail.

        Raises:
            ValueError: If `name` is blank, `margin` is not finite and
                positive, `low` is not finite and below a finite `high`, or
                `direction` is not in `DIRECTIONS`.
        """
        qualification.Field(name="name").require(self.name)
        qualification.Field(name="margin").positive(self.margin)
        if self.direction not in DIRECTIONS:
            raise errors.InputError(f"direction must be one of {DIRECTIONS}")
        if not qualification.Field(name="low").finite(
            self.low
        ) < qualification.Field(name="high").finite(self.high):
            raise errors.InputError("low must be below high")

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the guardrail from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt guardrail.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Experiment:
    """The pre-registered design of an A/B test and its decisions.

    Attributes:
        unit: Randomisation unit.
        primary: Primary metric.
        low: Smallest value of the primary metric.
        high: Largest value of the primary metric.
        assignment: Probability of the challenger arm, in (0, 1).
        delta: Smallest improvement worth acting on, in metric units.
        tolerance: Rollback tolerance `tau`, in metric units.
        limit: Most units the experiment may run.
        promotion: Total false-promotion level (alpha), as an exact
            fraction.
        rollback: Rollback level (alpha) per promoted champion.
        guardrails: Metrics that must not get worse.
        salt: Salt of the hashed assignment.
        srm: Level of the sample-ratio-mismatch (SRM) check.
        horizon: Number of experiments over which the false-promotion level
            is divided equally, or None for the open-ended sequence of
            decreasing shares.
    """

    current: ClassVar[int] = 2

    unit: str
    primary: str
    assignment: float
    delta: float
    tolerance: float
    limit: int
    promotion: Fraction
    rollback: Fraction
    low: float = 0.0
    high: float = 1.0
    guardrails: tuple[Guardrail, ...] = ()
    salt: str = "scmle"
    srm: float = 0.001
    horizon: int | None = None

    def __post_init__(self) -> None:
        """Validates the rollout.

        Raises:
            ValueError: If `unit`, `primary` or `salt` is blank;
                `assignment` or `srm` is not strictly in (0, 1); `delta` or
                `tolerance` is not finite and positive; `limit` is not an
                integer of at least 2; `promotion` or `rollback` is not
                strictly between 0 and 1; `low` is not finite and below a
                finite `high`; `delta` is not smaller than `high - low`;
                `guardrails` is not a tuple; or guardrail names repeat or
                include `primary`.
        """
        qualification.Field(name="unit").require(self.unit)
        qualification.Field(name="primary").require(self.primary)
        qualification.Field(name="salt").require(self.salt)
        Share(name="assignment").check(self.assignment)
        qualification.Field(name="delta").positive(self.delta)
        qualification.Field(name="tolerance").positive(self.tolerance)
        qualification.Field(name="limit").count(self.limit, minimum=2)
        for name in ("promotion", "rollback"):
            if not 0 < getattr(self, name) < 1:
                raise errors.InputError(
                    f"{name} must be strictly between 0 and 1"
                )
        if not qualification.Field(name="low").finite(
            self.low
        ) < qualification.Field(name="high").finite(self.high):
            raise errors.InputError("low must be below high")
        if self.delta >= self.high - self.low:
            raise errors.InputError(
                "delta must be smaller than the metric range"
            )
        Share(name="srm").check(self.srm)
        qualification.Field(name="guardrails").tupled(self.guardrails)
        names = [g.name for g in self.guardrails]
        if len(set(names)) != len(names) or self.primary in names:
            raise errors.InputError(
                "guardrail names must be distinct from each other"
            )

    def budget(self) -> scmle.assurance.ledger.budget.Decision:
        """Builds a decision budget from the rollout's levels.

        Returns:
            A new `budget.Decision` with this rollout's `promotion`,
            `rollback` and `horizon`.
        """
        return scmle.assurance.ledger.budget.Decision(
            promotion=self.promotion,
            rollback=self.rollback,
            horizon=self.horizon,
        )

    def encode(self) -> dict[str, Any]:
        """Serializes the rollout.

        Returns:
            A JSON-ready dict of the fields. The two alpha levels are
            written as ``"p/q"`` strings and `guardrails` as a list of
            dicts.
        """
        return {
            "unit": self.unit,
            "primary": self.primary,
            "assignment": self.assignment,
            "delta": self.delta,
            "tolerance": self.tolerance,
            "limit": self.limit,
            "promotion": str(self.promotion),
            "rollback": str(self.rollback),
            "low": self.low,
            "high": self.high,
            "guardrails": [g.encode() for g in self.guardrails],
            "salt": self.salt,
            "srm": self.srm,
            "horizon": self.horizon,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the rollout from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`; an alpha level
        that is not a valid fraction string raises `ValueError` from
        `budget.Amount.parse`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt rollout.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            unit=record["unit"],
            primary=record["primary"],
            assignment=record["assignment"],
            delta=record["delta"],
            tolerance=record["tolerance"],
            limit=record["limit"],
            promotion=scmle.assurance.ledger.budget.Amount(
                name="promotion"
            ).parse(record["promotion"]),
            rollback=scmle.assurance.ledger.budget.Amount(
                name="rollback"
            ).parse(record["rollback"]),
            low=record["low"],
            high=record["high"],
            guardrails=tuple(Guardrail.decode(g) for g in record["guardrails"]),
            salt=record["salt"],
            srm=record["srm"],
            horizon=record["horizon"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Layer:
    """The optional decision block of an `Charter`.

    Attributes:
        model: How the chartered costs are used.
        fairness: Declared fairness constraints (possibly none).
        rollout: The rollout design, or None when only offline evidence is
            wanted.
    """

    current: ClassVar[int] = 2

    model: Policy
    fairness: tuple[Constraint, ...] = ()
    rollout: Experiment | None = None

    def __post_init__(self) -> None:
        """Validates the block.

        A `fairness` that is not a tuple raises `ValueError` (from
        `qualification.Field.tupled`).
        """
        qualification.Field(name="fairness").tupled(self.fairness)

    def encode(self) -> dict[str, Any]:
        """Serializes the block.

        Returns:
            A JSON-ready dict with `model` and `fairness` (a list of
            dicts), plus `rollout` only when it is set.
        """
        record: dict[str, Any] = {
            "model": self.model.encode(),
            "fairness": [f.encode() for f in self.fairness],
        }
        if self.rollout is not None:
            record["rollout"] = self.rollout.encode()
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the block from a dict.

        `rollout` may be absent and then defaults to None. Other missing
        fields, and keys that are not fields, are rejected with the
        `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt block.
        """
        record = qualification.Stored(kind=cls).require(
            {
                "rollout": None,
                **records.Version(cls.current, cls.__name__).load(record),
            }
        )
        plan = record["rollout"]
        return cls(
            model=Policy.decode(record["model"]),
            fairness=tuple(Constraint.decode(f) for f in record["fairness"]),
            rollout=None if plan is None else Experiment.decode(plan),
        )
