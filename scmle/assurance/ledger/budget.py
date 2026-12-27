"""The error budget: exploration wealth and confirmation alpha.

The exploration alpha-wealth is a triage budget; the final claim guarantee
comes only from `alpha_confirm`, spent once on the confirmation set.
The two never add, so they are distinct types with no shared arithmetic, and
`Alpha.spend` can only touch the exploration side.

Amounts are exact `fractions.Fraction` values (a decimal float is read as it
is written, so `0.05` is exactly 1/20). That makes conservation of wealth and
order-independence of spending exact rather than true up to rounding.
"""

from collections.abc import Mapping
import dataclasses
import enum
from fractions import Fraction
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_PERMUTATIONS = 20
EXACT_HARMONIC_LIMIT = 10_000
EULER_GAMMA = 0.5772156649015329

Number = int | float | Fraction


class ExhaustedError(ValueError):
    """Raised when a spend exceeds the remaining exploration wealth."""


class Correction(enum.StrEnum):
    """Rule that adjusts the confirmation level for the survivor count."""

    BONFERRONI = "bonferroni"
    HOLM = "holm"
    BH = "bh"
    BY = "by"

    @staticmethod
    def harmonic(n: int) -> float:
        """Computes the n-th harmonic number.

        Args:
            n: Number of terms; the exact sum is used up to 10,000 terms and
                an asymptotic series beyond.

        Returns:
            The harmonic number as a float.
        """
        if n > EXACT_HARMONIC_LIMIT:
            return math.log(n) + EULER_GAMMA + 1 / (2 * n) - 1 / (12 * n * n)
        return math.fsum(1.0 / k for k in range(1, n + 1))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Amount:
    """Reads the exact value of one named amount.

    Attributes:
        name: Field name used in the error messages.
    """

    name: str

    def exact(self, value: Any) -> Fraction:
        """Reads a number exactly; a float is taken as its shortest decimal.

        Args:
            value: An int, a float or a `Fraction`; a bool is refused.

        Returns:
            The value as an exact fraction.

        Raises:
            InputError: If `value` is a bool, a non-finite float or not a
                number.
        """
        if isinstance(value, bool):
            raise errors.InputError(f"{self.name} must be a finite number")
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        if isinstance(value, float) and math.isfinite(value):
            return Fraction(repr(value))
        raise errors.InputError(f"{self.name} must be a finite number")

    def parse(self, text: Any) -> Fraction:
        """Parses a serialized fraction such as ``"1/20"``.

        Args:
            text: The serialized fraction (``"1/20"`` or a decimal such as
                ``"0.05"``); any value is converted with `str`.

        Returns:
            The parsed fraction.

        Raises:
            InputError: If the text is not a valid fraction or has a zero
                denominator.
        """
        try:
            return Fraction(str(text))
        except (ValueError, ZeroDivisionError) as error:
            raise errors.InputError(
                f"{self.name}: invalid fraction {text!r}"
            ) from error


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Confirmation:
    """Level spent once on the confirmation set.

    Attributes:
        alpha: Target FDR (or FWER) of the final claims, in (0, 1).
    """

    alpha: Fraction

    def __post_init__(self) -> None:
        """Validates the level.

        Raises:
            ValueError: If `alpha` is not strictly between 0 and 1.
        """
        if not 0 < self.alpha < 1:
            raise errors.InputError(
                "alpha_confirm must be strictly between 0 and 1"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Exploration:
    """Alpha-wealth for the exploration phase.

    Attributes:
        initial: Wealth at the start of exploration, in [0, 1].
        wealth: Wealth still unspent, in [0, initial].
    """

    initial: Fraction
    wealth: Fraction

    def __post_init__(self) -> None:
        """Validates the state.

        Raises:
            ValueError: If `initial` is outside [0, 1] or `wealth` is outside
                [0, initial].
        """
        if not 0 <= self.initial <= 1:
            raise errors.InputError("initial must be within [0, 1]")
        if not 0 <= self.wealth <= self.initial:
            raise errors.InputError("wealth must be between 0 and initial")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tolerance:
    """What a detector certificate must show before the detector may gate.

    Attributes:
        detector: The detector.
        alarms: Largest tolerated false-alarm rate.
        recall: Smallest tolerated Wilson lower bound of the recall.
    """

    current: ClassVar[int] = 2

    detector: str
    alarms: float
    recall: float

    def __post_init__(self) -> None:
        """Validates the tolerances.

        A blank detector id or a rate that is not a finite number in [0, 1]
        is refused with a `ValueError` by the checks it calls.
        """
        qualification.Field(name="detector").require(self.detector)
        qualification.Field(name="alarms").probability(self.alarms)
        qualification.Field(name="recall").probability(self.recall)

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the three fields to their values.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the tolerance, rejecting unknown or missing fields.

        Args:
            record: A mapping holding exactly the fields of the class.

        Returns:
            The tolerance described by the record. A record with an unknown
            or missing field, or with values the constructor refuses, raises
            a `ValueError` from `require` or the constructor.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reuse:
    """How far the reuse session may query the confirmation set.

    Under the `thresholdout` failure policy the charter run asks one
    agreement query per survivor column on the single opening of `C`
    (`governed.Replication`). These limits fix, before exploration, how many
    answers Thresholdout gives and how many of them may come from the
    holdout; a query past either is refused by the gate and the transcript
    records the session as exhausted. The tolerance of each answer follows
    from them (`thresholdout.Terms`): fewer queries and a smaller budget
    mean fewer possible transcripts and so a tighter bound for the same
    holdout.

    Attributes:
        queries: Largest number of answers, at least 1.
        budget: Largest number of holdout (overfitting) answers, from 1 to
            `queries`.
    """

    queries: int
    budget: int

    def __post_init__(self) -> None:
        """Validates the limits.

        Raises:
            ValueError: If `queries` or `budget` is not an integer of at
                least 1, or `budget` exceeds `queries`.
        """
        qualification.Field(name="queries").count(self.queries, minimum=1)
        qualification.Field(name="budget").count(self.budget, minimum=1)
        if self.budget > self.queries:
            raise errors.InputError("budget must not exceed queries")

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the two limits.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the limits, rejecting unknown or missing fields.

        Args:
            record: A mapping holding exactly `queries` and `budget`.

        Returns:
            The limits. An unknown or missing field, or a value the
            constructor refuses, raises a `ValueError`.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Alpha:
    """Everything a run may spend, fixed in the charter.

    Attributes:
        confirmation: Level for the single confirmation test.
        exploration: Alpha-wealth for the exploration phase.
        permutations: Permutations `B` for negative controls (at least 20).
        tolerances: Certificate thresholds per detector.
        reuse: Limits of the reuse session on `C` under the `thresholdout`
            failure policy, or None for the `thresholdout` defaults. It is
            serialised only when set, so a budget without it keeps its
            record and the charter its hash.
    """

    current: ClassVar[int] = 2

    confirmation: Confirmation
    exploration: Exploration
    permutations: int
    tolerances: tuple[Tolerance, ...]
    reuse: Reuse | None = None

    def __post_init__(self) -> None:
        """Validates the budget.

        Raises:
            ValueError: If a detector appears twice among the tolerances, or
                `reuse` is neither None nor a `Reuse`.
                A `permutations` below the minimum or not an integer, or
                tolerances that are not a tuple, are refused by the
                `qualification` checks with a `ValueError`.
        """
        qualification.Field(name="permutations").count(
            self.permutations, minimum=MIN_PERMUTATIONS
        )
        qualification.Field(name="tolerances").tupled(self.tolerances)
        names = [t.detector for t in self.tolerances]
        if len(set(names)) != len(names):
            raise errors.InputError("duplicate detector in tolerances")
        if self.reuse is not None and not isinstance(self.reuse, Reuse):
            raise errors.InputError("reuse must be a Reuse")

    @classmethod
    def create(
        cls,
        alpha: Number,
        wealth: Number,
        permutations: int = MIN_PERMUTATIONS,
        tolerances: tuple[Tolerance, ...] = (),
        reuse: Reuse | None = None,
    ) -> Self:
        """Builds a fresh budget from plain numbers.

        Args:
            alpha: Level of the final claims, in (0, 1).
            wealth: Initial exploration wealth, in [0, 1].
            permutations: Negative-control permutations.
            tolerances: Certificate thresholds per detector.
            reuse: Limits of the reuse session on `C`, or None.

        Returns:
            A budget whose exploration wealth equals its initial wealth.

        Raises:
            ValueError: On any out-of-range or non-finite input.
        """
        alpha = Amount(name="alpha_confirm").exact(alpha)
        wealth = Amount(name="wealth_exploration").exact(wealth)
        if not 0 <= wealth <= 1:
            raise errors.InputError("wealth_exploration must be within [0, 1]")
        return cls(
            confirmation=Confirmation(alpha=alpha),
            exploration=Exploration(initial=wealth, wealth=wealth),
            permutations=permutations,
            tolerances=tuple(tolerances),
            reuse=reuse,
        )

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A nested mapping in which fractions are written as ``"p/q"``
            strings; `reuse` appears only when set.
        """
        record: dict[str, Any] = {
            "confirmation": {"alpha_confirm": str(self.confirmation.alpha)},
            "exploration": {
                "initial": str(self.exploration.initial),
                "wealth": str(self.exploration.wealth),
            },
            "permutations": self.permutations,
            "tolerances": [t.encode() for t in self.tolerances],
        }
        if self.reuse is not None:
            record["reuse"] = self.reuse.encode()
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a budget exactly, rejecting unknown or missing fields.

        Args:
            record: A mapping as written by `encode`; `reuse` may be
                absent.

        Returns:
            The budget described by the record.

        Raises:
            ValueError: If the record or its confirmation, exploration or
                reuse part has unexpected or missing fields.
        """
        record = qualification.Stored(kind=cls).require(
            {"reuse": None, **record}
        )
        confirmation = record["confirmation"]
        exploration = record["exploration"]
        names = {"alpha_confirm"}
        if set(confirmation) != names:
            raise errors.InputError("unexpected or missing confirmation fields")
        if set(exploration) != {"initial", "wealth"}:
            raise errors.InputError("unexpected or missing exploration fields")
        return cls(
            confirmation=Confirmation(
                alpha=Amount(name="alpha_confirm").parse(
                    confirmation["alpha_confirm"]
                )
            ),
            exploration=Exploration(
                initial=Amount(name="initial").parse(exploration["initial"]),
                wealth=Amount(name="wealth").parse(exploration["wealth"]),
            ),
            permutations=record["permutations"],
            tolerances=tuple(
                Tolerance.decode(item) for item in record["tolerances"]
            ),
            reuse=(
                None
                if record["reuse"] is None
                else Reuse.decode(record["reuse"])
            ),
        )

    @property
    def remaining(self) -> float:
        """The exploration wealth still unspent, as a float."""
        return float(self.exploration.wealth)

    def spend(self, amount: Number) -> Self:
        """Spends exploration wealth and returns the new budget.

        Args:
            amount: Wealth to spend, at least 0.

        Returns:
            A budget with the amount deducted; this one is not modified. Its
            confirmation budget is the same object.

        Raises:
            InputError: If `amount` is negative or not a finite number.
            ExhaustedError: If `amount` exceeds the remaining wealth.
        """
        cost = Amount(name="amount").exact(amount)
        if cost < 0:
            raise errors.InputError("amount must be non-negative")
        left = self.exploration.wealth
        if cost > left:
            raise ExhaustedError(
                f"amount {float(cost):.6g} exceeds "
                f"remaining wealth {float(left):.6g}"
            )
        return dataclasses.replace(
            self,
            exploration=Exploration(
                initial=self.exploration.initial, wealth=left - cost
            ),
        )

    def apportion(self, weights: Mapping[str, Number]) -> dict[str, Self]:
        """Divides the budget among hypothesis families by weight.

        The confirmation levels of the parts sum exactly to the original
        level, and so do the initial and remaining wealth.

        Args:
            weights: Positive weight per family name.

        Returns:
            One budget per family, in the order of `weights`.

        Raises:
            InputError: If `weights` is empty, a name is blank or a weight is
                not a positive finite number.
        """
        if not weights:
            raise errors.InputError("weights must not be empty")
        shares: dict[str, Fraction] = {}
        for name, weight in weights.items():
            qualification.Field(name="family name").require(name)
            value = Amount(name=f"weight[{name}]").exact(weight)
            if value <= 0:
                raise errors.InputError(f"weight[{name}] must be positive")
            shares[name] = value
        total = sum(shares.values(), Fraction(0))
        parts = {}
        for name, weight in shares.items():
            share = weight / total
            parts[name] = dataclasses.replace(
                self,
                confirmation=Confirmation(
                    alpha=self.confirmation.alpha * share
                ),
                exploration=Exploration(
                    initial=self.exploration.initial * share,
                    wealth=self.exploration.wealth * share,
                ),
            )
        return parts

    def allot(self, survivors: int, rule: Correction) -> float:
        """Returns the smallest per-hypothesis level for `survivors`.

        This is the rank-1 threshold of the step rule, so a hypothesis with a
        p-value at or below it is rejected whatever the others are:
        `alpha / n` for Bonferroni, Holm and Benjamini-Hochberg, and
        `alpha / (n * H_n)` for Benjamini-Yekutieli.
        The full rank-dependent thresholds belong to the ledger. With no
        survivors there is nothing to correct and the whole level is
        returned.

        Args:
            survivors: Hypotheses that survived exploration.
            rule: Multiplicity rule for the confirmation test.

        Returns:
            A level in (0, alpha_confirm].

        Raises:
            InputError: If `survivors` is not a non-negative integer or
                `rule` is not a `Correction`.
        """
        qualification.Field(name="n_survivors").count(survivors)
        if not isinstance(rule, Correction):
            raise errors.InputError("rule must be a Correction")
        alpha = self.confirmation.alpha
        if survivors == 0:
            return float(alpha)
        if rule is Correction.BY:
            return float(alpha) / (survivors * Correction.harmonic(survivors))
        return float(alpha / survivors)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """Levels for sequential promote and rollback decisions.

    It sits beside the `Alpha` and shares no arithmetic with it: the
    promotion levels are spent by started experiments, and each promoted
    champion gets the whole rollback level for its own monitoring lifetime.
    Promotion levels follow the discount-only rule (valid by the union bound
    over experiments): experiment ``j`` is assigned
    ``promotion * gamma_j``. A level is spent when the experiment starts,
    whether or not it ends in a promotion. The record is stored at schema
    version 2, the one version it loads.

    Attributes:
        promotion: Total level (alpha) for false promotions, in (0, 1).
        rollback: Level (alpha) of each champion's rollback monitor, in
            (0, 1).
        horizon: Number of experiments the discount sequence covers, or None
            for the open-ended sequence ``gamma_j = 1 / (j (j + 1))``.
        assigned: ``(experiment_id, level)`` in assignment order.
        monitored: Champions whose rollback monitor has been started.
    """

    current: ClassVar[int] = 2

    promotion: Fraction
    rollback: Fraction
    horizon: int | None = None
    assigned: tuple[tuple[str, Fraction], ...] = ()
    monitored: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates the state, including that no level was overspent.

        Raises:
            ValueError: If a level is outside (0, 1), an experiment id or
                champion appears twice, an assigned level is not positive,
                or the assigned levels exceed `promotion`. An invalid
                `horizon` is refused by the `qualification` check with a
                `ValueError`.
        """
        for name in ("promotion", "rollback"):
            if not 0 < getattr(self, name) < 1:
                raise errors.InputError(
                    f"{name} must be strictly between 0 and 1"
                )
        if self.horizon is not None:
            qualification.Field(name="horizon").count(self.horizon, minimum=1)
        ids = [pair[0] for pair in self.assigned]
        if len(set(ids)) != len(ids):
            raise errors.InputError("duplicate experiment id in assigned")
        if any(pair[1] <= 0 for pair in self.assigned):
            raise errors.InputError("assigned levels must be positive")
        if self.spent > self.promotion:
            raise errors.InputError("assigned levels exceed promotion")
        if len(set(self.monitored)) != len(self.monitored):
            raise errors.InputError("duplicate champion in monitored")

    @classmethod
    def create(
        cls,
        promotion: Number,
        rollback: Number,
        horizon: int | None = None,
    ) -> Self:
        """Builds a fresh budget from plain numbers (floats read exactly).

        Args:
            promotion: Total level for false promotions, in (0, 1).
            rollback: Level of each champion's rollback monitor, in (0, 1).
            horizon: Number of experiments the discount sequence covers, or
                None for the open-ended sequence.

        Returns:
            A budget with no level assigned and no champion monitored. A
            level outside (0, 1), a non-finite number or an invalid horizon
            raises a `ValueError` from `Amount.exact` or the constructor.
        """
        return cls(
            promotion=Amount(name="promotion").exact(promotion),
            rollback=Amount(name="rollback").exact(rollback),
            horizon=horizon,
        )

    @property
    def spent(self) -> Fraction:
        """The sum of the assigned promotion levels."""
        return sum((pair[1] for pair in self.assigned), Fraction(0))

    @property
    def remaining(self) -> Fraction:
        """The promotion level not yet assigned."""
        return self.promotion - self.spent

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping with its `schema_version`, in which fractions are
            written as ``"p/q"`` strings and the assignments as
            ``[experiment_id, level]`` pairs.
        """
        return {
            records.KEY: self.current,
            "promotion": str(self.promotion),
            "rollback": str(self.rollback),
            "horizon": self.horizon,
            "assigned": [[name, str(level)] for name, level in self.assigned],
            "monitored": list(self.monitored),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the budget exactly, rejecting unknown or missing fields.

        Args:
            record: A mapping as written by `encode`, of any schema
                version.

        Returns:
            The budget described by the record. An unknown or missing
            field, an invalid fraction, a newer schema version or an
            overspent state raises a `ValueError` from `require`,
            `Amount.parse` or the constructor.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            promotion=Amount(name="promotion").parse(record["promotion"]),
            rollback=Amount(name="rollback").parse(record["rollback"]),
            horizon=record["horizon"],
            assigned=tuple(
                (str(name), Amount(name="level").parse(level))
                for name, level in record["assigned"]
            ),
            monitored=tuple(str(name) for name in record["monitored"]),
        )

    @staticmethod
    def gammas(index: int, horizon: int | None) -> Fraction:
        """Computes `gamma_index` of the discount sequence.

        With no horizon ``gamma_j = 1 / (j (j + 1))``, which sums to less
        than one for every finite count. With an integer ``H`` it is
        ``1 / H`` up to ``H`` and zero afterwards. An `index` or `horizon`
        that is not an integer of at least 1 is refused with a `ValueError`
        by `qualification.Field.count`.

        Args:
            index: Position ``j`` in the sequence, at least 1.
            horizon: ``H``, at least 1, or None for the open-ended sequence.

        Returns:
            The weight ``gamma_j`` as an exact fraction.
        """
        qualification.Field(name="index").count(index, minimum=1)
        if horizon is None:
            return Fraction(1, index * (index + 1))
        qualification.Field(name="horizon").count(horizon, minimum=1)
        return Fraction(1, horizon) if index <= horizon else Fraction(0)

    def enroll(
        self, experiment: str, level: Number | None = None
    ) -> tuple[Self, Fraction]:
        """Assigns a promotion level to an experiment before it has traffic.

        Args:
            experiment: A new, non-blank experiment identifier.
            level: An explicit level; by default ``promotion * gamma_j`` for
                the next index ``j``.

        Returns:
            The new budget (this one is not modified) and the level assigned.

        Raises:
            InputError: If the id is blank or already used, or the level is
                not positive.
            ExhaustedError: If the level would take the total past
                `promotion`, or the horizon is used up.
        """
        qualification.Field(name="experiment_id").require(experiment)
        if any(pair[0] == experiment for pair in self.assigned):
            raise errors.InputError(
                f"experiment {experiment} already has a level"
            )
        if level is None:
            gamma = self.gammas(len(self.assigned) + 1, self.horizon)
            chosen = self.promotion * gamma
            if chosen == 0:
                raise ExhaustedError("the experiment horizon is used up")
        else:
            chosen = Amount(name="level").exact(level)
            if chosen <= 0:
                raise errors.InputError("level must be positive")
        if chosen > self.remaining:
            raise ExhaustedError(
                f"level {float(chosen):.6g} exceeds the remaining promotion "
                f"level {float(self.remaining):.6g}"
            )
        logger.debug("assigned level %s to experiment %s", chosen, experiment)
        return (
            dataclasses.replace(
                self, assigned=(*self.assigned, (experiment, chosen))
            ),
            chosen,
        )

    def watch(self, champion: str) -> tuple[Self, Fraction]:
        """Starts the rollback monitor of a promoted champion.

        The rollback level is per champion and is not shared, so starting
        the monitor never reduces the promotion budget. A champion is
        monitored once.

        Args:
            champion: Identifier of the promoted champion.

        Returns:
            The new budget (this one is not modified) with the champion
            recorded as monitored, and the rollback level that champion's
            monitor may spend.

        Raises:
            InputError: If the id is blank or already monitored.
        """
        qualification.Field(name="champion_id").require(champion)
        if champion in self.monitored:
            raise errors.InputError(f"champion {champion} is already monitored")
        return (
            dataclasses.replace(self, monitored=(*self.monitored, champion)),
            self.rollback,
        )
