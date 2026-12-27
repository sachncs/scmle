"""The parts of a charter: estimand, decision rows, set sizes, choices."""

from collections.abc import Mapping
import dataclasses
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import scmle.assurance.charter.causal
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

FORMAT_VERSION = 12
ESTIMAND_KINDS = ("predictive", "causal")
MAX_CONFIRMATION_FRACTION = 0.5


NEW_ENTITY = "new_entity"
KNOWN_ENTITY_FUTURE = "known_entity_future"
UNITS_OF_PREDICTION = (NEW_ENTITY, KNOWN_ENTITY_FUTURE)


class Edict(enum.StrEnum):
    """Closed set of actions a check may trigger."""

    DROP_COLUMN = "drop_column"
    QUARANTINE_COLUMN = "quarantine_column"
    REWEIGHT = "reweight"
    SWITCH_SPLIT = "switch_split"
    BLOCK_RUN = "block_run"
    DOWNGRADE_TIER = "downgrade_tier"
    REFUSE_CLAIM = "refuse_claim"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """An event after the start that affects the target, and its strategy.

    Attributes:
        event: What happens (for example "account closed").
        strategy: How it is handled (censor, exclude, treat as outcome, ...).
    """

    current: ClassVar[int] = 1

    event: str
    strategy: str

    def __post_init__(self) -> None:
        """Validates the record.

        A blank `event` or `strategy` raises `ValueError` (from
        `qualification.Field.require`).
        """
        qualification.Field(name="event").require(self.event)
        qualification.Field(name="strategy").require(self.strategy)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the event from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt event.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimand:
    """What the analysis estimates, in terms of the ICH E9 addendum.

    Attributes:
        kind: `predictive` or `causal`; selects the admissibility rule.
        population: Who or what the claim is about.
        target: The variable, with its measurement window.
        moment: When a prediction is issued (the as-of rule).
        intercurrent: Intercurrent events and the strategy for each (at least
            one; declare "none" with strategy "not applicable" if there are
            none).
        summary: How the target is summarised (for example "ROC AUC").
        causal: The causal block (format 4); None for a predictive estimand
            and for every charter written before format 4, which serialise
            and hash as they did.
    """

    current: ClassVar[int] = 2

    kind: str
    population: str
    target: str
    moment: str
    intercurrent: tuple[Event, ...]
    summary: str
    causal: scmle.assurance.charter.causal.Question | None = None

    def __post_init__(self) -> None:
        """Validates the estimand.

        Raises:
            ValueError: If `kind` is not in `ESTIMAND_KINDS`, `population`,
                `target`, `moment` or `summary` is blank, `intercurrent` is
                not a tuple or is empty, or a causal block is given and
                `kind` is not `causal`.
        """
        if self.kind not in ESTIMAND_KINDS:
            raise errors.InputError(f"kind must be one of {ESTIMAND_KINDS}")
        qualification.Field(name="population").require(self.population)
        qualification.Field(name="target").require(self.target)
        qualification.Field(name="moment").require(self.moment)
        qualification.Field(name="summary").require(self.summary)
        qualification.Field(name="intercurrent").tupled(self.intercurrent)
        if not self.intercurrent:
            raise errors.InputError(
                "intercurrent must not be empty: state a strategy "
                "for each event, or declare 'none' as not applicable"
            )
        if self.causal is not None and self.kind != "causal":
            raise errors.InputError("a causal block needs kind='causal'")

    def encode(self) -> dict[str, Any]:
        """Serializes the estimand.

        Returns:
            A JSON-ready dict of the fields, with `intercurrent` as a list of
            dicts. `causal` is included, as a dict, only when set.
        """
        record: dict[str, Any] = {
            "kind": self.kind,
            "population": self.population,
            "target": self.target,
            "moment": self.moment,
            "intercurrent": [e.encode() for e in self.intercurrent],
            "summary": self.summary,
        }
        if self.causal is not None:
            record["causal"] = self.causal.encode()
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the estimand from a dict.

        `causal` may be absent and then defaults to None. Other missing
        fields, and keys that are not fields, are rejected with the
        `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt estimand.
        """
        record = qualification.Stored(kind=cls).require(
            {
                "causal": None,
                **records.Version(cls.current, cls.__name__).load(record),
            }
        )
        block = record["causal"]
        return cls(
            kind=record["kind"],
            population=record["population"],
            target=record["target"],
            moment=record["moment"],
            intercurrent=tuple(Event.decode(e) for e in record["intercurrent"]),
            summary=record["summary"],
            causal=(
                None
                if block is None
                else scmle.assurance.charter.causal.Question.decode(block)
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trigger:
    """Binds one check to the action its outcome triggers.

    Attributes:
        check: The check.
        trigger: A test outcome at the budgeted level (not a raw threshold).
        action: What happens when the trigger fires.
        certificate: The detector certificate that licenses gating
            (required for every gating check; see the charter lint).
    """

    current: ClassVar[int] = 2

    check: str
    trigger: str
    action: Edict
    certificate: str = ""

    def __post_init__(self) -> None:
        """Validates the row.

        Raises:
            ValueError: If `check` or `trigger` is blank, or `action` is
                not an `Edict`.
        """
        qualification.Field(name="check").require(self.check)
        qualification.Field(name="trigger").require(self.trigger)
        if not isinstance(self.action, Edict):
            raise errors.InputError("action must be an Edict")

    def encode(self) -> dict[str, Any]:
        """Serializes the row.

        Returns:
            A JSON-ready dict of the fields, with `action` as its string
            value.
        """
        return {
            "check": self.check,
            "trigger": self.trigger,
            "action": self.action.value,
            "certificate": self.certificate,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the row from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`; an `action`
        that is not an `Edict` value also raises `ValueError`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt row.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            check=record["check"],
            trigger=record["trigger"],
            action=Edict(record["action"]),
            certificate=record["certificate"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sizes:
    """How the development rows are divided.

    Attributes:
        confirmation: Share of development rows carved out as the
            confirmation set `C`, in (0, 0.5].
        embargo: Rows dropped around temporal confirmation blocks so serial
            dependence cannot cross the boundary.
    """

    current: ClassVar[int] = 2

    confirmation: float
    embargo: int = 0

    def __post_init__(self) -> None:
        """Validates the sizes.

        Raises:
            ValueError: If `confirmation` is not finite or is outside (0,
                `MAX_CONFIRMATION_FRACTION`], or `embargo` is not a
                non-negative integer.
        """
        fraction = qualification.Field(name="confirmation").finite(
            self.confirmation
        )
        if not 0 < fraction <= MAX_CONFIRMATION_FRACTION:
            raise errors.InputError(
                "confirmation must be in (0, "
                f"{MAX_CONFIRMATION_FRACTION}] so exploration keeps a majority"
            )
        qualification.Field(name="embargo").count(self.embargo)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the sizes from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt sizes.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Choice:
    """A defensible analysis choice declared before exploration.

    Attributes:
        name: The choice (for example "imputation").
        options: The defensible options.
        default: The option used in the primary analysis.
    """

    current: ClassVar[int] = 1

    name: str
    options: tuple[str, ...]
    default: str

    def __post_init__(self) -> None:
        """Validates the choice.

        Raises:
            ValueError: If `name` is blank, `options` is not a tuple, is
                empty or has a repeat, or `default` is not one of the
                options.
        """
        qualification.Field(name="name").require(self.name)
        qualification.Field(name="options").tupled(self.options)
        if not self.options or len(set(self.options)) != len(self.options):
            raise errors.InputError("options must be non-empty and distinct")
        if self.default not in self.options:
            raise errors.InputError("default must be one of the options")

    def encode(self) -> dict[str, Any]:
        """Serializes the choice.

        Returns:
            A JSON-ready dict of the fields, with `options` as a list.
        """
        return {
            "name": self.name,
            "options": list(self.options),
            "default": self.default,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the choice from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt choice.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            name=record["name"],
            options=tuple(record["options"]),
            default=record["default"],
        )
