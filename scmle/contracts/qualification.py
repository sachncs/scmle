"""Records for statistical data qualification.

A `Check` is one test or estimator with its null, statistic, evidence and
decision. A `Claim` is a finding tested on the confirmation set. A
`Certificate` records the measured operating characteristics of a detector on
planted defects. Every record carries an evidence `Tier`, and only a record
tied to the confirmation set may be `confirmed`.
"""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import datetime
import enum
import logging
import math
from typing import Any
from typing import ClassVar
from typing import NoReturn
from typing import Self

from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

SeedPath = tuple[str | int, ...]
DEFAULT_CONFIDENCE = 0.95
INTERVAL_LENGTH = 2


class Tier(enum.StrEnum):
    """How strongly a result is supported."""

    CONFIRMED = "confirmed"
    ATTESTED = "attested"
    UNVERIFIED = "unverified"


class Decision(enum.StrEnum):
    """Action a check triggers."""

    PASS = "pass"  # noqa: S105 -- check outcome, not a credential # nosec B105
    WARN = "warn"
    QUARANTINE = "quarantine"
    BLOCK = "block"


class Subset(enum.StrEnum):
    """Which data set a check read."""

    EXPLORATION = "X"
    CONFIRMATION = "C"
    FORWARD = "F"
    ALL = "all"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Field:
    """Checks the value of one named contract field.

    Every check raises an error naming the field, so a record that fails
    validation says which of its fields is wrong.

    Attributes:
        name: The field name, or a path such as `method.parameters[0]`.
    """

    name: str

    def fail(self, error: errors.ScmleError) -> NoReturn:
        """Logs a refused field value and raises the error.

        Args:
            error: The error to raise.

        Raises:
            ScmleError: Always, the error given.
        """
        logger.debug("field %s refused", self.name)
        raise error

    def require(self, value: str) -> str:
        """Returns non-empty, trimmed text.

        Args:
            value: The text to check.

        Returns:
            `value` with surrounding whitespace removed.

        Raises:
            InputError: If the trimmed text is empty.
        """
        result = value.strip()
        if not result:
            self.fail(errors.InputError(f"{self.name} must not be empty"))
        return result

    def blanks(self, values: tuple[str, ...]) -> None:
        """Checks that no value of a text collection is blank.

        Args:
            values: The values to check.

        Raises:
            InputError: If any value is blank.
        """
        if any(not value.strip() for value in values):
            self.fail(
                errors.InputError(f"{self.name} must not contain empty values")
            )

    def native(self, value: Any) -> object:
        """Validates and normalizes a JSON-native value.

        Only JSON-native values are accepted. In particular, non-finite
        floats, non-string object keys, NumPy scalars, and arbitrary objects
        are rejected instead of being silently stringified into evidence.

        Args:
            value: Candidate JSON value.

        Returns:
            A JSON-native value containing only dictionaries and lists.

        Raises:
            KindError: If the value is not JSON-native.
            InputError: If a float is not finite.
        """
        if value is None or type(value) is bool or type(value) is int:
            return value
        if type(value) is float:
            if not math.isfinite(value):
                self.fail(
                    errors.InputError(
                        f"{self.name} contains a non-finite float"
                    )
                )
            return value
        if type(value) is str:
            return value
        if isinstance(value, (list, tuple)):
            return [
                Field(name=f"{self.name}[{index}]").native(item)
                for index, item in enumerate(value)
            ]
        if isinstance(value, Mapping):
            normalized: dict[str, object] = {}
            for key, item in value.items():
                if type(key) is not str:
                    self.fail(
                        errors.KindError(
                            f"{self.name} has a non-string key: {key!r}"
                        )
                    )
                normalized[key] = Field(name=f"{self.name}.{key}").native(item)
            return normalized
        logger.debug("field %s is not JSON-native", self.name)
        raise errors.KindError(
            f"{self.name} must contain only JSON-native values, got "
            f"{type(value).__name__}"
        )

    def instant(self, value: str) -> str:
        """Validates an aware ISO-8601 timestamp without changing its text.

        Args:
            value: The timestamp text.

        Returns:
            `value`, unchanged.

        Raises:
            InputError: If the text is empty, not ISO-8601, or has no
                timezone.
        """
        self.require(value)
        try:
            parsed = datetime.datetime.fromisoformat(value)
        except ValueError as error:
            logger.debug("field %s is not ISO-8601", self.name, exc_info=True)
            raise errors.InputError(f"{self.name} must be ISO-8601") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            self.fail(
                errors.InputError(
                    f"{self.name} must include timezone information"
                )
            )
        return value

    def moment(self, value: str) -> datetime.datetime:
        """Parses an offset-aware ISO-8601 timestamp.

        Args:
            value: The timestamp; a trailing ``Z`` means UTC.

        Returns:
            The timestamp as a timezone-aware datetime.

        Raises:
            ValueError: If the timestamp is malformed (raised by
                `datetime.fromisoformat`).
            InputError: If the timestamp has no timezone.
        """
        timestamp = datetime.datetime.fromisoformat(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            self.fail(
                errors.InputError(
                    f"{self.name} must include timezone information"
                )
            )
        return timestamp

    def finite(self, value: Any) -> float:
        """Returns `value` as a float, requiring a finite real number.

        Args:
            value: The value to check.

        Returns:
            The value as a float.

        Raises:
            InputError: If the value is a bool, not an int or float, or not
                finite.
        """
        if isinstance(value, bool) or not isinstance(value, int | float):
            self.fail(errors.InputError(f"{self.name} must be a finite number"))
        number = float(value)
        if not math.isfinite(number):
            self.fail(errors.InputError(f"{self.name} must be a finite number"))
        return number

    def positive(self, value: Any) -> float:
        """Returns `value` as a float, requiring it finite and above zero.

        Args:
            value: The candidate number.

        Returns:
            `value` as a float.

        Raises:
            InputError: If `value` is not a finite int or float (a bool is
                rejected) or is not greater than 0.
        """
        number = self.finite(value)
        if number <= 0:
            self.fail(errors.InputError(f"{self.name} must be greater than 0"))
        return number

    def texts(self, values: Iterable[Any]) -> tuple[str, ...]:
        """Converts values to text and requires each to be non-blank.

        Args:
            values: The items; each is converted with `str`.

        Returns:
            The stripped strings, in the order of `values`.

        Raises:
            InputError: If a value is blank (from `require`).
        """
        return tuple(self.require(str(v)) for v in values)

    def probability(self, value: Any) -> float:
        """Returns `value` as a float in [0, 1].

        Args:
            value: The value to check.

        Returns:
            The value as a float.

        Raises:
            InputError: If the value is not a finite number within [0, 1].
        """
        number = self.finite(value)
        if not 0.0 <= number <= 1.0:
            self.fail(errors.InputError(f"{self.name} must be within [0, 1]"))
        return number

    def count(self, value: Any, minimum: int = 0) -> int:
        """Returns `value` as an integer of at least `minimum`.

        Args:
            value: The value to check.
            minimum: The smallest accepted value.

        Returns:
            The value, unchanged.

        Raises:
            InputError: If the value is not an integer (a bool does not
                count) or is below the minimum.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            self.fail(errors.InputError(f"{self.name} must be an integer"))
        if value < minimum:
            label = "non-negative" if minimum == 0 else f"at least {minimum}"
            self.fail(errors.InputError(f"{self.name} must be {label}"))
        return value

    def tupled(self, value: Any) -> None:
        """Requires a tuple so that records compare equal after a round trip.

        Args:
            value: The value to check.

        Raises:
            InputError: If the value is not a tuple.
        """
        if not isinstance(value, tuple):
            self.fail(errors.InputError(f"{self.name} must be a tuple"))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stored:
    """The stored layout of one dataclass record kind.

    Attributes:
        kind: The dataclass whose fields a stored record must hold; its
            `current` version, if it has one, is the only stored
            `schema_version` it accepts.
    """

    kind: type

    def require(self, record: Mapping[str, Any]) -> records.Layout:
        """Checks `record`'s version and requires it to hold the kind's fields.

        Args:
            record: The mapping to check.

        Returns:
            The record (without its version key, when the kind is versioned).

        Raises:
            InputError: If the record has a field the kind lacks or lacks one
                it has, or its schema version is unsupported.
        """
        current = getattr(self.kind, "current", None)
        if current is None:
            layout = dict(record)
        else:
            layout = records.Version(current, self.kind.__name__).strip(record)
        names = {field.name for field in dataclasses.fields(self.kind)}
        unexpected = sorted(set(layout) - names)
        missing = sorted(names - set(layout))
        if unexpected:
            logger.debug(
                "%s record has %d unexpected fields",
                self.kind.__name__,
                len(unexpected),
            )
            raise errors.InputError(f"unexpected field(s): {unexpected}")
        if missing:
            logger.debug(
                "%s record lacks %d fields", self.kind.__name__, len(missing)
            )
            raise errors.InputError(f"missing field(s): {missing}")
        return layout


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """One statistical test or estimator and its decision.

    Attributes:
        identifier: Stable identifier of the check.
        null: The null hypothesis being tested, in words.
        statistic: Test statistic or estimate.
        p_value: Probability under the null, when the check is a test.
        interval: Confidence interval, when the check is an estimator.
        effect: Effect size on a scale stated by the check.
        n: Rows the check used.
        decision: Action the result triggers.
        subset: Data set the check read.
        seeds: (run seed, component name, index) of its random stream.
        tier: Evidence tier. `confirmed` requires the confirmation set.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    identifier: str
    null: str
    statistic: float
    p_value: float | None
    interval: tuple[float, float] | None
    effect: float
    n: int
    decision: Decision
    subset: Subset
    seeds: SeedPath
    tier: Tier

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If an identity is blank, the statistic or effect is
                not a finite number, `n` is not a non-negative integer, the
                p-value is not within [0, 1], the interval is not a pair of
                finite numbers in a tuple with low <= high, neither a p-value
                nor an interval is given, the seed path is not a tuple, a
                decision, set or tier has the wrong type, or the confirmed
                tier is not on the confirmation set.
        """
        Field(name="identifier").require(self.identifier)
        Field(name="null").require(self.null)
        Field(name="statistic").finite(self.statistic)
        Field(name="effect").finite(self.effect)
        Field(name="n").count(self.n)
        if self.p_value is not None:
            Field(name="p_value").probability(self.p_value)
        if self.interval is not None:
            Field(name="interval").tupled(self.interval)
            if len(self.interval) != INTERVAL_LENGTH:
                logger.debug("interval must hold (low, high)")
                raise errors.InputError("interval must hold (low, high)")
            low = Field(name="interval").finite(self.interval[0])
            high = Field(name="interval").finite(self.interval[1])
            if low > high:
                logger.debug("interval must satisfy low <= high")
                raise errors.InputError("interval must satisfy low <= high")
        if self.p_value is None and self.interval is None:
            logger.debug("a check needs a p_value or interval")
            raise errors.InputError("a check needs a p_value or interval")
        Field(name="seeds").tupled(self.seeds)
        for decision, kind in (
            (self.decision, Decision),
            (self.subset, Subset),
            (self.tier, Tier),
        ):
            if not isinstance(decision, kind):
                logger.debug("expected a %s", kind.__name__)
                raise errors.InputError(f"expected a {kind.__name__}")
        on_confirmation = self.subset is Subset.CONFIRMATION
        if self.tier is Tier.CONFIRMED and not on_confirmation:
            logger.debug("confirmed tier requires the confirmation set 'C'")
            raise errors.InputError(
                "confirmed tier requires the confirmation set 'C'"
            )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            The check's fields as a dict, with enums as their values and
            sequences as lists.
        """
        return {
            "schema_version": self.current,
            "identifier": self.identifier,
            "null": self.null,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "interval": None if self.interval is None else list(self.interval),
            "effect": self.effect,
            "n": self.n,
            "decision": self.decision.value,
            "subset": self.subset.value,
            "seeds": list(self.seeds),
            "tier": self.tier.value,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a check, rejecting unknown or missing fields.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version.

        Returns:
            The check.
        """
        record = Stored(kind=cls).require(record)
        interval = record["interval"]
        return cls(
            identifier=record["identifier"],
            null=record["null"],
            statistic=record["statistic"],
            p_value=record["p_value"],
            interval=None if interval is None else tuple(interval),
            effect=record["effect"],
            n=record["n"],
            decision=Decision(record["decision"]),
            subset=Subset(record["subset"]),
            seeds=tuple(record["seeds"]),
            tier=Tier(record["tier"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Claim:
    """A finding that survived exploration and was tested on `C`.

    Attributes:
        identifier: Stable identifier of the claim.
        statement: The finding, in words.
        checks: Ids of the checks that support it.
        adjusted_p_value: Multiplicity-adjusted p-value from confirmation.
        effect: Confirmed effect size.
        tier: Evidence tier. `confirmed` needs an adjusted p-value.
        assumptions: Assumptions the guarantee depends on.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    identifier: str
    statement: str
    checks: tuple[str, ...]
    adjusted_p_value: float | None
    effect: float
    tier: Tier
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If the id or statement is blank, `checks` or
                `assumptions` is not a tuple, there are no check ids or one is
                blank, the adjusted p-value is not within [0, 1], the effect
                is not a finite number, the tier has the wrong type, or a
                confirmed claim has no adjusted p-value.
        """
        Field(name="identifier").require(self.identifier)
        Field(name="statement").require(self.statement)
        Field(name="checks").tupled(self.checks)
        Field(name="assumptions").tupled(self.assumptions)
        if not self.checks:
            logger.debug("checks must not be empty")
            raise errors.InputError("checks must not be empty")
        for check in self.checks:
            Field(name="checks").require(check)
        if self.adjusted_p_value is not None:
            Field(name="adjusted_p_value").probability(self.adjusted_p_value)
        Field(name="effect").finite(self.effect)
        if not isinstance(self.tier, Tier):
            logger.debug("expected a Tier")
            raise errors.InputError("expected a Tier")
        if self.tier is Tier.CONFIRMED and self.adjusted_p_value is None:
            logger.debug("confirmed claims need an adjusted_p_value")
            raise errors.InputError("confirmed claims need an adjusted_p_value")

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            The claim's fields as a dict, with sequences as lists and the tier
            as its value.
        """
        return {
            "schema_version": self.current,
            "identifier": self.identifier,
            "statement": self.statement,
            "checks": list(self.checks),
            "adjusted_p_value": self.adjusted_p_value,
            "effect": self.effect,
            "tier": self.tier.value,
            "assumptions": list(self.assumptions),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a claim, rejecting unknown or missing fields.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version.

        Returns:
            The claim.
        """
        record = Stored(kind=cls).require(record)
        return cls(
            identifier=record["identifier"],
            statement=record["statement"],
            checks=tuple(record["checks"]),
            adjusted_p_value=record["adjusted_p_value"],
            effect=record["effect"],
            tier=Tier(record["tier"]),
            assumptions=tuple(record["assumptions"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Certificate:
    """Measured operating characteristics of a detector.

    The detector ran on `planted` known defects and on `clean` rows
    without defects. Plants are synthetic, so recall is optimistic; the
    Wilson lower bound states how well the count supports it.

    Attributes:
        detector: Id of the detector that was measured.
        defect: Kind of defect planted.
        planted: Number of planted defects.
        detected: Planted defects the detector found.
        clean: Rows in the clean copy.
        alarms: Clean rows the detector flagged (false alarms).
        seeds: (run seed, component name, index) of the injection.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    detector: str
    defect: str
    planted: int
    detected: int
    clean: int
    alarms: int
    seeds: SeedPath

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If an identity is blank, a count is not an integer,
                the planted or clean-row count is below one, the detected or
                false-alarm count is negative, the detected count exceeds the
                planted count, the alarms exceed the clean rows, or the
                seed path is not a tuple.
        """
        Field(name="detector").require(self.detector)
        Field(name="defect").require(self.defect)
        Field(name="planted").count(self.planted, minimum=1)
        Field(name="detected").count(self.detected)
        if self.detected > self.planted:
            logger.debug("detected must be between 0 and planted")
            raise errors.InputError("detected must be between 0 and planted")
        Field(name="clean").count(self.clean, minimum=1)
        Field(name="alarms").count(self.alarms)
        if self.alarms > self.clean:
            logger.debug("alarms must be between 0 and clean")
            raise errors.InputError("alarms must be between 0 and clean")
        Field(name="seeds").tupled(self.seeds)

    @property
    def recall(self) -> float:
        """Share of planted defects that were found."""
        return self.detected / self.planted

    @property
    def fallout(self) -> float:
        """Share of clean rows that were flagged."""
        return self.alarms / self.clean

    def bound(self, confidence: float = DEFAULT_CONFIDENCE) -> float:
        """Returns the lower end of the two-sided Wilson interval for recall.

        Args:
            confidence: Level of the two-sided interval, in (0, 1).

        Returns:
            A value in [0, recall].

        Raises:
            ValueError: If `confidence` is outside (0, 1).
        """
        if not 0.0 < confidence < 1.0:
            logger.debug("confidence must be within (0, 1)")
            raise errors.InputError("confidence must be within (0, 1)")
        z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
        n = self.planted
        p = self.recall
        scale = 1.0 + z * z / n
        centre = (p + z * z / (2.0 * n)) / scale
        half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / scale
        return max(0.0, centre - half)

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            The certificate's fields as a dict, with the seed path as a list.
        """
        return {
            "schema_version": self.current,
            "detector": self.detector,
            "defect": self.defect,
            "planted": self.planted,
            "detected": self.detected,
            "clean": self.clean,
            "alarms": self.alarms,
            "seeds": list(self.seeds),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a certificate, rejecting unknown or missing fields.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version.

        Returns:
            The certificate.
        """
        record = Stored(kind=cls).require(record)
        return cls(
            detector=record["detector"],
            defect=record["defect"],
            planted=record["planted"],
            detected=record["detected"],
            clean=record["clean"],
            alarms=record["alarms"],
            seeds=tuple(record["seeds"]),
        )
