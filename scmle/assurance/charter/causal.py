"""The causal block of a charter estimand (charter format 4).

A `kind="causal"` estimand may carry a `Question`: the treatment, the
outcome, the estimand, the design columns, the assumptions the analyst
attests, the priority order of strategies, the pre-registered negative
controls and the sensitivity benchmark. The identification step reads this
block and nothing else to choose a strategy, so the choice is a function of
the charter and never of the outcome values.

Versioning. An estimand without the block serialises exactly as before (the
key is omitted), so every charter signed under format 1 to 3 keeps its hash
and its signature and loads unchanged. The block's own later fields
(`subgroups`, `attestors`, `attestations`, format 9) are omitted from the
record when empty, so a format 4 causal charter keeps its hash and signature
too.
"""

import abc
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

CAUSAL_ESTIMANDS = ("ATE", "ATT", "LATE", "ATT_DID", "ATT_SC", "LATE_RD")
UNCONFOUNDEDNESS_PREFIX = "unconfoundedness_given:"
MAX_TRIM_EXCLUSIVE = 0.5
FIXED_ASSUMPTIONS = (
    "positivity",
    "no_interference",
    "randomized_assignment",
    "parallel_trends",
    "no_anticipation",
    "instrument_relevance",
    "exclusion",
    "independence",
    "monotonicity",
    "continuity_at_cutoff",
    "no_manipulation",
    "synthetic_hull",
)
BENCHMARKS = ("strongest_observed", "fixed")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Control(abc.ABC):
    """A variable the treatment cannot affect that shares the confounding.

    Each kind is a subclass (`Outcome`, `Exposure`) that names its stored
    `kind` and registers itself in `kinds`; `decode` rebuilds the subclass
    the stored kind names. An identification strategy runs a control
    through `falsify` and `caveat`, which call the strategy's hook for the
    kind, so no strategy branches on the kind's name.

    Attributes:
        kinds: Every kind, by its stored name, filled in as subclasses are
            defined.
        kind: The stored name of the kind (the record's `kind` key).
        predetermined: Whether the variable is fixed before treatment, so
            a design can test it for balance.
        variable: The column.
    """

    current: ClassVar[int] = 1
    kinds: ClassVar[dict[str, type["Control"]]] = {}
    kind: ClassVar[str] = ""
    predetermined: ClassVar[bool] = False

    variable: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a kind under its stored name.

        `Control` is a slotted dataclass, whose zero-argument `super()` does
        not resolve before Python 3.14, so `object.__init_subclass__` is
        called directly.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        object.__init_subclass__(**kwargs)
        Control.kinds[cls.kind] = cls

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `variable` is blank.
        """
        qualification.Field(name="variable").require(self.variable)

    @abc.abstractmethod
    def falsify(self, strategy: Any, c: Any, level: float) -> Any:
        """Runs this control's falsification test through the strategy.

        Args:
            strategy: The identification strategy (an `Estimator`), whose
                hook for this kind computes the test.
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The strategy's test, or None when it has no usable test.
        """

    def caveat(self, strategy: Any) -> str | None:
        """A note that the strategy cannot run this control.

        Args:
            strategy: The identification strategy (an `Estimator`).

        Returns:
            None in the base class: every strategy runs the kind.
        """
        del strategy
        return None

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the stored kind and the record's fields.
        """
        return {"kind": self.kind, **dataclasses.asdict(self)}

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Control":
        """Rebuilds the control of the kind the record names.

        Keys other than `kind` and the fields, and missing fields, are
        rejected with the `ValueError` of `qualification.Stored.require`.

        Args:
            record: The stored kind and field names to values, as produced
                by `encode`.

        Returns:
            The rebuilt control, an instance of the kind's subclass.

        Raises:
            ValueError: If the record names no known kind.
        """
        layout = dict(record)
        found = cls.kinds.get(layout.pop("kind", None))
        if found is None:
            logger.debug("refused a control of an unknown kind")
            raise errors.InputError(f"kind must be one of {tuple(cls.kinds)}")
        qualification.Stored(kind=found).require(layout)
        return found(**layout)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome(Control):
    """An outcome the treatment cannot move: its estimated effect must be 0.

    It is fixed before treatment, so a design can also test it for balance.
    """

    kind: ClassVar[str] = "outcome"
    predetermined: ClassVar[bool] = True

    def falsify(self, strategy: Any, c: Any, level: float) -> Any:
        """Runs the strategy's estimate with this column as the outcome.

        Args:
            strategy: The identification strategy (an `Estimator`).
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The strategy's `outcome` test, or None.
        """
        return strategy.outcome(self, c, level)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Exposure(Control):
    """A treatment that cannot move the outcome: its effect must be 0."""

    kind: ClassVar[str] = "exposure"

    def falsify(self, strategy: Any, c: Any, level: float) -> Any:
        """Runs the strategy's estimate with this column as the treatment.

        Args:
            strategy: The identification strategy (an `Estimator`).
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The strategy's `exposure` test, or None.
        """
        return strategy.exposure(self, c, level)

    def caveat(self, strategy: Any) -> str | None:
        """A note that the strategy cannot estimate another treatment.

        Args:
            strategy: The identification strategy (an `Estimator`).

        Returns:
            The strategy's `unsupported` note, or None when it runs
            exposures.
        """
        return strategy.unsupported(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Subgroup:
    """A subgroup hypothesis: the effect among rows with given column values.

    One hypothesis per listed value, `theta_g = 0` for the rows where
    `column == value` (compared as text). Together with the primary
    hypothesis they form the family that the multiplicity rule adjusts.

    Attributes:
        column: Column that defines the subgroups.
        values: The levels, as text, fixed before any data is read.
    """

    current: ClassVar[int] = 1

    column: str
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `column` or any value is blank, `values` is not
                a tuple, is empty, or contains a duplicate.
        """
        qualification.Field(name="column").require(self.column)
        qualification.Field(name="values").tupled(self.values)
        if not self.values:
            raise errors.InputError("a subgroup needs at least one value")
        for value in self.values:
            qualification.Field(name="value").require(value)
        if len(set(self.values)) != len(self.values):
            raise errors.InputError("duplicate subgroup value")

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict with `column` and `values` (as a list).
        """
        return {"column": self.column, "values": list(self.values)}

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the subgroup from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt subgroup.
        """
        qualification.Stored(kind=cls).require(record)
        return cls(column=record["column"], values=tuple(record["values"]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attestor:
    """A person or role the charter lets sign identification assumptions.

    Attributes:
        name: Who signs; an attestation counts only under this exact name.
        role: Their role (for example "study statistician").
        assumptions: The assumptions of the causal block they may attest.
    """

    current: ClassVar[int] = 1

    name: str
    role: str
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `name` or `role` is blank, `assumptions` is not
                a tuple, is empty, holds a word `Question.vet` rejects,
                or contains a duplicate.
        """
        qualification.Field(name="name").require(self.name)
        qualification.Field(name="role").require(self.role)
        qualification.Field(name="assumptions").tupled(self.assumptions)
        if not self.assumptions:
            raise errors.InputError("an attestor needs at least one assumption")
        for item in self.assumptions:
            Question.vet(item)
        if len(set(self.assumptions)) != len(self.assumptions):
            raise errors.InputError("duplicate assumption for an attestor")

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields, with `assumptions` as
            a list.
        """
        return {
            "name": self.name,
            "role": self.role,
            "assumptions": list(self.assumptions),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the attestor from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt attestor.
        """
        qualification.Stored(kind=cls).require(record)
        return cls(
            name=record["name"],
            role=record["role"],
            assumptions=tuple(record["assumptions"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Confounding:
    """How strong an unmeasured confounder the claim must survive.

    Attributes:
        benchmark: `strongest_observed` lets the confounder be `strength`
            times as strong as the strongest observed adjustment covariate;
            `fixed` gives the partial R-squared of the confounder with the
            treatment and with the outcome directly (`strength`).
        strength: The multiplier, or the partial R-squared in (0, 1).
        multiple: For difference in differences, the largest multiple `M` of
            the biggest pre-period change that the claim must survive.
    """

    current: ClassVar[int] = 2

    benchmark: str = "strongest_observed"
    strength: float = 1.0
    multiple: float = 1.0

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `benchmark` is not in `BENCHMARKS`, `strength` is
                not a finite positive number (or is at least 1 for the
                `fixed` benchmark), or `multiple` is not finite or is
                negative.
        """
        if self.benchmark not in BENCHMARKS:
            raise errors.InputError(f"benchmark must be one of {BENCHMARKS}")
        value = qualification.Field(name="strength").finite(self.strength)
        if value <= 0:
            raise errors.InputError("strength must be positive")
        if self.benchmark == "fixed" and value >= 1:
            raise errors.InputError("a fixed strength is a partial R2 below 1")
        if qualification.Field(name="multiple").finite(self.multiple) < 0:
            raise errors.InputError("multiple must not be negative")

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt record.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Question:
    """The causal question of a charter.

    Attributes:
        treatment: Treatment column (binary for back-door, DiD, SC).
        outcome: Outcome column.
        estimand: One of `CAUSAL_ESTIMANDS`.
        unit: Unit identifier column (panel designs).
        time: Period column (panel designs).
        adoption: Column holding the first treated period of the unit, empty
            for a never-treated unit (DiD).
        instrument: Instrument column (one, binary or numeric).
        running_variable: Running variable (RD).
        cutoff: Cutoff of the running variable (RD).
        dag: Path of a hashed DAG hypothesis (informational for the
            selector; the back-door check needs the graph object).
        assumptions: Attested assumptions, a closed vocabulary.
        strategies: Strategy names in priority order, fixed here.
        controls: Pre-registered negative (falsification) controls.
        strata: Replication strata columns.
        sensitivity: Unmeasured-confounding benchmark, if declared.
        trim: Propensity trimming bound `eps` in [0, 0.5): units with an
            estimated propensity outside `[eps, 1 - eps]` are dropped and the
            report names the changed estimand. Zero means no trimming.
        retained: Smallest share of units that may remain after trimming.
        subgroups: Subgroup hypotheses (format 9), registered with the
            primary claim before `C` is opened; the effect in each declared
            subgroup is tested and the family is adjusted by Holm's
            step-down at the primary level.
        attestors: People or roles who may sign the identification
            assumptions (format 9). A claim can rise above `unverified` only
            when every assumption it needs carries a verified signed
            attestation by one of them.
        attestations: Path of the JSON file of signed attestations (see
            `scmle.causal.identification.attest`); required with attestors.
    """

    current: ClassVar[int] = 2

    treatment: str
    outcome: str
    estimand: str
    unit: str | None = None
    time: str | None = None
    adoption: str | None = None
    instrument: str | None = None
    running_variable: str | None = None
    cutoff: float | None = None
    dag: str | None = None
    assumptions: tuple[str, ...] = ()
    strategies: tuple[str, ...] = ()
    controls: tuple[Control, ...] = ()
    strata: tuple[str, ...] = ()
    sensitivity: Confounding | None = None
    trim: float = 0.0
    retained: float = 0.5
    subgroups: tuple[Subgroup, ...] = ()
    attestors: tuple[Attestor, ...] = ()
    attestations: str | None = None

    def __post_init__(self) -> None:
        """Validates the block.

        Raises:
            ValueError: If `treatment` or `outcome` is blank; `estimand` is
                not in `CAUSAL_ESTIMANDS`; a tuple-valued field is not a
                tuple; an assumption is outside the vocabulary or repeated;
                a strategy is repeated; the attestors are inconsistent (see
                `reconcile`); two subgroups share a column or a
                subgroup column is the treatment or the outcome; `cutoff`
                is not finite; `trim` is not finite or outside [0, 0.5);
                or `retained` is not finite or outside (0, 1].
        """
        qualification.Field(name="treatment").require(self.treatment)
        qualification.Field(name="outcome").require(self.outcome)
        if self.estimand not in CAUSAL_ESTIMANDS:
            raise errors.InputError(
                f"estimand must be one of {CAUSAL_ESTIMANDS}"
            )
        for name in (
            "assumptions",
            "strategies",
            "controls",
            "strata",
            "subgroups",
            "attestors",
        ):
            qualification.Field(name=name).tupled(getattr(self, name))
        for item in self.assumptions:
            self.vet(item)
        self.check()
        self.reconcile()
        columns = [g.column for g in self.subgroups]
        if len(set(columns)) != len(columns):
            raise errors.InputError("duplicate subgroup column")
        if {self.treatment, self.outcome} & set(columns):
            raise errors.InputError(
                "a subgroup cannot be defined by the treatment"
            )
        if self.cutoff is not None:
            qualification.Field(name="cutoff").finite(self.cutoff)
        trim = qualification.Field(name="trim").finite(self.trim)
        if not 0.0 <= trim < MAX_TRIM_EXCLUSIVE:
            raise errors.InputError("trim must be within [0, 0.5)")
        share = qualification.Field(name="retained").finite(self.retained)
        if not 0.0 < share <= 1.0:
            raise errors.InputError("retained must be within (0, 1]")

    @staticmethod
    def vet(item: str) -> None:
        """Checks an assumption word against the closed vocabulary.

        Args:
            item: One assumption: a member of `FIXED_ASSUMPTIONS`, or
                `unconfoundedness_given:` followed by covariate names.

        Raises:
            InputError: If `item` starts with `unconfoundedness_given:` but
                nothing (or only whitespace) follows it, or if it is neither
                a fixed assumption nor of that form.
        """
        if item in FIXED_ASSUMPTIONS:
            return
        if item.startswith(UNCONFOUNDEDNESS_PREFIX):
            if not item[len(UNCONFOUNDEDNESS_PREFIX) :].strip():
                logger.debug("unconfoundedness assumption without covariates")
                raise errors.InputError(
                    "unconfoundedness_given needs covariates, or 'none' for an "
                    "attestation that no adjustment is needed"
                )
            return
        logger.debug("assumption outside the vocabulary refused")
        raise errors.InputError(
            f"unknown assumption {item!r}; allowed: {FIXED_ASSUMPTIONS} and "
            f"'{UNCONFOUNDEDNESS_PREFIX}<columns>'"
        )

    @property
    def adjusters(self) -> tuple[str, ...] | None:
        """The covariates named by `unconfoundedness_given:...`.

        Only the first assumption with that prefix is read; the text after it
        is split on commas, stripped, and blank names are dropped.

        Returns:
            The covariate names in declared order; an empty tuple when the
            only name is `none` (no adjustment needed); None when no
            assumption carries the prefix.
        """
        for item in self.assumptions:
            if item.startswith(UNCONFOUNDEDNESS_PREFIX):
                names = item[len(UNCONFOUNDEDNESS_PREFIX) :].split(",")
                found = tuple(n.strip() for n in names if n.strip())
                return () if found == ("none",) else found
        return None

    def check(self) -> None:
        """Checks that no assumption or strategy is repeated.

        Raises:
            ValueError: If an assumption or a strategy is repeated.
        """
        if len(set(self.assumptions)) != len(self.assumptions):
            raise errors.InputError("duplicate assumption")
        if len(set(self.strategies)) != len(self.strategies):
            raise errors.InputError("duplicate strategy")

    def reconcile(self) -> None:
        """Checks the attestors against the rest of the block.

        Raises:
            ValueError: If two attestors share a name, attestors are given
                without an `attestations` file, an `attestations` file is
                given without attestors or is blank, or an attestor names an
                assumption that the block does not declare.
        """
        names = [a.name for a in self.attestors]
        if len(set(names)) != len(names):
            raise errors.InputError("duplicate attestor")
        if self.attestors and not self.attestations:
            raise errors.InputError("attestors need an attestations file")
        if self.attestations is not None:
            qualification.Field(name="attestations").require(self.attestations)
            if not self.attestors:
                raise errors.InputError("an attestations file needs attestors")
        for attestor in self.attestors:
            unknown = set(attestor.assumptions) - set(self.assumptions)
            if unknown:
                raise errors.InputError(
                    f"attestor {attestor.name} names assumptions the block "
                    f"does not declare: {sorted(unknown)}"
                )

    def encode(self) -> dict[str, Any]:
        """Serializes the block.

        Tuples become lists and nested records become dicts. `subgroups`,
        `attestors` and `attestations` are omitted when empty or None, so a
        block without them serializes as it did before they existed.

        Returns:
            A JSON-ready dict of the block.
        """
        record = dataclasses.asdict(self)
        record["controls"] = [c.encode() for c in self.controls]
        record["sensitivity"] = (
            None if self.sensitivity is None else self.sensitivity.encode()
        )
        for name in ("assumptions", "strategies", "strata"):
            record[name] = list(record[name])
        del record["subgroups"], record["attestors"], record["attestations"]
        if self.subgroups:
            record["subgroups"] = [g.encode() for g in self.subgroups]
        if self.attestors:
            record["attestors"] = [a.encode() for a in self.attestors]
        if self.attestations is not None:
            record["attestations"] = self.attestations
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the block from a dict.

        Fields that have a default may be absent from `record` and then take
        that default. Other missing fields, and keys that are not fields,
        are rejected with the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt block.
        """
        defaults = {
            f.name: f.default
            for f in dataclasses.fields(cls)
            if f.default is not dataclasses.MISSING
        }
        record = qualification.Stored(kind=cls).require(
            {
                **defaults,
                **records.Version(cls.current, cls.__name__).load(record),
            }
        )
        sensitivity = record["sensitivity"]
        return cls(
            treatment=record["treatment"],
            outcome=record["outcome"],
            estimand=record["estimand"],
            unit=record["unit"],
            time=record["time"],
            adoption=record["adoption"],
            instrument=record["instrument"],
            running_variable=record["running_variable"],
            cutoff=record["cutoff"],
            dag=record["dag"],
            assumptions=tuple(record["assumptions"]),
            strategies=tuple(record["strategies"]),
            controls=tuple(Control.decode(c) for c in record["controls"]),
            strata=tuple(record["strata"]),
            sensitivity=(
                None if sensitivity is None else Confounding.decode(sensitivity)
            ),
            trim=record["trim"],
            retained=record["retained"],
            subgroups=tuple(Subgroup.decode(g) for g in record["subgroups"]),
            attestors=tuple(Attestor.decode(a) for a in record["attestors"]),
            attestations=record["attestations"],
        )
