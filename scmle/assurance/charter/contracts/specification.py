"""The analysis charter itself and the readers of a charter file."""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.charter.contracts import parts
import scmle.assurance.charter.decision
import scmle.assurance.charter.ingest
import scmle.assurance.charter.rules
import scmle.assurance.charter.uncertainty
import scmle.assurance.framing.costs
import scmle.assurance.ledger.budget
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

# The optional blocks a stored charter may leave out, with their classes.
BLOCKS: dict[str, Any] = {
    "costs": scmle.assurance.framing.costs.Tariff,
    "rules": scmle.assurance.charter.rules.Procedure,
    "decision": scmle.assurance.charter.decision.Layer,
    "ingest": scmle.assurance.charter.ingest.Ingestion,
    "uncertainty": scmle.assurance.charter.uncertainty.Uncertainty,
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Charter:
    """The signed specification of an analysis, fixed before any exploration.

    Stored at schema version 2, the only version read; the hash and the
    signature cover the stored layout (`encode`). An optional block left as
    None is omitted from the layout, so the hash is the one it had before
    that block existed.

    Attributes:
        question: The question being answered.
        estimand: The estimand.
        unit: Unit of analysis (for example "customer-month").
        population: Deployment population (sample URI or marginals).
        gates: Checks that may gate a run (each with a row and certificate).
        triggers: Check to action bindings (the decision map).
        sets: How development rows are divided.
        effect: Smallest standardised effect worth acting on.
        quota: Most claims the run may carry into confirmation (`K_max`).
        power: Target power at `effect`, in (0, 1).
        budget: Error budget (alpha, wealth, permutations, tolerances).
        multiverse: Defensible choices declared in advance.
        seed: Seed of every random draw the charter governs.
        costs: Costs of acting and not acting, fixed before `C` is opened;
            None when no decision benefit is claimed.
        rules: Ledger rule, confirmation rule, failure policy and stability
            thresholds (format 3), or None.
        decision: The decision layer (format 5): use of the cost model,
            fairness constraints and rollout plan, or None. It needs `costs`.
        purpose: Unit of prediction (format 6): `new_entity` (an entity not
            seen in training; needs a group column and calibrates intervals
            on one score per entity) or `known_entity_future`, or None.
        ingest: Source budget, `B_feat`, windows, lag, reconciliation delay
            and key tolerances (format 7), or None to read a file.
        uncertainty: The cap on the fold models a bundle keeps for CV+
            (format 10, or 11 with the coverage claim on `C`), or None.
    """

    current: ClassVar[int] = 2

    question: str
    estimand: parts.Estimand
    unit: str
    population: str
    gates: tuple[str, ...]
    triggers: tuple[parts.Trigger, ...]
    sets: parts.Sizes
    effect: float
    quota: int
    power: float
    budget: scmle.assurance.ledger.budget.Alpha
    multiverse: tuple[parts.Choice, ...]
    seed: int
    costs: scmle.assurance.framing.costs.Tariff | None = None
    rules: scmle.assurance.charter.rules.Procedure | None = None
    decision: scmle.assurance.charter.decision.Layer | None = None
    purpose: str | None = None
    ingest: scmle.assurance.charter.ingest.Ingestion | None = None
    uncertainty: scmle.assurance.charter.uncertainty.Uncertainty | None = None

    def __post_init__(self) -> None:
        """Validates the charter, including the decision-map lint.

        Raises:
            InputError: If a text field is blank, a sequence not a tuple,
                `effect`, `quota`, `power` or `seed` out of range, a
                multiverse name repeats, the rows fail `cover`, a decision
                layer lacks `costs`, or `purpose` is unknown.
        """
        qualification.Field(name="question").require(self.question)
        qualification.Field(name="unit").require(self.unit)
        qualification.Field(name="population").require(self.population)
        for name in ("gates", "triggers", "multiverse"):
            qualification.Field(name=name).tupled(getattr(self, name))
        qualification.Field(name="effect").positive(self.effect)
        qualification.Field(name="quota").count(self.quota, minimum=1)
        power = qualification.Field(name="power").finite(self.power)
        if not 0 < power < 1:
            raise errors.InputError("power must be strictly between 0 and 1")
        qualification.Field(name="seed").count(self.seed)
        names = [c.name for c in self.multiverse]
        if len(set(names)) != len(names):
            raise errors.InputError("duplicate name in multiverse")
        self.cover()
        if self.decision is not None and self.costs is None:
            raise errors.InputError("a decision layer needs costs")
        if (
            self.purpose is not None
            and self.purpose not in parts.UNITS_OF_PREDICTION
        ):
            raise errors.InputError(
                f"purpose must be one of {parts.UNITS_OF_PREDICTION}"
            )

    def cover(self) -> None:
        """Checks that every gating check has one row and a certificate id.

        Raises:
            InputError: If a check has two rows, or a gate lacks either.
        """
        rows: dict[str, parts.Trigger] = {}
        for row in self.triggers:
            if row.check in rows:
                raise errors.InputError(
                    f"duplicate decision row for {row.check}"
                )
            rows[row.check] = row
        for check in self.gates:
            bound = rows.get(check)
            if bound is None:
                raise errors.InputError(
                    f"gating check {check} has no decision row"
                )
            if not bound.certificate.strip():
                raise errors.InputError(
                    f"gating check {check} needs a certificate"
                )

    def lint(self, known_checks: Iterable[str]) -> None:
        """Rejects rows or gates that name a check that does not exist.

        Args:
            known_checks: Identifiers of the registered checks.

        Raises:
            InputError: If a row or a gate names a check not in `known_checks`.
        """
        known = set(known_checks)
        for check in (*(r.check for r in self.triggers), *self.gates):
            if check not in known:
                raise errors.InputError(f"unknown check {check} in the charter")

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON of the stored charter (64 hex)."""
        return hashlib.sha256(
            signing.Signer.canonicalise(self.encode())
        ).hexdigest()

    def encode(self) -> dict[str, Any]:
        """Serializes the charter, with the optional blocks only when set.

        Returns:
            A JSON-ready dict of the charter with its `schema_version`;
            fractions in the error budget are written as ``"p/q"`` strings.
        """
        record: dict[str, Any] = {
            "question": self.question,
            "estimand": self.estimand.encode(),
            "unit": self.unit,
            "population": self.population,
            "gates": list(self.gates),
            "triggers": [r.encode() for r in self.triggers],
            "sets": self.sets.encode(),
            "effect": self.effect,
            "quota": self.quota,
            "power": self.power,
            "budget": self.budget.encode(),
            "multiverse": [c.encode() for c in self.multiverse],
            "seed": self.seed,
        }
        for name in BLOCKS:
            block = getattr(self, name)
            if block is not None:
                record[name] = block.encode()
        if self.purpose is not None:
            record["purpose"] = self.purpose
        return {records.KEY: self.current, **record}

    @property
    def edition(self) -> int:
        """The oldest charter format that can carry this charter.

        2 bare; 3 rules; 4 a causal block (9 with subgroups, attestors or
        attestations); 5 a decision layer; 6 a unit of prediction; 7 an
        ingest block (8 with entity or reconcile); 10 an uncertainty block
        (11 with its claim on `C`); 12 budget reuse limits. The largest wins.
        """
        found = 2 if self.rules is None else 3
        causal_block = self.estimand.causal
        if causal_block is not None:
            extended = (
                causal_block.subgroups
                or causal_block.attestors
                or causal_block.attestations
            )
            found = max(found, 9 if extended else 4)
        if self.decision is not None:
            found = max(found, 5)
        if self.purpose is not None:
            found = max(found, 6)
        if self.ingest is not None:
            sub = self.ingest.entity or self.ingest.reconcile
            found = max(found, 7 if sub is None else 8)
        if self.uncertainty is not None:
            found = max(found, 11 if self.uncertainty.confirmatory else 10)
        if self.budget.reuse is not None:
            found = max(found, 12)
        return found

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the charter from a dict at the current schema version.

        The version is checked first (`records.Version.load`); the optional
        blocks may be absent and then default to None. Other missing fields
        and unknown keys raise from `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt charter.
        """
        record = qualification.Stored(kind=cls).require(
            {
                **dict.fromkeys((*BLOCKS, "purpose")),
                **records.Version(cls.current, cls.__name__).load(record),
            }
        )
        blocks = {
            name: None if record[name] is None else kind.decode(record[name])
            for name, kind in BLOCKS.items()
        }
        return cls(
            question=record["question"],
            estimand=parts.Estimand.decode(record["estimand"]),
            unit=record["unit"],
            population=record["population"],
            gates=tuple(record["gates"]),
            triggers=tuple(parts.Trigger.decode(r) for r in record["triggers"]),
            sets=parts.Sizes.decode(record["sets"]),
            effect=record["effect"],
            quota=record["quota"],
            power=record["power"],
            budget=scmle.assurance.ledger.budget.Alpha.decode(record["budget"]),
            multiverse=tuple(
                parts.Choice.decode(c) for c in record["multiverse"]
            ),
            seed=record["seed"],
            purpose=record["purpose"],
            **blocks,
        )

    @classmethod
    def template(cls) -> dict[str, Any]:
        """Builds a skeleton record that fails validation until filled in.

        Text is blank and lists empty; the numbers start at confirmation
        0.25, embargo 0, effect 0.2, quota 10, power 0.8, budget levels 0.05
        and 0.1, and seed 0.

        Returns:
            A dict in the shape of `encode`.
        """
        blank = ("population", "target", "moment", "summary")
        return {
            records.KEY: cls.current,
            "question": "",
            "estimand": {
                "kind": "predictive",
                "intercurrent": [],
                **dict.fromkeys(blank, ""),
            },
            "unit": "",
            "population": "",
            "gates": [],
            "triggers": [],
            "sets": {"confirmation": 0.25, "embargo": 0},
            "effect": 0.2,
            "quota": 10,
            "power": 0.8,
            "budget": scmle.assurance.ledger.budget.Alpha.create(
                0.05, 0.1
            ).encode(),
            "multiverse": [],
            "seed": 0,
        }

    @classmethod
    def parse(cls, record: Mapping[str, Any]) -> Self:
        """Builds a charter from a record, reporting problems as config errors.

        Args:
            record: A charter record as written by `encode`.

        Returns:
            The validated charter.

        Raises:
            ConfigError: If `decode` raises `ValueError`, `KeyError` or
                `TypeError`.
        """
        try:
            return cls.decode(record)
        except (ValueError, KeyError, TypeError) as error:
            logger.debug("charter record refused: %s", type(error).__name__)
            raise errors.ConfigError(
                f"invalid analysis charter: {error}"
            ) from error
