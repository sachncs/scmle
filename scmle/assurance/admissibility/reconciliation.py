"""Reconciliation of the extract against independent records.

Row counts, key cardinalities and control totals of the extract are compared
with independent records (source counts, finance totals, log counts). For one
quantity the gap is `|extract - source| / |source|`. A gap above the
tolerance blocks unless named mechanisms account for it: each explanation
names one mechanism (a filter, late arrivals, de-duplication), describes it,
and states the signed amount of `extract - source` it accounts for. What
remains, `(extract - source) - sum(amounts)`, must itself be within the
tolerance. An explanation without an amount, or with an unnamed mechanism, is
not accepted.

The arithmetic is exact, with a closed-form referent: the tests compare it
with a brute-force evaluation, and the certificate plants gaps of known size.
The independent record is the weak point: its tier is `attested` at best,
since a person supplied the source number and its name.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DETECTOR_ID = "f4-reconciliation"
DEFECT_TYPE = "unexplained_gap"
# The one stored version of the reconciliation report.
FORMAT_VERSION = 3


class Mechanism(enum.StrEnum):
    """Named mechanisms that may explain a gap."""

    FILTER = "filter"
    LATE_ARRIVAL = "late_arrival"
    DEDUPE = "dedupe"


class Status(enum.StrEnum):
    """Result for one quantity."""

    MATCHED = "matched"
    EXPLAINED = "explained"
    UNEXPLAINED = "unexplained"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explanation:
    """A named mechanism and the part of the gap it accounts for.

    Attributes:
        mechanism: Which mechanism.
        detail: What it is, concretely (the rule, the cut-off, the job).
        amount: Signed part of `extract - source` it accounts for.
        attestor: Who vouches for it, or None.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    mechanism: Mechanism
    detail: str
    amount: float
    attestor: str | None = None

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `mechanism` is not a `Mechanism`, `detail` or
                `attestor` (when given) is empty, or `amount` is not
                finite.
        """
        if not isinstance(self.mechanism, Mechanism):
            raise errors.InputError("mechanism must be a Mechanism")
        qualification.Field(name="detail").require(self.detail)
        qualification.Field(name="amount").finite(self.amount)
        if self.attestor is not None:
            qualification.Field(name="attestor").require(self.attestor)

    def encode(self) -> dict[str, Any]:
        """Converts the explanation to a JSON-ready record.

        Returns:
            A dict with the mechanism (its string value), detail, amount
            and attester.
        """
        return {
            "mechanism": self.mechanism.value,
            "detail": self.detail,
            "amount": self.amount,
            "attestor": self.attestor,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record, rejecting unknown or missing fields.

        Args:
            record: A mapping in the form `encode` returns.

        Returns:
            The explanation. Unexpected or missing fields, an unknown
            mechanism and invalid values are rejected with a `ValueError`.
        """
        layout = qualification.Stored(kind=cls).require(record)
        return cls(
            mechanism=Mechanism(layout["mechanism"]),
            detail=layout["detail"],
            amount=layout["amount"],
            attestor=layout["attestor"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Item:
    """One quantity to reconcile.

    Attributes:
        name: What is counted (for example "orders.row_count").
        extract: Value in the extract.
        source: Value in the independent record; must be non-zero.
        origin: The independent record (system, report, ticket).
        explanations: Mechanisms offered for a gap.
    """

    name: str
    extract: float
    source: float
    origin: str
    explanations: tuple[Explanation, ...] = ()

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `name` or `origin` is empty, `extract` or
                `source` is not finite, `source` is zero, or
                `explanations` is not a tuple.
        """
        qualification.Field(name="name").require(self.name)
        qualification.Field(name="source_name").require(self.origin)
        qualification.Field(name="extract").finite(self.extract)
        if qualification.Field(name="source").finite(self.source) == 0.0:
            raise errors.InputError(
                "source must be non-zero to form a gap ratio"
            )
        qualification.Field(name="explanations").tupled(self.explanations)

    @property
    def gap(self) -> float:
        """`|extract - source| / |source|`."""
        return abs(self.extract - self.source) / abs(self.source)

    def settle(
        self,
        tolerance: float = 0.0,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        set_id: qualification.Subset = qualification.Subset.ALL,
        seed_path: qualification.SeedPath = (0, DETECTOR_ID, 0),
    ) -> "Verdict":
        """Reconciles one quantity.

        A gap equal to the tolerance matches. The check blocks when the gap is
        unexplained and `gate` is `GATING`; otherwise it warns.

        Args:
            tolerance: Largest relative gap that needs no explanation, in
                [0, 1].
            gate: Whether the reconciliation detector has a current certificate.
            set_id: Set the extract belongs to. Reconciliation reads no target.
            seed_path: Recorded on the check; no randomness is drawn.

        Returns:
            The verdict and its ledger record. A `tolerance` outside [0, 1] is
            rejected with a `ValueError`.
        """
        item = self
        level = qualification.Field(name="tolerance").probability(tolerance)
        gap = item.gap
        accounted = sum(e.amount for e in item.explanations)
        residual = abs((item.extract - item.source) - accounted) / abs(
            item.source
        )
        if gap <= level:
            status = Status.MATCHED
        elif item.explanations and residual <= level:
            status = Status.EXPLAINED
        else:
            status = Status.UNEXPLAINED
        attested = status is Status.MATCHED or (
            status is Status.EXPLAINED
            and all(e.attestor is not None for e in item.explanations)
        )
        tier = (
            qualification.Tier.ATTESTED
            if attested
            else qualification.Tier.UNVERIFIED
        )
        decision = (
            qualification.Decision.BLOCK
            if status is Status.UNEXPLAINED
            else qualification.Decision.PASS
        )
        check = qualification.Check(
            identifier=f"reconciliation.{item.name}",
            null=(
                f"the extract equals {item.origin} within {level:g}, or a "
                "named mechanism explains the gap"
            ),
            statistic=gap,
            p_value=None,
            interval=(min(gap, residual), max(gap, residual)),
            effect=gap,
            n=1,
            decision=gate.demote(decision),
            subset=set_id,
            seeds=seed_path,
            tier=tier,
        )
        return Verdict(
            item=item,
            gap=gap,
            residual=residual,
            status=status,
            tier=tier,
            check=check,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """Verdict for one quantity.

    Attributes:
        item: The quantity.
        gap: Relative gap before explanations.
        residual: Relative gap left after the explanations, written as
            `residual`.
        status: `matched`, `explained` or `unexplained`.
        tier: `attested` when the source is named and, for an explained gap,
            every explanation is attested; otherwise `unverified`.
        check: Ledger record.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 3

    item: Item
    gap: float
    residual: float
    status: Status
    tier: qualification.Tier
    check: qualification.Check

    def encode(self) -> dict[str, Any]:
        """Converts the verdict to a JSON-ready record.

        Returns:
            A dict with the quantity, both values, gaps, status, tier and
            the explanations offered.
        """
        return {
            "name": self.item.name,
            "extract": self.item.extract,
            "source": self.item.source,
            "source_name": self.item.origin,
            "gap": self.gap,
            "residual": self.residual,
            "status": self.status.value,
            "tier": self.tier.value,
            "explanations": [e.encode() for e in self.item.explanations],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reconciliation:
    """All quantities of an extract with their verdicts.

    Attributes:
        results: One result per quantity.
        tolerance: Relative gap that needs no explanation.
    """

    results: tuple[Verdict, ...]
    tolerance: float

    @property
    def passed(self) -> bool:
        """Whether no quantity has an unexplained gap."""
        return all(r.status is not Status.UNEXPLAINED for r in self.results)

    @property
    def checks(self) -> tuple[qualification.Check, ...]:
        """Ledger records, in order."""
        return tuple(r.check for r in self.results)

    @classmethod
    def reconcile(
        cls,
        items: Sequence[Item],
        tolerance: float = 0.0,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        set_id: qualification.Subset = qualification.Subset.ALL,
    ) -> Self:
        """Reconciles every quantity.

        Args:
            items: Quantities, with unique names.
            tolerance: Relative gap that needs no explanation, in [0, 1].
            gate: Whether the detector has a current certificate.
            set_id: Set the extract belongs to.

        Returns:
            The reconciliation; `passed` is False if any gap is unexplained.

        Raises:
            ValueError: If `items` is empty, names repeat, or `tolerance` is
                outside [0, 1].
        """
        if not items:
            logger.debug("reconciliation refused: no items")
            raise errors.InputError("at least one item is required")
        names = [i.name for i in items]
        if len(set(names)) != len(names):
            logger.debug("reconciliation refused: repeated item names")
            raise errors.InputError("item names must be unique")
        results = tuple(
            i.settle(tolerance, gate, set_id, (0, DETECTOR_ID, k))
            for k, i in enumerate(items)
        )
        return cls(results=results, tolerance=tolerance)

    def encode(self) -> dict[str, Any]:
        """Converts the reconciliation to a JSON-ready document.

        Returns:
            A dict with the format version, tolerance, whether it passed
            and the per-quantity results.
        """
        return {
            "format_version": FORMAT_VERSION,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "results": [r.encode() for r in self.results],
        }
