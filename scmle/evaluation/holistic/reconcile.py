"""Card reconciliation (N2) and the dataset-card and REFORMS blocks (N3, N4).

N2 (plan/research/ml_testing.md section 2.14, references [37] [199]): every
number a model card or report states is a `Statement` linked to the
verdict it came from, by probe name, field and the digest of the verdict
as stated. `Reconciler` checks each statement exactly: the source must
exist, the field must be a number, the value must be equal, and the digest
must still match (a verdict that changed after the card was written is a
stale link). It also refuses a card missing a required section, and, when
`complete`, a measured verdict the card never states (missing per-group
metrics). The result is an exact N2 verdict the card gate reads.

N3 and N4 are report blocks as records. `Datasheet` (N3, [38]) checks the
dataset card's fields; `Reforms` (N4, [199]) checks the REFORMS modules.
Each names its fields, flags the missing ones and ends in an exact verdict,
which a run lays into the coverage matrix as the cell named by the block's
`name` (`model_card.Reporting.lay`), beside the N2 cell.

Everything here reads verdicts and records only; nothing runs a probe.
"""

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The verdict fields a statement may cite directly; any other field is a
# path into the verdict's `detail` (`SEPARATOR`) or its threshold (`BAR`).
FIELDS = ("statistic", "low", "high")
BAR = "threshold"
"""The field citing the value of the threshold the verdict was held to."""
SEPARATOR = "."
"""Joins the keys of a number nested in `detail` (`rates.<group>`)."""
# The sections Card v3 must hold: plan/responsible_ml_plan.md section 3,
# with the `resources` (M3) and `provenance` (M1 and the run's provenance
# record) sections of plan/research/ml_testing.md section 3.1.
SECTIONS = (
    "performance",
    "behaviour",
    "calibration",
    "uncertainty",
    "robustness",
    "shift",
    "slices",
    "fairness",
    "privacy",
    "explanations",
    "data",
    "resources",
    "provenance",
    "coverage",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A recorded verdict as a card cites it.

    Attributes:
        name: The probe name (diagnostics stem).
        found: The verdict.
    """

    name: str
    found: verdict.Verdict

    def digest(self) -> str:
        """The SHA-256 of the verdict's canonical JSON encoding.

        Returns:
            The hex digest.
        """
        text = json.dumps(self.found.encode(), sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def read(self, field: str) -> float | None:
        """The number a field of the verdict holds.

        Args:
            field: `statistic`, `low`, `high`, `threshold` (the value of
                the bar the verdict was held to), a `detail` key, or the
                `SEPARATOR`-joined path of a number nested in `detail`
                (a per-group gap such as `rates.<group>`).

        Returns:
            The number, or None when the field is absent or not a number.
        """
        if field in FIELDS:
            value = getattr(self.found, field)
        elif field == BAR:
            value = (
                None
                if self.found.threshold is None
                else self.found.threshold.value
            )
        else:
            value = self.flatten(self.found.detail).get(field)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)

    def fields(self) -> tuple[str, ...]:
        """Every field of the verdict that holds a number, in card order.

        Returns:
            The statistic, the interval ends and the threshold value, then
            each numeric `detail` path in sorted order, nested numbers (a
            per-group gap) included.
        """
        nested = sorted(self.flatten(self.found.detail))
        return tuple(
            field
            for field in dict.fromkeys((*FIELDS, BAR, *nested))
            if self.read(field) is not None
        )

    @classmethod
    def flatten(
        cls, detail: Mapping[str, Any], prefix: str = ""
    ) -> dict[str, Any]:
        """The leaves of a detail mapping, keyed by their joined path.

        Args:
            detail: A verdict's detail, or a mapping nested in it.
            prefix: The path of `detail` itself ("" at the top).

        Returns:
            Each non-mapping value under its `SEPARATOR`-joined path; a
            path seen twice keeps its first value.
        """
        leaves: dict[str, Any] = {}
        for key, value in detail.items():
            path = f"{prefix}{key}"
            if isinstance(value, Mapping):
                nested = cls.flatten(value, f"{path}{SEPARATOR}")
                for name, leaf in nested.items():
                    leaves.setdefault(name, leaf)
            else:
                leaves.setdefault(path, value)
        return leaves


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Statement:
    """One number a card or report states, with the verdict it came from.

    Attributes:
        section: The card section stating it.
        key: The label it is stated under.
        value: The number stated.
        source: The probe name of the verdict it came from.
        field: The verdict field it reads (`statistic`, `low`, `high`,
            `threshold` or a `detail` path).
        digest: The source verdict's digest when the card was written.
    """

    section: str
    key: str
    value: float
    source: str
    field: str
    digest: str

    @classmethod
    def cite(
        cls, *, section: str, key: str, source: Source, field: str
    ) -> Self:
        """States a verdict's number, linked to the verdict.

        Args:
            section: The card section.
            key: The label.
            source: The cited verdict.
            field: The field to state.

        Returns:
            The statement.

        Raises:
            InputError: When the field holds no number.
        """
        value = source.read(field)
        if value is None:
            logger.debug("refused: %s has no number in %s", source.name, field)
            raise errors.InputError(
                f"verdict {source.name!r} holds no number in {field!r}"
            )
        return cls(
            section=section,
            key=key,
            value=value,
            source=source.name,
            field=field,
            digest=source.digest(),
        )

    def encode(self) -> records.Layout:
        """The JSON mapping of the statement.

        Returns:
            Every field.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a statement written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The statement.

        Raises:
            InputError: When a key is missing.
        """
        names = [field.name for field in dataclasses.fields(cls)]
        missing = [name for name in names if name not in layout]
        if missing:
            logger.debug("refused: statement layout without %s", missing)
            raise errors.InputError(f"not a card statement: no {missing}")
        return cls(
            section=str(layout["section"]),
            key=str(layout["key"]),
            value=float(layout["value"]),
            source=str(layout["source"]),
            field=str(layout["field"]),
            digest=str(layout["digest"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mismatch:
    """A stated number that does not reconcile with its verdict.

    Attributes:
        section: The card section stating it.
        source: The cited probe name.
        field: The cited field.
        stated: The number stated.
        found: The number the verdict holds, None when there is none.
        cause: `source` (no such verdict), `field` (no number there),
            `value` (unequal) or `stale` (equal, but the verdict changed
            since the card was written).
    """

    section: str
    source: str
    field: str
    stated: float
    found: float | None
    cause: str

    @property
    def label(self) -> str:
        """The defect label for the N2 verdict (no stated values).

        Returns:
            "<cause>:<source>.<field>".
        """
        return f"{self.cause}:{self.source}.{self.field}"

    def encode(self) -> records.Layout:
        """The JSON mapping of the mismatch.

        Returns:
            Every field.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a mismatch written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The mismatch.
        """
        found = layout.get("found")
        return cls(
            section=str(layout["section"]),
            source=str(layout["source"]),
            field=str(layout["field"]),
            stated=float(layout["stated"]),
            found=None if found is None else float(found),
            cause=str(layout["cause"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reconciliation:
    """What the card reconciliation found.

    Attributes:
        mismatches: Statements that do not reconcile.
        missing: Required sections the card lacks.
        unstated: Measured verdicts the card never states.
        outcome: The N2 verdict.
    """

    mismatches: tuple[Mismatch, ...]
    missing: tuple[str, ...]
    unstated: tuple[str, ...]
    outcome: verdict.Verdict

    def encode(self) -> records.Layout:
        """The JSON mapping of the reconciliation.

        Returns:
            Every field, the verdict as its own mapping.
        """
        return {
            "mismatches": [item.encode() for item in self.mismatches],
            "missing": list(self.missing),
            "unstated": list(self.unstated),
            "outcome": self.outcome.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a reconciliation written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The reconciliation.
        """
        return cls(
            mismatches=tuple(
                Mismatch.decode(item) for item in layout.get("mismatches", ())
            ),
            missing=tuple(str(name) for name in layout.get("missing", ())),
            unstated=tuple(str(name) for name in layout.get("unstated", ())),
            outcome=verdict.Verdict.decode(layout["outcome"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reconciler(matrix.Tally):
    """N2: checks a card's numbers against the verdicts they came from.

    Attributes:
        sections: Sections the card must hold.
        complete: Whether every measured verdict must be stated.
    """

    ids = ("N2",)
    citations = ("[37]", "[199]")
    bound = "mismatch"

    sections: tuple[str, ...] = SECTIONS
    complete: bool = True

    def reconcile(
        self,
        statements: Sequence[Statement],
        present: Collection[str],
        verdicts: Mapping[str, verdict.Verdict],
    ) -> Reconciliation:
        """Reconciles every statement and lists what the card lacks.

        Args:
            statements: The numbers the card states.
            present: The sections the card holds.
            verdicts: Recorded verdicts by probe name.

        Returns:
            The reconciliation and its exact N2 verdict.
        """
        sources = {
            name: Source(name=name, found=found)
            for name, found in verdicts.items()
        }
        mismatches = tuple(
            mismatch
            for statement in statements
            if (mismatch := self.check(statement, sources)) is not None
        )
        missing = tuple(s for s in self.sections if s not in present)
        cited = {statement.source for statement in statements}
        unstated = tuple(
            sorted(
                name
                for name, found in verdicts.items()
                if self.complete
                and found.status.available
                and name not in cited
            )
        )
        defects = [
            *(item.label for item in mismatches),
            *(f"section:{name}" for name in missing),
            *(f"unstated:{name}" for name in unstated),
        ]
        if not statements and not verdicts:
            outcome = self.unassessable("no statement and no verdict to read")
        else:
            outcome = self.conclude(defects, {"statements": len(statements)})
        return Reconciliation(
            mismatches=mismatches,
            missing=missing,
            unstated=unstated,
            outcome=outcome,
        )

    def check(
        self, statement: Statement, sources: Mapping[str, Source]
    ) -> Mismatch | None:
        """Checks one statement exactly.

        Args:
            statement: The stated number.
            sources: The recorded verdicts by name.

        Returns:
            The mismatch, or None when it reconciles.
        """
        source = sources.get(statement.source)
        found = None if source is None else source.read(statement.field)
        cause = ""
        if source is None:
            cause = "source"
        elif found is None:
            cause = "field"
        elif found != statement.value:
            cause = "value"
        elif source.digest() != statement.digest:
            cause = "stale"
        if not cause:
            return None
        logger.debug(
            "card %s: %s.%s does not reconcile (%s)",
            statement.section,
            statement.source,
            statement.field,
            cause,
        )
        return Mismatch(
            section=statement.section,
            source=statement.source,
            field=statement.field,
            stated=statement.value,
            found=found,
            cause=cause,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Item:
    """One field a report block must fill.

    Attributes:
        name: The record field (a single word).
        module: The checklist section it belongs to.
        text: What it records.
    """

    name: str
    module: str
    text: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Block:
    """A filled report block: what was answered and what is missing.

    Attributes:
        title: The block's title.
        answered: Fields with an answer.
        missing: Required fields without one.
        outcome: The block's exact verdict.
    """

    title: str
    answered: tuple[str, ...]
    missing: tuple[str, ...]
    outcome: verdict.Verdict

    def encode(self) -> records.Layout:
        """The JSON mapping of the block.

        Returns:
            Every field, the verdict as its own mapping.
        """
        return {
            "title": self.title,
            "answered": list(self.answered),
            "missing": list(self.missing),
            "outcome": self.outcome.encode(),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a block written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The block.
        """
        return cls(
            title=str(layout["title"]),
            answered=tuple(str(n) for n in layout.get("answered", ())),
            missing=tuple(str(n) for n in layout.get("missing", ())),
            outcome=verdict.Verdict.decode(layout["outcome"]),
        )


class Checklist(matrix.Tally):
    """A report block whose required fields must each hold an answer.

    Attributes:
        title: The block's title.
        items: Every field of the block.
    """

    __slots__ = ()

    title: ClassVar[str]
    items: ClassVar[tuple[Item, ...]]
    bound = "missing"

    def needed(self) -> tuple[Item, ...]:
        """The fields this block requires.

        Returns:
            Every item; a subclass narrows or widens it.
        """
        return self.items

    def check(self, answers: Mapping[str, object]) -> Block:
        """Flags each required field without an answer.

        An answer is missing when the field is absent, None, an empty
        string or an empty collection.

        Args:
            answers: Field name to its answer.

        Returns:
            The block and its exact verdict.
        """
        answered = tuple(
            item.name
            for item in self.items
            if self.filled(answers.get(item.name))
        )
        missing = tuple(
            item.name for item in self.needed() if item.name not in answered
        )
        outcome = self.conclude(missing, {"answered": len(answered)})
        logger.info("%s block: %d missing", self.title, len(missing))
        return Block(
            title=self.title,
            answered=answered,
            missing=missing,
            outcome=outcome,
        )

    @staticmethod
    def filled(answer: object) -> bool:
        """Whether an answer is present.

        Args:
            answer: The stored answer.

        Returns:
            False for None, a blank string or an empty collection.
        """
        if answer is None:
            return False
        if isinstance(answer, str):
            return bool(answer.strip())
        if isinstance(answer, Collection):
            return bool(answer)
        return True


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Datasheet(Checklist):
    """N3: the dataset card's fields (Gebru et al., [38]).

    The seven datasheet sections, the PII classification from G20, and the
    k-anonymity and l-diversity from G21 when a table is released.

    Attributes:
        name: The name of its coverage-matrix cell.
        released: Whether a table or synthetic data is released (then the
            anonymity field is required).
    """

    ids = ("N3",)
    citations = ("[38]",)
    title = "dataset card"
    name = "datasheet"
    items = (
        Item(
            name="motivation", module="motivation", text="why the data exists"
        ),
        Item(name="composition", module="composition", text="what a row is"),
        Item(
            name="collection", module="collection", text="how it was gathered"
        ),
        Item(
            name="preprocessing",
            module="preprocessing",
            text="cleaning and labelling applied",
        ),
        Item(name="uses", module="uses", text="intended and unsuitable uses"),
        Item(
            name="distribution", module="distribution", text="how it is shared"
        ),
        Item(name="maintenance", module="maintenance", text="who updates it"),
        Item(name="pii", module="composition", text="PII classification (G20)"),
        Item(
            name="anonymity",
            module="distribution",
            text="k-anonymity and l-diversity of a release (G21)",
        ),
    )

    released: bool = False

    def needed(self) -> tuple[Item, ...]:
        """Every field, less the anonymity field when nothing is released.

        Returns:
            The required items.
        """
        return tuple(
            item
            for item in self.items
            if self.released or item.name != "anonymity"
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reforms(Checklist):
    """N4: the REFORMS checklist mapped to record fields (Kapoor et al., [199]).

    REFORMS groups its 32 items into eight modules: study goals,
    computational reproducibility, data quality, data preprocessing,
    modeling, data leakage, metrics and uncertainty, and generalizability
    and limitations. This block maps each module to one machine-checkable
    record field. The item-level wording of [199] was not re-read for this
    mapping, so the 32 items are not yet individually mapped; a missing
    leakage or reproducibility record is flagged as the catalogue asks.

    Attributes:
        name: The name of its coverage-matrix cell.
    """

    ids = ("N4",)
    citations = ("[199]",)
    title = "REFORMS"
    name = "reforms"
    items = (
        Item(name="goals", module="study goals", text="population and target"),
        Item(
            name="reproducibility",
            module="computational reproducibility",
            text="data, code, environment and seed records",
        ),
        Item(name="quality", module="data quality", text="source and sample"),
        Item(
            name="preprocessing",
            module="data preprocessing",
            text="exclusions and transformations",
        ),
        Item(name="modeling", module="modeling", text="models and selection"),
        Item(
            name="leakage",
            module="data leakage",
            text="split independence and leakage screen",
        ),
        Item(
            name="metrics",
            module="metrics and uncertainty",
            text="metrics with intervals",
        ),
        Item(
            name="generalization",
            module="generalizability and limitations",
            text="where the results hold and where not",
        ),
    )
