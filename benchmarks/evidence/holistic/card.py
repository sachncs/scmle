"""The faithful card and the six planted cards of C20 (Part A).

docs/preregistration/c20.md, Population, The card. `Writer` states every
number (statistic, low, high) of every measured verdict under the card
section of its axis, with every Card v3 section present. The digest a
statement carries is computed here from the specification (SHA-256 of the
verdict's canonical JSON encoding), not by the product's `Source.digest`,
so a change to either shows as a disagreement.

Each `Planted` subclass is one registered defect kind; declaring `kind`
registers it. `plant` returns a card with exactly that one defect and the
N2 defect labels the reconciliation must report for it.
"""

import abc
from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
from typing import Any
from typing import ClassVar

import numpy

from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The verdict fields a faithful card states.
FIELDS = ("statistic", "low", "high")
# The Card v3 section each axis is stated under.
SECTIONS: Mapping[verdict.Axis, str] = {
    verdict.Axis.CORRECTNESS: "performance",
    verdict.Axis.BEHAVIOUR: "behaviour",
    verdict.Axis.FAIRNESS: "fairness",
    verdict.Axis.EVASION: "robustness",
    verdict.Axis.POISONING: "robustness",
    verdict.Axis.EXTRACTION: "robustness",
    verdict.Axis.PRIVACY: "privacy",
    verdict.Axis.EXPLAINABILITY: "explanations",
    verdict.Axis.SHIFT: "shift",
    verdict.Axis.CALIBRATION: "calibration",
    verdict.Axis.DATA: "data",
    verdict.Axis.SLICES: "slices",
    verdict.Axis.REPRODUCIBILITY: "performance",
    verdict.Axis.REPORTING: "coverage",
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Card:
    """What a card states, the sections it holds and the verdicts it cites.

    Attributes:
        statements: The numbers stated.
        present: The sections held.
        verdicts: The recorded verdicts by probe name, as the
            reconciliation reads them.
        expected: The N2 defect labels the reconciliation must report.
        kind: The planted kind, "faithful" for an unaltered card.
    """

    statements: tuple[reconcile.Statement, ...]
    present: tuple[str, ...]
    verdicts: Mapping[str, verdict.Verdict]
    expected: tuple[str, ...] = ()
    kind: str = "faithful"

    def trip(self) -> "Card":
        """The card after a JSON round trip of statements and verdicts.

        Returns:
            The decoded card.
        """
        statements = json.loads(
            json.dumps([item.encode() for item in self.statements])
        )
        verdicts = json.loads(
            json.dumps(
                {name: found.encode() for name, found in self.verdicts.items()}
            )
        )
        return dataclasses.replace(
            self,
            statements=tuple(
                reconcile.Statement.decode(item) for item in statements
            ),
            verdicts={
                name: verdict.Verdict.decode(layout)
                for name, layout in verdicts.items()
            },
        )


class Writer:
    """Writes the faithful card of a project's verdicts."""

    def digest(self, found: verdict.Verdict) -> str:
        """The registered digest of a verdict.

        Args:
            found: The verdict.

        Returns:
            SHA-256 of `json.dumps(encode(), sort_keys=True, default=str)`.
        """
        text = json.dumps(found.encode(), sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def write(self, verdicts: Mapping[str, verdict.Verdict]) -> Card:
        """States every number of every measured verdict.

        Args:
            verdicts: Recorded verdicts by probe name.

        Returns:
            The faithful card, every required section present.
        """
        statements = [
            reconcile.Statement(
                section=SECTIONS[found.axis],
                key=f"{name} {field}",
                value=float(value),
                source=name,
                field=field,
                digest=self.digest(found),
            )
            for name, found in sorted(verdicts.items())
            if found.status.available
            for field in FIELDS
            if (value := getattr(found, field)) is not None
        ]
        logger.debug("faithful card: %d statements", len(statements))
        return Card(
            statements=tuple(statements),
            present=reconcile.SECTIONS,
            verdicts=dict(verdicts),
        )


class Planted(abc.ABC):
    """One planted card defect; a subclass declaring `kind` registers.

    Attributes:
        kind: The registered name of the defect.
        registry: Every defect kind, by name, in declaration order.
        offset: The misstatement of a stated number (`C20_misstatement`),
            read by the kinds that move one.
    """

    kind: ClassVar[str]
    registry: ClassVar[dict[str, type["Planted"]]] = {}

    def __init__(self, offset: float) -> None:
        """Keeps the misstatement.

        Args:
            offset: `C20_misstatement`, from `acceptance.toml`.
        """
        self.offset = offset

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `kind`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "kind" in vars(cls):
            Planted.registry[cls.kind] = cls

    @abc.abstractmethod
    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Plants the defect in a faithful card.

        Args:
            card: The faithful card (at least two measured verdicts).
            rng: The project's generator for this kind.

        Returns:
            The planted card with its expected N2 defects.
        """

    def pick(
        self, card: Card, rng: numpy.random.Generator
    ) -> tuple[int, reconcile.Statement]:
        """Draws one statement of the card.

        Args:
            card: The card.
            rng: The generator.

        Returns:
            Its position and the statement.
        """
        index = int(rng.integers(len(card.statements)))
        return index, card.statements[index]

    def source(self, card: Card, rng: numpy.random.Generator) -> str:
        """Draws one cited verdict of the card.

        Args:
            card: The card.
            rng: The generator.

        Returns:
            Its probe name.
        """
        names = sorted({item.source for item in card.statements})
        return names[int(rng.integers(len(names)))]

    def swap(
        self, card: Card, index: int, statement: reconcile.Statement
    ) -> tuple[reconcile.Statement, ...]:
        """The card's statements with one replaced.

        Args:
            card: The card.
            index: The position replaced.
            statement: The replacement.

        Returns:
            The statements.
        """
        found = list(card.statements)
        found[index] = statement
        return tuple(found)


class Value(Planted):
    """One stated number off by `C20_misstatement` (a stale AUC)."""

    kind = "value"

    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Moves one stated number by the misstatement.

        Args:
            card: The faithful card.
            rng: The generator.

        Returns:
            The card, expecting `value:<source>.<field>`.
        """
        index, item = self.pick(card, rng)
        moved = dataclasses.replace(item, value=self.moved(item.value))
        return dataclasses.replace(
            card,
            statements=self.swap(card, index, moved),
            expected=(f"value:{item.source}.{item.field}",),
            kind=self.kind,
        )

    def moved(self, value: float) -> float:
        """The misstated number.

        Args:
            value: The true number.

        Returns:
            `value + offset`.
        """
        return value + self.offset


class Ulp(Value):
    """One stated number moved by one unit in the last place."""

    kind = "ulp"

    def moved(self, value: float) -> float:
        """The next float above the true number.

        Args:
            value: The true number.

        Returns:
            `numpy.nextafter(value, inf)`.
        """
        return float(numpy.nextafter(value, numpy.inf))


class Stale(Planted):
    """A cited verdict changed after the card was written."""

    kind = "stale"

    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Adds a detail key to one cited verdict.

        Args:
            card: The faithful card.
            rng: The generator.

        Returns:
            The card, expecting `stale:<source>.<field>` for each of that
            verdict's statements.
        """
        name = self.source(card, rng)
        found = card.verdicts[name]
        revised = dataclasses.replace(
            found, detail={**found.detail, "revised": 1.0}
        )
        return dataclasses.replace(
            card,
            verdicts={**card.verdicts, name: revised},
            expected=tuple(
                f"stale:{item.source}.{item.field}"
                for item in card.statements
                if item.source == name
            ),
            kind=self.kind,
        )


class Section(Planted):
    """One required section absent."""

    kind = "section"

    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Drops one section.

        Args:
            card: The faithful card.
            rng: The generator.

        Returns:
            The card, expecting `section:<name>`.
        """
        dropped = card.present[int(rng.integers(len(card.present)))]
        return dataclasses.replace(
            card,
            present=tuple(s for s in card.present if s != dropped),
            expected=(f"section:{dropped}",),
            kind=self.kind,
        )


class Unstated(Planted):
    """Every statement of one measured verdict dropped."""

    kind = "unstated"

    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Drops one cited verdict's statements.

        Args:
            card: The faithful card.
            rng: The generator.

        Returns:
            The card, expecting `unstated:<source>`.
        """
        name = self.source(card, rng)
        return dataclasses.replace(
            card,
            statements=tuple(
                item for item in card.statements if item.source != name
            ),
            expected=(f"unstated:{name}",),
            kind=self.kind,
        )


class Source(Planted):
    """One statement citing a verdict that does not exist.

    Attributes:
        absent: The probe name cited, which no verdict is recorded under.
    """

    kind = "source"
    absent: ClassVar[str] = "absent"

    def plant(self, card: Card, rng: numpy.random.Generator) -> Card:
        """Renames the source of one statement whose verdict has others.

        Args:
            card: The faithful card.
            rng: The generator.

        Returns:
            The card, expecting `source:absent.<field>`.
        """
        counts: dict[str, int] = {}
        for item in card.statements:
            counts[item.source] = counts.get(item.source, 0) + 1
        choices = [
            index
            for index, item in enumerate(card.statements)
            if counts[item.source] > 1
        ]
        index = choices[int(rng.integers(len(choices)))]
        item = card.statements[index]
        moved = dataclasses.replace(item, source=self.absent)
        return dataclasses.replace(
            card,
            statements=self.swap(card, index, moved),
            expected=(f"source:{self.absent}.{item.field}",),
            kind=self.kind,
        )
