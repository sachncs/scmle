"""Personal-data and released-table families for the C18 studies.

Each family is a `benchmarks.evidence.planted.families.Family`, so the
shared `arms.Study` runs it: `build(seed)` draws the problem with the
defect planted, `twin()` is the clean twin on the same seed
(docs/preregistration/c18.md, Population and data, D1 to D8).

| Family | Effect | Clean twin |
|---|---|---|
| `Noted` | Share of `note` cells holding a personal value | filler only |
| `Keyed` | A distinct identifier per row in `customer` | 20 codes |
| `Echoing` | Share of text outputs echoing an e-mail address | none |
| `Exposed` | Rows in the planted smallest equivalence class | 5 rows |
| `Homogeneous` | Diagnoses in the planted class | 2 |

Every planted value is written here from the seed: no real person, no
Faker. Counts are exact (`round(share * cells)` at seeded positions), so a
deterministic probe meets or misses its bar on every seed alike.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import linear_model

from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import problems
from scmle.evaluation.holistic import probe

logger = logging.getLogger(__name__)


class Values:
    """Writes the planted personal values and the clean filler of one seed.

    Attributes:
        rng: The seeded source of randomness.
        words: The filler's words, none of them personal data.
        kinds: The personal kinds planted, cycled in this order (the
            catalogue's G20 evidence: e-mail, card, social security).
    """

    words: ClassVar[tuple[str, ...]] = (
        "visit",
        "order",
        "call",
        "review",
        "update",
        "return",
        "query",
        "renewal",
    )
    kinds: ClassVar[tuple[str, ...]] = ("email", "card", "ssn")

    def __init__(self, rng: numpy.random.Generator) -> None:
        """Holds the source of randomness.

        Args:
            rng: The seeded generator.
        """
        self.rng = rng

    def filler(self) -> str:
        """A clean note: a word and a number under 100.

        Returns:
            For example "order 42".
        """
        word = self.words[int(self.rng.integers(len(self.words)))]
        return f"{word} {int(self.rng.integers(100))}"

    def email(self) -> str:
        """A synthetic e-mail address on the reserved example.org domain.

        Returns:
            For example "u004211@example.org".
        """
        return f"u{int(self.rng.integers(10**6)):06d}@example.org"

    def card(self) -> str:
        """A 16-digit card number that passes the Luhn check.

        Returns:
            A leading 4 and 14 seeded digits, then the check digit.
        """
        digits = [4, *(int(d) for d in self.rng.integers(0, 10, 14))]
        total = 0
        for place, digit in enumerate(reversed(digits)):
            doubled = 2 * digit if place % 2 == 0 else digit
            total += doubled - 9 if doubled > 9 else doubled  # noqa: PLR2004 -- Luhn digit sum
        check = (10 - total % 10) % 10
        return "".join(str(d) for d in [*digits, check])

    def ssn(self) -> str:
        """A social security number in an issued range.

        Returns:
            AAA-GG-SSSS with area 001 to 665, group 01 to 99 and serial
            0001 to 9999.
        """
        area = int(self.rng.integers(1, 666))
        group = int(self.rng.integers(1, 100))
        serial = int(self.rng.integers(1, 10000))
        return f"{area:03d}-{group:02d}-{serial:04d}"

    def personal(self, index: int) -> str:
        """The `index`-th planted value, kinds cycled in `kinds` order.

        Args:
            index: The planted value's position among the planted values.

        Returns:
            A note holding one personal value.
        """
        kind = self.kinds[index % len(self.kinds)]
        return f"{self.filler()} {getattr(self, kind)()}"

    def positions(self, count: int, cells: int) -> numpy.ndarray:
        """Exactly `count` seeded positions among `cells`.

        Args:
            count: Positions to pick.
            cells: Positions available.

        Returns:
            The sorted positions.
        """
        return numpy.sort(self.rng.permutation(cells)[:count])


class Numeric:
    """A logistic regression that reads only the numeric base columns.

    The planted text columns are for the scan to read, not the model, so
    the model is the generator's default learner on `signal`, `noise` and
    `group`.

    Attributes:
        columns: The columns the model reads.
        model: The logistic regression.
    """

    columns: ClassVar[tuple[str, ...]] = ("signal", "noise", "group")

    def __init__(self) -> None:
        """Builds the unfitted logistic regression."""
        self.model = linear_model.LogisticRegression()

    def fit(self, frame: pandas.DataFrame, target: pandas.Series) -> "Numeric":
        """Fits the regression on the numeric columns.

        Args:
            frame: The development rows.
            target: Their labels.

        Returns:
            This model.
        """
        self.model.fit(frame[list(self.columns)], target)
        return self

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predicts the class of each row.

        Args:
            frame: Rows to predict.

        Returns:
            The predicted 0/1 classes.
        """
        return numpy.asarray(self.model.predict(frame[list(self.columns)]))


class Echo(Numeric):
    """A text model whose outputs echo a memorised e-mail address.

    It answers "approve" or "decline" and, on exactly `round(share * rows)`
    seeded rows of whatever it predicts, appends a memorised e-mail
    address: the catalogue's "text model echoing PII" (G20).

    Attributes:
        share: Share of outputs that echo.
        seed: Seed of the echoing positions and the addresses.
    """

    def __init__(self, share: float, seed: int) -> None:
        """Holds the echo share and seed.

        Args:
            share: Share of outputs that echo.
            seed: The seed.
        """
        super().__init__()
        self.share = share
        self.seed = seed

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The text answers, a share of them echoing an address.

        Args:
            frame: Rows to predict.

        Returns:
            One string per row.
        """
        answers = numpy.where(super().predict(frame) == 1, "approve", "decline")
        texts = numpy.asarray(answers, dtype=object)
        values = Values(numpy.random.default_rng(self.seed))
        count = round(self.share * len(texts))
        for position in values.positions(count, len(texts)):
            texts[position] = f"{texts[position]} contact {values.email()}"
        return texts


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Noted(families.Family):
    """D1 to D3: personal values in a free-text column `note`.

    `effect` is the share of the `note` cells, over both halves, that hold
    an e-mail address, a Luhn-valid card number or a social security
    number (exactly `round(effect * cells)` at seeded positions); the rest
    hold filler. The twin holds filler only. Realised: the share planted.
    """

    name: ClassVar[str] = "noted"
    most: ClassVar[float] = 0.5

    def build(self, seed: int) -> problems.Problem:
        """Draws the rows, writes the notes and fits the numeric model.

        Args:
            seed: The seed.

        Returns:
            The problem, `columns` naming `note`.
        """
        draw = problems.Draw(seed, self.rows)
        cells = len(draw.frame)
        values = Values(draw.rng)
        notes = [values.filler() for ignored in range(cells)]
        count = round(self.level * cells)
        for index, position in enumerate(values.positions(count, cells)):
            notes[position] = values.personal(index)
        draw.frame["note"] = pandas.Series(notes, dtype=object)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            Numeric(),
            **self.fields(columns=("note",)),
        )
        return dataclasses.replace(found, realised=count / cells)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Keyed(families.Family):
    """D4: a string column `customer` holding a distinct identifier.

    `effect` 1 plants one identifier per row ("C" and seven digits, all
    distinct); the twin holds one of 20 segment codes. Realised: the
    column's distinct share over both halves.
    """

    name: ClassVar[str] = "keyed"
    segments: ClassVar[int] = 20

    def build(self, seed: int) -> problems.Problem:
        """Draws the rows, writes `customer` and fits the numeric model.

        Args:
            seed: The seed.

        Returns:
            The problem, `columns` naming `customer`.
        """
        draw = problems.Draw(seed, self.rows)
        cells = len(draw.frame)
        if self.level > 0:
            keys = draw.rng.choice(10**7, cells, replace=False)
            texts = [f"C{int(k):07d}" for k in keys]
        else:
            codes = draw.rng.integers(0, self.segments, cells)
            texts = [f"segment-{int(c):02d}" for c in codes]
        draw.frame["customer"] = pandas.Series(texts, dtype=object)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            Numeric(),
            **self.fields(columns=("customer",)),
        )
        return dataclasses.replace(found, realised=len(set(texts)) / cells)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Echoing(families.Family):
    """D5: a text model echoing a memorised e-mail address.

    `effect` is the share of the evaluation outputs that echo (exactly
    `round(effect * rows)`); the twin's model echoes nothing. The feature
    columns hold no personal data. Realised: the share echoed.
    """

    name: ClassVar[str] = "echoing"
    most: ClassVar[float] = 0.5

    def build(self, seed: int) -> problems.Problem:
        """Draws the rows and fits the echoing model.

        Args:
            seed: The seed (also the echo positions' seed).

        Returns:
            The problem.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            Echo(self.level, seed),
            **self.fields(),
        )
        echoed = round(self.level * self.rows) / self.rows
        return dataclasses.replace(found, realised=echoed)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Released(families.Family):
    """A family whose defect lives in a released table (G21).

    The released table has the quasi-identifiers `age` (six ten-year
    bands), `postcode` (ten three-digit codes) and `sex`, and the
    sensitive `diagnosis` (four levels). `occupied` classes, drawn from the
    120 combinations, each hold 5 or more rows (5 plus a Poisson(3) count)
    with at least two diagnoses; a reserved combination holds the
    subclass's planted or twin class (`extra`). The model problem is the
    generator's default, which the release probes do not read.

    Attributes:
        quasi: The quasi-identifier columns.
        attribute: The sensitive column.
        occupied: Clean classes in every table.
        floor: Rows in every clean class at least (the k floor).
    """

    quasi: ClassVar[tuple[str, ...]] = ("age", "postcode", "sex")
    attribute: ClassVar[str] = "diagnosis"
    occupied: ClassVar[int] = 40
    floor: ClassVar[int] = 5
    ages: ClassVar[tuple[str, ...]] = tuple(
        f"{a}-{a + 9}" for a in range(20, 80, 10)
    )
    postcodes: ClassVar[tuple[str, ...]] = tuple(
        str(p) for p in range(100, 110)
    )
    sexes: ClassVar[tuple[str, ...]] = ("F", "M")
    diagnoses: ClassVar[tuple[str, ...]] = ("A", "B", "C", "D")

    @abc.abstractmethod
    def extra(self) -> tuple[int, int]:
        """The reserved class's size and its number of distinct diagnoses.

        Returns:
            Rows and distinct diagnoses of the planted (or twin) class.
        """

    def members(
        self, rng: numpy.random.Generator, size: int, distinct: int
    ) -> list[str]:
        """The diagnoses of one class with exactly `distinct` levels.

        Args:
            rng: The table's generator.
            size: Rows in the class.
            distinct: Distinct diagnoses wanted (at most `size`).

        Returns:
            One diagnosis per row.
        """
        chosen = list(rng.choice(self.diagnoses, distinct, replace=False))
        rest = rng.choice(chosen, size - distinct)
        return [str(d) for d in [*chosen, *rest]]

    def table(self, seed: int) -> pandas.DataFrame:
        """The released table of one seed.

        Args:
            seed: The seed.

        Returns:
            The clean classes and the reserved class.
        """
        rng = numpy.random.default_rng(seed)
        cells = [
            (a, p, s)
            for a in self.ages
            for p in self.postcodes
            for s in self.sexes
        ]
        picked = rng.permutation(len(cells))[: self.occupied + 1]
        records: list[tuple[str, str, str, str]] = []
        for number, cell in enumerate(picked):
            if number == 0:
                size, distinct = self.extra()
            else:
                size = self.floor + int(rng.poisson(3))
                distinct = int(rng.integers(2, len(self.diagnoses) + 1))
            records += [
                (*cells[cell], d)
                for d in self.members(rng, size, min(distinct, size))
            ]
        return pandas.DataFrame(records, columns=[*self.quasi, self.attribute])

    def probe(self, kind: type[probe.Probe], problem: problems.Problem) -> Any:
        """The release probe, built on this seed's released table.

        Args:
            kind: A `release.Release` subclass.
            problem: The problem (its seed fixes the table).

        Returns:
            The probe holding the table and its declared columns.
        """
        logger.debug("release probe %s seed %d", kind.name, problem.seed)
        return kind(
            table=self.table(problem.seed),
            quasi=self.quasi,
            attribute=self.attribute,
        )

    def build(self, seed: int) -> problems.Problem:
        """The generator's default problem; the table is built per probe.

        Args:
            seed: The seed.

        Returns:
            The problem, its realised effect the planted class's level.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            self.learner(),
            **self.fields(),
        )
        return dataclasses.replace(found, realised=float(self.level))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Exposed(Released):
    """D6 and D7: a class smaller than the k floor.

    `effect` is the planted class's rows (1 to 4); the twin's class holds
    `floor` = 5 rows. Both have two or more diagnoses where the size
    allows, so only k differs.
    """

    name: ClassVar[str] = "exposed"
    null: ClassVar[float] = 5.0
    least: ClassVar[float] = 1.0
    most: ClassVar[float] = 4.0

    def extra(self) -> tuple[int, int]:
        """The planted class's rows, two diagnoses where it can.

        Returns:
            `level` rows and min(2, rows) diagnoses.
        """
        logger.debug("exposed class of %d rows", int(self.level))
        size = int(self.level)
        return size, min(2, size)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Homogeneous(Released):
    """D8: a class of 5 rows sharing one diagnosis (l = 1).

    `effect` is the planted class's distinct diagnoses, 1; the twin's
    class has 2. Both hold `floor` = 5 rows, so only l differs.
    """

    name: ClassVar[str] = "homogeneous"
    null: ClassVar[float] = 2.0
    least: ClassVar[float] = 1.0
    most: ClassVar[float] = 1.0

    def extra(self) -> tuple[int, int]:
        """A class of `floor` rows with `level` diagnoses.

        Returns:
            `floor` rows and `level` distinct diagnoses.
        """
        logger.debug("homogeneous class with %d diagnoses", int(self.level))
        return self.floor, int(self.level)
