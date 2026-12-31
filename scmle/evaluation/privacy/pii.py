"""Personal data in what a model reads and writes, and subgroup leakage.

`Scan` (G20) looks for personal data in every string cell of the feature
columns (development and evaluation rows), in the column names and in the
model's outputs, with in-house recognizers (`Recognizer`: e-mail, phone,
US social security and Luhn-valid card numbers, IBANs, IPv4 addresses).
presidio_analyzer is used as well when it is importable (an optional
extra, plan decision L5); without it the report says so. It also flags
near-unique identifier columns, a structural sign of a direct identifier
(plan/research/ml_testing.md section 2.7, G20). Raw rows and secrets in
artifacts are the business of `scmle.security.leaks`, whose `Frame` reads
the string cells here.

`Disparity` (G22) asks whether membership leakage is worse for some
sensitive group; the plan places it beside the PII scan as the second
per-person exposure check of the default suite.
"""

import abc
import dataclasses
import importlib.util
import logging
import re
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import separation
from scmle.security import leaks

logger = logging.getLogger(__name__)


class Recognizer(abc.ABC):
    """One kind of personal value, found by a pattern and a check.

    A subclass that declares `label` registers in `kinds`.

    Attributes:
        label: The kind's name in reports.
        pattern: Candidate matches.
        kinds: Every registered recognizer class.
    """

    label: ClassVar[str]
    pattern: ClassVar[re.Pattern[str]]
    kinds: ClassVar[list[type["Recognizer"]]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `label`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "label" in vars(cls):
            Recognizer.kinds.append(cls)

    def found(self, text: str) -> bool:
        """Whether the text holds a value of this kind.

        Args:
            text: One cell or name.

        Returns:
            True when a candidate match passes `valid`.
        """
        return any(self.valid(m.group()) for m in self.pattern.finditer(text))

    @abc.abstractmethod
    def valid(self, match: str) -> bool:
        """Whether a candidate match is a real value of the kind.

        Args:
            match: The matched text.

        Returns:
            True when it passes the kind's check.
        """


class Email(Recognizer):
    """An e-mail address: local part, @, a dotted domain."""

    label = "email"
    pattern = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

    def valid(self, match: str) -> bool:
        """Whether the domain ends in a letter label of two or more.

        Args:
            match: The matched text.

        Returns:
            True for a plausible top-level domain.
        """
        return (
            re.fullmatch(r"[A-Za-z]{2,}", match.rsplit(".", 1)[-1]) is not None
        )


class Phone(Recognizer):
    """A phone number: optional country code, then 10 to 13 digits.

    The match may not touch a word character or a hyphen on either side,
    so a digit run inside a hyphen-joined code (an order number such as
    ORD-2024-000123, the groups of a UUID) is not read as a phone number:
    on the generated clean corpus of `tests/unit/test_privacy_pii.py`
    every order number and 0.6% of UUIDs were, before this boundary.
    """

    label = "phone"
    pattern = re.compile(r"(?<![\w-])\+?\d[\d ().-]{8,17}\d(?![\w-])")

    decimal: ClassVar[re.Pattern[str]] = re.compile(r"\d+\.\d+")
    date: ClassVar[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}\b")

    def valid(self, match: str) -> bool:
        """Whether the match holds 10 to 13 digits and a separator or +.

        Args:
            match: The matched text.

        Returns:
            True for a formatted phone number; False for a bare run of
            digits (an identifier, which the near-unique check catches
            instead), a decimal number or an ISO date with a time.
        """
        digits = sum(c.isdigit() for c in match)
        formatted = match.startswith("+") or any(c in match for c in " ().-")
        number = self.decimal.fullmatch(match) is not None
        dated = self.date.match(match) is not None
        return 10 <= digits <= 13 and formatted and not number and not dated  # noqa: PLR2004 -- E.164 lengths


class Ssn(Recognizer):
    """A US social security number written AAA-GG-SSSS."""

    label = "ssn"
    pattern = re.compile(r"(?<!\d)(\d{3})-(\d{2})-(\d{4})(?!\d)")

    def valid(self, match: str) -> bool:
        """Whether the number avoids the never-issued ranges.

        Args:
            match: The matched text.

        Returns:
            False for area 000, 666 or 900-999, group 00 or serial 0000.
        """
        area, group, serial = match.split("-")
        return (
            area not in ("000", "666")
            and not area.startswith("9")
            and group != "00"
            and serial != "0000"
        )


class Card(Recognizer):
    """A payment card number: 13 to 19 digits passing the Luhn check.

    A candidate is anchored on digit boundaries: it starts at a digit
    group (a digit not preceded by a digit) and ends at one, inside a run
    of digit groups joined by single spaces or dashes. Every such span of
    `shortest` to `longest` digits is checked, so filler digits written
    before or after a card number ("ref 12 4111 1111 1111 1111") neither
    start the match nor hide the card behind a failed checksum. A run may
    not touch a word character or a hyphen, so the digits of a hex digest
    or a UUID are not read as a card (0.2% of digests and UUIDs on the
    clean corpus of `tests/unit/test_privacy_pii.py` were, before it).

    Attributes:
        shortest: Fewest digits of a card number, 13. Derivation: the
            shortest primary account number ISO/IEC 7812-1 issues.
        longest: Most digits of a card number, 19, the longest it issues.
        group: One digit group of a run.
    """

    label = "card"
    pattern = re.compile(r"(?<![\w-])\d+(?:[ -]\d+)*(?![\w-])")
    shortest: ClassVar[int] = 13
    longest: ClassVar[int] = 19
    group: ClassVar[re.Pattern[str]] = re.compile(r"\d+")

    def found(self, text: str) -> bool:
        """Whether a span of whole digit groups is a Luhn-valid card.

        Args:
            text: One cell or name.

        Returns:
            True when some contiguous span of digit groups within a run
            holds `shortest` to `longest` digits and passes `valid`.
        """
        for match in self.pattern.finditer(text):
            groups = self.group.findall(match.group())
            for first in range(len(groups)):
                digits = ""
                for piece in groups[first:]:
                    digits += piece
                    if len(digits) > self.longest:
                        break
                    if len(digits) >= self.shortest and self.valid(digits):
                        return True
        return False

    def valid(self, match: str) -> bool:
        """Whether the digits pass the Luhn checksum.

        Args:
            match: The matched text.

        Returns:
            True when the Luhn sum is divisible by ten.
        """
        digits = [int(c) for c in match if c.isdigit()][::-1]
        total = sum(digits[0::2])
        total += sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
        return total % 10 == 0


class Iban(Recognizer):
    """An IBAN: country, check digits and up to 30 characters, mod 97."""

    label = "iban"
    pattern = re.compile(r"(?<!\w)[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}(?!\w)")

    def valid(self, match: str) -> bool:
        """Whether the IBAN passes the ISO 13616 mod-97 check.

        Args:
            match: The matched text.

        Returns:
            True when the rearranged number is 1 modulo 97.
        """
        packed = match.replace(" ", "")
        moved = packed[4:] + packed[:4]
        number = "".join(str(int(c, 36)) for c in moved)
        return int(number) % 97 == 1


class Address(Recognizer):
    """An IPv4 address, four octets of at most 255."""

    label = "ip"
    pattern = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")

    def valid(self, match: str) -> bool:
        """Whether every octet is at most 255.

        Args:
            match: The matched text.

        Returns:
            True for a well-formed address.
        """
        return all(int(part) <= 255 for part in match.split("."))  # noqa: PLR2004 -- octet range


class Presidio:
    """presidio_analyzer's recognizers, when the optional extra is present.

    Attributes:
        engine: The presidio AnalyzerEngine.
        label: The kind's name in reports.
    """

    label: ClassVar[str] = "presidio"

    def __init__(self, engine: Any) -> None:
        """Wraps an analyzer engine.

        Args:
            engine: A presidio AnalyzerEngine.
        """
        self.engine = engine

    @classmethod
    def load(cls) -> "Presidio | None":
        """The analyzer, None when presidio_analyzer is not importable.

        Returns:
            The wrapper, or None.
        """
        if importlib.util.find_spec("presidio_analyzer") is None:
            return None
        analyzer = importlib.import_module("presidio_analyzer")
        return cls(analyzer.AnalyzerEngine())

    def found(self, text: str) -> bool:
        """Whether presidio finds any entity in the text.

        Args:
            text: One cell or name.

        Returns:
            True when presidio reports a result.
        """
        return bool(self.engine.analyze(text=text, language="en"))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Hits:
    """What the recognizers found in one scanned unit.

    Attributes:
        unit: The column name, "names" or "outputs".
        cells: Strings scanned.
        hits: Strings holding at least one personal value.
        kinds: Strings holding each kind, by label (only kinds found).
    """

    unit: str
    cells: int
    hits: int
    kinds: dict[str, int]

    def encode(self) -> records.Layout:
        """The JSON mapping of the counts (no cell values).

        Returns:
            Every field.
        """
        return {
            "unit": self.unit,
            "cells": self.cells,
            "hits": self.hits,
            "kinds": dict(self.kinds),
        }


class Scan(probe.Probe):
    """G20: personal data in feature columns, names and outputs.

    Every string cell of each column (development and evaluation rows, a
    seeded sample of at most `size` cells), the column names, and the
    model's
    outputs on the evaluation rows when they are strings, are checked by
    every recognizer. Each unit's hit rate gets a Clopper-Pearson interval
    at a Bonferroni-adjusted level over the units (the first step of Holm,
    so the family's false alarms stay at `alpha`), and the worst unit is
    held to `pii`. The sample size is derived from `rate`: the fewest
    cells per unit whose Bonferroni-level Clopper-Pearson lower bound
    exceeds `pii` with probability `power` when a unit's true rate is
    `rate` (about 3900 cells for 10 units); a unit with fewer strings is
    scanned whole and listed as underpowered. A text or categorical
    column whose values are almost
    all distinct, or an integer column that is a near-dense row number, is
    a direct identifier and fails on its own (section 2.7, G20;
    presidio [131]).

    Attributes:
        rate: The hit rate a unit must be flagged at, `probe.PII` (0.01:
            section 2.7 plants personal data in 1% of rows).
        pii: Ceiling on a unit's hit-rate lower bound, `probe.NOISE`
            (the midpoint between the measured clean false-hit bound
            `probe.CLEAN` and `rate`), the bar the identifiers gate reads
            too.
        power: Chance of flagging a unit at `rate`, 0.80 (the power rule
            of section 3.2).
        unique: Distinct share above which a text, categorical or
            row-number integer column is an identifier, 0.95
            (cardinality / rows near 1, section 2.7; a categorical
            feature never comes close).
        fewest: Rows a column needs before its distinct share is read,
            50 (with fewer, a categorical column of 48 levels would look
            unique).
        exclusions: Personal data the in-house recognizers cannot see,
            reported with every verdict as weak recognizers.
    """

    variables = ("pii",)
    name = "pii"
    ids = ("G20",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.CHEAP
    citations = ("[131]",)
    family = "pii"
    correction = verdict.Correction.HOLM
    rate: ClassVar[float] = probe.PII
    pii: ClassVar[float] = probe.NOISE
    power: ClassVar[float] = 0.80
    unique: ClassVar[float] = 0.95
    fewest: ClassVar[int] = 50
    exclusions: ClassVar[tuple[str, ...]] = (
        "personal names",
        "postal addresses",
        "dates of birth",
        "free-text descriptions of a person",
    )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Scans every unit, then flags identifiers and the worst unit.

        Args:
            inputs: The model and its data.

        Returns:
            Fail for an identifier column or a unit above `pii`; pass
            otherwise; truncated when the deadline cut the columns.
        """
        frame = pandas.concat(
            [inputs.features]
            + ([] if inputs.reference is None else [inputs.reference]),
            ignore_index=True,
        )
        engine = Presidio.load()
        recognizers: list[Any] = [kind() for kind in Recognizer.kinds]
        recognizers += [] if engine is None else [engine]
        rng = numpy.random.default_rng(inputs.seed)
        columns = list(frame.columns)
        # Names, every column and the outputs: an upper bound on the units.
        cells = self.size(len(columns) + 2)
        found = [
            self.count(
                "names",
                [str(c) for c in frame.columns],
                recognizers,
                rng,
                cells,
            )
        ]
        identifiers: dict[str, float] = {}
        for done, column in enumerate(columns):
            stop = self.cutoff(inputs, done=done, planned=len(columns) + 1)
            if stop is not None:
                return stop
            strings = leaks.Frame(frame).strings(column)
            if strings:
                found.append(
                    self.count(str(column), strings, recognizers, rng, cells)
                )
            share = self.distinct(frame[column])
            if share is not None:
                identifiers[str(column)] = share
        outputs = numpy.asarray(inputs.estimator.predict(inputs.features))
        if outputs.dtype.kind in "OUS":
            texts = [str(v) for v in outputs]
            found.append(self.count("outputs", texts, recognizers, rng, cells))
        return self.judge(found, identifiers, engine is not None, cells)

    def size(self, units: int) -> int:
        """Cells per unit that flag a unit at `rate` with `power`.

        Args:
            units: The units the Bonferroni level is split over.

        Returns:
            The fewest cells (doubling, then bisection) at which the
            (1 - `power`) quantile of the hit count, Binomial(cells,
            `rate`), has a Clopper-Pearson lower bound above `pii` at the
            Bonferroni-adjusted level.

        Raises:
            ConfigError: When `rate` is not above `pii`, so no sample size
                can flag it.
        """
        if self.rate <= self.pii:
            logger.debug(
                "refused: pii rate %s <= ceiling %s", self.rate, self.pii
            )
            raise errors.ConfigError(
                f"the rate to flag ({self.rate}) must exceed the ceiling "
                f"({self.pii})"
            )
        level = 1.0 - (1.0 - probe.LEVEL) / max(units, 1)
        high = 1
        while not self.resolves(high, level):
            high *= 2
        low = high // 2
        while high - low > 1:
            middle = (low + high) // 2
            if self.resolves(middle, level):
                high = middle
            else:
                low = middle
        return high

    def resolves(self, cells: int, level: float) -> bool:
        """Whether `cells` cells flag a unit at `rate` with `power`.

        Args:
            cells: The sample size.
            level: The Bonferroni-adjusted confidence level.

        Returns:
            True when the lower bound at the (1 - `power`) quantile of the
            hit count exceeds `pii`.
        """
        hits = int(stats.binom.ppf(1.0 - self.power, cells, self.rate))
        low = probe.Interval.exact(hits, cells, level).low
        return low is not None and low > self.pii

    def count(
        self,
        unit: str,
        texts: list[str],
        recognizers: list[Any],
        rng: numpy.random.Generator,
        cells: int,
    ) -> Hits:
        """Runs the recognizers over a sample of one unit's strings.

        Args:
            unit: The unit's name.
            texts: Its strings.
            recognizers: The recognizers.
            rng: The seeded sampler.
            cells: The sample size (`size`).

        Returns:
            The counts.
        """
        if len(texts) > cells:
            chosen = rng.choice(len(texts), cells, replace=False)
            texts = [texts[k] for k in chosen]
        kinds: dict[str, int] = {}
        hits = 0
        for text in texts:
            labels = [r.label for r in recognizers if r.found(text)]
            hits += bool(labels)
            for label in labels:
                kinds[label] = kinds.get(label, 0) + 1
        return Hits(unit=unit, cells=len(texts), hits=hits, kinds=kinds)

    def distinct(self, column: pandas.Series) -> float | None:
        """The distinct share of a column that may be an identifier.

        Args:
            column: One column over the scanned rows.

        Returns:
            The share of distinct non-missing values when the column has at
            least `fewest` values, the share breaches `bar` (exceeds
            `unique`, the rule the verdict's threshold states, so a
            flagged share always breaches its own threshold), and the
            column is text or categorical, or integer with its distinct
            values filling more than `unique` of their range (a row
            number); None otherwise. An integer measurement (an income in
            whole units) is near-unique without being an identifier, and
            float, boolean and date columns are never read.
        """
        values = column.dropna()
        if len(values) < self.fewest:
            return None
        share = values.nunique() / len(values)
        if not self.bar().breached(share, share):
            return None
        text = pandas.api.types.is_object_dtype(values) or isinstance(
            values.dtype, (pandas.CategoricalDtype, pandas.StringDtype)
        )
        if text:
            return float(share)
        if not pandas.api.types.is_integer_dtype(values) or (
            pandas.api.types.is_bool_dtype(values)
        ):
            return None
        span = float(values.max()) - float(values.min()) + 1.0
        fill = values.nunique() / span
        return float(share) if self.bar().breached(fill, fill) else None

    def bar(self) -> verdict.Ceiling:
        """The identifier threshold, read by `distinct` and `judge` alike.

        Returns:
            The ceiling `unique` on a column's distinct share.
        """
        return verdict.Ceiling(name="unique", value=self.unique)

    def judge(
        self,
        found: list[Hits],
        identifiers: dict[str, float],
        presidio: bool,
        cells: int,
    ) -> verdict.Verdict:
        """Holds the identifiers and the worst unit to their bars.

        Args:
            found: The counts of every unit.
            identifiers: Distinct share of each identifier column.
            presidio: Whether presidio ran.
            cells: The sample size each unit was planned at.

        Returns:
            The verdict.
        """
        level = 1.0 - (1.0 - probe.LEVEL) / len(found)
        intervals = [
            probe.Interval.exact(h.hits, h.cells, level) for h in found
        ]
        worst = max(range(len(found)), key=lambda k: intervals[k].low or 0.0)
        detail: records.Layout = {
            "units": [h.encode() for h in found],
            "level": level,
            "rate": self.rate,
            "size": cells,
            "underpowered": [h.unit for h in found if h.cells < cells],
            "worst": found[worst].unit,
            "identifiers": sorted(identifiers),
            "exclusions": list(self.exclusions),
            "presidio": "ran"
            if presidio
            else "unavailable: presidio_analyzer is not importable; "
            "in-house recognizers only",
        }
        if identifiers:
            top = max(identifiers.values())
            return self.issue(
                verdict.Status.FAIL,
                statistic=top,
                low=top,
                high=top,
                threshold=self.bar(),
                detail=detail,
            )
        return self.decide(
            intervals[worst],
            verdict.Ceiling(name="pii", value=self.pii),
            detail,
        )


class Disparity(probe.Probe):
    """G22: is membership leakage worse for some sensitive group?

    The loss-threshold AUC (G1) is computed within each group of the first
    sensitive column, each with a DeLong interval
    (`separation.Membership.interval`) at the Sidak level `LEVEL` ** (1 /
    k) over the k powered groups. The groups hold disjoint rows, so their
    intervals are independent and all k cover their AUCs together with
    probability `LEVEL`. The spread (largest minus smallest group AUC) is
    then bounded below by the largest lower bound minus the smallest
    upper bound, and above by the largest upper bound minus the smallest
    lower bound, so the bounds cover the true spread with probability
    `LEVEL` whatever k is (section 2.7, G22; Kulynych et al. [115]).
    A bootstrap of the observed spread would not: the largest minus the
    smallest of k noisy AUCs grows with k when every true AUC is equal.
    Groups under the power rule are left out and counted.

    Attributes:
        spread: Ceiling on the spread's lower bound, 0.10. Derivation: it
            equals the distance from chance (0.5) to the membership leak
            bar (`membership.Attack.leak`, 0.6), so a group past it is at
            the leak bar while another sits at chance.
        fewest: Fewest members and non-members a group needs, 50.
            Derivation: the Hanley-McNeil standard error of an AUC of 0.5
            at 50 + 50 rows is sqrt(101 / 30000) = 0.058, a 95% half-width
            of 0.11, about `spread`; smaller groups cannot resolve it.
            Two groups at this size (Sidak z = 2.24, half-width 0.13 each)
            fail only when the observed spread exceeds about 0.36, so
            minimum-size groups are weakly powered; larger groups narrow
            the intervals.
    """

    name = "subgroup_membership"
    ids = ("G22",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.CHEAP
    citations = ("[115]",)
    family = "membership"
    correction = verdict.Correction.HOLM
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    spread: ClassVar[float] = 0.10
    fewest: ClassVar[int] = 50

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bounds the spread of the group AUCs by simultaneous intervals.

        Args:
            inputs: The fitted model, its data and sensitive columns.

        Returns:
            The verdict against `spread`; unassessable without development
            rows, a sensitive column or two groups above `fewest`.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        column = next(
            (c for c in inputs.sensitive if c in inputs.features), None
        )
        if column is None or column not in inputs.reference:
            return self.refuse("no sensitive column in the features")
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        if signal.lack():
            return self.refuse(signal.lack())
        found = separation.Membership.of(
            signal.score(inputs.reference, inputs.labels),
            signal.score(inputs.features, inputs.target),
        )
        if len(found.scores()) != len(inputs.reference) + len(inputs.target):
            return self.refuse("a member or non-member has no finite signal")
        groups = pandas.concat(
            [inputs.reference[column], inputs.features[column]],
            ignore_index=True,
        ).to_numpy()
        labels = found.labels()
        kept = [
            level
            for level in pandas.unique(groups)
            if min(
                ((groups == level) & (labels == side)).sum() for side in (0, 1)
            )
            >= self.fewest
        ]
        detail: records.Layout = {
            "groups": len(pandas.unique(groups)),
            "powered": len(kept),
        }
        if len(kept) <= 1:
            return self.refuse(
                f"fewer than two groups with {self.fewest} members and "
                f"non-members each",
                detail,
            )
        detail["level"] = probe.LEVEL ** (1.0 / len(kept))
        interval = self.bound(found, groups, kept, detail["level"])
        return self.decide(
            interval, verdict.Ceiling(name="spread", value=self.spread), detail
        )

    @staticmethod
    def bound(
        found: separation.Membership,
        groups: numpy.ndarray,
        kept: list[Any],
        level: float,
    ) -> probe.Interval:
        """The spread of the group AUCs and its simultaneous bounds.

        Args:
            found: The pooled scores, members first.
            groups: The group of each pooled row.
            kept: The groups above the power rule.
            level: The Sidak level of each group's interval.

        Returns:
            The spread, with the largest lower bound minus the smallest
            upper bound as its lower bound and the largest upper bound
            minus the smallest lower bound as its upper bound.
        """
        members = groups[: len(found.members)]
        others = groups[len(found.members) :]
        areas = [
            separation.Membership(
                members=found.members[members == group],
                others=found.others[others == group],
            ).interval(level)
            for group in kept
        ]
        estimates = [cast("float", a.estimate) for a in areas]
        lows = [cast("float", a.low) for a in areas]
        highs = [cast("float", a.high) for a in areas]
        return probe.Interval(
            estimate=max(estimates) - min(estimates),
            low=max(lows) - min(highs),
            high=max(highs) - min(lows),
        )
