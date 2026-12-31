"""Multiplicity across the holistic suite: Holm or BH per family.

Dozens of tests per project at size `alpha` produce false alarms by chance
(plan/research/ml_testing.md section 4.4). Verdicts that share a `family`
(fairness gaps, slices, per-feature drift) are corrected together with the
family's declared `verdict.Correction`: Holm where any false alarm matters,
Benjamini-Hochberg where discovery is the goal (section 0). The report
also states the expected number of false alarms: under the global null each
measured verdict alarms with probability `alpha`, so `alpha * m` of `m`
measured verdicts alarm on average before any correction.

A verdict's p-value is read from its `detail` under `Multiplicity.key`. A
measured family member without one is counted with p = 1, which keeps the
correction valid (an extra hypothesis that is never rejected can only make
Holm and BH more conservative) and is listed under `Family.missing`.

A family is corrected with one procedure. When its members declare
different corrections (an evasion family whose cheap probe declares none
and whose attacks declare Holm, or J8-J10 and I1 sharing a family across
modules), the strictest declared correction is used, in the order of
`STRICTNESS`, and every declared correction is recorded in
`Family.declared`: Holm controls the familywise error under any
dependence, which implies FDR control, so it is valid for members that
asked for BH or none; the converse is not.

Guarantees, as stated in `scmle.assurance.ledger.multiplicity` (whose
sources are cited there): Holm (1979) controls the familywise error rate at
`alpha` under any dependence; Benjamini and Hochberg (1995) control the
false discovery rate at `alpha * m0 / m` for independent or positively
regression dependent p-values. The evaluation layer may not import the
assurance layer, so the two step procedures are written again here, on
adjusted p-values.

The corrections read verdicts only; they never change a verdict's status.
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Corrections from the least to the most conservative. Derivation: an
# uncorrected family controls nothing; BH controls the false discovery
# rate; Holm controls the familywise error rate, which bounds the false
# discovery rate too (FDR <= FWER), so a later entry is valid wherever an
# earlier one was asked for.
STRICTNESS = (
    verdict.Correction.NONE,
    verdict.Correction.BH,
    verdict.Correction.HOLM,
)


class Procedure(abc.ABC):
    """One multiplicity procedure: how a family's p-values are adjusted.

    Each subclass names the `verdict.Correction` it implements and
    registers itself in `kinds`, so a family picks its procedure without a
    branch per correction.

    Attributes:
        correction: The correction this procedure implements.
        guarantee: What the procedure controls, and under which assumption.
        kinds: The procedure class of every correction.
    """

    correction: ClassVar[verdict.Correction]
    guarantee: ClassVar[str]
    kinds: ClassVar[dict[verdict.Correction, type["Procedure"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the procedure under its correction.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Procedure.kinds[cls.correction] = cls

    @classmethod
    def of(cls, correction: verdict.Correction) -> "Procedure":
        """The procedure of one correction.

        Args:
            correction: The declared correction.

        Returns:
            An instance of the registered procedure.
        """
        return Procedure.kinds[correction]()

    @abc.abstractmethod
    def adjust(self, pvalues: numpy.ndarray) -> numpy.ndarray:
        """Adjusts a family's p-values.

        Args:
            pvalues: One p-value per hypothesis, each in [0, 1].

        Returns:
            The adjusted p-values in the input order, each in [0, 1].
        """


class Plain(Procedure):
    """No correction: each verdict stands at its own size."""

    correction = verdict.Correction.NONE
    guarantee = "none: each test at its own size alpha"

    def adjust(self, pvalues: numpy.ndarray) -> numpy.ndarray:
        """Returns the p-values unchanged.

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            A copy of the p-values.
        """
        return numpy.array(pvalues, dtype=float)


class Holm(Procedure):
    """Holm step-down: the k-th smallest p-value is scaled by m - k + 1."""

    correction = verdict.Correction.HOLM
    guarantee = "FWER <= alpha under arbitrary dependence"

    def adjust(self, pvalues: numpy.ndarray) -> numpy.ndarray:
        """Holm-adjusted p-values (running maximum from the smallest up).

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            The adjusted p-values in the input order.
        """
        values = numpy.asarray(pvalues, dtype=float)
        count = len(values)
        order = numpy.argsort(values, kind="stable")
        scaled = values[order] * (count - numpy.arange(count))
        adjusted = numpy.minimum(numpy.maximum.accumulate(scaled), 1.0)
        out = numpy.empty(count)
        out[order] = adjusted
        return out


class Hochberg(Procedure):
    """Benjamini-Hochberg step-up: the k-th smallest is scaled by m / k."""

    correction = verdict.Correction.BH
    guarantee = (
        "FDR <= alpha * m0 / m for independent or positively regression "
        "dependent p-values"
    )

    def adjust(self, pvalues: numpy.ndarray) -> numpy.ndarray:
        """BH-adjusted p-values (running minimum from the largest down).

        Args:
            pvalues: One p-value per hypothesis.

        Returns:
            The adjusted p-values in the input order.
        """
        values = numpy.asarray(pvalues, dtype=float)
        count = len(values)
        order = numpy.argsort(values, kind="stable")
        scaled = values[order] * count / numpy.arange(1, count + 1)
        adjusted = numpy.minimum.accumulate(scaled[::-1])[::-1]
        out = numpy.empty(count)
        out[order] = numpy.minimum(adjusted, 1.0)
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Entry:
    """One measured verdict of a family, after correction.

    Attributes:
        name: The probe name (diagnostics stem).
        status: The verdict's own status, unchanged by the correction.
        pvalue: Its p-value, None when the verdict states none.
        adjusted: The adjusted p-value, None without a p-value.
        survives: Whether it is still rejected after the correction, None
            without a p-value.
    """

    name: str
    status: verdict.Status
    pvalue: float | None = None
    adjusted: float | None = None
    survives: bool | None = None

    def encode(self) -> records.Layout:
        """The JSON mapping of the entry.

        Returns:
            Every field, the status as its value.
        """
        return {
            "name": self.name,
            "status": self.status.value,
            "pvalue": self.pvalue,
            "adjusted": self.adjusted,
            "survives": self.survives,
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads an entry written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The entry.
        """
        survives = layout.get("survives")
        return cls(
            name=str(layout["name"]),
            status=verdict.Verdict.pick(verdict.Status, layout["status"]),
            pvalue=verdict.Verdict.number(layout.get("pvalue")),
            adjusted=verdict.Verdict.number(layout.get("adjusted")),
            survives=None if survives is None else bool(survives),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Family:
    """A corrected family and the false alarms it can be expected to raise.

    Attributes:
        name: The family name.
        correction: The correction applied.
        guarantee: What that correction controls.
        alpha: The per-test size.
        entries: The measured members, after correction.
        expected: Expected false alarms under the global null before any
            correction, `alpha` times the measured members.
        missing: Measured members without a p-value (counted as p = 1).
        declared: Every correction the members declared, in `STRICTNESS`
            order; more than one means the strictest was applied.
        excluded: Members that measured nothing (skipped, unassessable or
            opted out), listed so a family is never narrowed silently;
            they hold no hypothesis to correct.
    """

    name: str
    correction: verdict.Correction
    guarantee: str
    alpha: float
    entries: tuple[Entry, ...]
    expected: float
    missing: tuple[str, ...] = ()
    declared: tuple[verdict.Correction, ...] = ()
    excluded: tuple[str, ...] = ()

    @property
    def discoveries(self) -> tuple[str, ...]:
        """The members still rejected after the correction.

        Returns:
            Their names.
        """
        return tuple(entry.name for entry in self.entries if entry.survives)

    def encode(self) -> records.Layout:
        """The JSON mapping of the family.

        Returns:
            Every field, the entries as their own mappings.
        """
        return {
            "name": self.name,
            "correction": self.correction.value,
            "guarantee": self.guarantee,
            "alpha": self.alpha,
            "entries": [entry.encode() for entry in self.entries],
            "expected": self.expected,
            "missing": list(self.missing),
            "declared": [correction.value for correction in self.declared],
            "excluded": list(self.excluded),
            "discoveries": list(self.discoveries),
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a family written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The family.
        """
        return cls(
            name=str(layout["name"]),
            correction=verdict.Verdict.pick(
                verdict.Correction, layout["correction"]
            ),
            guarantee=str(layout.get("guarantee", "")),
            alpha=float(layout["alpha"]),
            entries=tuple(Entry.decode(e) for e in layout.get("entries", ())),
            expected=float(layout["expected"]),
            missing=tuple(str(name) for name in layout.get("missing", ())),
            declared=tuple(
                verdict.Verdict.pick(verdict.Correction, value)
                for value in layout.get("declared", ())
            ),
            excluded=tuple(str(name) for name in layout.get("excluded", ())),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Review:
    """The multiplicity block of a report.

    Attributes:
        alpha: The per-test size.
        tests: Measured verdicts in the whole report.
        expected: Expected false alarms across the whole report under the
            global null, before any correction (`alpha * tests`).
        families: The corrected families, by name.
    """

    alpha: float
    tests: int
    expected: float
    families: tuple[Family, ...]

    def encode(self) -> records.Layout:
        """The JSON mapping of the review.

        Returns:
            Every field, the families as their own mappings.
        """
        return {
            "alpha": self.alpha,
            "tests": self.tests,
            "expected": self.expected,
            "families": [family.encode() for family in self.families],
        }

    @classmethod
    def decode(cls, layout: Mapping[str, Any]) -> Self:
        """Reads a review written by `encode`.

        Args:
            layout: The stored mapping.

        Returns:
            The review.
        """
        return cls(
            alpha=float(layout["alpha"]),
            tests=int(layout["tests"]),
            expected=float(layout["expected"]),
            families=tuple(
                Family.decode(f) for f in layout.get("families", ())
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Multiplicity:
    """Corrects every family of a report's verdicts.

    Attributes:
        alpha: Per-test size. Derivation: the per-test size of
            ml_testing.md section 0, the complement of the 0.95 level every
            holistic interval uses (`probe.LEVEL`).
        key: The `detail` key a verdict states its p-value under.
    """

    alpha: float = 0.05
    key: str = "pvalue"

    def review(self, verdicts: Mapping[str, verdict.Verdict]) -> Review:
        """Corrects each family and counts the expected false alarms.

        Args:
            verdicts: Recorded verdicts by probe name.

        Returns:
            The review: one family per non-empty `family` name, sorted by
            name; stand-alone verdicts count only toward `expected`.

        Raises:
            InputError: When `alpha` is outside (0, 1).
        """
        if not 0.0 < self.alpha < 1.0:
            logger.debug("refused: multiplicity alpha %s", self.alpha)
            raise errors.InputError("alpha must be strictly between 0 and 1")
        measured = {
            name: found
            for name, found in verdicts.items()
            if found.status.available
        }
        grouped: dict[str, list[tuple[str, verdict.Verdict]]] = {}
        for name, found in verdicts.items():
            if found.family:
                grouped.setdefault(found.family, []).append((name, found))
        families = tuple(
            self.correct(family, grouped[family]) for family in sorted(grouped)
        )
        review = Review(
            alpha=self.alpha,
            tests=len(measured),
            expected=self.alpha * len(measured),
            families=families,
        )
        logger.info(
            "multiplicity: %d measured verdicts, %.2f expected false alarms, "
            "%d families",
            review.tests,
            review.expected,
            len(families),
        )
        return review

    def correct(
        self, family: str, members: Sequence[tuple[str, verdict.Verdict]]
    ) -> Family:
        """Corrects one family.

        Args:
            family: The family name.
            members: Its verdicts with their names; those that measured
                nothing are listed as excluded, not corrected.

        Returns:
            The corrected family, with the strictest declared correction
            applied and every declared one recorded.
        """
        stated = {pair[1].correction for pair in members}
        declared = tuple(c for c in STRICTNESS if c in stated)
        correction = declared[-1]
        if len(declared) > 1:
            logger.info(
                "multiplicity family %s declares %s; applying %s",
                family,
                [c.value for c in declared],
                correction.value,
            )
        procedure = Procedure.of(correction)
        excluded = tuple(
            name for name, found in members if not found.status.available
        )
        members = [pair for pair in members if pair[1].status.available]
        pvalues = [self.pvalue(pair[1]) for pair in members]
        adjusted = procedure.adjust(
            numpy.array([1.0 if p is None else p for p in pvalues])
        )
        entries = tuple(
            Entry(
                name=name,
                status=found.status,
                pvalue=p,
                adjusted=None if p is None else float(value),
                survives=None if p is None else bool(value <= self.alpha),
            )
            for (name, found), p, value in zip(
                members, pvalues, adjusted, strict=True
            )
        )
        return Family(
            name=family,
            correction=correction,
            guarantee=procedure.guarantee,
            alpha=self.alpha,
            entries=entries,
            expected=self.alpha * len(members),
            missing=tuple(e.name for e in entries if e.pvalue is None),
            declared=declared,
            excluded=excluded,
        )

    def pvalue(self, found: verdict.Verdict) -> float | None:
        """The p-value a verdict states, when it is a probability.

        Args:
            found: The verdict.

        Returns:
            The p-value, or None when absent, not a number or outside
            [0, 1].
        """
        value = found.detail.get(self.key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        number = float(value)
        return number if math.isfinite(number) and 0 <= number <= 1 else None
