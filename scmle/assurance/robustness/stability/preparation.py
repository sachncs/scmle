"""The declared judgment calls and the feature and target they act on."""

from collections.abc import Sequence
import dataclasses
import itertools
import logging
import math
import operator
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import stats

from scmle.assurance.charter import contracts
from scmle.assurance.robustness import multiverse
from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

IMPUTATION = "imputation"
OUTLIER_RULE = "outlier_rule"
INCLUSION = "inclusion"
MIN_PAIRS = 10
CONFIDENCE = 0.95
WINSOR_TAILS = (1.0, 99.0)
IQR_FENCE = 1.5


class Step:
    """One declared judgment call, applied to a feature and its target.

    A family (`Imputation`, `Outlier`, `Inclusion`) holds the behaviour its
    options share and registers in `families` by its `choice`; each option
    is a subclass registered in its family's `options` by its `option`.

    Attributes:
        families: Choice name to its family class.
        choice: The charter choice a family acts on.
        default: The option a specification that omits the choice gets.
        option: The option an option class implements.
        options: Option name to its class, per family, in definition order.
    """

    families: ClassVar[dict[str, type["Step"]]] = {}
    choice: ClassVar[str]
    default: ClassVar[str]
    option: ClassVar[str]
    options: ClassVar[dict[str, type["Step"]]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a family by its choice, or an option with its family.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "choice" in cls.__dict__:
            cls.options = {}
            Step.families[cls.choice] = cls
        else:
            cls.options[cls.option] = cls

    @classmethod
    def of(cls, spec: multiverse.Specification) -> Self:
        """The option of this family a specification names.

        Args:
            spec: The specification.

        Returns:
            An instance of the option's class; the family's default when the
            specification omits the choice.

        Raises:
            InputError: If the specification names an option this family
                does not implement.
        """
        option = spec.encode().get(cls.choice, cls.default)
        known = cls.options.get(option)
        if known is None or not issubclass(known, cls):
            logger.debug("unimplemented option %s of %s", option, cls.choice)
            raise errors.InputError(
                f"option '{option}' of '{cls.choice}' is not implemented"
            )
        return known()

    @classmethod
    def actionable(
        cls, choices: Sequence[contracts.Choice]
    ) -> tuple[tuple[contracts.Choice, ...], tuple[str, ...]]:
        """The declared choices the steps can act on, and what was dropped.

        Args:
            choices: The charter's multiverse.

        Returns:
            (choices restricted to implemented options, plain-language notes
            about everything that was left out).
        """
        kept: list[contracts.Choice] = []
        notes: list[str] = []
        for choice in choices:
            family = cls.families.get(choice.name)
            if family is None:
                notes.append(
                    f"choice '{choice.name}' has no effect on a "
                    "rank-correlation finding here: not run"
                )
                continue
            options = tuple(o for o in choice.options if o in family.options)
            dropped = [o for o in choice.options if o not in family.options]
            if dropped:
                notes.append(
                    f"options {dropped} of '{choice.name}' are not "
                    "implemented: not run"
                )
            if choice.default not in options:
                notes.append(
                    f"default '{choice.default}' of '{choice.name}' is not "
                    "implemented: choice not run"
                )
                continue
            kept.append(
                contracts.Choice(
                    name=choice.name, options=options, default=choice.default
                )
            )
        return tuple(kept), tuple(notes)


class Imputation(Step):
    """Fills the missing values of the feature; the median by default."""

    choice = IMPUTATION
    default = "median"

    def apply(
        self, values: numpy.ndarray, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Fills every missing feature value with `fill` of the observed ones.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.

        Returns:
            The feature with no missing value and the target unchanged.
        """
        missing = ~numpy.isfinite(values)
        if not missing.any():
            return values, target
        return numpy.where(missing, self.fill(values[~missing]), values), target

    def fill(self, seen: numpy.ndarray) -> float:
        """The value that replaces a missing one: zero here.

        Args:
            seen: The observed feature values.

        Returns:
            The fill value.
        """
        del seen
        return 0.0


class Median(Imputation):
    """Fills with the median of the observed values (zero if none)."""

    option = "median"

    def fill(self, seen: numpy.ndarray) -> float:
        """The median of the observed values, or zero when there are none.

        Args:
            seen: The observed feature values.

        Returns:
            The fill value.
        """
        return float(numpy.median(seen)) if seen.size else 0.0


class Mean(Imputation):
    """Fills with the mean of the observed values (zero if none)."""

    option = "mean"

    def fill(self, seen: numpy.ndarray) -> float:
        """The mean of the observed values, or zero when there are none.

        Args:
            seen: The observed feature values.

        Returns:
            The fill value.
        """
        return float(seen.mean()) if seen.size else 0.0


class Zero(Imputation):
    """Fills with zero."""

    option = "zero"


class Complete(Imputation):
    """Drops the rows whose feature is missing (complete-case analysis)."""

    option = "complete_case"

    def apply(
        self, values: numpy.ndarray, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Drops every row whose feature value is missing.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.

        Returns:
            The feature and target without those rows.
        """
        missing = ~numpy.isfinite(values)
        return values[~missing], target[~missing]


class Outlier(Step):
    """Treats extreme feature values; leaves them alone by default."""

    choice = OUTLIER_RULE
    default = "none"

    def apply(
        self, values: numpy.ndarray, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Applies `trim` when any feature value is observed.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.

        Returns:
            The feature and target after the rule.
        """
        observed = values[numpy.isfinite(values)]
        if not observed.size:
            return values, target
        return self.trim(values, target, observed)

    def trim(
        self,
        values: numpy.ndarray,
        target: numpy.ndarray,
        observed: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Leaves the feature and target as they are.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.
            observed: The finite feature values.

        Returns:
            `values` and `target`.
        """
        del observed
        return values, target


class Retain(Outlier):
    """Keeps every value."""

    option = "none"


class Winsorize(Outlier):
    """Clips the feature to the `WINSOR_TAILS` percentiles."""

    option = "winsorize"

    def trim(
        self,
        values: numpy.ndarray,
        target: numpy.ndarray,
        observed: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Clips the observed values to the percentiles of `WINSOR_TAILS`.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.
            observed: The finite feature values.

        Returns:
            The clipped feature (missing values stay missing) and the target.
        """
        low, high = numpy.percentile(observed, WINSOR_TAILS)
        clipped = numpy.where(
            numpy.isfinite(values), numpy.clip(values, low, high), values
        )
        return clipped, target


class Fence(Outlier):
    """Drops values beyond `IQR_FENCE` interquartile ranges of the quartiles."""

    option = "iqr_drop"

    def trim(
        self,
        values: numpy.ndarray,
        target: numpy.ndarray,
        observed: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Drops the rows whose feature lies outside the Tukey fences.

        Args:
            values: Feature values, NaN where missing.
            target: Target values, aligned with `values`.
            observed: The finite feature values.

        Returns:
            The feature and target without the rows outside the fences.
        """
        first, third = numpy.percentile(observed, (25.0, 75.0))
        fence = IQR_FENCE * (third - first)
        outside = numpy.isfinite(values) & (
            (values < first - fence) | (values > third + fence)
        )
        return values[~outside], target[~outside]


class Inclusion(Step):
    """Selects rows by their stored position; all of them by default."""

    choice = INCLUSION
    default = "all"

    def keep(self, pair: "Pair") -> numpy.ndarray:
        """Keeps every row.

        Args:
            pair: The feature and target with their original positions.

        Returns:
            A boolean mask, one entry per row of `pair`.
        """
        return numpy.ones(len(pair.feature), dtype=bool)


class Whole(Inclusion):
    """Keeps every row."""

    option = "all"


class First(Inclusion):
    """Keeps the rows in the first half of the stored order."""

    option = "first_half"

    def keep(self, pair: "Pair") -> numpy.ndarray:
        """Keeps the rows whose original position is in the first half.

        Args:
            pair: The feature and target with their original positions.

        Returns:
            A boolean mask, one entry per row of `pair`.
        """
        return pair.positions < pair.rows / 2.0


class Second(Inclusion):
    """Keeps the rows in the second half of the stored order."""

    option = "second_half"

    def keep(self, pair: "Pair") -> numpy.ndarray:
        """Keeps the rows whose original position is in the second half.

        Args:
            pair: The feature and target with their original positions.

        Returns:
            A boolean mask, one entry per row of `pair`.
        """
        return pair.positions >= pair.rows / 2.0


IMPLEMENTED: dict[str, tuple[str, ...]] = {
    name: tuple(family.options) for name, family in Step.families.items()
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """A feature and its target, with the original position of each row.

    Attributes:
        feature: Feature values, NaN where missing.
        target: Target codes, one per row.
        positions: Original row position of each entry, so `inclusion`
            refers to the stored order even after resampling.
        rows: Number of rows in the full data.
    """

    feature: numpy.ndarray
    target: numpy.ndarray
    positions: numpy.ndarray
    rows: int

    @classmethod
    def whole(cls, feature: numpy.ndarray, target: numpy.ndarray) -> "Pair":
        """The full data: every row at its own position.

        Args:
            feature: Feature values, NaN where missing.
            target: Target codes, one per row.

        Returns:
            The pair.
        """
        rows = len(feature)
        return cls(
            feature=feature,
            target=target,
            positions=numpy.arange(rows),
            rows=rows,
        )

    def prepare(self, spec: multiverse.Specification) -> "Pair":
        """Applies a specification to the feature and target.

        Args:
            spec: The specification.

        Returns:
            The feature and target after inclusion, outlier rule and
            imputation, as float arrays of equal length. Rows dropped by the
            outlier rule or by `complete_case`, and rows whose target is not
            finite, are removed from both.

        Raises:
            InputError: If the specification names an option no step
                implements.
        """
        keep = Inclusion.of(spec).keep(self)
        values = numpy.array(self.feature[keep], dtype=float)
        target = numpy.array(self.target[keep], dtype=float)
        values, target = Outlier.of(spec).apply(values, target)
        values, target = Imputation.of(spec).apply(values, target)
        ok = numpy.isfinite(target)
        return Pair.whole(values[ok], target[ok])

    def rankcorr(self) -> float:
        """Computes Spearman's rank correlation of the feature and target.

        Returns:
            Spearman's rho, or NaN when it is not defined: fewer than
            `MIN_PAIRS` pairs, arrays of different length, or either array
            constant.
        """
        count = len(self.feature)
        if count < MIN_PAIRS or len(self.target) != count:
            return math.nan
        first = stats.rankdata(self.feature)
        second = stats.rankdata(self.target)
        if first.std() == 0.0 or second.std() == 0.0:
            return math.nan
        return float(numpy.corrcoef(first, second)[0, 1])

    def resample(
        self, strata: numpy.ndarray | None, rng: numpy.random.Generator
    ) -> "Pair":
        """Draws a bootstrap resample of the rows.

        Args:
            strata: A label per row, or None. When given, whole strata are
                drawn with replacement instead of single rows.
            rng: Random generator.

        Returns:
            The resampled pair, whose `positions` are the drawn rows: `rows`
            of them without strata, otherwise the concatenated members of
            the drawn strata (so their number varies with the strata drawn).
        """
        if strata is None:
            positions = rng.integers(0, self.rows, size=self.rows)
        else:
            labels = numpy.asarray(strata)
            names, inverse = numpy.unique(labels, return_inverse=True)
            members = [
                numpy.flatnonzero(inverse == k) for k in range(len(names))
            ]
            drawn = rng.integers(0, len(names), size=len(names))
            positions = numpy.concatenate([members[k] for k in drawn])
        return Pair(
            feature=self.feature[positions],
            target=self.target[positions],
            positions=positions,
            rows=self.rows,
        )

    def estimate(
        self,
        spec: multiverse.Specification,
        seed: int,
        finding: str,
        strata: numpy.ndarray | None,
        bootstrap: int,
    ) -> dict[str, float]:
        """Estimates one specification's effect and its bootstrap interval.

        Args:
            spec: The specification.
            seed: Run seed.
            finding: Name of the finding, part of the bootstrap stream's name.
            strata: Group or block labels for resampling, or None.
            bootstrap: Number of resamples.

        Returns:
            ``effect``, ``low`` and ``high``; a key is omitted when it is not
            defined (so the dictionary can be cached as numbers only). The
            interval is left out when fewer than half the resamples (and fewer
            than two) give a defined effect.
        """
        effect = self.prepare(spec).rankcorr()
        out: dict[str, float] = {}
        if not math.isfinite(effect):
            return out
        out["effect"] = effect
        rng = randomness.Stream(
            seed=seed,
            component=f"f6.stability.{finding}.{spec.sha256}",
            index=0,
        ).spawn()
        picks = list(
            map(
                operator.call,
                itertools.repeat(lambda: self.resample(strata, rng), bootstrap),
            )
        )
        values = [pick.prepare(spec).rankcorr() for pick in picks]
        draws = [v for v in values if math.isfinite(v)]
        if len(draws) >= max(bootstrap // 2, 2):
            tail = (1.0 - CONFIDENCE) / 2.0 * 100.0
            low, high = numpy.percentile(draws, (tail, 100.0 - tail))
            out["low"], out["high"] = float(low), float(high)
        return out
