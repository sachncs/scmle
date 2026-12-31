"""The survival rule and the estimates of one finding per specification."""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DETECTOR_ID = "f6-stability"
DEFECT_OUTLIER = "fragile_outlier_driven"
DEFECT_REVERSAL = "fragile_inclusion_reversal"
DEFECT_NULL = "no_effect"
DEFECT_TYPES = (DEFECT_OUTLIER, DEFECT_REVERSAL, DEFECT_NULL)
STABLE = "stable"
FRAGILE = "fragile"
NOT_EVALUABLE = "not_evaluable"
MIN_CHOICE_LEVELS = 2
MIN_SPECS = 4
BOOTSTRAP = 100
SIGNIFICANCE = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholds:
    """The survival rule, fixed before any result exists.

    Attributes:
        agreement: Smallest share of specifications whose effect has the sign of
            the median.
        band: Largest relative distance of the median effect from the
            headline effect.
        exclusion: Smallest share of specifications whose perturbation interval
            excludes zero.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    agreement: float = 0.8
    band: float = 0.5
    exclusion: float = 0.8

    def __post_init__(self) -> None:
        """Validates the thresholds.

        Raises:
            ValueError: If `agreement` or `exclusion` is outside (0, 1], or
                `band` is not positive.
        """
        for name, value in (
            ("s_min", self.agreement),
            ("q_min", self.exclusion),
        ):
            share = qualification.Field(name=name).finite(value)
            if not 0.0 < share <= 1.0:
                raise errors.InputError(f"{name} must be within (0, 1]")
        if qualification.Field(name="band").finite(self.band) <= 0.0:
            raise errors.InputError("band must be positive")

    def encode(self) -> dict[str, float]:
        """Converts the rule to a JSON-ready dictionary.

        Returns:
            The thresholds `agreement`, `band` and `exclusion` by name.
        """
        return dataclasses.asdict(self)

    def failures(
        self, agreement: float, distance: float, exclusion: float
    ) -> list[str]:
        """Names every threshold the measured shares and distance miss.

        Args:
            agreement: Share of specifications agreeing in sign.
            distance: Relative distance of the median from the headline.
            exclusion: Share of intervals that exclude zero.

        Returns:
            One plain-language sentence per failed threshold, empty when the
            finding survives.
        """
        failures = []
        if agreement < self.agreement:
            failures.append(
                f"the sign agrees in {agreement:.0%} of "
                f"specifications (need {self.agreement:.0%})"
            )
        if distance > self.band:
            failures.append(
                f"the median effect is {distance:.0%} away from "
                f"the headline (limit {self.band:.0%})"
            )
        if exclusion < self.exclusion:
            failures.append(
                f"the interval excludes zero in {exclusion:.0%} "
                f"of specifications (need {self.exclusion:.0%})"
            )
        return failures


DEFAULT_RULE = Thresholds()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Variant:
    """One specification's estimate of a finding.

    Attributes:
        sha256: Specification hash.
        choices: The specification as choice to option.
        effect: Spearman's rho, or None when not defined.
        low: Lower end of the perturbation interval, or None.
        high: Upper end of the perturbation interval, or None.
    """

    sha256: str
    choices: dict[str, str]
    effect: float | None
    low: float | None
    high: float | None

    @property
    def conclusive(self) -> bool:
        """Whether the perturbation interval is defined and excludes zero."""
        return (
            self.low is not None
            and self.high is not None
            and (self.low > 0.0 or self.high < 0.0)
        )

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimates:
    """The per-specification estimates of one finding.

    Attributes:
        variants: One entry per evaluated specification.
    """

    variants: Sequence[Variant]

    def verdict(
        self, headline: float | None, rule: Thresholds
    ) -> tuple[str, str, dict[str, float | None]]:
        """Applies the survival rule to the per-specification effects.

        Args:
            headline: The default specification's effect, or None.
            rule: Thresholds.

        Returns:
            (status, reason, numbers). The status is `not_evaluable` when
            there is no headline or fewer than `MIN_SPECS` defined effects,
            then `fragile` if any threshold fails, otherwise `stable`. The
            numbers hold `median`, `sign_share`, `size_ratio` (infinite when
            the headline is zero) and `interval_share`, all None when not
            evaluable.
        """
        defined = [e.effect for e in self.variants if e.effect is not None]
        numbers: dict[str, float | None] = dict.fromkeys(
            ("median", "sign_share", "size_ratio", "interval_share")
        )
        if headline is None or len(defined) < MIN_SPECS:
            logger.debug(
                "stability not evaluable with %d defined effects", len(defined)
            )
            return (
                NOT_EVALUABLE,
                (
                    f"fewer than {MIN_SPECS} specifications gave an estimate "
                    "(or the headline specification did not)"
                ),
                numbers,
            )
        median = float(numpy.median(defined))
        sign = float(numpy.sign(median))
        agreement = (
            0.0
            if sign == 0.0
            else float(numpy.mean([numpy.sign(v) == sign for v in defined]))
        )
        distance = (
            math.inf
            if headline == 0.0
            else abs(median - headline) / abs(headline)
        )
        exclusion = float(
            numpy.mean(
                [e.conclusive for e in self.variants if e.effect is not None]
            )
        )
        numbers = {
            "median": median,
            "sign_share": agreement,
            "size_ratio": distance,
            "interval_share": exclusion,
        }
        failures = rule.failures(agreement, distance, exclusion)
        logger.debug("stability rule failed %d thresholds", len(failures))
        if failures:
            return FRAGILE, "; ".join(failures), numbers
        return (
            STABLE,
            "sign, size and interval hold across the declared grid",
            numbers,
        )

    def attribution(self) -> dict[str, dict[str, Any]]:
        """Attributes the spread of the estimates to the declared choices.

        For each varied choice, the share of the variance of the estimates
        between specifications that its options explain (one-way eta
        squared), with the mean estimate under each option.

        Returns:
            Choice name to a dictionary with `option_means` (option to mean
            estimate), `spread` (largest minus smallest option mean) and
            `eta_squared` (0 when the estimates do not vary). Choices with
            fewer than two options among the defined estimates are left out;
            the result is empty when no estimate is defined.
        """
        rows = [e for e in self.variants if e.effect is not None]
        out: dict[str, dict[str, Any]] = {}
        if not rows:
            return out
        values = numpy.array([e.effect for e in rows], dtype=float)
        total = float(((values - values.mean()) ** 2).sum())
        for name in sorted({k for e in rows for k in e.choices}):
            groups: dict[str, list[float]] = {}
            for e, value in zip(rows, values, strict=True):
                groups.setdefault(e.choices[name], []).append(float(value))
            if len(groups) < MIN_CHOICE_LEVELS:
                continue
            means = {k: float(numpy.mean(v)) for k, v in sorted(groups.items())}
            between = sum(
                len(v) * (numpy.mean(v) - values.mean()) ** 2
                for v in groups.values()
            )
            out[name] = {
                "option_means": means,
                "spread": max(means.values()) - min(means.values()),
                "eta_squared": float(between / total) if total > 0 else 0.0,
            }
        return out
