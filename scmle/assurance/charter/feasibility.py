"""Closed-form power and feasibility of the confirmation set.

With `K` the most claims carried into confirmation, each claim is tested at
the Bonferroni level `alpha / K`. That level is conservative for BH, so a
pass here is a pass under the real procedure. For a standardised mean effect
`delta` and a two-sided z test,

    n >= ((z_{1-a/(2K)} + z_{power}) / delta) ** 2,

for a correlation `r` it is `((z_{1-a/(2K)} + z_{power}) / atanh(r)) ** 2 + 3`,
and the minimum detectable effect is the inverse of each formula. The
formulas are auditable by hand and match published tables (Cohen: r = 0.3 at
power 0.8 needs 85 rows).
"""

from collections.abc import Mapping
import dataclasses
import enum
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_CONFIRMATION_ROWS = 30
FISHER_Z_OFFSET = 3
DEFAULT_CONFIDENCE = 0.95
CONFIRMATORY = "confirmatory"
UNCONFIRMED = "exploratory_unconfirmed"


class Verdict(enum.StrEnum):
    """Whether the confirmation set can support the promised power."""

    FEASIBLE = "feasible"
    DOWNGRADE = "downgrade"
    INFEASIBLE = "infeasible"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Number:
    """Checks one named input of the power formulas.

    Attributes:
        name: The input's name, used in the error message.
    """

    name: str

    def confine(self, value: Any, low: float = 0.0) -> float:
        """Checks that a number lies strictly inside `(low, 1)`.

        Args:
            value: The candidate; a bool or a non-number is rejected.
            low: Exclusive lower bound.

        Returns:
            `value` as a float.

        Raises:
            InputError: If `value` is a bool, not an int or float, not
                finite, or not strictly between `low` and 1.
        """
        candidate: object = value
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int | float)
            or not low < candidate < 1
            or not math.isfinite(candidate)
        ):
            logger.debug("input %s outside its open interval", self.name)
            raise errors.InputError(
                f"{self.name} must be strictly between {low} and 1"
            )
        return float(value)

    def require(self, value: float) -> float:
        """Checks that a number is finite and strictly greater than zero.

        Args:
            value: The candidate; a bool or a non-number is rejected.

        Returns:
            `value` as a float.

        Raises:
            InputError: If `value` is a bool, not an int or float, not
                finite, or not greater than 0.
        """
        candidate: object = value
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int | float)
            or not math.isfinite(candidate)
            or candidate <= 0
        ):
            logger.debug("input %s is not positive", self.name)
            raise errors.InputError(
                f"{self.name} must be a finite number greater than 0"
            )
        return float(value)

    def countable(self, value: int) -> int:
        """Checks that a count is an integer of at least 1.

        Args:
            value: The candidate count; a bool is rejected.

        Returns:
            `value` unchanged.

        Raises:
            InputError: If `value` is not an int or is below 1.
        """
        candidate: object = value
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int)
            or candidate < 1
        ):
            logger.debug("input %s is not a positive count", self.name)
            raise errors.InputError(
                f"{self.name} must be an integer of at least 1"
            )
        return value


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Design:
    """A Bonferroni test plan: its level, claim count and target power.

    Each claim is tested at `alpha / quota`, two-sided. The inputs are
    checked when a formula uses them, not when the plan is built.

    Attributes:
        alpha: Family-wise level of the final claims, in (0, 1).
        quota: Most claims carried into confirmation (`K_max`), at least 1.
        power: Target power, in (0, 1); None when only `detectability` is
            asked, which does not use it.
    """

    alpha: float
    quota: int
    power: float | None = None

    def combine(self) -> float:
        """Computes `z_{1-alpha/(2K)} + z_{power}`, shared by the formulas.

        Both quantiles are standard normal. An invalid `alpha`, `power` or
        `quota` raises `InputError` from the `Number` checks.

        Returns:
            The sum of the two standard normal quantiles.
        """
        Number(name="alpha").confine(self.alpha)
        power = Number(name="power").confine(self.power)
        Number(name="k_max").countable(self.quota)
        return float(
            stats.norm.ppf(1 - self.alpha / (2 * self.quota))
            + stats.norm.ppf(power)
        )

    def means(self, delta: float) -> int:
        """Computes the rows needed to detect a standardised mean effect.

        The result is `ceil((z_sum / delta) ** 2)` (see `combine`).

        Args:
            delta: Standardised mean effect to detect, finite and positive.

        Returns:
            The smallest number of rows `n`.
        """
        Number(name="delta").require(delta)
        return math.ceil((self.combine() / delta) ** 2)

    def detect(self, n: int) -> float:
        """Computes the minimum detectable standardised mean effect.

        The result is `z_sum / sqrt(n)` (see `combine`).

        Args:
            n: Rows available.

        Returns:
            The smallest standardised effect detectable at `n` rows; NaN
            when `n` is below 1.
        """
        if n < 1:
            return math.nan
        return self.combine() / math.sqrt(n)

    def detectability(self, delta: float, n: int) -> float:
        """Computes the power to detect an effect at the Bonferroni level.

        The result is `Phi(delta * sqrt(max(n, 0)) - z_{1-alpha/(2K)})`;
        `power` is not used.

        Args:
            delta: Standardised mean effect, finite and positive.
            n: Rows available; values below 0 count as 0.

        Returns:
            The probability, in [0, 1], of rejecting at level `alpha / K`
            when the true effect is `delta`.
        """
        Number(name="delta").require(delta)
        Number(name="alpha").confine(self.alpha)
        Number(name="k_max").countable(self.quota)
        critical = stats.norm.ppf(1 - self.alpha / (2 * self.quota))
        return float(stats.norm.cdf(delta * math.sqrt(max(n, 0)) - critical))

    def correlations(self, r: float) -> int:
        """Computes the rows needed to detect a correlation (Fisher z).

        The result is `ceil((z_sum / atanh(|r|)) ** 2 + 3)` (see `combine`).

        Args:
            r: Correlation to detect; only its absolute value matters, which
                must lie strictly in (0, 1).

        Returns:
            The smallest number of rows `n`.
        """
        Number(name="r").confine(abs(r))
        return math.ceil((self.combine() / math.atanh(abs(r))) ** 2 + 3)

    def resolution(self, n: int) -> float:
        """Computes the minimum detectable correlation.

        The result is `tanh(z_sum / sqrt(n - 3))` (see `combine`).

        Args:
            n: Rows available.

        Returns:
            The smallest correlation, in (0, 1), detectable at `n` rows; NaN
            when `n` is 3 or less.
        """
        if n <= FISHER_Z_OFFSET:
            return math.nan
        return math.tanh(self.combine() / math.sqrt(n - FISHER_Z_OFFSET))

    def proportions(self, first: float, second: float) -> int:
        """Computes the rows per group to tell two proportions apart.

        Uses the pooled-variance test at the Bonferroni level `alpha / K`.

        Args:
            first: Proportion in the first group, strictly in (0, 1).
            second: Proportion in the second group, strictly in (0, 1).

        Returns:
            The smallest number of rows in each of the two groups.

        Raises:
            InputError: If a proportion is not strictly in (0, 1), the two
                are equal, or `alpha`, `power` or `quota` is invalid.
        """
        Number(name="p1").confine(first)
        Number(name="p2").confine(second)
        if first == second:
            logger.debug("two equal proportions refused")
            raise errors.InputError("p1 and p2 must differ")
        Number(name="alpha").confine(self.alpha)
        power = Number(name="power").confine(self.power)
        Number(name="k_max").countable(self.quota)
        pooled = (first + second) / 2
        spread = first * (1 - first) + second * (1 - second)
        root = stats.norm.ppf(1 - self.alpha / (2 * self.quota)) * math.sqrt(
            2 * pooled * (1 - pooled)
        ) + stats.norm.ppf(power) * math.sqrt(spread)
        return math.ceil(float(root) ** 2 / (first - second) ** 2)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Feasibility:
    """What the confirmation set can and cannot support.

    Attributes:
        verdict: Feasible, downgrade (claims capped) or infeasible (no `C`).
        scope: `confirmatory` or `exploratory_unconfirmed`.
        confirmation: Rows available in the confirmation set.
        required: Rows needed for the promised power.
        mde: Minimum detectable standardised effect at `confirmation` rows.
        power: Achieved power at the charter's minimum effect.
        reason: Why the verdict was reached.
    """

    current: ClassVar[int] = 2

    verdict: Verdict
    scope: str
    confirmation: int
    required: int
    mde: float
    power: float
    reason: str

    def encode(self) -> dict[str, Any]:
        """Serializes the report.

        Returns:
            A JSON-ready dict of the fields and the `schema_version`, with
            `verdict` as its string value and every non-finite float written
            as None.
        """
        record = dataclasses.asdict(self)
        record["verdict"] = self.verdict.value
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                record[key] = None
        return {records.KEY: self.current, **record}

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a report written by `encode`.

        Args:
            record: Field names to values, as produced by `encode`, at any
                schema version.

        Returns:
            The report, with a None `mde` or `power` read back as NaN.
        """
        values = records.Version(cls.current, cls.__name__).load(record)
        del values[records.KEY]
        values["verdict"] = Verdict(values["verdict"])
        for key in ("mde", "power"):
            if values[key] is None:
                values[key] = math.nan
        return cls(**values)

    @staticmethod
    def halfwidth(
        p: float, n: int, confidence: float = DEFAULT_CONFIDENCE
    ) -> float:
        """Computes the half-width of the Wilson interval for a proportion.

        Args:
            p: Observed proportion, in [0, 1].
            n: Rows the proportion is based on.
            confidence: Two-sided confidence level of the interval.

        Returns:
            Half of the width of the Wilson interval; infinity when `n` is
            below 1.
        """
        if n < 1:
            return math.inf
        z = float(stats.norm.ppf(0.5 + confidence / 2))
        spread = math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return z * spread / (1 + z * z / n)

    @classmethod
    def assess(
        cls,
        *,
        n_confirmation: int,
        min_effect: float,
        alpha: float,
        k_max: int,
        power: float,
        n_minority: int | None = None,
        max_half_width: float | None = None,
    ) -> Self:
        """Decides whether the confirmation set supports the promised power.

        `INFEASIBLE` below `MIN_CONFIRMATION_ROWS` rows, otherwise
        `DOWNGRADE` when the rows are fewer than `Design.means` needs for
        `min_effect` or the worst-case (p = 0.5) Wilson half-width at
        `n_minority` exceeds `max_half_width`, otherwise `FEASIBLE`. The
        scope is `CONFIRMATORY` only for `FEASIBLE`. Invalid inputs raise
        `InputError` from the checks of `Design.means`.

        Args:
            n_confirmation: Rows in the confirmation set.
            min_effect: Smallest standardised effect worth acting on.
            alpha: Level of the final claims.
            k_max: Most claims carried into confirmation.
            power: Target power at `min_effect`.
            n_minority: Minority-class rows in the confirmation set, if any.
            max_half_width: Widest Wilson half-width the decision tolerates
                at `n_minority` (worst case p = 0.5).

        Returns:
            The verdict, its scope and reason, the rows required, the
            minimum detectable effect and the power at `min_effect`.
        """
        design = Design(alpha=alpha, quota=k_max, power=power)
        required = design.means(min_effect)
        mde = design.detect(n_confirmation)
        achieved = design.detectability(min_effect, n_confirmation)
        width = (
            math.nan if n_minority is None else cls.halfwidth(0.5, n_minority)
        )
        if n_confirmation < MIN_CONFIRMATION_ROWS:
            verdict = Verdict.INFEASIBLE
            reason = (
                f"{n_confirmation} confirmation rows is below the "
                f"{MIN_CONFIRMATION_ROWS} needed for a normal approximation"
            )
        elif n_confirmation < required:
            verdict = Verdict.DOWNGRADE
            reason = (
                f"{n_confirmation} rows < {required} needed for power "
                f"{power} at effect {min_effect}; detectable effect is "
                f"{mde:.3f}"
            )
        elif max_half_width is not None and width > max_half_width:
            verdict = Verdict.DOWNGRADE
            reason = (
                f"minority count {n_minority} gives a Wilson half-width of "
                f"{width:.3f} > {max_half_width}"
            )
        else:
            verdict = Verdict.FEASIBLE
            reason = (
                f"{n_confirmation} rows >= {required} needed for power {power}"
            )
        logger.debug("confirmation feasibility: %s", verdict.value)
        return cls(
            verdict=verdict,
            scope=CONFIRMATORY if verdict is Verdict.FEASIBLE else UNCONFIRMED,
            confirmation=n_confirmation,
            required=required,
            mde=mde,
            power=achieved,
            reason=reason,
        )
