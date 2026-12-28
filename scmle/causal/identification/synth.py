"""Synthetic control with placebo-in-space inference.

One treated unit, many donors, a pre-period and a post-period. The weights
are non-negative, sum to one and minimise the squared distance between the
treated unit's pre-period outcomes and the weighted donors' (Abadie, Diamond
and Hainmueller 2010, from memory; outcomes only, no covariates). The effect
is the mean post-period gap. Inference re-assigns the treatment to each
donor in turn (the treated unit is dropped from the pool), refits, and ranks
the post/pre root-mean-squared prediction error ratio:

    p = (1 + #{donors whose ratio >= the treated unit's}) / (J + 1).

The smallest attainable p-value is `1 / (J + 1)`, so at level `alpha` at least
`ceil(1 / alpha) - 1` donors are needed and the module refuses with fewer.
With one treated unit there is no confirmation sample to hold out; the result
is a single-unit inference whose validity rests on the donors being
exchangeable with the treated unit apart from the treatment, and the tier rule
caps such a claim at `attested`.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import optimize

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_PRE_PERIODS = 2
MIN_DONOR_WEIGHT = 1e-6


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Simplex:
    """Simplex-constrained least squares of one unit on its donors.

    Attributes:
        target: Pre-period outcomes of the unit to match.
        donors: Pre-period outcomes of the donors, one column per donor.
    """

    target: numpy.ndarray
    donors: numpy.ndarray

    def loss(self, w: numpy.ndarray) -> float:
        """Computes the squared distance of the weighted donors.

        Args:
            w: Donor weights.

        Returns:
            The sum of squared pre-period gaps.
        """
        return float(numpy.sum((self.target - self.donors @ w) ** 2))

    def gradient(self, w: numpy.ndarray) -> numpy.ndarray:
        """Computes the gradient of `loss`.

        Args:
            w: Donor weights.

        Returns:
            The gradient with respect to the weights.
        """
        slope: numpy.ndarray = (
            -2.0 * self.donors.T @ (self.target - self.donors @ w)
        )
        return slope

    @staticmethod
    def total(w: numpy.ndarray) -> float:
        """Measures how far the weights are from summing to one.

        Args:
            w: Donor weights.

        Returns:
            The sum of the weights minus one.
        """
        return float(w.sum() - 1.0)

    def weigh(self) -> numpy.ndarray:
        """Fits the donor weights.

        Returns:
            Non-negative weights, one per donor column, that sum to one.
        """
        k = self.donors.shape[1]
        start = numpy.full(k, 1.0 / k)
        result = optimize.minimize(
            self.loss,
            start,
            jac=self.gradient,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": self.total}],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        weights = numpy.clip(result.x, 0.0, None)
        shares: numpy.ndarray = weights / weights.sum()
        return shares


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Panel:
    """Outcomes of a balanced panel, split at the first treated period.

    Attributes:
        pre: Pre-period outcomes, one row per period, one column per unit.
        post: Post-period outcomes, laid out as `pre`.
        units: The unit of each column.
    """

    pre: numpy.ndarray
    post: numpy.ndarray
    units: tuple[Any, ...]

    @classmethod
    def pivot(
        cls,
        frame: pandas.DataFrame,
        unit: str,
        time: str,
        outcome: str,
        treated: Any,
        first: Any,
    ) -> "Panel":
        """Pivots the long panel to periods by units and splits it.

        Args:
            frame: Long panel data.
            unit: Unit column.
            time: Period column.
            outcome: Outcome column.
            treated: The one treated unit.
            first: First treated period; earlier periods are the pre-period.

        Returns:
            The panel, periods in order.

        Raises:
            InputError: If a unit-period pair is repeated, an outcome is
                missing after pivoting, the treated unit is absent, or fewer
                than two periods precede `first` or none follow it.
        """
        wide = frame.pivot(  # noqa: PD010 -- pivot_table would average repeated unit-period rows; pivot raises on them, as documented
            index=time, columns=unit, values=outcome
        ).sort_index()
        if wide.isna().any().any():
            logger.debug("synthetic control refused: unbalanced panel")
            raise errors.InputError(
                "the panel must be balanced with no missing outcomes"
            )
        if treated not in wide.columns:
            logger.debug("synthetic control refused: no treated unit")
            raise errors.InputError("the treated unit is not in the panel")
        before = wide.index < first
        if before.sum() < MIN_PRE_PERIODS or (~before).sum() < 1:
            logger.debug("synthetic control refused: too few periods")
            raise errors.InputError("need two pre-periods and one post-period")
        values = wide.to_numpy(dtype=float)
        return cls(
            pre=values[before],
            post=values[~before],
            units=tuple(wide.columns),
        )

    def gauge(
        self, treated: int, pool: list[int]
    ) -> tuple[float, float, float, numpy.ndarray, numpy.ndarray]:
        """Fits one unit on a donor pool and measures its prediction error.

        Args:
            treated: Column of the unit being fitted.
            pool: Columns of the donors used.

        Returns:
            The pre-period RMSPE, the post-period RMSPE, their post/pre ratio
            (infinity when the pre-period fit is exact), the post-period gaps
            and the donor weights.
        """
        pre, post = self.pre, self.post
        w = Simplex(target=pre[:, treated], donors=pre[:, pool]).weigh()
        before = pre[:, treated] - pre[:, pool] @ w
        after = post[:, treated] - post[:, pool] @ w
        early = math.sqrt(float(numpy.mean(before**2)))
        late = math.sqrt(float(numpy.mean(after**2)))
        ratio = late / early if early > 0 else math.inf
        return early, late, ratio, after, w


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """A synthetic control fit.

    Attributes:
        effect: Mean post-period gap (treated minus synthetic).
        gaps: Gap per post period.
        weights: Donor to weight (only weights above 1e-6 are kept).
        pre_rmspe: Pre-period root mean squared prediction error.
        post_rmspe: Post-period root mean squared gap.
        ratio: Post over pre RMSPE.
        p_value: Placebo-in-space rank p-value.
        donors: Donors in the pool.
        floor: Smallest attainable p-value, `1 / (donors + 1)`.
        placebos: Ratio per donor.
        alpha: Level the donor count was checked against.
    """

    effect: float
    gaps: tuple[float, ...]
    weights: dict[str, float]
    pre_rmspe: float
    post_rmspe: float
    ratio: float
    p_value: float
    donors: int
    floor: float
    placebos: dict[str, float]
    alpha: float

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {
            "min_p": "floor",
            "placebo_ratios": "placebos",
        },
        groups={
            "rmspe": {
                "pre_rmspe": "pre",
                "post_rmspe": "post",
            },
        },
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every field.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @staticmethod
    def quorum(alpha: float) -> int:
        """Counts the donors needed so that `1 / (J + 1) <= alpha`.

        Args:
            alpha: The level, in (0, 1).

        Returns:
            ``ceil(1 / alpha) - 1`` (19 at 0.05).
        """
        return math.ceil(1.0 / alpha) - 1

    @classmethod
    def fit(
        cls,
        frame: pandas.DataFrame,
        unit: str,
        time: str,
        outcome: str,
        treated: Any,
        first: Any,
        alpha: float = 0.05,
    ) -> "Estimate":
        """Fits the synthetic control and its placebo distribution.

        Args:
            frame: Long panel data.
            unit: Unit column.
            time: Period column.
            outcome: Outcome column.
            treated: The one treated unit.
            first: First treated period; earlier periods are the pre-period.
            alpha: The level the donor count must be able to reach.

        Returns:
            The effect (mean post-period gap) and the gap per post period,
            the donor weights, the pre and post RMSPE and their ratio, the
            placebo-in-space p-value, the donor count with its smallest
            attainable p-value, and the placebo ratios keyed by donor.

        Raises:
            InputError: If any outcome is missing after pivoting to one row
                per period and one column per unit (or a unit-period pair is
                repeated), the treated unit is absent, fewer than two periods
                precede `first` or none follow it, or fewer than
                `quorum(alpha)` donors exist.
        """
        panel = Panel.pivot(frame, unit, time, outcome, treated, first)
        donors = [u for u in panel.units if u != treated]
        if len(donors) < cls.quorum(alpha):
            logger.debug("synthetic control refused: %d donors", len(donors))
            raise errors.InputError(
                f"{len(donors)} donors cannot reach p <= {alpha}: at least "
                f"{cls.quorum(alpha)} are needed"
            )
        index = {u: i for i, u in enumerate(panel.units)}
        pool = [index[u] for u in donors]
        early, late, ratio, gap, w = panel.gauge(index[treated], pool)
        placebos = {}
        for donor in donors:
            others = [index[u] for u in donors if u != donor]
            placebos[str(donor)] = panel.gauge(index[donor], others)[2]
        exceed = sum(1 for r in placebos.values() if r >= ratio)
        logger.info("synthetic control: fitted on %d donors", len(donors))
        return cls(
            effect=float(gap.mean()),
            gaps=tuple(float(g) for g in gap),
            weights={
                str(d): float(x)
                for d, x in zip(donors, w, strict=True)
                if x > MIN_DONOR_WEIGHT
            },
            pre_rmspe=early,
            post_rmspe=late,
            ratio=ratio,
            p_value=(1 + exceed) / (len(donors) + 1),
            donors=len(donors),
            floor=1.0 / (len(donors) + 1),
            placebos=placebos,
            alpha=alpha,
        )
