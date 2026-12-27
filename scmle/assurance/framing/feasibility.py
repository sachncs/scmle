"""Feasibility of the baseline claim from the closed form.

The per-row gains `d_i(t)` measured on `X` have standard deviation `s_d`. The
smallest gain worth acting on, `delta_min`, gives the standardised effect
`delta = delta_min / s_d`, and `charter.feasibility` applies as is. For
clustered rows the required rows are multiplied by the design effect
`1 + (m - 1) rho` (`m` the mean cluster size, `rho` the intraclass
correlation from the one-way ANOVA estimator on `X`). Both are estimates, so
the verdict is computed at the ends of an interval for `s_d` (chi-square) and
reported `inconclusive` when they disagree.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from numpy.typing import ArrayLike
from scipy import stats

from scmle.assurance.charter import feasibility
from scmle.assurance.framing import baseline
from scmle.contracts import errors

logger = logging.getLogger(__name__)

INCONCLUSIVE = "inconclusive"
CONFIDENCE = 0.95
MIN_CLUSTERS = 2
MIN_GAIN_ROWS = 3


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """The verdict for the baseline claim, with its uncertainty.

    Attributes:
        verdict: `feasible`, `downgrade`, `infeasible` or `inconclusive`.
        scope: `confirmatory` or `exploratory_unconfirmed`.
        deviation: Standard deviation of the gain on `X`.
        interval: Chi-square interval for `deviation`.
        rho: Estimated intraclass correlation.
        deff: `1 + (m - 1) rho`.
        required: Rows needed at the point estimate.
        effective: Confirmation rows divided by the design effect.
        reason: Why the verdict was reached.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    verdict: str
    scope: str
    deviation: float
    interval: tuple[float, float]
    rho: float
    deff: float
    required: int
    effective: float
    reason: str

    def encode(self) -> dict[str, Any]:
        """Returns the verdict as a JSON-ready record.

        Returns:
            A mapping of every field to its value, with `interval` as a
            list.
        """
        record = dataclasses.asdict(self)
        record["interval"] = list(self.interval)
        return record

    @staticmethod
    def intraclass(d: ArrayLike, clusters: ArrayLike) -> tuple[float, float]:
        """Estimates the intraclass correlation by the one-way ANOVA estimator.

        A `d` that is not a non-empty 1-d array, or a `clusters` that is not
        1-d, raises `ValueError`.

        Args:
            d: Per-row gains.
            clusters: Cluster label of each row.

        Returns:
            The intraclass correlation `rho`, clipped to [0, 1], and the
            mean cluster size. With fewer than two clusters, or no more rows
            than clusters, `rho` is 0.
        """
        values = baseline.Clustered.vector(d, "d")
        codes, g = baseline.Clustered.factorize(clusters)
        n = values.size
        if g < MIN_CLUSTERS or n <= g:
            return 0.0, n / max(g, 1)
        counts = numpy.bincount(codes, minlength=g).astype(float)
        means = numpy.bincount(codes, weights=values, minlength=g) / counts
        grand = float(values.mean())
        ssb = float(numpy.sum(counts * (means - grand) ** 2))
        ssw = float(numpy.sum((values - means[codes]) ** 2))
        msb, msw = ssb / (g - 1), ssw / (n - g)
        m0 = (n - float(numpy.sum(counts**2)) / n) / (g - 1)
        denominator = msb + (m0 - 1) * msw
        rho = (msb - msw) / denominator if denominator > 0 else 0.0
        return min(max(rho, 0.0), 1.0), n / g

    @staticmethod
    def judge(
        deviation: float,
        *,
        smallest: float,
        rows: float,
        alpha: float,
        claims: int,
        power: float,
    ) -> feasibility.Feasibility:
        """Computes the closed-form verdict for a given `s_d` and rows.

        Args:
            deviation: Standard deviation of the per-row gain, `s_d`.
            smallest: Smallest net-benefit gain worth acting on.
            rows: Effective confirmation rows (truncated to an int).
            alpha: Level of the claim.
            claims: Claims carried into confirmation.
            power: Target power.

        Returns:
            The feasibility verdict for the standardised effect
            `smallest / deviation`.
        """
        return feasibility.Feasibility.assess(
            n_confirmation=int(rows),
            min_effect=smallest / deviation,
            alpha=alpha,
            k_max=claims,
            power=power,
        )

    @classmethod
    def assess(
        cls,
        d: ArrayLike,
        clusters: ArrayLike,
        *,
        delta_min: float,
        n_confirmation: int,
        alpha: float,
        k_max: int,
        power: float,
    ) -> Self:
        """Estimates feasibility from the gains measured on `X`.

        Args:
            d: Per-row gains `d_i(t)` on `X` at the harder endpoint.
            clusters: Grouping unit of each `X` row.
            delta_min: Smallest net-benefit gain worth acting on.
            n_confirmation: Rows the confirmation set will hold.
            alpha: Level of the claim.
            k_max: Claims carried into confirmation.
            power: Target power.

        Returns:
            The verdict, computed at the point estimate of `s_d`. It is
            `inconclusive` when the verdict differs at either end of the
            chi-square interval for `s_d`.

        Raises:
            ValueError: If `delta_min` is not positive, or `d` has fewer
                than three values or zero standard deviation. A `d` that is
                not a non-empty 1-d array also raises it.
        """
        values = baseline.Clustered.vector(d, "d")
        if delta_min <= 0:
            logger.debug("refused a smallest gain that is not positive")
            raise errors.InputError("delta_min must be greater than 0")
        n = values.size
        s_d = float(values.std(ddof=1))
        if n < MIN_GAIN_ROWS or s_d == 0.0:
            logger.debug("refused gains whose deviation cannot be estimated")
            raise errors.InputError("s_d cannot be estimated from these gains")
        rho, m = cls.intraclass(values, clusters)
        deff = 1.0 + (m - 1.0) * rho
        tail = (1.0 - CONFIDENCE) / 2.0
        low = s_d * math.sqrt((n - 1) / float(stats.chi2.ppf(1 - tail, n - 1)))
        high = s_d * math.sqrt((n - 1) / float(stats.chi2.ppf(tail, n - 1)))
        effective = n_confirmation / deff
        settings: dict[str, Any] = {
            "smallest": delta_min,
            "rows": effective,
            "alpha": alpha,
            "claims": k_max,
            "power": power,
        }
        point = cls.judge(s_d, **settings)
        ends = {
            cls.judge(low, **settings).verdict,
            cls.judge(high, **settings).verdict,
        }
        verdict, scope, reason = point.verdict.value, point.scope, point.reason
        if len(ends | {point.verdict}) > 1:
            verdict, scope = INCONCLUSIVE, feasibility.UNCONFIRMED
            reason = (
                "the verdict changes across the interval for s_d "
                f"[{low:.4f}, {high:.4f}]; collect more exploration rows or "
                "treat the claim as unconfirmed"
            )
        logger.info("baseline claim feasibility: %s", verdict)
        return cls(
            verdict=verdict,
            scope=scope,
            deviation=s_d,
            interval=(low, high),
            rho=rho,
            deff=deff,
            required=point.required,
            effective=effective,
            reason=reason,
        )
