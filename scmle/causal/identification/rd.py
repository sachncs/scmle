"""Sharp regression discontinuity at a cutoff.

Estimator. Triangular-kernel local polynomial fits on each side of the
cutoff. The conventional estimate is the difference of the two local-linear
intercepts. The reported interval is bias-corrected: it uses the difference
of the local-quadratic intercepts at the same bandwidth and the
heteroskedasticity-robust variance of that fit. This is the Calonico,
Cattaneo and Titiunik (2014) construction with the bias bandwidth equal to
the estimation bandwidth (their `rho = 1`), where the bias-corrected
estimator is exactly the local quadratic intercept, and the HC3
(leverage-corrected) variance; the reference package
`rdrobust` was not available here, so agreement with it is not claimed.
The jump is referred to Student's t with Welch-Satterthwaite degrees of
freedom: each side's intercept is a weighted sum of its outcomes, whose
variance estimate has about `(sum a^2)^2 / sum a^4` degrees of freedom
for intercept weights `a`, and the two sides combine as in Welch's test.
The kernel concentrates the intercept on a few points near the cutoff
(about 120 of 400 in the falsification worlds), and the normal reference
used before rejected the falsification battery at 0.0119 against its
level 0.01 (30000 development worlds of `gate_battery_rd`, exact lower
bound 0.0109); with t it rejects at 0.0097 (upper bound 0.0107).

Bandwidth. Chosen by one-sided leave-out cross-validation (in the manner of
Imbens and Lemieux 2008, from memory): each of up to 40 evaluation points
among the nearest half of a side is predicted by a local-linear fit that uses
only the points on the same side that lie farther from the cutoff than the
evaluation point, which mimics estimation at a boundary. The grid is fixed
(`GRID`, quantiles of the distance to the cutoff) and the larger of the two
sides' choices is used. It is not the CCT mean-squared-error-optimal
bandwidth.

Diagnostics. A binomial test of the counts just left and right of the cutoff
within the bandwidth (a crude density check, valid when the density is flat
across the window; it is not the McCrary or Cattaneo-Jansson-Ma test), placebo
cutoffs at the median of each side (estimated with that side's data only),
covariate discontinuities, and the estimate at multiples of the bandwidth.

The estimand is the effect at the cutoff for units at the cutoff; it is never
extended further. Continuity and absence of manipulation are not checked
beyond the diagnostics above.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.contracts import records
import scmle.contracts.errors

logger = logging.getLogger(__name__)

GRID = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
CV_POINTS = 40
MIN_SIDE = 15
SENSITIVITY_MULTIPLES = (0.5, 0.75, 1.25, 1.5)
MIN_FAR_ROWS = 3
MIN_NEAR_ROWS = 3
MIN_CV_ERRORS = 5


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Fit:
    """Intercept of a weighted polynomial fit and its robust variance.

    Attributes:
        intercept: The fitted value at the evaluation point.
        variance: Leverage-corrected (HC3) robust variance of the intercept.
        n: Number of points with positive weight.
        dof: Satterthwaite degrees of freedom of the variance,
            `(sum a^2)^2 / sum a^4` for the intercept weights `a`.
    """

    intercept: float
    variance: float
    n: int
    dof: float

    @classmethod
    def polyfit(
        cls, x: numpy.ndarray, y: numpy.ndarray, h: float, order: int
    ) -> Self | None:
        """Fits a triangular-kernel polynomial and reads it at 0.

        Args:
            x: Running variable, already centred at the evaluation point.
            y: Outcome.
            h: Bandwidth; points at distance `h` or more get zero weight.
            order: Polynomial order (1 for linear, 2 for quadratic).

        Returns:
            The intercept, its HC3 variance, the number of points used and the
            Satterthwaite degrees of freedom of the variance, or
            None when fewer than ``order + 3`` points have positive weight, the
            weighted Gram matrix is singular or a point has leverage 1. HC3
            divides each residual by one minus its weighted leverage: at a
            boundary the kernel puts the most weight on the points with the
            most leverage, and the HC1 sandwich used before (residuals scaled by
            ``n / (n - k)``) understated the variance there, so the placebo
            and balance tests rejected about 1.2 times their level (10000
            development worlds of `gate_battery_rd`); with HC3 they reject
            at it.
        """
        weight = numpy.clip(1.0 - numpy.abs(x) / h, 0.0, None)
        keep = weight > 0
        if keep.sum() < order + 3:
            return None
        xs, ys, ws = x[keep], y[keep], weight[keep]
        design = numpy.vander(xs, order + 1, increasing=True)
        gram = design.T @ (design * ws[:, None])
        try:
            bread = numpy.linalg.inv(gram)
        except numpy.linalg.LinAlgError:
            # handled: documented None for singular Gram matrix
            return None
        coef = bread @ (design.T @ (ws * ys))
        resid = ys - design @ coef
        leverage = ws * numpy.einsum("ij,jk,ik->i", design, bread, design)
        if not (leverage < 1).all():
            return None
        score = design * (ws * resid / (1.0 - leverage))[:, None]
        variance = float((bread @ score.T @ score @ bread)[0, 0])
        share = (bread @ (design * ws[:, None]).T)[0] ** 2
        dof = float(share.sum() ** 2 / (share**2).sum())
        return cls(
            intercept=float(coef[0]), variance=variance, n=len(xs), dof=dof
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cutoff:
    """A running variable and outcome around one cutoff.

    Attributes:
        x: Running variable.
        y: Outcome (or a covariate whose jump is tested).
        cutoff: Where the jump is measured.
        level: Confidence level.
    """

    x: numpy.ndarray
    y: numpy.ndarray
    cutoff: float
    level: float

    def left(self) -> numpy.ndarray:
        """Marks the rows below the cutoff.

        Returns:
            The mask of the rows whose running value is below the cutoff.
        """
        return self.x < self.cutoff

    @staticmethod
    def crossvalidate(x: numpy.ndarray, y: numpy.ndarray) -> float:
        """Cross-validates the bandwidth for one signed side of the cutoff.

        `x` holds distances from the cutoff, positive, nearest first after
        sorting; evaluation points are at most `CV_POINTS` distinct positions
        evenly spread among the nearest half (at least five positions).

        Args:
            x: Distances from the cutoff, positive.
            y: Outcomes, aligned with `x`.

        Returns:
            The bandwidth, one of the grid quantiles of `x`, that has the
            smallest mean squared leave-out prediction error among those with at
            least five evaluation errors; the median of `x` if none has.
        """
        order = numpy.argsort(x)
        x, y = x[order], y[order]
        pool = max(len(x) // 2, 5)
        picks = numpy.unique(numpy.linspace(2, pool - 1, CV_POINTS).astype(int))
        best, lowest = float(numpy.quantile(x, 0.5)), numpy.inf
        for fraction in GRID:
            h = float(numpy.quantile(x, fraction))
            losses = []
            for i in picks:
                far = numpy.arange(len(x)) > i
                if h <= 0 or far.sum() < MIN_FAR_ROWS:
                    continue
                near = far & (x - x[i] < h)
                if near.sum() < MIN_NEAR_ROWS:
                    continue
                fit = Fit.polyfit(x[near] - x[i], y[near], h, 1)
                if fit is not None:
                    losses.append((y[i] - fit.intercept) ** 2)
            if len(losses) >= MIN_CV_ERRORS and numpy.mean(losses) < lowest:
                best, lowest = h, float(numpy.mean(losses))
        return best

    def discontinuity(self, h: float) -> dict[str, float] | None:
        """Computes the conventional and bias-corrected jump at a cutoff.

        Args:
            h: Bandwidth, used on both sides.

        Returns:
            None when a side has too few points for a fit or a singular one.
            Otherwise a mapping
            with the conventional `estimate`, the `bias_corrected` jump, its
            robust `se`, its Welch-Satterthwaite degrees of freedom `dof`, the
            Student-t interval limits `low` and `high` around the
            bias-corrected jump, and the two-sided Student-t p-value `p` of the
            bias-corrected jump (1 when `se` is not positive).
        """
        x, y, cutoff = self.x, self.y, self.cutoff
        left = self.left()
        pieces = {}
        for name, mask in (("left", left), ("right", ~left)):
            linear = Fit.polyfit(x[mask] - cutoff, y[mask], h, 1)
            quadratic = Fit.polyfit(x[mask] - cutoff, y[mask], h, 2)
            if linear is None or quadratic is None:
                return None
            pieces[name] = (linear, quadratic)
        conventional = (
            pieces["right"][0].intercept - pieces["left"][0].intercept
        )
        corrected = pieces["right"][1].intercept - pieces["left"][1].intercept
        sides = (pieces["left"][1], pieces["right"][1])
        se = float(numpy.sqrt(sum(f.variance for f in sides)))
        spread = sum(f.variance**2 / f.dof for f in sides)
        dof = float(se**4 / spread) if spread > 0 else math.inf
        quantile = float(stats.t.ppf(0.5 + self.level / 2, dof))
        return {
            "estimate": float(conventional),
            "bias_corrected": float(corrected),
            "se": se,
            "dof": dof,
            "low": float(corrected - quantile * se),
            "high": float(corrected + quantile * se),
            "p": float(2 * stats.t.sf(abs(corrected) / se, dof))
            if se > 0
            else 1.0,
        }

    def choose(self, bandwidth: float | None) -> float:
        """Takes the fixed bandwidth, or cross-validates one on each side.

        Args:
            bandwidth: A fixed bandwidth, or None to cross-validate.

        Returns:
            `bandwidth` as a float, or the larger of the two cross-validated
            bandwidths.
        """
        if bandwidth is None:
            x, y, cutoff, left = self.x, self.y, self.cutoff, self.left()
            return max(
                self.crossvalidate(cutoff - x[left], y[left]),
                self.crossvalidate(x[~left] - cutoff, y[~left]),
            )
        return float(bandwidth)

    def falsify(
        self,
        frame: pandas.DataFrame,
        h: float,
        covariates: tuple[str, ...],
    ) -> tuple[
        dict[str, dict[str, float]],
        dict[str, dict[str, float]],
        dict[str, dict[str, float]],
    ]:
        """Fits the placebo cutoffs, covariate jumps and bandwidth multiples.

        Args:
            frame: Rows with the covariates, aligned with the running variable.
            h: The bandwidth.
            covariates: Predetermined covariates to test for a jump.

        Returns:
            The fits at the median of each side (with their `cutoff`), of each
            covariate at the cutoff, and at each of `SENSITIVITY_MULTIPLES`
            times the bandwidth; degenerate fits are left out.
        """
        x, y, left = self.x, self.y, self.left()
        placebos = {}
        for name, mask in (("left_median", left), ("right_median", ~left)):
            point = float(numpy.median(x[mask]))
            side = Cutoff(x=x[mask], y=y[mask], cutoff=point, level=self.level)
            found = side.discontinuity(h)
            if found is not None:
                placebos[name] = {"cutoff": point, **found}
        balance = {}
        for name in covariates:
            covariate = frame[name].to_numpy(dtype=float)
            found = dataclasses.replace(self, y=covariate).discontinuity(h)
            if found is not None:
                balance[name] = found
        sensitivity = {}
        for multiple in SENSITIVITY_MULTIPLES:
            found = self.discontinuity(h * multiple)
            if found is not None:
                sensitivity[str(multiple)] = found
        return placebos, balance, sensitivity


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """A regression discontinuity fit.

    Attributes:
        estimate: Conventional (local linear) estimate.
        corrected: Local quadratic estimate (the interval's centre).
        se: Robust standard error of the bias-corrected estimate.
        low: Lower interval limit.
        high: Upper interval limit.
        level: Confidence level.
        bandwidth: The bandwidth used on both sides.
        n_left: Rows inside the bandwidth to the left.
        n_right: Rows inside the bandwidth to the right.
        density: Binomial p-value of the left/right counts.
        placebos: Placebo name (`left_median` or `right_median`) to its
            `cutoff` and the `discontinuity` record at that cutoff.
        balance: Covariate to its `discontinuity` record.
        sensitivity: Bandwidth multiple (as text) to the `discontinuity`
            record at that bandwidth.
    """

    estimate: float
    corrected: float
    se: float
    low: float
    high: float
    level: float
    bandwidth: float
    n_left: int
    n_right: int
    density: float
    placebos: dict[str, dict[str, float]]
    balance: dict[str, dict[str, float]]
    sensitivity: dict[str, dict[str, float]]

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {
            "bias_corrected": "corrected",
            "density_p": "density",
        },
        groups={
            "counts": {
                "n_left": "left",
                "n_right": "right",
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

    @classmethod
    def fit(
        cls,
        frame: pandas.DataFrame,
        running: str,
        outcome: str,
        cutoff: float,
        level: float = 0.95,
        bandwidth: float | None = None,
        covariates: tuple[str, ...] = (),
    ) -> Self:
        """Fits the discontinuity, its diagnostics and bandwidth sensitivity.

        Args:
            frame: Rows with the running variable and outcome.
            running: Running variable column.
            outcome: Outcome column.
            cutoff: The threshold; treatment is assigned at `running >= cutoff`.
            level: Confidence level.
            bandwidth: A fixed bandwidth, or None to cross-validate.
            covariates: Predetermined covariates to test for a jump.

        Returns:
            The fit: the estimates and interval at the bandwidth, the binomial
            density p-value, and the placebo, covariate and bandwidth-multiple
            results (entries whose fit was degenerate are left out).

        Raises:
            ValueError: If a running or outcome value is missing or non-finite,
                a side has fewer than `MIN_SIDE` rows, or the main fit has too
                few rows inside the bandwidth.
        """
        x = frame[running].to_numpy(dtype=float)
        y = frame[outcome].to_numpy(dtype=float)
        if not (numpy.isfinite(x).all() and numpy.isfinite(y).all()):
            raise scmle.contracts.errors.InputError(
                "RD columns must not hold missing values"
            )
        around = Cutoff(x=x, y=y, cutoff=cutoff, level=level)
        left = around.left()
        if min(left.sum(), (~left).sum()) < MIN_SIDE:
            raise scmle.contracts.errors.InputError(
                f"each side needs at least {MIN_SIDE} rows"
            )
        h = around.choose(bandwidth)
        main = around.discontinuity(h)
        if main is None:
            raise scmle.contracts.errors.InputError(
                "too few rows inside the bandwidth to fit"
            )
        inside_left = int(((x < cutoff) & (x > cutoff - h)).sum())
        inside_right = int(((x >= cutoff) & (x < cutoff + h)).sum())
        total = inside_left + inside_right
        density_p = float(stats.binomtest(inside_right, total, 0.5).pvalue)
        placebos, balance, sensitivity = around.falsify(frame, h, covariates)
        logger.info(
            "regression discontinuity: bandwidth %.4f, density p %.4f",
            h,
            density_p,
        )
        return cls(
            estimate=main["estimate"],
            corrected=main["bias_corrected"],
            se=main["se"],
            low=main["low"],
            high=main["high"],
            level=level,
            bandwidth=h,
            n_left=inside_left,
            n_right=inside_right,
            density=density_p,
            placebos=placebos,
            balance=balance,
            sensitivity=sensitivity,
        )
