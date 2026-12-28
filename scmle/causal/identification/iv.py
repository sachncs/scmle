"""Instrumental variables: just-identified 2SLS with weak-instrument care.

One endogenous regressor `d`, one instrument `z` and optional exogenous
controls `W` (with an intercept). All variables are residualised on `W`; then

    beta   = sum(z y) / sum(z d)                       (the Wald ratio),
    Var    = sum(z^2 u^2) / sum(z d)^2,   u = y - beta d  (robust, HC1),
    F      = pi^2 / Var(pi),   pi = sum(z d) / sum(z z)   (robust first stage).

With one instrument the robust first-stage F is the effective F statistic of
Olea and Pflueger (2013); that equality is from memory and not re-verified.

The Anderson-Rubin set inverts the robust test of `beta = b0`: the statistic
`(pi_y - b0 pi_d)^2 / (v_yy - 2 b0 v_yd + b0^2 v_dd)` is below the chi-square
quantile on a set that solves a quadratic in `b0`; it is a bounded interval, a
union of two rays, or the whole line, and its coverage does not depend on the
instrument's strength. The 2SLS interval is reported as the headline only when
`F >= F_THRESHOLD`; otherwise the headline is the Anderson-Rubin set. The
threshold 10 is the common rule of thumb, not a Stock-Yogo critical value;
what it buys is measured in the certificate.

Not covered: overidentification tests (one instrument means the model is just
identified and `exclusion` cannot be tested), several instruments, several
endogenous regressors. The estimand is the local average treatment effect for
compliers and needs monotonicity; none of exclusion, independence or
monotonicity is checked here.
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

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

F_THRESHOLD = 10.0
FIRST_STAGE_TOLERANCE = 1e-12


@dataclasses.dataclass(frozen=True, kw_only=True)
class Region:
    """A confidence set for the effect, registered by its `kind`.

    Not slotted: a slotted dataclass breaks the zero-argument `super()` of
    `__init_subclass__` before Python 3.14.

    Attributes:
        low: Lower end (bounded), end of the left ray (complement) or minus
            infinity (whole line); NaN for an empty bounded set.
        high: Upper end (bounded), start of the right ray (complement) or
            plus infinity (whole line); NaN for an empty bounded set.
    """

    low: float
    high: float

    kind: ClassVar[str] = ""
    registry: ClassVar[dict[str, type["Region"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its `kind`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Region.registry[cls.kind] = cls

    @classmethod
    def named(cls, kind: str, low: float, high: float) -> "Region":
        """Builds the registered region of `kind`.

        Args:
            kind: `bounded`, `complement` or `whole_line`.
            low: Its lower end.
            high: Its upper end.

        Returns:
            The region.
        """
        return cls.registry[kind](low=low, high=high)

    @classmethod
    def invert(
        cls, z: numpy.ndarray, y: numpy.ndarray, d: numpy.ndarray, level: float
    ) -> "Region":
        """Computes the Anderson-Rubin set for one instrument.

        Args:
            z: Residualised instrument.
            y: Residualised outcome.
            d: Residualised regressor.
            level: Confidence level.

        Returns:
            A bounded interval (both ends NaN when the set is empty), the
            complement of an open interval (the end of the left ray and the
            start of the right ray), or the whole line.
        """
        szz = float(z @ z)
        pi_y, pi_d = float(z @ y) / szz, float(z @ d) / szz
        r_y, r_d = y - pi_y * z, d - pi_d * z
        v_yy = float(numpy.sum(z**2 * r_y**2)) / szz**2
        v_dd = float(numpy.sum(z**2 * r_d**2)) / szz**2
        v_yd = float(numpy.sum(z**2 * r_y * r_d)) / szz**2
        c = float(stats.chi2.ppf(level, 1))
        a = pi_d**2 - c * v_dd
        b = -2.0 * (pi_y * pi_d - c * v_yd)
        k = pi_y**2 - c * v_yy
        disc = b * b - 4 * a * k
        if a > 0:
            if disc <= 0:
                return Bounded(low=float("nan"), high=float("nan"))
            root = math.sqrt(disc)
            return Bounded(
                low=(-b - root) / (2 * a), high=(-b + root) / (2 * a)
            )
        if a < 0 and disc > 0:
            root = math.sqrt(disc)
            left, right = sorted(((-b - root) / (2 * a), (-b + root) / (2 * a)))
            return Complement(low=left, high=right)
        return Line(low=-math.inf, high=math.inf)

    def excludes(self, value: float) -> bool:
        """Tests whether the set excludes a value.

        The base set is the whole line, which excludes nothing.

        Args:
            value: The candidate value of the effect.

        Returns:
            False.
        """
        del value
        return False

    def headline(self) -> tuple[float, float]:
        """Gives the interval limits the set is reported with.

        Returns:
            Minus and plus infinity: a set that is not a bounded interval
            has no finite limits.
        """
        return -math.inf, math.inf


@dataclasses.dataclass(frozen=True, kw_only=True)
class Bounded(Region):
    """A bounded interval, empty when its ends are NaN."""

    kind = "bounded"

    def excludes(self, value: float) -> bool:
        """Tests whether `value` lies outside the interval.

        Args:
            value: The candidate value of the effect.

        Returns:
            True outside the interval; an empty set (NaN ends) excludes
            every value.
        """
        return not self.low <= value <= self.high

    def headline(self) -> tuple[float, float]:
        """Gives the interval ends.

        Returns:
            The lower and upper end.
        """
        return self.low, self.high


@dataclasses.dataclass(frozen=True, kw_only=True)
class Complement(Region):
    """The union of two rays, `(-inf, low]` and `[high, inf)`."""

    kind = "complement"

    def excludes(self, value: float) -> bool:
        """Tests whether `value` lies in the gap between the rays.

        Args:
            value: The candidate value of the effect.

        Returns:
            True strictly between the two ends.
        """
        return self.low < value < self.high


@dataclasses.dataclass(frozen=True, kw_only=True)
class Line(Region):
    """The whole real line."""

    kind = "whole_line"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """A just-identified IV fit.

    Attributes:
        estimate: The 2SLS (Wald) estimate.
        se: Robust standard error.
        wald_low: Lower limit of the 2SLS interval.
        wald_high: Upper limit of the 2SLS interval.
        stage: First-stage coefficient.
        fstat: Robust first-stage F.
        weak: Whether `f_stat < F_THRESHOLD`.
        ar_kind: `bounded`, `complement` or `whole_line`.
        ar_low: Lower end (bounded), end of the left ray (complement) or
            minus infinity (whole line); NaN for an empty bounded set.
        ar_high: Upper end (bounded), start of the right ray (complement)
            or plus infinity (whole line); NaN for an empty bounded set.
        low: Headline lower limit: the 2SLS limit, the bounded
            Anderson-Rubin end, or minus infinity when the Anderson-Rubin
            headline set is not a bounded interval.
        high: Headline upper limit, with plus infinity in the same case.
        headline: `wald` or `anderson_rubin`.
        level: Confidence level.
        n: Rows.
    """

    estimate: float
    se: float
    wald_low: float
    wald_high: float
    stage: float
    fstat: float
    weak: bool
    ar_kind: str
    ar_low: float
    ar_high: float
    low: float
    high: float
    headline: str
    level: float
    n: int

    def region(self) -> Region:
        """Rebuilds the headline set.

        Its `excludes` is True when a value lies outside the 2SLS interval
        (headline `wald`), outside the bounded Anderson-Rubin interval, or
        inside the gap between the two rays of a `complement` set; always
        False for the whole line. An empty bounded set (NaN ends) excludes
        every value.

        Returns:
            The Anderson-Rubin set when the instrument is weak, otherwise the
            2SLS interval.
        """
        if self.weak:
            return Region.named(self.ar_kind, self.ar_low, self.ar_high)
        return Bounded(low=self.wald_low, high=self.wald_high)

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {
            "first_stage": "stage",
            "f_stat": "fstat",
        },
        groups={
            "wald": {
                "wald_low": "low",
                "wald_high": "high",
            },
            "ar": {
                "ar_kind": "kind",
                "ar_low": "low",
                "ar_high": "high",
            },
        },
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every field; non-finite floats (infinite interval
            ends, NaN) are written as strings.
        """
        record = dataclasses.asdict(self)
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                record[key] = str(value)
        return self.spelling.write(record)

    @staticmethod
    def residualise(
        columns: list[numpy.ndarray], controls: numpy.ndarray
    ) -> list[numpy.ndarray]:
        """Residualises each column on the controls (with an intercept).

        Args:
            columns: The variables to residualise, each with one entry per row.
            controls: Control matrix with one row per observation (no intercept
                column; one is added).

        Returns:
            The residuals of each column, in the order given.
        """
        design = numpy.column_stack([numpy.ones(len(controls)), controls])
        out = []
        for column in columns:
            coef = numpy.linalg.lstsq(design, column, rcond=None)[0]
            out.append(column - design @ coef)
        return out

    @classmethod
    def fit(
        cls,
        frame: pandas.DataFrame,
        treatment: str,
        outcome: str,
        instrument: str,
        controls: tuple[str, ...] = (),
        level: float = 0.95,
    ) -> Self:
        """Fits the just-identified model.

        Args:
            frame: The data.
            treatment: Name of the endogenous regressor column.
            outcome: Name of the outcome column.
            instrument: Name of the instrument column.
            controls: Names of the exogenous control columns.
            level: Confidence level.

        Returns:
            The fit. The headline set is the 2SLS interval when the first-stage
            F reaches the threshold, otherwise the Anderson-Rubin set (unbounded
            ends when that set is not a bounded interval, NaN ends when it is
            empty).

        Raises:
            ValueError: If the data hold missing or non-finite values, or the
                residualised instrument has no variation or is uncorrelated with
                the residualised regressor (sums of squares or products at most
                1e-12).
        """
        names = [treatment, outcome, instrument, *controls]
        data = frame[names].to_numpy(dtype=float)
        if not numpy.isfinite(data).all():
            raise errors.InputError("IV columns must not hold missing values")
        n = len(data)
        d, y, z = data[:, 0], data[:, 1], data[:, 2]
        w = data[:, 3:] if controls else numpy.empty((n, 0))
        d, y, z = cls.residualise([d, y, z], w)
        szd, szz = float(z @ d), float(z @ z)
        if szz <= FIRST_STAGE_TOLERANCE or abs(szd) <= FIRST_STAGE_TOLERANCE:
            raise errors.InputError(
                "the instrument has no first-stage variation"
            )
        scale = n / (n - 2 - w.shape[1])
        beta = float(z @ y) / szd
        u = y - beta * d
        se = math.sqrt(scale * float(numpy.sum(z**2 * u**2))) / abs(szd)
        pi = szd / szz
        v = d - pi * z
        f_stat = pi**2 / (scale * float(numpy.sum(z**2 * v**2)) / szz**2)
        quantile = float(stats.norm.ppf(0.5 + level / 2))
        wald = (beta - quantile * se, beta + quantile * se)
        region = Region.invert(z, y, d, level)
        weak = f_stat < F_THRESHOLD
        if weak:
            headline = "anderson_rubin"
            low, high = region.headline()
        else:
            headline, low, high = "wald", wald[0], wald[1]
        logger.info(
            "instrument first-stage F %.2f: %s headline", f_stat, headline
        )
        return cls(
            estimate=beta,
            se=se,
            wald_low=wald[0],
            wald_high=wald[1],
            stage=pi,
            fstat=float(f_stat),
            weak=bool(weak),
            ar_kind=region.kind,
            ar_low=region.low,
            ar_high=region.high,
            low=low,
            high=high,
            headline=headline,
            level=level,
            n=n,
        )

    def bias(self, effect: float) -> float:
        """Returns the 2SLS bias if the instrument had a direct effect.

        A direct effect `gamma` of the instrument on the outcome moves the Wald
        ratio by `gamma / pi`, with `pi` the first-stage coefficient.

        Args:
            effect: The assumed direct effect `gamma` of the instrument.

        Returns:
            The bias `gamma / pi`.
        """
        return effect / self.stage
