"""Sensitivity of a causal estimate to unmeasured confounding.

E-value (VanderWeele and Ding 2017). For a risk ratio `RR >= 1` the minimum
strength of association, on the risk-ratio scale, that an unmeasured
confounder would need with both treatment and outcome to explain the
association away is `RR + sqrt(RR (RR - 1))`; for `RR < 1` the reciprocal is
used. For the confidence limit nearest the null the same formula applies, and
the E-value is 1 when the interval contains 1. A standardised mean difference
`d` is converted by `RR ~ exp(0.91 d)` (VanderWeele and Ding). Checked here
against the paper's worked example (`RR = 3.9` gives 7.26); no frozen output
of the R package `EValue` was available.

Robustness value and partial-R-squared bounds (Cinelli and Hazlett 2020,
JRSS-B 82(1)) for a linear model `Y ~ D + X`. With `t` the t statistic of `D`
and `df` the residual degrees of freedom, `f = t / sqrt(df)`:

    RV_q       = (sqrt(f_q^4 + 4 f_q^2) - f_q^2) / 2,   f_q = q |f|,
    RV_{q,a}   = the same with f_q = q |f| - t*_{a, df-1} / sqrt(df - 1),
    |bias|     = se sqrt(df) sqrt(R2yz R2dz / (1 - R2dz)),
    se_adj     = se sqrt((1 - R2yz) / (1 - R2dz)) sqrt(df / (df - 1)).

The formulas of the robustness value (eq. 18 to 20), the standard-error
adjustment (eq. 12) and the bound were read in the paper on 2026-11-05 and
agree. The paper's Table 1 for the same example (estimate 0.097, `t = 4.18`,
`df = 783`: partial R2 2.2%, `RV_1 = 13.9%`, `RV_{1,0.05} = 7.6%`) is
reproduced to the printed digits; the R package itself was not run here. One
rule of the paper is NOT implemented: when `RV_{q,a} <= 1 - 1/f_q^2` (which
needs `f_q > 1`) the paper sets `RV_{q,a} = (f_q^2 - f*^2) / (1 + f_q^2)`
with `f* = t*_{a,df-1} / sqrt(df - 1)`, so that no weaker confounder
overturns the conclusion; the code applies eq. 20 unchanged.

Benchmarking against an observed covariate `x_j`: the confounder is allowed
to be `kd` times as strongly related to the treatment and `ky` times as
strongly related to the outcome as `x_j`. The conversions used are

    R2dz   = kd f2_dxj,    f2_dxj = R2_{D~xj|X-j} / (1 - R2_{D~xj|X-j}),
    R2zxj  = kd R2_dxj^2 / ((1 - kd R2_dxj)(1 - R2_dxj)),
    R2yz   = ((sqrt(ky) + sqrt(R2zxj)) / sqrt(1 - R2zxj))^2
             * R2_{Y~xj|D,X} / (1 - R2_{Y~xj|D,X}),

checked on 2026-11-05 against the paper's Supplement B (eq. 76 to 84:
`eta = (sqrt(kY) + f_KD f_D) / sqrt(1 - f_KD^2 f_D^2)`, `R2zxj` equal to
`f_KD^2 f_D^2`, and the bound on `R2yz` equal to `eta^2` times the covariate's
partial Cohen's f^2) and found to agree algebraically; the paper defines `kD`
and `kY` on the partial R2 of `Xj` given `X-j` (eq. 21) and states the bound
as an upper bound that is tight. The package was not run. The simulation
certificate measures whether the resulting bound covers
the truth, and a failure there is published, not tuned away. Benchmarking is
an assumption about the unobserved, and the report says so. The bound applies
to the linear-model coefficient of `D`; for an AIPW estimate it is a
description of how fragile that linear summary is.
"""

import abc
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

D_TO_RR = 0.91
INFEASIBLE = 0.999
MIN_RESIDUAL_DOF = 3


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ratio:
    """A risk ratio and its E-values.

    Attributes:
        value: The risk ratio.
    """

    value: float

    @classmethod
    def convert(cls, d: float) -> "Ratio":
        """Converts a standardised mean difference to a risk ratio.

        Args:
            d: The standardised mean difference.

        Returns:
            The approximate risk ratio ``exp(0.91 d)``.
        """
        return cls(value=math.exp(D_TO_RR * d))

    def evalue(self) -> float:
        """Computes the E-value of the ratio (reciprocal taken below 1).

        Returns:
            The minimum confounder strength, on the risk-ratio scale, that
            explains the association away: ``RR + sqrt(RR (RR - 1))`` after
            taking the reciprocal of a ratio below 1.

        Raises:
            InputError: If the ratio is not positive.
        """
        if not self.value > 0:
            logger.debug("e-value refused: the risk ratio is not positive")
            raise errors.InputError("a risk ratio must be positive")
        ratio = self.value if self.value >= 1 else 1.0 / self.value
        return ratio + math.sqrt(ratio * (ratio - 1.0))

    def evalues(self, low: float, high: float) -> dict[str, float]:
        """Computes the E-values of the ratio and of its limit nearest null.

        Args:
            low: Lower confidence limit.
            high: Upper confidence limit.

        Returns:
            A mapping with `point`, the E-value of the ratio, and `limit`,
            the E-value of the limit nearest 1 (1.0 when the interval
            contains 1).

        Raises:
            InputError: If the ratio does not lie within its limits.
        """
        if not low <= self.value <= high:
            logger.debug("e-values refused: the ratio is outside its limits")
            raise errors.InputError("the estimate must lie within its limits")
        nearest = low if self.value >= 1 else high
        return {
            "point": self.evalue(),
            "limit": (
                1.0
                if low <= 1.0 <= high
                else type(self)(value=nearest).evalue()
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Regression:
    """The coefficient of `D` in `Y ~ D + X` and what the bounds need.

    Attributes:
        estimate: Coefficient of `D`.
        se: Its conventional standard error.
        dof: Residual degrees of freedom.
        t: The t statistic.
        r2yd: Partial R-squared of `D` with `Y` given `X`.
        benchmarks: Per covariate, `(R2_{D~xj|X-j}, R2_{Y~xj|D,X})`.
    """

    estimate: float
    se: float
    dof: int
    t: float
    r2yd: float
    benchmarks: dict[str, tuple[float, float]]

    @staticmethod
    def rsquared(t: float, dof: int) -> float:
        """Computes a partial R-squared from a t statistic.

        Args:
            t: The t statistic of a coefficient.
            dof: Residual degrees of freedom.

        Returns:
            ``t^2 / (t^2 + dof)``.
        """
        return t * t / (t * t + dof)

    @classmethod
    def fit(
        cls,
        frame: pandas.DataFrame,
        treatment: str,
        outcome: str,
        covariates: tuple[str, ...],
    ) -> "Regression":
        """Fits `Y ~ D + X` and the benchmark partial R-squareds.

        Covariates must be numeric (encode categories first). A singular
        design matrix propagates numpy's `LinAlgError`.

        Args:
            frame: The data.
            treatment: Treatment column `D`.
            outcome: Outcome column `Y`.
            covariates: Numeric adjustment columns `X`.

        Returns:
            The coefficient of `D` with its standard error, t statistic and
            residual degrees of freedom, and the benchmark partial
            R-squareds of each covariate.

        Raises:
            InputError: If fewer than three residual degrees of freedom
                remain.
        """
        n = len(frame)
        x = (
            frame[list(covariates)].to_numpy(dtype=float)
            if covariates
            else numpy.empty((n, 0))
        )
        d = frame[treatment].to_numpy(dtype=float)
        y = frame[outcome].to_numpy(dtype=float)
        full = numpy.column_stack([numpy.ones(n), d, x])
        dof = n - full.shape[1]
        if dof < MIN_RESIDUAL_DOF:
            logger.debug("regression refused: %d residual degrees", dof)
            raise errors.InputError("too few rows for the regression")
        coef = numpy.linalg.lstsq(full, y, rcond=None)[0]
        resid = y - full @ coef
        sigma2 = float(resid @ resid) / dof
        cov = sigma2 * numpy.linalg.inv(full.T @ full)
        se = float(math.sqrt(cov[1, 1]))
        t = float(coef[1] / se)
        benchmarks = {}
        for j, name in enumerate(covariates):
            ty = float(coef[2 + j] / math.sqrt(cov[2 + j, 2 + j]))
            r2y = cls.rsquared(ty, dof)
            design = numpy.column_stack([numpy.ones(n), x])
            cd = numpy.linalg.lstsq(design, d, rcond=None)[0]
            rd = d - design @ cd
            dofd = n - design.shape[1]
            covd = float(rd @ rd) / dofd * numpy.linalg.inv(design.T @ design)
            td = float(cd[1 + j] / math.sqrt(covd[1 + j, 1 + j]))
            benchmarks[name] = (cls.rsquared(td, dofd), r2y)
        return cls(
            estimate=float(coef[1]),
            se=se,
            dof=dof,
            t=t,
            r2yd=cls.rsquared(t, dof),
            benchmarks=benchmarks,
        )

    @staticmethod
    def rvalue(
        t: float, dof: int, q: float = 1.0, alpha: float | None = None
    ) -> float:
        """Computes the robustness value of an estimate.

        It is the strength a confounder needs, with both treatment and
        outcome, to cut the estimate by a fraction `q`.

        Args:
            t: The t statistic of the treatment coefficient.
            dof: Residual degrees of freedom.
            q: Fraction of the estimate to explain away (1 for all of it).
            alpha: Significance level for the version that makes the
                estimate lose significance, or None for the point-estimate
                version.

        Returns:
            The robustness value as a partial R-squared; 0.0 when `alpha` is
            given and `q * |t| / sqrt(dof)` does not exceed the critical t
            value (on `dof - 1` degrees of freedom) over `sqrt(dof - 1)`,
            that is, when the estimate is already not significant at that
            level.
        """
        f = abs(t) / math.sqrt(dof)
        fq = q * f
        if alpha is not None:
            crit = float(stats.t.ppf(1 - alpha / 2, dof - 1))
            fq -= crit / math.sqrt(dof - 1)
            if fq <= 0:
                return 0.0
        return 0.5 * (math.sqrt(fq**4 + 4 * fq**2) - fq**2)

    def ceiling(self, r2yz: float, r2dz: float) -> float:
        """Computes the largest absolute bias of a confounder.

        Args:
            r2yz: Partial R-squared of the confounder with the outcome, in
                [0, 1).
            r2dz: Partial R-squared of the confounder with the treatment, in
                [0, 1).

        Returns:
            ``se * sqrt(dof) * sqrt(r2yz * r2dz / (1 - r2dz))``.

        Raises:
            InputError: If either partial R-squared is outside [0, 1).
        """
        if not (0 <= r2yz < 1 and 0 <= r2dz < 1):
            logger.debug("bias bound refused: a partial R2 is outside [0, 1)")
            raise errors.InputError("partial R-squareds must lie in [0, 1)")
        return (
            self.se * math.sqrt(self.dof) * math.sqrt(r2yz * r2dz / (1 - r2dz))
        )

    def robustify(
        self, r2yz: float, r2dz: float, level: float = 0.95
    ) -> tuple[float, float]:
        """Computes the interval over both directions of a confounder.

        Args:
            r2yz: Partial R-squared of the confounder with the outcome.
            r2dz: Partial R-squared of the confounder with the treatment.
            level: Confidence level.

        Returns:
            The lower and upper limits, the estimate moved by the bias bound
            and the adjusted standard error times a t quantile. Partial
            R-squareds outside [0, 1) are refused with an `InputError` by
            `ceiling`.
        """
        bias = self.ceiling(r2yz, r2dz)
        adjusted = (
            self.se
            * math.sqrt((1 - r2yz) / (1 - r2dz))
            * math.sqrt(self.dof / (self.dof - 1))
        )
        z = float(stats.t.ppf(0.5 + level / 2, self.dof - 1))
        return (
            self.estimate - bias - z * adjusted,
            self.estimate + bias + z * adjusted,
        )

    @staticmethod
    def calibrate(
        r2dxj: float, r2yxj: float, kd: float, ky: float
    ) -> tuple[float, float]:
        """Converts benchmark multiples into confounder strengths.

        Args:
            r2dxj: Partial R-squared of the benchmark covariate with the
                treatment given the others.
            r2yxj: Partial R-squared of the benchmark covariate with the
                outcome given the treatment and the others.
            kd: How many times as strongly related to the treatment as the
                benchmark.
            ky: How many times as strongly related to the outcome as the
                benchmark.

        Returns:
            ``(R2yz, R2dz)``, the confounder's partial R-squareds with the
            outcome and with the treatment.

        Raises:
            InputError: If a multiple is so large that an implied strength
                (`R2dz`, `R2yz` or the intermediate covariate-to-confounder
                share) reaches 1 or more.
        """
        r2dz = kd * r2dxj / (1 - r2dxj)
        if r2dz >= 1:
            raise errors.InputError(
                "the benchmark multiple is too large for this covariate"
            )
        r2zx = kd * r2dxj**2 / ((1 - kd * r2dxj) * (1 - r2dxj))
        if r2zx >= 1:
            raise errors.InputError(
                "the benchmark multiple is too large for this covariate"
            )
        r2yz = (
            ((math.sqrt(ky) + math.sqrt(r2zx)) / math.sqrt(1 - r2zx)) ** 2
            * r2yxj
            / (1 - r2yxj)
        )
        if r2yz >= 1:
            raise errors.InputError(
                "the benchmark multiple is too large for this covariate"
            )
        return r2yz, r2dz


class Bound(abc.ABC):
    """How the charter bounds the strength of an unmeasured confounder.

    Subclasses name their charter word in `kind` and register themselves;
    `of` returns the bound for a word.

    Attributes:
        kind: The charter word of the bound.
        kinds: Charter word to bound class.
    """

    kind: ClassVar[str] = ""
    kinds: ClassVar[dict[str, type["Bound"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a bound under its charter word.

        Args:
            **kwargs: Passed to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Bound.kinds[cls.kind] = cls

    @classmethod
    def of(cls, kind: str) -> "Bound":
        """Builds the bound a charter word names.

        Args:
            kind: The charter word; a word no bound registered falls back
                to `strongest_observed`.

        Returns:
            The bound.
        """
        return cls.kinds.get(kind, cls.kinds["strongest_observed"])()

    @abc.abstractmethod
    def strengths(
        self, fit: Regression, covariates: tuple[str, ...], strength: float
    ) -> tuple[float, float, str, str | None]:
        """Chooses the confounder's partial R-squareds.

        Args:
            fit: The fitted regression.
            covariates: Numeric adjustment columns.
            strength: The charter's strength.

        Returns:
            The partial R-squareds with the outcome and with the treatment,
            the words that describe them and the benchmark covariate, if
            any.
        """


class Fixed(Bound):
    """Uses the charter's strength as both partial R-squareds."""

    kind = "fixed"

    def strengths(
        self,
        fit: Regression,  # noqa: ARG002 -- overrides Bound.strengths
        covariates: tuple[str, ...],  # noqa: ARG002 -- overrides Bound.strengths
        strength: float,
    ) -> tuple[float, float, str, str | None]:
        """Takes `strength` as both partial R-squareds.

        Args:
            fit: The fitted regression (not read).
            covariates: Numeric adjustment columns (not read).
            strength: The partial R-squared.

        Returns:
            `strength` twice, the words and no benchmark covariate.
        """
        value = float(strength)
        words = f"fixed partial R2 {strength} with treatment and outcome"
        return value, value, words, None


class Strongest(Bound):
    """Benchmarks against the observed covariate with the widest bound."""

    kind = "strongest_observed"

    def strengths(
        self, fit: Regression, covariates: tuple[str, ...], strength: float
    ) -> tuple[float, float, str, str | None]:
        """Takes multiples `kd = ky = strength` of the widest covariate.

        Args:
            fit: The fitted regression.
            covariates: Numeric adjustment columns.
            strength: The multiple.

        Returns:
            The strengths of the covariate whose bound is widest (0.999 each
            when the multiple is infeasible for it), the words and the
            covariate.

        Raises:
            InputError: If there are no covariates.
        """
        if not covariates:
            logger.debug("sensitivity refused: benchmarking without covariates")
            raise errors.InputError("benchmarking needs at least one covariate")
        best = -1.0
        r2yz = r2dz = 0.0
        chosen: str | None = None
        for name, (r2d, r2y) in fit.benchmarks.items():
            try:
                a, b = Regression.calibrate(r2d, r2y, strength, strength)
            except ValueError:  # handled: set infeasible; wording says so
                a, b = INFEASIBLE, INFEASIBLE
            width = fit.ceiling(min(a, INFEASIBLE), min(b, INFEASIBLE))
            if width > best:
                best, r2yz, r2dz, chosen = width, a, b, name
        words = (
            f"a confounder {strength} times as strong as {chosen}, the "
            "observed covariate with the widest bound (an assumption about "
            "the unobserved)"
        )
        return r2yz, r2dz, words, chosen


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sensitivity:
    """Result of the sensitivity gate.

    Attributes:
        estimate: Linear-model coefficient of `D`.
        rv: Robustness value for a full reduction (`q = 1`).
        rvalpha: Robustness value for losing significance.
        benchmark: What bounded the confounder (words).
        r2yz: Assumed partial R2 of the confounder with the outcome.
        r2dz: Assumed partial R2 with the treatment.
        bias: Largest absolute bias at that strength.
        low: Lower limit of the adjusted interval.
        high: Upper limit.
        holds: Whether the adjusted interval still excludes zero.
        covariate: The covariate that set the strength, if benchmarked.
    """

    estimate: float
    rv: float
    rvalpha: float
    benchmark: str
    r2yz: float
    r2dz: float
    bias: float
    low: float
    high: float
    holds: bool
    covariate: str | None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "rv_alpha": "rvalpha",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every field.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def assess(
        cls,
        frame: pandas.DataFrame,
        treatment: str,
        outcome: str,
        covariates: tuple[str, ...],
        benchmark: str = "strongest_observed",
        strength: float = 1.0,
        level: float = 0.95,
    ) -> "Sensitivity":
        """Runs the charter's sensitivity gate for the linear effect summary.

        `strongest_observed` takes the covariate whose benchmarked bound is
        widest, with multiples `kd = ky = strength`; `fixed` uses `strength`
        as both partial R-squareds.

        Args:
            frame: The data.
            treatment: Treatment column.
            outcome: Outcome column.
            covariates: Numeric adjustment columns.
            benchmark: `strongest_observed` (default) or `fixed`.
            strength: The multiple (or, for `fixed`, the partial R-squared).
            level: Confidence level.

        Returns:
            The report: robustness values, the assumed strengths and their
            bound, the adjusted interval, and whether it still excludes zero.
            When a multiple is infeasible for a covariate its strengths are
            set to 0.999 and the wording records it. A `fixed` strength above
            0.999 is capped at 0.999 without that note. `rv_alpha` uses
            `alpha = 1 - level`.

        Raises:
            InputError: If benchmarking is requested without covariates, if
                too few residual degrees of freedom remain, or if a `fixed`
                strength is negative.
        """
        fit = Regression.fit(frame, treatment, outcome, covariates)
        r2yz, r2dz, words, chosen = Bound.of(benchmark).strengths(
            fit, covariates, strength
        )
        if INFEASIBLE in (r2yz, r2dz):
            words += (
                "; the multiple exceeds what the data allow for that "
                f"covariate, so both strengths are set to {INFEASIBLE} and "
                "the gate fails"
            )
        r2yz, r2dz = min(r2yz, INFEASIBLE), min(r2dz, INFEASIBLE)
        low, high = fit.robustify(r2yz, r2dz, level)
        holds = bool(low > 0 or high < 0)
        logger.info("sensitivity: the bounded interval holds=%s", holds)
        return cls(
            estimate=fit.estimate,
            rv=Regression.rvalue(fit.t, fit.dof, 1.0),
            rvalpha=Regression.rvalue(fit.t, fit.dof, 1.0, 1 - level),
            benchmark=words,
            r2yz=r2yz,
            r2dz=r2dz,
            bias=fit.ceiling(r2yz, r2dz),
            low=low,
            high=high,
            holds=holds,
            covariate=chosen,
        )
