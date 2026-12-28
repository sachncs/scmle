"""Overidentification tests for several instruments (descriptive).

`iv.py` handles one instrument, where the model is just identified and the
exclusion restriction cannot be tested. With `k >= 2` instruments for one
endogenous regressor there are `k - 1` testable restrictions: if all
instruments are valid, the 2SLS residual is uncorrelated with every one of
them. Two tests of that, both after partialling out the exogenous controls
(and an intercept):

* `sargan`: `n * R^2` of the 2SLS residual regressed on the instruments, chi-
  square with `k - 1` degrees of freedom; valid under homoskedastic errors;
* `hansen`: the two-step efficient GMM criterion with the heteroskedasticity
  robust weight matrix, chi-square with `k - 1` degrees of freedom.

What a result shows. A rejection says that at least one instrument is not
valid or that the effect is not the same for every instrument (several local
average treatment effects); it does not say which instrument. A pass does not
show validity: all instruments can fail in the same direction, and with weak
instruments the tests have little power. The tests are descriptive: they do
not enter the tier of an IV claim, which stays `attested` because exclusion
is never verified (`iv.py`). The false-alarm rate with valid instruments and
the detection of one invalid instrument are checked by simulation in
`tests/unit/test_identification_overid.py` against floors written before the
first run; there is no certificate in `f10_certificates.json`.
"""

import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import stats

from scmle.contracts import errors

logger = logging.getLogger(__name__)

NOTE = (
    "a rejection means some instrument is invalid or the instruments "
    "identify different effects, not which one; a pass does not show "
    "validity, and weak instruments give the tests little power"
)

MIN_INSTRUMENTS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Instruments:
    """One outcome, one endogenous regressor and several instruments.

    Every variable has the exogenous controls (and an intercept) partialled
    out.

    Attributes:
        outcome: Residualised outcome.
        regressor: Residualised endogenous regressor.
        z: Residualised instruments, one column each.
    """

    outcome: NDArray[numpy.float64]
    regressor: NDArray[numpy.float64]
    z: NDArray[numpy.float64]

    @classmethod
    def prepare(
        cls,
        y: ArrayLike,
        d: ArrayLike,
        instruments: ArrayLike,
        controls: ArrayLike | None = None,
    ) -> Self:
        """Partials the controls (and an intercept) out of every variable.

        Args:
            y: Outcome.
            d: Endogenous regressor.
            instruments: One column per instrument, or one vector.
            controls: Exogenous controls, or None for an intercept only.

        Returns:
            The residualised outcome, regressor and instrument matrix (one
            column per instrument).

        Raises:
            ValueError: If the outcome, regressor and instruments differ in
                length, or the controls differ in length from the outcome.
        """
        outcome = numpy.asarray(y, dtype=float)
        regressor = numpy.asarray(d, dtype=float)
        z = numpy.asarray(instruments, dtype=float)
        if z.ndim == 1:
            z = z[:, None]
        if not len(outcome) == len(regressor) == len(z):
            logger.debug("overidentification inputs of unequal length refused")
            raise errors.InputError(
                "y, d and the instruments must have the same length"
            )
        rows = len(outcome)
        base = numpy.ones((rows, 1))
        if controls is not None:
            extra = numpy.asarray(controls, dtype=float)
            if extra.ndim == 1:
                extra = extra[:, None]
            if len(extra) != rows:
                raise errors.InputError("controls must have the length of y")
            base = numpy.column_stack([base, extra])
        return cls(
            outcome=cls.residual(base, outcome),
            regressor=cls.residual(base, regressor),
            z=numpy.column_stack(
                [cls.residual(base, z[:, k]) for k in range(z.shape[1])]
            ),
        )

    @staticmethod
    def residual(
        base: NDArray[numpy.float64], values: NDArray[numpy.float64]
    ) -> NDArray[numpy.float64]:
        """Residualises one variable on the controls.

        Args:
            base: The intercept and control columns.
            values: The variable.

        Returns:
            The least-squares residual of `values` on `base`.
        """
        fit = numpy.linalg.lstsq(base, values, rcond=None)[0]
        return numpy.asarray(values - base @ fit)

    def abstain(self, name: str) -> dict[str, Any]:
        """Builds the result when there is nothing to test.

        Args:
            name: Name of the test.

        Returns:
            A record with status `not_testable`, no statistic or p-value, zero
            degrees of freedom, the instrument count and a note that a single
            instrument is just identified.
        """
        return {
            "test": name,
            "status": "not_testable",
            "statistic": None,
            "degrees_of_freedom": 0,
            "p_value": None,
            "instruments": self.z.shape[1],
            "note": (
                "one instrument is just identified: exclusion is not testable"
            ),
        }

    def result(self, name: str, statistic: float) -> dict[str, Any]:
        """Builds the described result of a test on `k - 1` degrees of freedom.

        Args:
            name: Name of the test.
            statistic: The test statistic.

        Returns:
            A record with status `described`, the statistic, the degrees of
            freedom, the chi-square upper-tail p-value, the instrument and row
            counts and a note on how to read the result.
        """
        count = self.z.shape[1]
        df = count - 1
        return {
            "test": name,
            "status": "described",
            "statistic": float(statistic),
            "degrees_of_freedom": df,
            "p_value": float(stats.chi2.sf(statistic, df)),
            "instruments": count,
            "rows": len(self.outcome),
            "note": NOTE,
        }

    def estimate(self) -> float:
        """Computes the 2SLS coefficient of the regressor.

        Returns:
            The coefficient of the regressor in the 2SLS fit.
        """
        z, d = self.z, self.regressor
        projected = z @ numpy.linalg.lstsq(z, d, rcond=None)[0]
        return float(projected @ self.outcome / (projected @ d))

    def sargan(self) -> dict[str, Any]:
        """Computes Sargan's test: `n * R^2` of the 2SLS residual.

        Returns:
            A result record; with fewer than two instruments the status is
            `not_testable`, otherwise `described` with the statistic and its
            p-value on `k - 1` degrees of freedom.
        """
        outcome, regressor, z = self.outcome, self.regressor, self.z
        if z.shape[1] < MIN_INSTRUMENTS:
            return self.abstain("sargan")
        residual = outcome - self.estimate() * regressor
        fit = z @ numpy.linalg.lstsq(z, residual, rcond=None)[0]
        total = float(residual @ residual)
        share = float(fit @ fit) / total if total > 0 else 0.0
        return self.result("sargan", len(outcome) * share)

    def hansen(self) -> dict[str, Any]:
        """Computes Hansen's J: the two-step efficient GMM criterion.

        The weight matrix is heteroskedasticity robust.

        Returns:
            A result record; with fewer than two instruments the status is
            `not_testable`, otherwise `described` with the statistic and its
            p-value on one fewer degrees of freedom than instruments.
        """
        outcome, regressor, z = self.outcome, self.regressor, self.z
        if z.shape[1] < MIN_INSTRUMENTS:
            return self.abstain("hansen_j")
        rows = len(outcome)
        first = outcome - self.estimate() * regressor
        moments = z * first[:, None]
        weight = numpy.linalg.pinv(moments.T @ moments / rows)
        left = z.T @ regressor / rows
        right = z.T @ outcome / rows
        beta = float(left @ weight @ right / (left @ weight @ left))
        gap = z.T @ (outcome - beta * regressor) / rows
        return self.result("hansen_j", rows * float(gap @ weight @ gap))
