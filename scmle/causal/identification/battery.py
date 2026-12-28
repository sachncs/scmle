"""The falsification battery and stratum replication.

Every test here can only falsify. A battery that finds nothing does not show
the assumptions hold: it shows that no violation of the kind and size it was
certified to detect (`delta_min`, measured in the certificate) was present,
and a confounder that the negative controls do not share passes undetected.

Tests. A negative-control outcome (an outcome the treatment cannot move that
shares the confounding) and a negative-control exposure (a treatment that
cannot move the outcome) are each run through the same estimator; the null
"effect = 0" is tested with a Wald statistic. Placebo tests (placebo cutoffs,
pre-period event-study coefficients) arrive as p-values from their own
modules. All p-values of one battery are tested together by Holm's step-down
at `alpha_falsify`, so the probability that a valid design is flagged is at
most that level when the p-values are valid.

Replication. The estimate is recomputed in each declared stratum; the
claim replicates when every stratum estimate has the sign of the pooled
estimate and Cochran's Q does not reject equality at `alpha_heterogeneity`.
At least two strata are required.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation import coverage

logger = logging.getLogger(__name__)

MIN_STRATA = 2
FALSIFY_WEIGHTS = {"estimate": 4, "falsify": 1}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Test:
    """One falsification test.

    Attributes:
        name: What was tested (for example `negative_outcome:prior_spend`).
        kind: `negative_outcome`, `negative_exposure` or `placebo`.
        p_value: Two-sided p-value of the null of no effect.
        estimate: The placebo effect, if the test has one.
        se: Its standard error, if any.
    """

    name: str
    kind: str
    p_value: float
    estimate: float | None = None
    se: float | None = None

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the name, kind, p-value, estimate and standard
            error.
        """
        return dataclasses.asdict(self)

    @classmethod
    def wald(
        cls,
        name: str,
        kind: str,
        estimate: float,
        se: float,
        df: float = math.inf,
    ) -> Self:
        """Runs a two-sided Wald test of `estimate = 0`.

        Args:
            name: What is tested.
            kind: `negative_outcome`, `negative_exposure` or `placebo`.
            estimate: The placebo effect.
            se: Its standard error, which must be positive.
            df: Degrees of freedom of the t reference the estimator's own
                interval uses (Welch for a difference in means); infinite for
                the normal reference.

        Returns:
            The test, with the two-sided p-value of ``estimate / se`` under the
            t distribution on `df` degrees of freedom (normal when infinite), so
            the test rejects exactly when the estimator's interval at the same
            level excludes zero.

        Raises:
            ValueError: If `se` is not positive.
        """
        if not se > 0:
            raise errors.InputError(
                "a Wald test needs a positive standard error"
            )
        z = abs(estimate) / se
        tail = stats.t.sf(z, df) if math.isfinite(df) else stats.norm.sf(z)
        p = float(2 * tail)
        return cls(name=name, kind=kind, p_value=p, estimate=estimate, se=se)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Battery:
    """Outcome of the battery.

    Attributes:
        alpha: Familywise level (`alpha_falsify`).
        tests: The tests, in the order run.
        rejected: Names of the tests Holm rejected.
        passed: True when nothing was rejected and at least one test ran.
        ran: Whether any test ran (an empty battery is not a pass).
    """

    alpha: float
    tests: tuple[Test, ...]
    rejected: tuple[str, ...]
    passed: bool
    ran: bool

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the level, the tests (as records), the rejected
            names as a list, and the `passed` and `ran` flags.
        """
        return {
            "alpha": self.alpha,
            "tests": [t.encode() for t in self.tests],
            "rejected": list(self.rejected),
            "passed": self.passed,
            "ran": self.ran,
        }

    @classmethod
    def correct(cls, tests: list[Test], alpha: float) -> Self:
        """Applies Holm's step-down over all tests at familywise level `alpha`.

        Args:
            tests: The tests of the battery, in the order run.
            alpha: Familywise level, strictly between 0 and 1.

        Returns:
            The report: the names of the rejected tests, `ran` when any test was
            given, and `passed` when tests ran and none was rejected.

        Raises:
            ValueError: If `alpha` is not strictly between 0 and 1.
        """
        if not 0 < alpha < 1:
            raise errors.InputError("alpha must be within (0, 1)")
        flags = (
            coverage.Holm(pvalues=[t.p_value for t in tests]).rejected(
                alpha=alpha
            )
            if tests
            else []
        )
        rejected = tuple(t.name for t, f in zip(tests, flags, strict=True) if f)
        logger.info(
            "falsification battery: %d tests, %d rejected at %.4f",
            len(tests),
            len(rejected),
            alpha,
        )
        return cls(
            alpha=alpha,
            tests=tuple(tests),
            rejected=rejected,
            passed=bool(tests) and not rejected,
            ran=bool(tests),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Replication:
    """Stratum-wise replication of an estimate.

    Attributes:
        strata: Stratum to `(estimate, se)`.
        sign: Sign of the pooled estimate.
        agreeing: Whether every stratum has that sign.
        q: Cochran's Q.
        heterogeneity: Its chi-square p-value.
        alpha: Level of the heterogeneity test.
        passed: Same sign everywhere, no heterogeneity, enough strata.
    """

    strata: dict[str, tuple[float, float]]
    sign: int
    agreeing: bool
    q: float
    heterogeneity: float
    alpha: float
    passed: bool

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "pooled_sign": "sign",
            "same_sign": "agreeing",
            "p_heterogeneity": "heterogeneity",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of every field, with each stratum written as a list
            ``[estimate, se]``.
        """
        record = dataclasses.asdict(self)
        record["strata"] = {k: list(v) for k, v in self.strata.items()}
        return self.spelling.write(record)

    @classmethod
    def replicate(
        cls,
        strata: dict[str, tuple[float, float]],
        pooled: float,
        alpha: float = 0.05,
    ) -> Self:
        """Checks sign agreement and Cochran's Q across strata.

        Args:
            strata: Stratum name to ``(estimate, se)``.
            pooled: The pooled estimate whose sign the strata must share.
            alpha: Level of the heterogeneity test.

        Returns:
            The replication result; `passed` needs every stratum estimate to
            have the sign of `pooled` (a zero `pooled` counts as positive; a
            stratum estimate of exactly zero never matches) and Cochran's Q
            p-value to be at least `alpha`.

        Raises:
            ValueError: If there are fewer than two strata or a standard error
                is not positive.
        """
        if len(strata) < MIN_STRATA:
            raise errors.InputError(
                f"replication needs at least {MIN_STRATA} strata"
            )
        est = numpy.array([v[0] for v in strata.values()])
        se = numpy.array([v[1] for v in strata.values()])
        if not (se > 0).all():
            raise errors.InputError("stratum standard errors must be positive")
        weight = 1.0 / se**2
        center = float((weight * est).sum() / weight.sum())
        q = float((weight * (est - center) ** 2).sum())
        p = float(stats.chi2.sf(q, len(est) - 1))
        sign = 1 if pooled >= 0 else -1
        same = bool((numpy.sign(est) == sign).all())
        return cls(
            strata=dict(strata),
            sign=sign,
            agreeing=same,
            q=q,
            heterogeneity=p,
            alpha=alpha,
            passed=same and p >= alpha,
        )
