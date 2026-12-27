"""Missingness: what the gaps say, and how far a conclusion survives them.

Mechanism is argued from evidence, never asserted:

* MCAR is tested with Little's chi-square test (own implementation; the
  project has no statsmodels dependency).
* MAR is probed with an indicator model: can the other columns predict that a
  value is missing? Out-of-fold AUC is compared with a permutation null.
* MNAR cannot be tested from the data. `Sensitivity.tipover` reports the
  shift of the missing values at which a conclusion flips, over a declared
  range.
* The per-column screen against the target stays in
  `scmle.data.profiling.missingness`.
* How well each imputation strategy fills the gaps is measured in
  `imputation`.

References:
    Little, R. J. A. (1988). A test of missing completely at random for
    multivariate data with missing values. JASA 83(404), 1198-1202. The
    statistic and its degrees of freedom (sum of observed counts per pattern
    minus the number of variables) were checked against R package
    documentation, not the paper text (unverified against the paper itself).
    Rubin, D. B. (1976). Inference and missing data. Biometrika 63(3).
    Dempster, Laird and Rubin (1977), EM algorithm, JRSS-B 39(1).

Limits: Little's test assumes multivariate normality and low power is well
known; a non-rejection does not establish MCAR. The indicator model is
linear, so it misses nonlinear dependence. Rows beyond `MAX_ROWS` are
sampled and the sampling cap is recorded.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import itertools
import logging
import operator
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats

import scmle.contracts.errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

MAX_ROWS = 5000
MAX_COLUMNS = 40
MAX_INDICATOR_COLUMNS = 8
MIN_ROWS = 30
MIN_MISSING = 5
EM_MAX_ITER = 500
EM_TOLERANCE = 1e-9
RIDGE = 1e-8
ALPHA = 0.01
PERMUTATIONS = 199
FOLDS = 5
MIN_DISTINCT_VALUES = 2
MATRIX_DIMENSIONS = 2
MIN_COLUMNS = 2
MIN_FOLDS = 2
MIN_STEPS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Moments:
    """Maximum-likelihood mean and covariance under a normal model.

    Attributes:
        mean: Estimated mean vector.
        covariance: Estimated covariance (divisor n).
        iterations: EM iterations used.
        converged: Whether the change fell below the tolerance.
    """

    mean: numpy.ndarray
    covariance: numpy.ndarray
    iterations: int
    converged: bool

    @classmethod
    def estimate(
        cls,
        values: numpy.ndarray,
        limit: int = EM_MAX_ITER,
        tolerance: float = EM_TOLERANCE,
    ) -> Self:
        """EM estimate of the mean and covariance with missing entries.

        Standard EM for the multivariate normal (Dempster, Laird and Rubin
        1977): the E-step fills each pattern with its conditional mean and
        adds the conditional covariance; the M-step recomputes the moments.

        Args:
            values: Array of shape (n, p) with NaN for missing entries.
            limit: Iteration cap.
            tolerance: Stop when the largest change in the mean or
                covariance, relative to the covariance scale, is below this.

        Returns:
            The estimated mean and covariance, the iterations used and
            whether the tolerance was reached.

        Raises:
            InputError: If a column is entirely missing or `values` is not
                2-D.
        """
        if values.ndim != MATRIX_DIMENSIONS:
            logger.debug("refused values of %d dimensions", values.ndim)
            raise scmle.contracts.errors.InputError(
                "values must be two-dimensional"
            )
        n, p = values.shape
        seen = ~numpy.isnan(values)
        if not seen.any(axis=0).all():
            logger.debug("refused a column with no observed value")
            raise scmle.contracts.errors.InputError(
                "every column needs at least one observed value"
            )
        variance = numpy.nanvar(values, axis=0)
        current = cls(
            mean=numpy.nanmean(values, axis=0),
            covariance=numpy.diag(numpy.where(variance > 0, variance, 1.0)),
            iterations=0,
            converged=False,
        )
        groups = cls.group(seen)
        for step in range(1, limit + 1):
            total = numpy.zeros(p)
            second = numpy.zeros((p, p))
            for observed, rows in groups:
                filled, extra = current.expect(
                    values[numpy.ix_(rows, observed)], observed
                )
                total += filled.sum(axis=0)
                second += filled.T @ filled + len(rows) * extra
            mean = total / n
            covariance = second / n - numpy.outer(mean, mean)
            covariance = (covariance + covariance.T) / 2.0 + RIDGE * numpy.eye(
                p
            )
            scale = max(float(numpy.abs(covariance).max()), 1.0)
            change = max(
                float(numpy.abs(mean - current.mean).max()),
                float(numpy.abs(covariance - current.covariance).max()),
            )
            current = cls(
                mean=mean,
                covariance=covariance,
                iterations=step,
                converged=change <= tolerance * scale,
            )
            if current.converged:
                break
        return current

    @staticmethod
    def group(
        seen: numpy.ndarray,
    ) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        """Groups row positions by which columns are observed.

        Args:
            seen: Boolean array (n, p), True where a value is observed.

        Returns:
            One pair per missingness pattern: the positions of the observed
            columns and the positions of the rows with that pattern.
        """
        keys: dict[bytes, list[int]] = {}
        for row, flags in enumerate(seen):
            keys.setdefault(flags.tobytes(), []).append(row)
        groups = []
        for rows in keys.values():
            observed = numpy.flatnonzero(seen[rows[0]])
            groups.append((observed, numpy.array(rows)))
        return groups

    def expect(
        self, block: numpy.ndarray, observed: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Runs the E-step for rows sharing one missingness pattern.

        Args:
            block: The observed values of those rows, shape (rows,
                observed).
            observed: Positions of the observed columns.

        Returns:
            The rows with missing entries replaced by their conditional
            means, shape (rows, p), and the conditional covariance of the
            missing entries, shape (p, p), which is zero outside them.
        """
        mean, covariance = self.mean, self.covariance
        p = len(mean)
        rows = block.shape[0]
        filled = numpy.tile(mean, (rows, 1))
        extra = numpy.zeros((p, p))
        if len(observed) == 0:
            extra[:, :] = covariance
            return filled, extra
        filled[:, observed] = block
        hidden = numpy.setdiff1d(numpy.arange(p), observed)
        if len(hidden) == 0:
            return filled, extra
        known = covariance[numpy.ix_(observed, observed)]
        cross = covariance[numpy.ix_(hidden, observed)]
        slope = numpy.linalg.solve(known, cross.T).T
        filled[:, hidden] = mean[hidden] + (block - mean[observed]) @ slope.T
        extra[numpy.ix_(hidden, hidden)] = (
            covariance[numpy.ix_(hidden, hidden)] - slope @ cross.T
        )
        return filled, extra

    def measure(self, values: numpy.ndarray) -> tuple[float, int]:
        """Little's d2 and its degrees of freedom for these ML estimates.

        d2 = sum over patterns j of n_j (ybar_j - mu_j)' S_j^{-1}
        (ybar_j - mu_j), where mu_j and S_j are the ML mean and covariance
        restricted to the variables observed in pattern j. df = sum_j k_j -
        p.

        Args:
            values: Array (n, p) with NaN for missing entries, the data the
                estimates were fitted on.

        Returns:
            The statistic d2 and its degrees of freedom.
        """
        seen = ~numpy.isnan(values)
        p = values.shape[1]
        statistic = 0.0
        total = 0
        for observed, rows in self.group(seen):
            if len(observed) == 0:
                continue
            gap = (
                values[numpy.ix_(rows, observed)].mean(axis=0)
                - self.mean[observed]
            )
            known = self.covariance[numpy.ix_(observed, observed)]
            statistic += len(rows) * float(gap @ numpy.linalg.solve(known, gap))
            total += len(observed)
        return statistic, total - p


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mcar:
    """Outcome of Little's MCAR test.

    Attributes:
        statistic: Chi-square statistic d2.
        df: Degrees of freedom, sum of observed counts minus variables.
        p_value: Upper-tail chi-square probability.
        patterns: Number of distinct missingness patterns used.
        rows: Rows used.
        columns: Columns used.
        converged: Whether EM converged.
    """

    statistic: float
    df: int
    p_value: float
    patterns: int
    rows: int
    columns: tuple[str, ...]
    converged: bool

    @classmethod
    def test(
        cls,
        frame: pandas.DataFrame,
        columns: Sequence[Any] | None = None,
        transform: str = "normal_scores",
    ) -> Self | None:
        """Little's test of missing completely at random.

        Args:
            frame: Table.
            columns: Numeric columns to use; defaults to all non-constant,
                non-boolean numeric ones.
            transform: `normal_scores` (see `normalize`) or `none`.

        Returns:
            The result, or None when fewer than two columns are used, no
            value is missing (a non-finite value counts as missing, and rows
            with every value missing are dropped first), or the degrees of
            freedom are not positive.

        Raises:
            InputError: On an unknown transform or non-numeric column.
        """
        if transform not in ("normal_scores", "none"):
            logger.debug("refused the transform %r", transform)
            raise scmle.contracts.errors.InputError(
                "transform must be 'normal_scores' or 'none'"
            )
        names = (
            list(columns)
            if columns is not None
            else Missingness.numerics(frame)
        )
        for name in names:
            if not pandas.api.types.is_numeric_dtype(frame[name]):
                logger.debug("refused a non-numeric column")
                raise scmle.contracts.errors.InputError(
                    f"column '{name}' is not numeric"
                )
        values = frame[names].to_numpy(dtype=float, copy=True)
        values[~numpy.isfinite(values)] = numpy.nan
        values = values[~numpy.isnan(values).all(axis=1)]
        if len(names) < MIN_COLUMNS or not numpy.isnan(values).any():
            return None
        if transform == "normal_scores":
            values = cls.normalize(values)
        fit = Moments.estimate(values)
        statistic, df = fit.measure(values)
        if df <= 0:
            return None
        return cls(
            statistic=statistic,
            df=df,
            p_value=float(stats.chi2.sf(statistic, df)),
            patterns=len(Moments.group(~numpy.isnan(values))),
            rows=len(values),
            columns=tuple(str(n) for n in names),
            converged=fit.converged,
        )

    @staticmethod
    def normalize(values: numpy.ndarray) -> numpy.ndarray:
        """Rank-based inverse-normal scores per column, NaN kept.

        A monotone transform of the observed values leaves the missingness
        mechanism unchanged, and makes the normal model of Little's test
        less sensitive to skew.

        Args:
            values: Array (n, p) with NaN for missing entries.

        Returns:
            An array of the same shape holding the inverse-normal score of
            each observed value's rank within its column, NaN where missing.
        """
        out = numpy.full_like(values, numpy.nan, dtype=float)
        for j in range(values.shape[1]):
            column = values[:, j]
            seen = ~numpy.isnan(column)
            ranks = stats.rankdata(column[seen])
            out[seen, j] = stats.norm.ppf((ranks - 0.5) / seen.sum())
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Predictability:
    """Can the other columns predict that this column is missing?

    Attributes:
        column: Column whose missing indicator was modelled.
        auc: Out-of-fold area under the ROC curve.
        p_value: Permutation p-value for AUC above its null.
        missing: Number of missing values.
    """

    column: str
    auc: float
    p_value: float
    missing: int

    @classmethod
    def predict(
        cls,
        frame: pandas.DataFrame,
        column: str,
        seed: int = 0,
        permutations: int = PERMUTATIONS,
        folds: int = FOLDS,
    ) -> Self | None:
        """Tests whether other columns predict that `column` is missing.

        A least-squares linear probability model on the standardized,
        mean-filled other numeric columns gives out-of-fold scores; their
        AUC is compared with the AUC obtained after permuting the indicator
        and refitting with the same folds. The p-value is
        (1 + #{null >= observed}) / (B + 1).

        Args:
            frame: Table.
            column: Column to model.
            seed: Run seed for folds and permutations.
            permutations: Permutation count B, at least 1.
            folds: Cross-validation folds, at least 2.

        Returns:
            The result, or None when there are too few missing or observed
            values or no other numeric column.

        Raises:
            InputError: If `permutations` is below 1 or `folds` is below 2.
        """
        if permutations < 1 or folds < MIN_FOLDS:
            logger.debug(
                "refused %d permutations, %d folds", permutations, folds
            )
            raise scmle.contracts.errors.InputError(
                "need permutations >= 1 and folds >= 2"
            )
        flag = frame[column].isna().to_numpy()
        others = [c for c in Missingness.numerics(frame) if c != column]
        missing = int(flag.sum())
        if (
            not others
            or missing < MIN_MISSING
            or len(flag) - missing < MIN_ROWS
        ):
            return None
        design = cls.design(frame, others)
        rng = randomness.Stream(
            seed=seed, component=f"detectors.indicator.{column}", index=0
        ).spawn()
        order = rng.permutation(len(flag))
        parts = [numpy.sort(part) for part in numpy.array_split(order, folds)]
        target = flag.astype(float)
        observed = cls.ranksum(cls.crossfit(design, target, parts), flag)
        beaten = 0
        shuffles = list(
            map(
                operator.call,
                itertools.repeat(lambda: rng.permutation(flag), permutations),
            )
        )
        for shuffled in shuffles:
            null = cls.ranksum(
                cls.crossfit(design, shuffled.astype(float), parts), shuffled
            )
            beaten += int(null >= observed)
        return cls(
            column=str(column),
            auc=float(observed),
            p_value=(1 + beaten) / (permutations + 1),
            missing=missing,
        )

    @staticmethod
    def design(frame: pandas.DataFrame, others: list[Any]) -> numpy.ndarray:
        """Builds the indicator model's design from the other columns.

        Args:
            frame: Table.
            others: The numeric columns that predict the indicator.

        Returns:
            An intercept column and the standardized, mean-filled columns.
        """
        block = frame[others].to_numpy(dtype=float, copy=True)
        block[~numpy.isfinite(block)] = numpy.nan
        block = numpy.where(
            numpy.isnan(block), numpy.nanmean(block, axis=0), block
        )
        spread = block.std(axis=0)
        block = (block - block.mean(axis=0)) / numpy.where(
            spread > 0, spread, 1.0
        )
        return numpy.column_stack([numpy.ones(len(block)), block])

    @staticmethod
    def ranksum(scores: numpy.ndarray, positive: numpy.ndarray) -> float:
        """Computes the area under the ROC curve via the rank-sum identity.

        Args:
            scores: Score of each row.
            positive: Boolean per row, True for the positive class. Both
                classes must be present.

        Returns:
            The area under the curve, with ties given average ranks.
        """
        ranks = stats.rankdata(scores)
        positives = int(positive.sum())
        negatives = len(positive) - positives
        total = float(ranks[positive].sum()) - positives * (positives + 1) / 2.0
        return total / (positives * negatives)

    @staticmethod
    def crossfit(
        design: numpy.ndarray,
        target: numpy.ndarray,
        folds: list[numpy.ndarray],
    ) -> numpy.ndarray:
        """Computes out-of-fold least-squares scores of a 0/1 target.

        Args:
            design: Design matrix, one row per observation.
            target: The 0/1 target as floats.
            folds: Row positions of each held-out fold.

        Returns:
            For each row, the prediction of a model fitted on the other
            folds.
        """
        scores = numpy.zeros(len(target))
        for held in folds:
            fit = numpy.setdiff1d(numpy.arange(len(target)), held)
            coefficients = numpy.linalg.lstsq(
                design[fit], target[fit], rcond=None
            )[0]
            scores[held] = design[held] @ coefficients
        return scores


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Missingness:
    """Evidence about the missingness mechanism of a table.

    Attributes:
        checked: Rows used after the cap.
        received: Rows given.
        little: Little's test, or None when it was not run.
        indicators: One result per modelled column.
        rejected: Whether either test rejects MCAR after a split of
            `alpha` (half to Little, half Bonferroni over the indicators).
        alpha: Family level.
        skipped: Reasons something was not run ("skipped, over budget").
        tier: Always `unverified`: no provenance is supplied.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    checked: int
    received: int
    little: Mcar | None
    indicators: tuple[Predictability, ...]
    rejected: bool
    alpha: float
    skipped: tuple[str, ...]
    tier: str = "unverified"

    def encode(self) -> dict[str, Any]:
        """Returns the report as a JSON-ready record.

        Returns:
            A mapping of every field to its value.
        """
        return dataclasses.asdict(self)

    @staticmethod
    def numerics(frame: pandas.DataFrame) -> list[Any]:
        """Finds the numeric, non-boolean columns that are not constant.

        Args:
            frame: Any table.

        Returns:
            The column names, in table order.
        """
        names: list[Any] = []
        for name in frame.columns:
            column = frame[name]
            if not pandas.api.types.is_numeric_dtype(column):
                continue
            if pandas.api.types.is_bool_dtype(column):
                continue
            if column.nunique(dropna=True) < MIN_DISTINCT_VALUES:
                continue
            names.append(name)
        return names

    @classmethod
    def investigate(
        cls,
        frame: pandas.DataFrame,
        seed: int = 0,
        alpha: float = ALPHA,
        permutations: int = PERMUTATIONS,
    ) -> Self:
        """Collects the evidence about the missingness mechanism.

        Args:
            frame: Exploration rows only.
            seed: Run seed.
            alpha: Family level, in (0, 1).
            permutations: Permutations per indicator model.

        Returns:
            The report. `rejected` is True when Little's test rejects at
            `alpha / 2` or any indicator model rejects at `alpha / 2`
            divided by the number of models. Anything not run is listed in
            `skipped`.

        Raises:
            InputError: If `alpha` is not strictly between 0 and 1.
        """
        if not 0.0 < alpha < 1.0:
            logger.debug("refused the family level %s", alpha)
            raise scmle.contracts.errors.InputError(
                "alpha must be within (0, 1)"
            )
        skipped: list[str] = []
        received = len(frame)
        if received > MAX_ROWS:
            rng = randomness.Stream(
                seed=seed, component="detectors.missingness.cap", index=0
            ).spawn()
            keep = numpy.sort(rng.choice(received, MAX_ROWS, replace=False))
            frame = frame.iloc[keep]
            skipped.append(f"rows sampled to {MAX_ROWS} of {received}")
        numeric = cls.numerics(frame)
        if len(numeric) > MAX_COLUMNS:
            skipped.append(
                f"skipped, over budget: {len(numeric)} numeric columns exceed "
                f"{MAX_COLUMNS}"
            )
            numeric = []
        little = Mcar.test(frame, numeric) if numeric else None
        gaps = sorted(
            (c for c in numeric if frame[c].isna().any()),
            key=lambda c: (-int(frame[c].isna().to_numpy().sum()), c),
        )
        if len(gaps) > MAX_INDICATOR_COLUMNS:
            skipped.append(
                f"skipped, over budget: indicator models for "
                f"{len(gaps) - MAX_INDICATOR_COLUMNS} columns"
            )
            gaps = gaps[:MAX_INDICATOR_COLUMNS]
        results = []
        for name in gaps:
            found = Predictability.predict(frame, name, seed, permutations)
            if found is not None:
                results.append(found)
        rejected = bool(
            (little is not None and little.p_value < alpha / 2.0)
            or any(r.p_value < alpha / 2.0 / len(results) for r in results)
        )
        return cls(
            checked=len(frame),
            received=received,
            little=little,
            indicators=tuple(results),
            rejected=rejected,
            alpha=alpha,
            skipped=tuple(skipped),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sensitivity:
    """Where a conclusion flips when missing values are shifted by delta.

    Attributes:
        low: Lower end of the declared delta range.
        high: Upper end of the declared delta range.
        flip: Smallest-magnitude delta in the range at which the
            conclusion differs from the delta = 0 conclusion, or None.
        flipped: Whether a flip exists inside the range.
        baseline: The conclusion at delta = 0.
        steps: Grid size used.
    """

    low: float
    high: float
    flip: float | None
    flipped: bool
    baseline: bool
    steps: int

    @classmethod
    def tipover(
        cls,
        observed: numpy.ndarray,
        missing: int,
        conclusion: Callable[[numpy.ndarray], bool],
        low: float,
        high: float,
        steps: int = 201,
    ) -> Self:
        """Tipping-point (delta-adjustment) sensitivity analysis.

        Missing values are imputed at the observed mean and shifted by
        delta; the conclusion is re-evaluated on the completed data over a
        grid of deltas spanning the charter-declared range. MNAR is
        untestable, so this reports sensitivity, never a mechanism.

        Args:
            observed: Observed values of the column.
            missing: Number of missing values, at least 1.
            conclusion: Maps the completed values to a boolean conclusion.
            low: Lower end of the declared range (<= 0 <= high not
                required).
            high: Upper end of the declared range, above `low`.
            steps: Grid points over `[low, high]`, at least 2.

        Returns:
            The tipping point.

        Raises:
            InputError: On an empty sample, bad range or too few steps.
        """
        values = numpy.asarray(observed, dtype=float)
        if values.size == 0 or missing < 1:
            logger.debug(
                "refused %d observed and %d missing", values.size, missing
            )
            raise scmle.contracts.errors.InputError(
                "need observed values and at least one missing"
            )
        if not low < high or steps < MIN_STEPS:
            logger.debug(
                "refused the range %s to %s in %d steps", low, high, steps
            )
            raise scmle.contracts.errors.InputError(
                "need low < high and steps >= 2"
            )
        centre = float(values.mean())
        filler = numpy.full(missing, centre)
        baseline = bool(conclusion(numpy.concatenate([values, filler])))
        grid = numpy.linspace(low, high, steps)
        flips = [
            float(d)
            for d in grid
            if bool(conclusion(numpy.concatenate([values, filler + d])))
            != baseline
        ]
        flip = min(flips, key=abs) if flips else None
        return cls(
            low=low,
            high=high,
            flip=flip,
            flipped=flip is not None,
            baseline=baseline,
            steps=steps,
        )
