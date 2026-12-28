"""Two-sample shift tests between the exploration set and a reference.

Three tests, each returning `Check` records:

* `Classifier`: a classifier two-sample test (Lopez-Paz and Oquab, 2017,
  ICLR). A gradient-boosting classifier is fitted on half of the pooled rows and
  scored on the other half. Given the fitted classifier, the held-out side
  labels are exchangeable under the null that both samples share one
  distribution, so the permutation p-value of the held-out AUC is exact with
  no refitting. The AUC carries a DeLong interval (DeLong, DeLong and
  Clarke-Pearson, 1988, Biometrics 44:837-845), which treats the fitted
  classifier as fixed.
* `Kernel`: the unbiased squared maximum mean discrepancy with a Gaussian
  kernel (Gretton et al., 2012, JMLR 13:723-773), the bandwidth fixed by the
  median heuristic on the pooled sample before any permutation (the pooled
  sample does not change when labels are permuted, so the heuristic keeps the
  permutation test exact), and a permutation p-value.
* `columns.Drift.compare`: Kolmogorov-Smirnov for numeric columns and
  chi-square for categorical ones, with Benjamini-Hochberg adjustment over
  the family.

Permutation p-values are ``(1 + #{T_b >= T}) / (B + 1)``, exact under
exchangeability of the side labels. Where rows come in clusters or blocks,
pass `strata` so labels are permuted only within a stratum; that is valid
only when each stratum holds rows of both samples. Two-sample tests detect
covariate shift, not label or concept shift, and a non-rejection is a
failure to detect, never evidence of equivalence.

Operating characteristics (size and power at a planted shift) are on file in
`scmle/certificates/f6_certificates.json`; until a current certificate
passes, decisions are demoted to warnings.
"""

import dataclasses
import enum
import itertools
import logging
import math
import operator
import sys
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from scipy.spatial import distance
from sklearn import ensemble
from sklearn import metrics

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.ledger import controls
from scmle.assurance.robustness import columns
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

C2ST_ID = "f6-shift-c2st"
MMD_ID = "f6-shift-mmd"
DEFECT_TYPE = "mean_shift_auc060"
ALPHA = 0.05
PERMUTATIONS = 199
MIN_ROWS = 50
MAX_MMD_ROWS = 1000
MAX_ONE_HOT = 20
HOLDOUT = 0.5
CHUNK = 100
TIE_TOLERANCE = 1e-12
MIN_CLASS_ROWS = 2


class Status(enum.StrEnum):
    """Outcome of a shift check against a deployment sample."""

    PASS = "pass"  # nosec B105  # noqa: S105 -- a check outcome, not a credential
    FAIL = "fail"
    UNVERIFIABLE = "unverifiable"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """A two-sample test of the exploration rows against a reference.

    Each subclass is one test; it holds the settings the test shares with
    the other and writes one `Check`.

    Attributes:
        seed: Run seed, which fixes every random draw of the test.
        permutations: Number of label permutations B.
        alpha: Level of the test.
        strata: One label per pooled row (sample rows, then reference rows);
            labels are permuted within a stratum. None permutes freely.
        gate: Whether a current certificate lets the check act.
        action: Action requested when the test fires.
        identifier: The detector id the test's checks carry.
    """

    identifier: ClassVar[str] = ""

    seed: int
    permutations: int = PERMUTATIONS
    alpha: float = ALPHA
    strata: numpy.ndarray | None = None
    gate: certificates.Authority = certificates.Authority.DESCRIPTIVE
    action: qualification.Decision = qualification.Decision.WARN

    @staticmethod
    def rank(observed: float, null: numpy.ndarray) -> float:
        """Computes ``(1 + #{null >= observed}) / (B + 1)``.

        A draw counts as at least as large as `observed` when it is within
        `TIE_TOLERANCE` below it.

        Args:
            observed: The statistic on the real labels.
            null: The statistic on the B permuted labellings.

        Returns:
            The permutation p-value, in (0, 1].
        """
        draws = numpy.asarray(null, dtype=float)
        hits = int(numpy.sum(draws >= observed - TIE_TOLERANCE))
        return (1.0 + hits) / (draws.size + 1.0)

    @staticmethod
    def align(sample: pandas.DataFrame, reference: pandas.DataFrame) -> None:
        """Requires the same columns and enough rows on both sides.

        Args:
            sample: Exploration rows.
            reference: Deployment sample.

        Raises:
            InputError: If the two tables have different column sets, or
                either has fewer than `MIN_ROWS` rows.
        """
        if set(sample.columns) != set(reference.columns):
            logger.debug("shift test refused: the column sets differ")
            raise errors.InputError(
                "sample and reference must have the same columns"
            )
        if min(len(sample), len(reference)) < MIN_ROWS:
            logger.debug("shift test refused: fewer than %d rows", MIN_ROWS)
            raise errors.InputError(f"each side needs at least {MIN_ROWS} rows")

    @classmethod
    def fingerprint(cls) -> str:
        """Hashes the source of the module that defines the tests.

        Returns:
            The code hash that keys the tests' certificates.
        """
        return hashing.Code(objects=(sys.modules[cls.__module__],)).digest()

    def decide(self, rejected: bool) -> qualification.Decision:
        """Chooses the decision for a test outcome.

        Args:
            rejected: Whether the test fires.

        Returns:
            `Decision.PASS` when the test does not fire; otherwise `action`,
            limited to a warning when the gate is not gating.
        """
        if not rejected:
            return qualification.Decision.PASS
        return self.gate.demote(self.action)

    def stream(self, index: int = 0) -> randomness.Stream:
        """The random stream of the test.

        Args:
            index: Repeat counter of the stream.

        Returns:
            The stream keyed by the seed, the test's id and `index`.
        """
        return randomness.Stream(
            seed=self.seed, component=self.identifier, index=index
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Classifier(Comparison):
    """Classifier two-sample test with a permutation p-value.

    Attributes:
        delta: Minimum excess AUC worth acting on (from the charter): the
            decision fires only when the AUC lower bound exceeds
            ``0.5 + delta`` as well as ``p <= alpha``.
    """

    identifier: ClassVar[str] = C2ST_ID

    delta: float = 0.0

    @staticmethod
    def delong(
        scores: numpy.ndarray, side: numpy.ndarray, confidence: float = 0.95
    ) -> tuple[float, tuple[float, float]]:
        """ROC AUC with the DeLong interval, from midranks.

        Args:
            scores: Classifier scores.
            side: 1 for the positive class, 0 for the negative class.
            confidence: Level of the two-sided interval, in (0, 1).

        Returns:
            (AUC, (low, high)) clipped to [0, 1]. The interval is degenerate
            when the estimated variance is zero.

        Raises:
            InputError: If a class has fewer than two rows or the level is
                bad.
        """
        if not 0.0 < confidence < 1.0:
            raise errors.InputError("confidence must be within (0, 1)")
        values = numpy.asarray(scores, dtype=float)
        labels = numpy.asarray(side)
        positive = values[labels == 1]
        negative = values[labels == 0]
        m, n = len(positive), len(negative)
        if min(m, n) < MIN_CLASS_ROWS:
            raise errors.InputError("each class needs at least two rows")
        pooled = stats.rankdata(numpy.r_[positive, negative])
        v10 = (pooled[:m] - stats.rankdata(positive)) / n
        v01 = 1.0 - (pooled[m:] - stats.rankdata(negative)) / m
        auc = float(v10.mean())
        variance = float(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
        z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
        half = z * math.sqrt(max(variance, 0.0))
        return auc, (max(0.0, auc - half), min(1.0, auc + half))

    @staticmethod
    def pool(
        sample: pandas.DataFrame, reference: pandas.DataFrame
    ) -> pandas.DataFrame:
        """Stacks the two tables into one numeric table.

        Args:
            sample: Exploration rows.
            reference: Deployment sample; it must hold every column of
                `sample`.

        Returns:
            A float table with the sample rows first and then the reference
            rows (index reset), the columns of `sample` in order.
            Non-numeric columns are replaced by the integer codes of their
            categories (-1 for a missing value).
        """
        names = list(sample.columns)
        both = pandas.concat(
            [sample[names], reference[names]], ignore_index=True
        )
        for name in names:
            if not pandas.api.types.is_numeric_dtype(both[name]):
                both[name] = both[name].astype("category").cat.codes
        return both.astype(float)

    @staticmethod
    def holdout(
        side: numpy.ndarray, rng: numpy.random.Generator
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Splits the pooled rows into train and test, stratified by side.

        Within each side the rows are shuffled and the first
        ``round(rows * (1 - HOLDOUT))`` go to the train part.

        Args:
            side: The side label of each pooled row, 0 or 1.
            rng: Random generator that shuffles the rows.

        Returns:
            (train, test) arrays of row positions, each sorted ascending.
        """
        train: list[int] = []
        test: list[int] = []
        for label in (0.0, 1.0):
            rows = rng.permutation(numpy.flatnonzero(side == label))
            cut = round(len(rows) * (1.0 - HOLDOUT))
            train.extend(rows[:cut].tolist())
            test.extend(rows[cut:].tolist())
        return numpy.array(sorted(train)), numpy.array(sorted(test))

    def shuffle(
        self,
        held: numpy.ndarray,
        labels: numpy.ndarray | None,
        scores: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Draws the permutation null of the held-out AUC.

        Args:
            held: Side of each held-out row (0 sample, 1 reference).
            labels: Stratum of each held-out row, or None.
            scores: Classifier score of each held-out row.
            rng: Generator of the test, after the holdout split.

        Returns:
            The AUC of each of the `permutations` permutations of `held`
            within its strata.
        """
        return numpy.array(
            list(
                map(
                    operator.call,
                    itertools.repeat(
                        lambda: metrics.roc_auc_score(
                            controls.Shuffle(rng=rng, strata=labels).permute(
                                held
                            ),
                            scores,
                        ),
                        self.permutations,
                    ),
                )
            )
        )

    def test(
        self, sample: pandas.DataFrame, reference: pandas.DataFrame
    ) -> qualification.Check:
        """Runs the classifier two-sample test.

        Args:
            sample: Exploration rows.
            reference: Deployment sample, same columns.

        Returns:
            A check whose statistic is the held-out AUC, effect the excess
            over 0.5, interval the DeLong interval and p-value the
            permutation value. Differing columns or too few rows raise
            `InputError` (see `align`).
        """
        self.align(sample, reference)
        both = self.pool(sample, reference)
        # Side of each pooled row: 0 per sample row, then 1 per reference row.
        side: numpy.ndarray = numpy.r_[
            numpy.zeros(len(sample)), numpy.ones(len(reference))
        ]
        rng = self.stream().spawn()
        train, test = self.holdout(side, rng)
        model = ensemble.HistGradientBoostingClassifier(
            random_state=self.stream(1).narrow()
        )
        model.fit(both.iloc[train], side[train])
        scores = model.predict_proba(both.iloc[test])[:, 1]
        held = side[test]
        observed = float(metrics.roc_auc_score(held, scores))
        labels = (
            None if self.strata is None else numpy.asarray(self.strata)[test]
        )
        null = self.shuffle(held, labels, scores, rng)
        p_value = self.rank(observed, null)
        auc, interval = self.delong(scores, held)
        fires = p_value <= self.alpha and interval[0] > 0.5 + self.delta
        return qualification.Check(
            identifier=self.identifier,
            null="exploration rows and the reference sample come "
            "from one distribution",
            statistic=auc,
            p_value=p_value,
            interval=interval,
            effect=auc - 0.5,
            n=len(test),
            decision=self.decide(fires),
            subset=qualification.Subset.EXPLORATION,
            seeds=self.stream().path(),
            tier=qualification.Tier.UNVERIFIED,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Kernel(Comparison):
    """Kernel MMD two-sample test with a permutation p-value.

    At most `MAX_MMD_ROWS` rows per side are used (a seeded subsample),
    which bounds the kernel matrix.
    """

    identifier: ClassVar[str] = MMD_ID

    @staticmethod
    def embed(both: pandas.DataFrame, rows: int) -> numpy.ndarray:
        """Numeric design for the kernel: standardised, categories one-hot.

        Missing numbers are filled with the pooled median. Categorical
        columns with more than `MAX_ONE_HOT` levels are left out.

        Args:
            both: The pooled rows. Boolean columns are treated as
                categorical.
            rows: Row count of the matrix returned when no column is usable.

        Returns:
            A float matrix with one row per pooled row: each numeric column
            standardised to mean 0 and unit spread (left unscaled when
            constant), then one indicator column per level of each kept
            categorical column. A single zero column of `rows` rows when no
            column is kept.
        """
        parts = []
        for name in both.columns:
            column = both[name]
            if pandas.api.types.is_numeric_dtype(column) and not (
                pandas.api.types.is_bool_dtype(column)
            ):
                values = column.to_numpy(dtype=float)
                filled = numpy.where(
                    numpy.isfinite(values), values, numpy.nanmedian(values)
                )
                spread = float(filled.std())
                parts.append(
                    (
                        (filled - filled.mean())
                        / (spread if spread > 0 else 1.0)
                    )[:, None]
                )
            elif column.nunique(dropna=False) <= MAX_ONE_HOT:
                parts.append(
                    pandas.get_dummies(column.astype(str)).to_numpy(dtype=float)
                )
        if not parts:
            return numpy.zeros((rows, 1))
        return numpy.hstack(parts)

    @staticmethod
    def sigma(design: numpy.ndarray) -> float:
        """Computes the median-heuristic kernel bandwidth.

        Args:
            design: The pooled design matrix, one row per observation.

        Returns:
            The median pairwise Euclidean distance of the rows, or 1 when
            that median is zero or there are fewer than two rows.
        """
        pairwise = distance.pdist(design)
        middle = float(numpy.median(pairwise)) if pairwise.size else 0.0
        return middle if middle > 0.0 else 1.0

    @staticmethod
    def gaussian(design: numpy.ndarray, bandwidth: float) -> numpy.ndarray:
        """Computes ``exp(-|a - b|^2 / (2 h^2))`` for every pair of rows.

        Args:
            design: The pooled design matrix, one row per observation.
            bandwidth: The bandwidth h.

        Returns:
            The symmetric kernel matrix, with ones on the diagonal.
        """
        squared = distance.cdist(design, design, "sqeuclidean")
        kernel: numpy.ndarray = numpy.exp(
            -squared / (2.0 * bandwidth * bandwidth)
        )
        return kernel

    @staticmethod
    def mmds(kernel: numpy.ndarray, first: numpy.ndarray) -> numpy.ndarray:
        """Unbiased squared MMD for each column of 0/1 membership indicators.

        Args:
            kernel: Symmetric kernel matrix of the pooled rows.
            first: Matrix with one column per labelling; 1 marks the first
                sample. Every column must hold the same two group sizes.

        Returns:
            A float array with one statistic per column of `first`.
        """
        off = kernel - numpy.diag(numpy.diag(kernel))
        second = 1.0 - first
        m = first.sum(axis=0)
        r = second.sum(axis=0)
        xx = (first * (off @ first)).sum(axis=0)
        yy = (second * (off @ second)).sum(axis=0)
        xy = (first * (off @ second)).sum(axis=0)
        statistics: numpy.ndarray = (
            xx / (m * (m - 1.0)) + yy / (r * (r - 1.0)) - 2.0 * xy / (m * r)
        )
        return statistics

    def permute(
        self,
        kernel: numpy.ndarray,
        indicator: numpy.ndarray,
        labels: numpy.ndarray | None,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Draws the permutation null of the squared MMD, `CHUNK` at a time.

        Args:
            kernel: Kernel matrix of the pooled rows.
            indicator: 1 for each sample row, then 0 for each reference row.
            labels: Stratum of each pooled row, or None.
            rng: Generator of the test, after the subsample draw.

        Returns:
            The statistic of each of the `permutations` permutations of
            `indicator` within its strata.
        """
        null = numpy.empty(self.permutations)
        for start in range(0, self.permutations, CHUNK):
            stop = min(start + CHUNK, self.permutations)
            block = numpy.column_stack(
                list(
                    map(
                        operator.call,
                        itertools.repeat(
                            lambda: controls.Shuffle(
                                rng=rng, strata=labels
                            ).permute(indicator),
                            stop - start,
                        ),
                    )
                )
            )
            null[start:stop] = self.mmds(kernel, block)
        return null

    def test(
        self, sample: pandas.DataFrame, reference: pandas.DataFrame
    ) -> qualification.Check:
        """Runs the kernel two-sample test.

        Args:
            sample: Exploration rows.
            reference: Deployment sample, same columns.

        Returns:
            A check whose statistic is the unbiased squared MMD, effect the
            MMD (square root of its positive part) and p-value the
            permutation value. Differing columns or too few rows raise
            `InputError` (see `align`).
        """
        self.align(sample, reference)
        rng = self.stream().spawn()
        first = numpy.sort(
            rng.choice(
                len(sample), min(len(sample), MAX_MMD_ROWS), replace=False
            )
        )
        second = numpy.sort(
            rng.choice(
                len(reference),
                min(len(reference), MAX_MMD_ROWS),
                replace=False,
            )
        )
        both = pandas.concat(
            [sample.iloc[first], reference.iloc[second]], ignore_index=True
        )
        design = self.embed(both, len(both))
        kernel = self.gaussian(design, self.sigma(design))
        labels = (
            None
            if self.strata is None
            else numpy.r_[
                numpy.asarray(self.strata)[first],
                numpy.asarray(self.strata)[len(sample) + second],
            ]
        )
        indicator = numpy.r_[numpy.ones(len(first)), numpy.zeros(len(second))]
        observed = float(self.mmds(kernel, indicator[:, None])[0])
        null = self.permute(kernel, indicator, labels, rng)
        p_value = self.rank(observed, null)
        return qualification.Check(
            identifier=self.identifier,
            null="exploration rows and the reference sample come "
            "from one distribution",
            statistic=observed,
            p_value=p_value,
            interval=None,
            effect=math.sqrt(max(observed, 0.0)),
            n=len(both),
            decision=self.decide(p_value <= self.alpha),
            subset=qualification.Subset.EXPLORATION,
            seeds=self.stream().path(),
            tier=qualification.Tier.UNVERIFIED,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shift:
    """The overall verdict of a comparison with a deployment sample.

    Attributes:
        status: `pass` (no shift detected, not proof of none), `fail`
            (the classifier test rejected) or `unverifiable`.
        reason: One sentence saying why.
        c2st: The classifier test, or None when unverifiable.
        mmd: The kernel test, or None when unverifiable.
        features: Per-column tests.
        agreement: Whether the two overall tests reached the same decision,
            or None when unverifiable.
    """

    status: Status
    reason: str
    c2st: qualification.Check | None
    mmd: qualification.Check | None
    features: tuple[columns.Drift, ...]
    agreement: bool | None

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name, with `status` as its string value, the
            checks as dictionaries (or None) and `features` as a list.
        """
        return {
            "status": self.status.value,
            "reason": self.reason,
            "c2st": None if self.c2st is None else self.c2st.encode(),
            "mmd": None if self.mmd is None else self.mmd.encode(),
            "agreement": self.agreement,
            "features": [f.encode() for f in self.features],
        }

    @classmethod
    def unverifiable(cls, reason: str) -> "Shift":
        """Builds a result that says nothing could be checked, and why.

        Args:
            reason: One sentence saying why.

        Returns:
            An `unverifiable` result with no checks and no column tests.
        """
        logger.info("shift unverifiable: %s", reason)
        return cls(
            status=Status.UNVERIFIABLE,
            reason=reason,
            c2st=None,
            mmd=None,
            features=(),
            agreement=None,
        )

    @classmethod
    def assess(
        cls,
        sample: pandas.DataFrame,
        reference: pandas.DataFrame | None,
        seed: int,
        *,
        permutations: int = PERMUTATIONS,
        alpha: float = ALPHA,
        delta: float = 0.0,
        classifier: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        kernel: certificates.Authority = certificates.Authority.DESCRIPTIVE,
    ) -> "Shift":
        """Compares exploration rows with a deployment sample.

        Without a reference the result is `unverifiable`, never `pass`. The
        status follows the classifier test; the kernel test is a second,
        independent statistic and their agreement is reported.

        Args:
            sample: Exploration rows.
            reference: Deployment sample, or None when the charter supplies
                none.
            seed: Run seed.
            permutations: Permutations for both tests.
            alpha: Level of the tests.
            delta: Minimum excess AUC worth acting on.
            classifier: Gate status of the classifier test.
            kernel: Gate status of the kernel test.

        Returns:
            The verdict with its checks. It is `unverifiable` when there is
            no reference, no shared column, differing columns or too few
            rows; otherwise `fail` when the classifier test fires and `pass`
            if not.
        """
        if reference is None:
            return cls.unverifiable("no deployment sample was supplied")
        shared = [c for c in sample.columns if c in reference.columns]
        if not shared:
            return cls.unverifiable("the reference shares no feature columns")
        left, right = sample[shared], reference[shared]
        try:
            Comparison.align(left, right)
        except ValueError as error:
            # handled: returned as an unverifiable verdict with the error text
            return cls.unverifiable(str(error))
        first = Classifier(
            seed=seed,
            permutations=permutations,
            alpha=alpha,
            delta=delta,
            gate=classifier,
        ).test(left, right)
        second = Kernel(
            seed=seed, permutations=permutations, alpha=alpha, gate=kernel
        ).test(left, right)
        fired = first.decision is not qualification.Decision.PASS
        agree = (first.p_value is not None and first.p_value <= alpha) == (
            second.p_value is not None and second.p_value <= alpha
        )
        logger.info("shift %s", "detected" if fired else "not detected")
        return cls(
            status=Status.FAIL if fired else Status.PASS,
            reason="the classifier can tell the two samples apart"
            if fired
            else "no shift detected (not evidence that none exists)",
            c2st=first,
            mmd=second,
            features=columns.Drift.compare(left, right, alpha),
            agreement=agree,
        )
