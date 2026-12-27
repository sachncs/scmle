"""Label noise: two detectors that must agree, and a noise-rate interval.

Detector 1 is confident learning (Northcutt, Jiang and Chuang 2021, JAIR 70):
out-of-fold class probabilities, a per-class threshold t_j equal to the mean
probability of class j over rows labelled j, and the off-diagonal cells of
the confident joint. A row is an issue when the class it is confidently
counted into differs from its given label. Definitions were checked against
cleanlab's documentation (`filter_by="confident_learning"`), not against the
paper text.

Detector 2 is an in-sample area under the margin in the spirit of Pleiss et
al. (2020, NeurIPS): the margin of the given label's score over the best
other score, averaged over the boosting stages of a small model fitted on all
rows; a negative area flags the row. This is NOT the published procedure: the
original averages over neural-network epochs and reads its cutoff from
"threshold samples" (99th percentile). That cutoff was tried on boosting and
flagged most clean rows because the trees memorise the threshold class, so it
was dropped. The zero cutoff and the small model are design choices whose
operating characteristics rest on the certificate alone.

A row is a suspect only if both detectors flag it. The noise rate has two
forms: with an audited random sample, a prediction-powered interval
(Angelopoulos et al. 2023, Science 382; the estimator "mean of predictions
over unlabeled data minus the rectifier" was verified against secondary
descriptions, the CLT interval is the standard one and is checked by a
coverage simulation); without an audit, a detector-only flag rate with a
model-dependence caveat and tier `unverified`.
"""

from collections.abc import Sequence
import dataclasses
import math
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import ensemble
from sklearn import model_selection

from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import records
from scmle.runtime import randomness

MIN_ROWS = 50
FOLDS = 5
MAX_ITER = 50
MAX_LEAF_NODES = 31
MAX_ROWS = 5000
MARGIN_LEAVES = 4
SAMPLING_CONFIDENCE = 0.95
MIN_CLASSES = 2
MIN_FOLDS = 2
MIN_AUDIT_ROWS = 2
MIN_UNAUDITED_ROWS = 2


@dataclasses.dataclass(frozen=True)
class Rate:
    """Estimate of the label-noise rate.

    Attributes:
        estimate: Point estimate.
        interval: (low, high) at `confidence`.
        method: `prediction_powered` or `detector_only`.
        confidence: Level of the interval.
        tier: `unverified` unless an audit supplied the truth.
        caveat: What the number does not mean.
        audited: Size of the audited sample, 0 if none.
    """

    estimate: float
    interval: tuple[float, float]
    method: str
    confidence: float
    tier: str
    caveat: str
    audited: int


@dataclasses.dataclass(frozen=True)
class Noise:
    """Result of the two-detector label-noise check.

    Attributes:
        candidates: Row positions flagged by confident learning.
        margin: Row positions flagged by the margin detector.
        suspects: Row positions flagged by both, ascending.
        agreement: Jaccard overlap of the two flag sets (1.0 if both empty).
        checked: Rows used: the labelled rows, after the cap.
        received: Rows given.
        bound: Hoeffding half-width of a rate estimated from the
            capped sample (0.0 when no sampling happened).
        rate: Noise-rate estimate for the suspects.
        thresholds: Confident-learning class thresholds.
        migrations: The written layout's version steps, oldest first;
            version 2 writes `candidates`, `checked`, `received` and
            `bound`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "confident_learning": "candidates",
                "rows_checked": "checked",
                "input_rows": "received",
                "sampling_bound": "bound",
            }
        ),
    )

    candidates: tuple[int, ...]
    margin: tuple[int, ...]
    suspects: tuple[int, ...]
    agreement: float
    checked: int
    received: int
    bound: float
    rate: Rate
    thresholds: tuple[float, ...]

    def encode(self) -> dict[str, Any]:
        """Returns the report as a JSON-ready record.

        Returns:
            A mapping of every field to its value.
        """
        return records.History(self.migrations).upgrade(
            dataclasses.asdict(self), records.ORIGIN
        )


def encode(
    labels: Sequence[Any] | pandas.Series,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Encodes a label vector as integer codes.

    Args:
        labels: The class label of each row.

    Returns:
        The sorted distinct class values, and the integer code of each row
        (an index into the class values).
    """
    classes, codes = numpy.unique(numpy.asarray(labels), return_inverse=True)
    return classes, numpy.asarray(codes).ravel()


def model(
    seed: int, leaves: int = MAX_LEAF_NODES
) -> ensemble.HistGradientBoostingClassifier:
    """Builds the boosting model.

    Args:
        seed: Random seed of the model.
        leaves: Maximum number of leaves per tree.

    Returns:
        An unfitted gradient-boosting classifier of `MAX_ITER` rounds
        without early stopping.
    """
    return ensemble.HistGradientBoostingClassifier(
        max_iter=MAX_ITER,
        max_leaf_nodes=leaves,
        early_stopping=False,  # pyright: ignore[reportArgumentType]  # scikit-learn infers this parameter as str from its default
        random_state=seed,
    )


def heldout(
    features: pandas.DataFrame, codes: numpy.ndarray, seed: int
) -> numpy.ndarray:
    """Computes class probabilities from models that never saw the row.

    Args:
        features: Numeric feature frame.
        codes: Integer class code of each row.
        seed: Run seed, from which the fold assignment is derived.

    Returns:
        An array of shape (rows, classes) of cross-validated probabilities,
        using at most `FOLDS` stratified folds.

    Raises:
        ValueError: With too few rows, one class, or a class of one row.
    """
    counts = numpy.bincount(codes)
    if len(codes) < MIN_ROWS or len(counts) < MIN_CLASSES:
        raise errors.InputError(
            f"label-noise detection needs {MIN_ROWS}+ rows and two classes"
        )
    folds = min(FOLDS, int(numpy.min(counts)))
    if folds < MIN_FOLDS:
        raise errors.InputError("every class needs at least two rows")
    probabilities: numpy.ndarray = cast(
        "numpy.ndarray",
        model_selection.cross_val_predict(
            model(seed),
            features,
            codes,
            cv=model_selection.StratifiedKFold(
                folds,
                shuffle=True,
                random_state=randomness.Stream(
                    seed=seed, component="labels.folds", index=0
                ).narrow(),
            ),
            method="predict_proba",
        ),
    )
    return probabilities


def cutoffs(
    probabilities: numpy.ndarray, codes: numpy.ndarray
) -> numpy.ndarray:
    """Computes the confident-learning thresholds.

    Args:
        probabilities: Out-of-fold probabilities, shape (n, K).
        codes: Given label codes.

    Returns:
        For each class j, the mean probability of class j over the rows
        labelled j.
    """
    return numpy.array(
        [
            probabilities[codes == j, j].mean()
            for j in range(probabilities.shape[1])
        ]
    )


def assign(
    probabilities: numpy.ndarray, thresholds: numpy.ndarray
) -> numpy.ndarray:
    """Finds the class each row is confidently counted into, or -1.

    Among classes whose probability reaches their threshold, the one with the
    largest probability.

    Args:
        probabilities: Out-of-fold probabilities, shape (n, K).
        thresholds: Per-class thresholds, length K.

    Returns:
        The class code of each row, or -1 where no class reaches its
        threshold.
    """
    eligible = probabilities >= thresholds
    masked = numpy.where(eligible, probabilities, -numpy.inf)
    best = masked.argmax(axis=1)
    return numpy.where(eligible.any(axis=1), best, -1)


def mislabeled(
    probabilities: numpy.ndarray, codes: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Rows in the off-diagonal cells of the confident joint.

    Args:
        probabilities: Out-of-fold probabilities, shape (n, K).
        codes: Given label codes.

    Returns:
        A boolean flag per row and the class thresholds.
    """
    thresholds = cutoffs(probabilities, codes)
    assigned = assign(probabilities, thresholds)
    return (assigned >= 0) & (assigned != codes), thresholds


def integrate(
    features: pandas.DataFrame, codes: numpy.ndarray, seed: int
) -> numpy.ndarray:
    """Computes the area under the margin over boosting stages.

    Args:
        features: Numeric feature frame.
        codes: Integer class code of each row.
        seed: Random seed of the model.

    Returns:
        For each row, the mean over boosting stages of the score of the
        given label minus the best other score.
    """
    fitted = model(seed, MARGIN_LEAVES).fit(features, codes)
    total = numpy.zeros(len(codes))
    stages = 0
    rows = numpy.arange(len(codes))
    for stage_scores in fitted.staged_decision_function(features):
        scores = numpy.asarray(stage_scores)
        if scores.ndim == 1:
            scores = numpy.column_stack([-scores / 2.0, scores / 2.0])
        own = scores[rows, codes]
        rest = scores.copy()
        rest[rows, codes] = -numpy.inf
        total += own - rest.max(axis=1)
        stages += 1
    return total / stages


def margins(
    features: pandas.DataFrame, codes: numpy.ndarray, seed: int
) -> numpy.ndarray:
    """Rows whose given label loses on average over the boosting stages.

    The model is fitted on all rows with their given labels and kept small
    (`MARGIN_LEAVES`) so that it cannot memorise wrong labels; a row is
    flagged when its area under the margin is negative, that is, the model
    scores some other class above the given one on average.

    Args:
        features: Numeric feature frame.
        codes: Integer class code of each row.
        seed: Random seed of the model.

    Returns:
        A boolean per row, True where the area under the margin is negative.
    """
    area = integrate(features, codes, seed)
    return area < 0.0


def ppi(
    predicted_unlabeled: numpy.ndarray,
    predicted_labeled: numpy.ndarray,
    truth_labeled: numpy.ndarray,
    confidence: float = SAMPLING_CONFIDENCE,
) -> tuple[float, tuple[float, float]]:
    """Prediction-powered confidence interval for a mean.

    The estimate is the mean of the predictions over the unlabeled rows
    minus the rectifier, the mean of (prediction - truth) over the labeled
    rows. Its variance is estimated as s_f^2 / N + s_rect^2 / n and the
    interval is normal, clipped to [0, 1] by the caller's use.

    Args:
        predicted_unlabeled: Predictions on N rows without a truth value.
        predicted_labeled: Predictions on the n audited rows.
        truth_labeled: Audited truth on those rows.
        confidence: Interval level in (0, 1).

    Returns:
        The estimate of the mean and its (low, high) interval.

    Raises:
        ValueError: With fewer than 2 audited rows or fewer than 2 unlabeled
            rows, if the audited predictions and truth differ in length, or
            if `confidence` is not strictly between 0 and 1.
    """
    f_big = numpy.asarray(predicted_unlabeled, dtype=float)
    f_small = numpy.asarray(predicted_labeled, dtype=float)
    y_small = numpy.asarray(truth_labeled, dtype=float)
    n, big = len(f_small), len(f_big)
    if n < MIN_AUDIT_ROWS or big < MIN_UNAUDITED_ROWS or len(y_small) != n:
        raise errors.InputError("need 2+ audited and 2+ unaudited rows")
    if not 0.0 < confidence < 1.0:
        raise errors.InputError("confidence must be within (0, 1)")
    rectifier = f_small - y_small
    estimate = float(f_big.mean() - rectifier.mean())
    variance = f_big.var(ddof=1) / big + rectifier.var(ddof=1) / n
    half = float(stats.norm.ppf(0.5 + confidence / 2.0) * math.sqrt(variance))
    return estimate, (estimate - half, estimate + half)


def noisiness(
    flags: numpy.ndarray,
    audit: pandas.Series | None = None,
    confidence: float = SAMPLING_CONFIDENCE,
) -> Rate:
    """Noise-rate interval from detector flags and an optional audit.

    Args:
        flags: Boolean suspect flag per row (positional).
        audit: Boolean Series whose index holds row positions that were
            audited at random and whose value is True when the label is
            wrong. The sample must be random; a convenience sample voids the
            interval.
        confidence: Interval level.

    Returns:
        With an audit of 2+ rows (and 2+ others), a prediction-powered
        interval, tier `attested`; otherwise the detector-only flag rate with
        a Wilson interval for the flag *rate* and tier `unverified`.

    Raises:
        ValueError: If the audit positions are not unique.
    """
    flags = numpy.asarray(flags, dtype=bool)
    n = len(flags)
    if (
        audit is not None
        and MIN_AUDIT_ROWS <= len(audit) <= n - MIN_UNAUDITED_ROWS
    ):
        positions = numpy.asarray(audit.index, dtype=int)
        if len(numpy.unique(positions)) != len(positions):
            raise errors.InputError("audit positions must be unique")
        mask = numpy.zeros(n, dtype=bool)
        mask[positions] = True
        estimate, (low, high) = ppi(
            flags[~mask].astype(float),
            flags[positions].astype(float),
            audit.to_numpy(dtype=float),
            confidence,
        )
        return Rate(
            estimate=min(1.0, max(0.0, estimate)),
            interval=(max(0.0, low), min(1.0, high)),
            method="prediction_powered",
            confidence=confidence,
            tier="attested",
            caveat=(
                "valid only if the audited rows are a random sample and the "
                "audit is correct"
            ),
            audited=len(audit),
        )
    low, high = certificates.bound(int(flags.sum()), n, confidence)
    return Rate(
        estimate=float(flags.mean()),
        interval=(low, high),
        method="detector_only",
        confidence=confidence,
        tier="unverified",
        caveat=(
            "share of rows flagged by the detectors, not the noise rate: "
            "it is biased by their recall and false-alarm rate and depends "
            "on the model"
        ),
        audited=0,
    )


def hoeffding(rows: int, confidence: float = SAMPLING_CONFIDENCE) -> float:
    """Computes the half-width of a Hoeffding interval for a rate.

    Args:
        rows: Number of draws the rate is estimated from.
        confidence: Confidence level of the interval.

    Returns:
        The half-width of the interval.
    """
    return math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * rows))


def sample(
    features: pandas.DataFrame,
    labels: pandas.Series,
    seed: int,
    audit: pandas.Series | None = None,
) -> tuple[pandas.DataFrame, pandas.Series, pandas.Series | None]:
    """Picks the rows to check: the labelled rows, capped at `MAX_ROWS`.

    A row whose label is missing has no class to be wrong about, so it is
    left out (with any audit of it); the cap then draws from the labelled
    rows and keeps every audited one.

    Args:
        features: Numeric feature frame.
        labels: Class labels aligned with `features`, possibly missing.
        seed: Run seed.
        audit: Optional audited sample; positions refer to the rows given.

    Returns:
        The features, labels and audit of the picked rows, the audit's
        positions remapped to them.
    """
    known = labels.notna().to_numpy()
    positions = numpy.flatnonzero(known)
    audited = None
    if audit is not None:
        audited = numpy.asarray(audit.index, dtype=int)
        audit = audit[known[audited]]
        audited = audited[known[audited]]
    if len(positions) > MAX_ROWS:
        rng = randomness.Stream(
            seed=seed, component="labels.cap", index=0
        ).spawn()
        others = (
            positions
            if audited is None
            else numpy.setdiff1d(positions, audited)
        )
        room = MAX_ROWS - (0 if audited is None else len(audited))
        take = rng.choice(others, max(room, 0), replace=False)
        positions = numpy.sort(
            take if audited is None else numpy.concatenate([take, audited])
        )
    if len(positions) < len(labels):
        features = features.iloc[positions]
        labels = labels.iloc[positions]
        if audit is not None:
            remap = {int(p): i for i, p in enumerate(positions)}
            audit = pandas.Series(
                audit.to_numpy(),
                index=[remap[int(p)] for p in audit.index],
            )
    return features, labels, audit


def detect(
    features: pandas.DataFrame,
    labels: pandas.Series,
    seed: int = 0,
    audit: pandas.Series | None = None,
) -> Noise:
    """Runs both detectors and reports where they agree.

    Too few rows or classes raise `ValueError` (see
    `heldout`).

    Args:
        features: Numeric feature frame (exploration rows only).
        labels: Class labels aligned with `features`; rows whose label is
            missing are left out (see `sample`).
        seed: Run seed.
        audit: Optional audited sample, see `noisiness`; positions refer to
            the rows of `features` as given.

    Returns:
        The report; positions refer to the checked sample (the labelled
        rows, capped), which keeps the audited rows. When rows are capped,
        `bound` records the Hoeffding half-width of a rate from the sample.

    """
    input_rows = len(features)
    capped = int(labels.notna().sum()) > MAX_ROWS
    features, labels, audit = sample(features, labels, seed, audit)
    codes = encode(labels)[1]
    probabilities = heldout(features, codes, seed)
    cl_flags, thresholds = mislabeled(probabilities, codes)
    aum_flags = margins(features, codes, seed)
    both = cl_flags & aum_flags
    union = int((cl_flags | aum_flags).sum())
    agreement = 1.0 if union == 0 else float(both.sum()) / union
    return Noise(
        candidates=tuple(int(i) for i in numpy.flatnonzero(cl_flags)),
        margin=tuple(int(i) for i in numpy.flatnonzero(aum_flags)),
        suspects=tuple(int(i) for i in numpy.flatnonzero(both)),
        agreement=agreement,
        checked=len(features),
        received=input_rows,
        bound=hoeffding(len(features)) if capped else 0.0,
        rate=noisiness(both, audit),
        thresholds=tuple(float(t) for t in thresholds),
    )
