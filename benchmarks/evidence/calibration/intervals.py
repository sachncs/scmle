"""Prediction-interval and screening worlds of the C3 calibration.

Each draw is one trial of a `checks.Scenario`: it simulates data from a
known truth, calls one product surface as a user would, and returns 0/1
records (or ranks in [0, 1)). The nominal values that are not the level
the product was asked for are exact here: `attained` (the finite-sample
rank of a split-conformal margin), `mondrian` (its mixture over class
sizes), `holm` (the familywise rate of exact slice tests, over the beta
mixture of the shared quantile for conformal slices) and `risk` (the
least-squares error each cross-validation interval targets).
"""

import dataclasses
import math

import numpy
import pandas
from scipy import integrate
from scipy import stats
from sklearn import linear_model

from benchmarks.evidence.calibration import checks
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import scanner
from scmle.evaluation import confidence
from scmle.evaluation import conformal
from scmle.evaluation import cv_plus
import scmle.evaluation.coverage

# n + 1 = 200 calibration scores: (n + 1) * 0.9 and (n + 1) * 0.85 are whole,
# so the split-conformal coverage is exactly nominal, not just above it.
CALIBRATION = 199
TRAIN = 100
FEATURES = 5
WEIGHTS = numpy.linspace(1.0, 0.2, FEATURES)
SHARES = (0.5, 0.3, 0.2)
CENTRES = numpy.array([[0.0, 0.0], [1.5, 0.0], [0.0, 1.5]])
SHIFT = 0.5
FOLDS = 5
VALIDATION_ROWS = 200
PROBE_ROWS = 200
CLUSTER = 5
SCREEN_ROWS = 300
GAPS = 0.2
PREVALENCE = 0.4
SLICES = 4
SLICE_ROWS = 100


def attained(rows: int, coverage: float) -> float:
    """The exact coverage of a split-conformal margin from `rows` scores.

    Args:
        rows: Calibration scores (continuous, so without ties).
        coverage: The coverage asked for.

    Returns:
        `ceil((n + 1) c) / (n + 1)`, or 1 when that rank exceeds `n` (the
        margin is then infinite); the product's own rank expression.
    """
    rank = math.ceil((rows + 1) * coverage)
    return 1.0 if rank > rows else rank / (rows + 1)


def mondrian() -> float:
    """Exact coverage of class-conditional sets in the `classify` world.

    Returns:
        The mixture over the test row's class `k` (chance `SHARES[k]`) and
        its calibration count `m ~ Binomial(CALIBRATION, SHARES[k])` of
        `attained(m, conformal.DEFAULT_COVERAGE)`.
    """
    rows = numpy.arange(CALIBRATION + 1)
    exact = numpy.array(
        [attained(int(m), conformal.DEFAULT_COVERAGE) for m in rows]
    )
    return float(
        sum(
            share * (stats.binom.pmf(rows, CALIBRATION, share) * exact).sum()
            for share in SHARES
        )
    )


def holm(
    rows: int, null: float, tests: int, calibration: int | None = None
) -> float:
    """Exact familywise rate of the slice flags when every slice is at null.

    Holm rejects any slice exactly when the smallest one-sided p-value
    (`coverage.Binomial.deficit`) is at most `familywise / tests`, that is
    when some slice's count is at most the largest count `h` whose p-value
    reaches the cut. Independent rows give independent slices. Rows of one
    split-conformal interval share its coverage `t ~ Beta(k, n + 1 - k)`,
    `k = ceil((n + 1) null)`, and are independent only given `t`.

    Args:
        rows: Rows per slice.
        null: Each row's chance of being covered, or the level of the
            split-conformal interval.
        tests: Slices.
        calibration: Calibration scores `n` of the split-conformal
            interval; None for independent rows.

    Returns:
        `1 - (1 - P(X <= h))^tests` for `X ~ Binomial(rows, null)`; with
        `calibration`, its average over `t` of
        `1 - (1 - P(Binomial(rows, t) <= h))^tests`.
    """
    cut = scmle.evaluation.coverage.DEFAULT_FAMILYWISE / tests
    counts = numpy.arange(rows + 1)
    tail = numpy.array(
        [
            scmle.evaluation.coverage.Binomial(
                covered=int(h), rows=rows
            ).deficit(nominal=null, calibration=calibration)
            for h in counts
        ]
    )
    reach = counts[tail <= cut]
    if not reach.size:
        return 0.0
    top = int(reach.max())
    if calibration is None:
        return 1 - (1 - float(stats.binom.cdf(top, rows, null))) ** tests
    rank = math.ceil((calibration + 1) * null)
    if rank > calibration:
        return 0.0
    return float(
        integrate.quad(
            lambda t: (
                (1 - (1 - stats.binom.cdf(top, rows, t)) ** tests)
                * stats.beta.pdf(t, rank, calibration + 1 - rank)
            ),
            0.0,
            1.0,
            points=(null,),
            limit=200,
        )[0]
    )


def risk(coef: numpy.ndarray | None = None) -> float:
    """Squared prediction error of least squares on fresh rows.

    Args:
        coef: The coefficients of the fit on all rows; None for the
            expected error of a fit on one fold's training rows.

    Returns:
        With `coef`, `1 + |coef - WEIGHTS|^2`: unit noise plus the excess
        error under independent standard Gaussian features, the error
        `Err_XY` of the fit on all rows that the nested cross-validation
        interval targets (Bates, Hastie and Tibshirani 2023). Without it,
        `1 + p / (n - p - 1)` for `p = FEATURES` and `n` training rows of
        one fold, the Nadeau-Bengio target.
    """
    if coef is not None:
        return 1.0 + float(((coef - WEIGHTS) ** 2).sum())
    rows = VALIDATION_ROWS * (FOLDS - 1) // FOLDS
    return 1 + FEATURES / (rows - FEATURES - 1)


def regress(
    rng: numpy.random.Generator, rows: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Rows of a linear world with heteroskedastic heavy-tailed noise."""
    x = rng.standard_normal((rows, FEATURES))
    noise = (0.5 + numpy.abs(x[:, 0])) * rng.standard_t(5, rows)
    return x, x @ WEIGHTS + noise


def calibrate(
    rng: numpy.random.Generator, tests: int
) -> tuple[conformal.Calibrator, numpy.ndarray, numpy.ndarray]:
    """Fits least squares, calibrates on fresh rows, predicts test rows."""
    x, y = regress(rng, TRAIN + CALIBRATION + tests)
    coef = numpy.linalg.lstsq(x[:TRAIN], y[:TRAIN], rcond=None)[0]
    pred = x @ coef
    split = TRAIN + CALIBRATION
    calibrator = conformal.Regression.calibrate(
        y[TRAIN:split].tolist(), pred[TRAIN:split].tolist()
    )
    return calibrator, y[split:], pred[split:]


def conform(rng: numpy.random.Generator) -> dict[str, float]:
    """Split-conformal regression interval and the new score's rank."""
    calibrator, y, pred = calibrate(rng, 1)
    low, high = calibrator.interval(pred, conformal.DEFAULT_COVERAGE)
    score = abs(y[0] - pred[0])
    below = int((numpy.asarray(calibrator.scores) < score).sum())
    return {
        "covered": float(low[0] <= y[0] <= high[0]),
        "rank": below / (CALIBRATION + 1),
    }


def classify(rng: numpy.random.Generator) -> dict[str, float]:
    """Pooled and class-conditional sets from true class probabilities."""
    labels = rng.choice(len(SHARES), CALIBRATION + 1, p=SHARES)
    x = CENTRES[labels] + rng.standard_normal((CALIBRATION + 1, 2))
    gaps = ((x[:, None, :] - CENTRES[None]) ** 2).sum(axis=2)
    density = numpy.exp(-gaps / 2) * numpy.asarray(SHARES)
    chances = density / density.sum(axis=1, keepdims=True)
    classes = tuple(range(len(SHARES)))
    calibrator = conformal.Classification.classify(
        labels[:-1].tolist(), chances[:-1], classes
    )
    truth = int(labels[-1])
    pooled = calibrator.sets(chances[-1:], conformal.DEFAULT_COVERAGE)[0]
    within = calibrator.sets(chances[-1:], conformal.DEFAULT_COVERAGE, "class")[
        0
    ]
    score = 1 - chances[-1, truth]
    below = int((numpy.asarray(calibrator.scores) < score).sum())
    return {
        "covered": float(truth in pooled),
        "conditional": float(truth in within),
        "rank": below / (CALIBRATION + 1),
    }


def reweight(rng: numpy.random.Generator) -> dict[str, float]:
    """Weighted conformal under a covariate shift with the exact ratio."""
    x = rng.standard_normal(CALIBRATION)
    y = x + (0.5 + numpy.abs(x)) * rng.standard_normal(CALIBRATION)
    new = SHIFT + rng.standard_normal()
    outcome = new + (0.5 + abs(new)) * rng.standard_normal()
    calibrator = conformal.Regression.calibrate(y.tolist(), x.tolist())
    low, high = calibrator.reweight(
        [new],
        numpy.exp(SHIFT * x - SHIFT**2 / 2),
        [math.exp(SHIFT * new - SHIFT**2 / 2)],
        conformal.DEFAULT_COVERAGE,
    )
    return {"covered": float(low[0] <= outcome <= high[0])}


def folds(rng: numpy.random.Generator, rows: int) -> numpy.ndarray:
    """A shuffled fold index per row, folds as equal as they come."""
    found = numpy.arange(rows) % FOLDS
    rng.shuffle(found)
    return found


def crossfit(rng: numpy.random.Generator) -> dict[str, float]:
    """CV+ interval from stored fold models at one new row."""
    x, y = regress(rng, TRAIN + 1)
    frame = pandas.DataFrame(x, columns=[f"x{i}" for i in range(FEATURES)])
    fold = folds(rng, TRAIN)
    residuals = numpy.empty(TRAIN)
    models = []
    for k in range(FOLDS):
        held = numpy.flatnonzero(fold == k)
        kept = numpy.flatnonzero(fold != k)
        model = linear_model.LinearRegression()
        model.fit(frame.iloc[kept], y[kept])
        residuals[held] = numpy.abs(y[held] - model.predict(frame.iloc[held]))
        models.append(model)
    ensemble = cv_plus.Ensemble(
        models=tuple(models), folds=fold, residuals=residuals
    )
    low, high = ensemble.interval(
        frame.iloc[[TRAIN]], conformal.DEFAULT_COVERAGE
    )
    return {"covered": float(low[0] <= y[TRAIN] <= high[0])}


def validate(rng: numpy.random.Generator, nested: bool) -> dict[str, float]:
    """A cross-validation interval of a least-squares error.

    Args:
        rng: Source of the rows and the folds.
        nested: The nested cross-validation interval (`confidence.Nested`)
            when True, else the Nadeau-Bengio interval of the five fold
            scores (`confidence.Folds.bound`) the pipeline reports.

    Returns:
        Whether the interval held its target (`risk`).
    """
    x = rng.standard_normal((VALIDATION_ROWS, FEATURES))
    y = x @ WEIGHTS + rng.standard_normal(VALIDATION_ROWS)
    if not nested:
        fold = folds(rng, VALIDATION_ROWS)
        scores = []
        for k in range(FOLDS):
            held, kept = fold == k, fold != k
            coef = numpy.linalg.lstsq(x[kept], y[kept], rcond=None)[0]
            scores.append(float(((y[held] - x[held] @ coef) ** 2).mean()))
        share = VALIDATION_ROWS / FOLDS
        found = confidence.Folds(
            scores=scores,
            training=VALIDATION_ROWS - share,
            validation=share,
            strategy="random",
            greater=False,
        ).bound()
        low, high = found["interval"]
        return {"covered": float(low <= risk() <= high)}
    found = confidence.Nested(folds=FOLDS).interval(
        VALIDATION_ROWS,
        lambda train, test: (
            (
                y[test]
                - x[test]
                @ numpy.linalg.lstsq(x[train], y[train], rcond=None)[0]
            )
            ** 2
        ),
        rng,
    )
    low, high = found["interval"]
    full = numpy.linalg.lstsq(x, y, rcond=None)[0]
    return {"covered": float(low <= risk(full) <= high)}


def settings(rng: numpy.random.Generator) -> leakage.Config:
    """The certified leakage settings with a fresh run seed."""
    return dataclasses.replace(leakage.CERTIFIED, seed=int(rng.integers(2**31)))


def probe(rng: numpy.random.Generator, grouped: bool) -> dict[str, float]:
    """The single-feature skill permutation test on a null feature."""
    groups = None
    if grouped:
        count = PROBE_ROWS // CLUSTER
        units = numpy.repeat(numpy.arange(count), CLUSTER)
        feature = rng.standard_normal(size=count)[units]
        feature = feature + 0.3 * rng.standard_normal(PROBE_ROWS)
        logit = rng.standard_normal(size=count)[units]
        groups = pandas.Series(units)
    else:
        feature = rng.standard_normal(PROBE_ROWS)
        logit = numpy.zeros(PROBE_ROWS)
    target = (rng.uniform(size=PROBE_ROWS) < 1 / (1 + numpy.exp(-logit))) * 1
    cfg = settings(rng)
    found = leakage.Skill.probe(
        pandas.Series(feature, name="f"),
        pandas.Series(target),
        "classification",
        cfg,
        groups,
    )
    return {
        "rejected": float(found.p_value <= cfg.alpha),
        "rank": checks.rank(found.p_value),
    }


def blank(rng: numpy.random.Generator, rows: int) -> numpy.ndarray:
    """A null feature with values missing completely at random."""
    values = rng.standard_normal(rows)
    values[rng.uniform(size=rows) < GAPS] = math.nan
    return values


def gap(rng: numpy.random.Generator) -> dict[str, float]:
    """The missingness test on gaps independent of the outcome."""
    target = (rng.uniform(size=SCREEN_ROWS) < PREVALENCE) * 1
    found = leakage.Missingness.test(
        pandas.Series(blank(rng, SCREEN_ROWS), name="f"),
        pandas.Series(target),
        "classification",
        leakage.CERTIFIED,
    )
    if found is None:
        return {}
    return {
        "rejected": float(found.p_value <= leakage.CERTIFIED.alpha),
        "rank": checks.rank(found.p_value),
    }


def scan(rng: numpy.random.Generator) -> dict[str, float]:
    """The leakage screen on a table where no column carries the outcome."""
    frame = pandas.DataFrame(
        {f"c{i}": rng.standard_normal(SCREEN_ROWS) for i in range(4)}
    )
    frame["gaps"] = blank(rng, SCREEN_ROWS)
    frame["y"] = (rng.uniform(size=SCREEN_ROWS) < PREVALENCE) * 1
    found = scanner.Scanner(
        target="y", task="classification", cfg=settings(rng)
    ).screen(frame)
    return {"rejected": float(any(f.significant for f in found.findings))}


def partition(rng: numpy.random.Generator, conformed: bool) -> dict[str, float]:
    """Slice flags on exchangeable slices at their null coverage."""
    labels = numpy.repeat(numpy.arange(SLICES), SLICE_ROWS)
    floor = conformal.DEFAULT_COVERAGE - scmle.evaluation.coverage.SLICE_MARGIN
    if conformed:
        calibrator, y, pred = calibrate(rng, SLICES * SLICE_ROWS)
        low, high = calibrator.interval(pred, conformal.DEFAULT_COVERAGE)
        first = (low <= y) & (y <= high)
        low, high = calibrator.interval(pred, floor)
        second = (low <= y) & (y <= high)
    else:
        first = rng.uniform(size=labels.size) < conformal.DEFAULT_COVERAGE
        second = rng.uniform(size=labels.size) < floor
    names = labels.tolist()
    calibration = CALIBRATION if conformed else None
    nominal = scmle.evaluation.coverage.Coverage(
        covered=first, nominal=conformal.DEFAULT_COVERAGE
    ).stratify(labels=names, calibration=calibration)
    margin = scmle.evaluation.coverage.Coverage(
        covered=second, nominal=conformal.DEFAULT_COVERAGE
    ).undercovered(labels=names, calibration=calibration)
    return {
        "coverage.flagged": float(bool(nominal["flagged"])),
        "floor.flagged": float(bool(margin["flagged"])),
    }
