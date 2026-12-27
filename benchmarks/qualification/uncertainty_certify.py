"""Measured gates for the coverage and breadth methods.

Every threshold below is fixed in this file before the measurement and is not
retuned: a gate that misses its floor is filed as measured and `passed` is
false, so that method is descriptive. Certification seeds are `0 ..
replicates - 1`; development looks use seeds from `DEV_SEED_BASE`, which never
overlap.

Gates (worlds are simulated; real data may violate them). Each is the
function named in brackets and is filed under the key in `GATES`:

* Split conformal (`gate_g1`): `n_cal = 500`, `a = 0.1`, scores `|N(0,1)|`.
  The coverage given the calibration set is exact (normal cdf at the
  conformal quantile), so the noise of a finite test sample is removed.
  Pass: mean in `[0.9 - 3 se, 0.9 + 1/(n+1) + 3 se]` with `se` the standard
  deviation of `Beta(451, 50)` over `sqrt(R)`, and a Kolmogorov-Smirnov test
  of the replicates against `Beta(451, 50)` with `p > 0.001`. The Beta law is
  from memory; the test is what checks it.
* CV+ (`gate_g2`): `n = 200`, K in (10, 5), 1-NN (unstable learner) and a
  linear learner, 2000 test rows per replicate. Pass: mean coverage
  `>= 0.9 - 3 se`. The `1 - 2a` worst case is not the criterion. A
  differential against MAPIE has NOT run (MAPIE is not installed here):
  replaced by a brute-force loop implementation in the unit tests.
* CQR (`gate_g3`): noise sd rises 5x across `x`; boosted quantile models at
  0.05/0.95. Pass: marginal coverage `>= 0.9 - 3 se` and
  highest-noise-decile coverage `>= 0.87`, with the constant-width
  split-conformal control below `0.87` there (a gate without a failing
  control is not accepted). Replicates are `CQR_REPLICATES`, fewer than the
  other gates because each fits three models.
* Class-conditional sets (`gate_g4`): five classes, minority prior 2
  percent, a temperature-distorted posterior. Pass: every class
  `>= 0.9 - 3 se`, with the pooled margin below `0.9 - 3 se` on the minority
  class.
* Slice flag (`gate_g5`): (i) 8 exchangeable slices, familywise false-flag
  rate `<= 0.05 + 2 sqrt(0.05 * 0.95 / R)`; (ii) one slice at 3x noise,
  recall by slice size. The flag is certified only from the smallest tested
  size whose Wilson lower bound is `>= 0.80`; below it, descriptive.
* Slice flag with a margin fixed in advance (`gate_g5b`; registered
  2026-11-06, before its first run; the redesign that the miss of the plain
  slice flag called for, which is neither changed nor re-run).
  `coverage.Coverage.undercovered` tests, for each slice of at least 30
  rows, the one-sided exact binomial hypothesis "coverage `>= nominal - 0.05`"
  (`SLICE_MARGIN = 0.05`, about 3.7 standard deviations of the
  calibration-conditional coverage at `n_cal = 500`, `Beta(451, 50)` sd
  0.0134) and flags by Holm at familywise 0.05 over all slices of at least 30
  rows. Worlds as the plain slice flag but with the harder `n_cal = 500` (it
  used 1000): (i) 8 exchangeable slices of 200 rows, `R = 2000`, familywise
  false-flag rate `<= 0.05 + 2 sqrt(0.05 * 0.95 / R)`; (ii) one slice of 30,
  50, 100, 200 or 400 rows at 3x noise (true coverage about 0.42), `R = 2000`
  each, detection of that slice. Pass: (i) within its bound and (ii) with
  Wilson lower bound `>= 0.80` at some size; the flag is certified from the
  smallest such size (`min_certified_rows`) and descriptive below it. Filed,
  not gated: detection at 1.5x noise (true coverage about 0.73) and at 1.25x
  (about 0.81). By construction the flag cannot see a shortfall under about
  0.05; it says "below nominal by more than the margin", not "below nominal".
* Weighted conformal (`gate_g6`): Gaussian mean shift in 3 features, noise sd
  `exp(0.6 x1)`. Known ratio: shifted-test coverage `>= 0.9 - 3 se` with the
  unweighted version lower. Estimated ratio (logistic discriminator, clipped
  odds): coverage reported with its interval and effective size; passes only
  at the same floor.
* Hierarchical reconciliation (`gate_g9`): hierarchy of 7 series,
  non-diagonal base error covariance. Pass: paired mean squared-error
  difference (MinT minus bottom-up) has a 95 percent upper limit `< 0` and
  coherence residual `< 1e-8`. WIS is not evaluated; the metric is squared
  error.
* Survival concordance (`gate_g11i`): Weibull proportional hazards,
  censoring that depends on the covariates. Truth is the truncated
  concordance of a large uncensored sample. Pass: the covariate-censoring
  IPCW estimate is within `3 se` of the truth and the marginal Kaplan-Meier
  estimate is outside `3 se` (control). The reference differential against
  scikit-survival/R has NOT run.
* Panel (`gate_g13`): random intercept, new-entity target. Pass: entity-wise
  calibration (one random row per entity) has coverage within `3 se` of
  nominal; row-wise coverage is reported either way.

NOT measured here (need outside data or tools): real datasets, M4/M5
forecasts, a public ranking set, a scikit-survival differential, multilabel
sets, a near-duplicate split, an encoder baseline and a MAPIE differential
(the `NOT_MEASURED` list).

    python -m benchmarks.qualification.uncertainty_certify --write
    python -m benchmarks.qualification.uncertainty_certify --check
"""

import argparse
import json
import math
import sys
from typing import Any

import numpy
from scipy import stats
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors

from scmle.assurance import coverage_slices
from scmle.assurance.detectors import hashing
from scmle.assurance.detectors import intervals
import scmle.certificates
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import ipcw
from scmle.evaluation import quantile
from scmle.evaluation import reconcile
from scmle.evaluation import shift_weights

STORE_PATH = scmle.certificates.DIRECTORY / "uncertainty_certificates.json"
DEV_SEED_BASE = 10_000
ALPHA = 0.1
LEVEL = 1.0 - ALPHA
REPLICATES = 2000
CQR_REPLICATES = 150
ESTIMATED_RATIO_REPLICATES = 200
SURVIVAL_REPLICATES = 100
# smallest Kolmogorov-Smirnov p-value of the coverage law that passes
KS_P_FLOOR = 0.001
# floor on the highest-noise-decile coverage of the quantile conformal rule
TOP_DECILE_FLOOR = 0.87
# floor on the Wilson lower bound of a slice flag recall
SLICE_RECALL_FLOOR = 0.80
# largest coherence residual that passes
COHERENCE_TOLERANCE = 1e-8
GATES = (
    "G1",
    "G2",
    "G3",
    "G4",
    "G5",
    "G5b",
    "G6",
    "G9",
    "G11i",
    "G13",
)
NOT_MEASURED = (
    "G7 real datasets",
    "G8 M4/M5 forecast",
    "G10 public ranking set",
    "G11ii scikit-survival differential",
    "G12 multilabel sets",
    "G14 near-duplicate split",
    "G15 encoder baseline",
    "MAPIE differential for G2/G4",
)


def wilson_lower(hits: int, rows: int) -> float:
    """Wilson 95 percent lower bound.

    Args:
        hits: Number of successes.
        rows: Number of trials.

    Returns:
        The lower bound of the 95 percent Wilson interval.
    """
    return intervals.Proportion(successes=hits, trials=rows).wilson(0.95)[0]


def mean_floor(values: numpy.ndarray, nominal: float = LEVEL) -> dict[str, Any]:
    """Mean and the `nominal - 3 se` floor for replicate coverages.

    Args:
        values: One coverage per replicate.
        nominal: The nominal coverage.

    Returns:
        The mean, its standard error, the floor `nominal - 3 se` and whether
        the mean is at least the floor.
    """
    standard = float(values.std(ddof=1) / math.sqrt(len(values)))
    mean = float(values.mean())
    return {
        "mean": mean,
        "se": standard,
        "floor": nominal - 3 * standard,
        "meets_floor": mean >= nominal - 3 * standard,
    }


def gate_g1(replicates: int, base: int = 0) -> dict[str, Any]:
    """Split-conformal coverage law.

    Args:
        replicates: Number of calibration sets.
        base: Seed offset (0 for certification).

    Returns:
        The design, the mean exact coverage, the pass band, the
        Kolmogorov-Smirnov p-value against the Beta law and `passed`.
    """
    n_cal = 500
    k = math.ceil((n_cal + 1) * LEVEL)
    beta = stats.beta(k, n_cal + 1 - k)
    values = numpy.empty(replicates)
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        score = numpy.abs(rng.standard_normal(n_cal))
        quantile_value = conformal.Calibrator.cutoff(score, LEVEL)
        values[index] = 2 * stats.norm.cdf(quantile_value) - 1
    se = float(beta.std() / math.sqrt(replicates))
    mean = float(values.mean())
    low, high = LEVEL - 3 * se, LEVEL + 1 / (n_cal + 1) + 3 * se
    ks = stats.kstest(values, beta.cdf)
    return {
        "design": {"n_cal": n_cal, "alpha": ALPHA, "beta": [k, n_cal + 1 - k]},
        "mean": mean,
        "band": [low, high],
        "ks_p": float(ks.pvalue),
        "passed": bool(low <= mean <= high and ks.pvalue > KS_P_FLOOR),
    }


def cv_plus_replicate(
    seed: int, folds: int, learner: str
) -> tuple[float, float]:
    """Coverage of CV+ and of pooled-residual-plus-refit for one world.

    Args:
        seed: Replicate seed.
        folds: Number of cross-validation folds.
        learner: `knn1` for 1-nearest-neighbour, otherwise linear regression.

    Returns:
        The CV+ coverage and the coverage of the pooled-residual control, on
        2000 fresh test rows.
    """
    rng = numpy.random.default_rng(seed)
    n, d, test = 200, 3, 2000
    beta = numpy.array([1.0, -1.0, 0.5])
    x = rng.standard_normal((n, d))
    y = x @ beta + rng.standard_normal(n)
    xt = rng.standard_normal((test, d))
    yt = xt @ beta + rng.standard_normal(test)
    fold_of = rng.permutation(n) % folds

    def make() -> Any:
        """A fresh, unfitted learner of the chosen kind.

        Returns:
            A 1-nearest-neighbour regressor or a linear regression.
        """
        if learner == "knn1":
            return neighbors.KNeighborsRegressor(1)
        return linear_model.LinearRegression()

    models = []
    residuals = numpy.empty(n)
    for k in range(folds):
        held = fold_of == k
        model = make().fit(x[~held], y[~held])
        models.append(model)
        residuals[held] = numpy.abs(y[held] - model.predict(x[held]))
    preds = numpy.column_stack([m.predict(xt) for m in models])
    low, high = conformal.Plus(folds=fold_of, residuals=residuals).bounds(
        predictions=preds, coverage=LEVEL
    )
    cv = float(numpy.mean((yt >= low) & (yt <= high)))
    refit = make().fit(x, y).predict(xt)
    margin = conformal.Calibrator.cutoff(residuals, LEVEL)
    pooled = float(numpy.mean(numpy.abs(yt - refit) <= margin))
    return cv, pooled


def gate_g2(replicates: int, base: int = 0) -> dict[str, Any]:
    """CV+ marginal coverage.

    Args:
        replicates: Scales the number of worlds per cell (a tenth, at least
            50).
        base: Seed offset (0 for certification).

    Returns:
        The number of replicates, per learner and fold count the CV+
        coverage with its floor check and the pooled-refit control, and
        `passed`.
    """
    runs = max(replicates // 10, 50)
    result: dict[str, Any] = {"replicates": runs, "worlds": {}}
    ok = True
    for learner in ("knn1", "linear"):
        for folds in (10, 5):
            pairs = numpy.array(
                [
                    cv_plus_replicate(base + i, folds, learner)
                    for i in range(runs)
                ]
            )
            cv = mean_floor(pairs[:, 0])
            result["worlds"][f"{learner}_K{folds}"] = {
                "cv_plus": cv,
                "pooled_refit_control": float(pairs[:, 1].mean()),
            }
            ok = ok and cv["meets_floor"]
    result["passed"] = bool(ok)
    return result


def gate_g3(replicates: int, base: int = 0) -> dict[str, Any]:
    """CQR against constant-width split conformal.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        Marginal coverage with its floor check, the coverage of CQR and of
        the constant-width control in the highest-noise decile, the
        control's marginal coverage and `passed`.
    """
    n_fit, n_cal, n_test = 1000, 600, 4000

    def draw(rng: numpy.random.Generator, n: int) -> tuple[numpy.ndarray, ...]:
        """The world: noise sd rises from 0.5 to 2.5 across x.

        Args:
            rng: Random generator.
            n: Number of rows.

        Returns:
            The feature x of shape (n, 1), the noise draw and the noise sd of
            each row.
        """
        x = rng.uniform(0, 1, (n, 1))
        sd = 0.5 + 2.0 * x[:, 0]
        return x, sd * rng.standard_normal(n), sd

    rows = []
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        xf, yf, ignored = draw(rng, n_fit)
        xc, yc, ignored = draw(rng, n_cal)
        xt, yt, sdt = draw(rng, n_test)
        kw = {"n_estimators": 40, "max_depth": 2, "random_state": index}
        lo = ensemble.GradientBoostingRegressor(
            loss="quantile", alpha=quantile.LOWER_LEVEL, **kw
        ).fit(xf, yf)
        hi = ensemble.GradientBoostingRegressor(
            loss="quantile", alpha=quantile.UPPER_LEVEL, **kw
        ).fit(xf, yf)
        mean = ensemble.GradientBoostingRegressor(**kw).fit(xf, yf)
        band = quantile.Band.calibrate(
            yc.tolist(),
            numpy.minimum(lo.predict(xc), hi.predict(xc)),
            numpy.maximum(lo.predict(xc), hi.predict(xc)),
        )
        margin = band.margin(LEVEL)
        a, b = lo.predict(xt), hi.predict(xt)
        cqr_in = (yt >= numpy.minimum(a, b) - margin) & (
            yt <= numpy.maximum(a, b) + margin
        )
        resid = conformal.Calibrator.cutoff(
            numpy.abs(yc - mean.predict(xc)), LEVEL
        )
        const_in = numpy.abs(yt - mean.predict(xt)) <= resid
        top = sdt >= numpy.quantile(sdt, 0.9)
        rows.append(
            [
                cqr_in.mean(),
                cqr_in[top].mean(),
                const_in.mean(),
                const_in[top].mean(),
            ]
        )
    data = numpy.array(rows)
    marginal = mean_floor(data[:, 0])
    top_cqr, top_const = float(data[:, 1].mean()), float(data[:, 3].mean())
    return {
        "replicates": replicates,
        "cqr_marginal": marginal,
        "cqr_top_decile": top_cqr,
        "constant_width_top_decile": top_const,
        "constant_width_marginal": float(data[:, 2].mean()),
        "passed": bool(
            marginal["meets_floor"] and top_cqr >= TOP_DECILE_FLOOR > top_const
        ),
    }


def class_world(
    rng: numpy.random.Generator, n: int
) -> tuple[numpy.ndarray, ...]:
    """Five classes (minority 2 percent) and a distorted posterior.

    Args:
        rng: Random generator.
        n: Number of rows.

    Returns:
        The class labels and the model's class probabilities, shape
        (n, 5).
    """
    priors = numpy.array([0.4, 0.3, 0.2, 0.08, 0.02])
    means = numpy.array([[0, 0], [2, 0], [0, 2], [2, 2], [1, 1.0]])
    labels = rng.choice(5, size=n, p=priors)
    x = means[labels] + rng.standard_normal((n, 2))
    logit = -0.5 * ((x[:, None, :] - means[None]) ** 2).sum(-1)
    logit = logit * 0.6 + numpy.log(priors)[None]
    logit -= logit.max(1, keepdims=True)
    prob = numpy.exp(logit)
    return labels, prob / prob.sum(1, keepdims=True)


def gate_g4(replicates: int, base: int = 0) -> dict[str, Any]:
    """Class-conditional against pooled sets.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        Per class the coverage floor check for class-conditional sets and
        for the pooled control, and `passed`.
    """
    hit = numpy.zeros((replicates, 5))
    pooled = numpy.zeros((replicates, 5))
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        cl, cp = class_world(rng, 2500)
        tl, tp = class_world(rng, 5000)
        calibrator = conformal.Classification.classify(
            cl.tolist(), cp, list(range(5))
        )
        for mode, store in (("class", hit), (None, pooled)):
            keep = numpy.array(
                [
                    [c in s for c in range(5)]
                    for s in calibrator.sets(tp, LEVEL, mode)
                ]
            )
            inside = keep[numpy.arange(len(tl)), tl]
            for k in range(5):
                store[index, k] = inside[tl == k].mean()
    floors = [mean_floor(hit[:, k]) for k in range(5)]
    pooled_floor = [mean_floor(pooled[:, k]) for k in range(5)]
    return {
        "replicates": replicates,
        "class_conditional": floors,
        "pooled_control": pooled_floor,
        "passed": bool(
            all(f["meets_floor"] for f in floors)
            and not all(f["meets_floor"] for f in pooled_floor)
        ),
    }


def gate_g5(replicates: int, base: int = 0) -> dict[str, Any]:
    """Slice flag: false flags and recall by slice size.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The familywise false-flag rate and its bound, the recall and Wilson
        lower bound by slice size, the smallest certified size (None if
        none) and `passed`.
    """
    size = 200
    flagged = 0
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        q = conformal.Calibrator.cutoff(
            numpy.abs(rng.standard_normal(1000)), LEVEL
        )
        err = numpy.abs(rng.standard_normal(8 * size))
        report = coverage.Coverage(covered=err <= q, nominal=LEVEL).stratify(
            labels=numpy.repeat(numpy.arange(8), size).tolist()
        )
        flagged += bool(report["flagged"])
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / replicates)
    recall = {}
    for rows in (30, 50, 100, 200, 400):
        hits = 0
        for index in range(replicates):
            rng = numpy.random.default_rng(base + index)
            q = conformal.Calibrator.cutoff(
                numpy.abs(rng.standard_normal(1000)), LEVEL
            )
            err = numpy.abs(rng.standard_normal(8 * rows))
            err[:rows] *= 3.0
            report = coverage.Coverage(
                covered=err <= q, nominal=LEVEL
            ).stratify(labels=numpy.repeat(numpy.arange(8), rows).tolist())
            hits += "0" in report["flagged"]
        recall[str(rows)] = {
            "recall": hits / replicates,
            "wilson_lower": wilson_lower(hits, replicates),
        }
    certified = [
        int(k)
        for k, v in recall.items()
        if v["wilson_lower"] >= SLICE_RECALL_FLOOR
    ]
    return {
        "replicates": replicates,
        "familywise_false_flag": flagged / replicates,
        "false_flag_bound": bound,
        "recall_by_slice_rows": recall,
        "min_certified_rows": min(certified) if certified else None,
        "passed": bool(flagged / replicates <= bound and certified),
    }


def gate_g5b(replicates: int, base: int = 0) -> dict[str, Any]:
    """Slice flag with a margin: false flags and detection by slice size.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The calibration size, margin, familywise false-flag rate and bound,
        the detection by slice size at each noise level, the smallest
        certified size at 3x noise (None if none), the method hash and
        `passed`.
    """
    size, calibration = 200, 500
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / replicates)

    def flagged_slices(rows: int, noise: float, index: int) -> set[str]:
        """Slices flagged in one world.

        Args:
            rows: Rows per slice.
            noise: Error scale of slice 0; the others have scale 1.
            index: Replicate number.

        Returns:
            The names of the flagged slices.
        """
        rng = numpy.random.default_rng(base + index)
        q = conformal.Calibrator.cutoff(
            numpy.abs(rng.standard_normal(calibration)), LEVEL
        )
        err = numpy.abs(rng.standard_normal(8 * rows))
        err[:rows] *= noise
        report = coverage.Coverage(
            covered=err <= q, nominal=LEVEL
        ).undercovered(labels=numpy.repeat(numpy.arange(8), rows).tolist())
        return {str(name) for name in report["flagged"]}

    false_flags = sum(
        bool(flagged_slices(size, 1.0, index)) for index in range(replicates)
    )
    detection: dict[str, Any] = {}
    for noise in (3.0, 1.5, 1.25):
        by_rows = {}
        for rows in (30, 50, 100, 200, 400):
            hits = sum(
                "0" in flagged_slices(rows, noise, index)
                for index in range(replicates)
            )
            by_rows[str(rows)] = {
                "recall": hits / replicates,
                "wilson_lower": wilson_lower(hits, replicates),
            }
        detection[f"noise_{noise:g}x"] = by_rows
    certified = [
        int(k)
        for k, v in detection["noise_3x"].items()
        if v["wilson_lower"] >= SLICE_RECALL_FLOOR
    ]
    return {
        "replicates": replicates,
        "calibration_rows": calibration,
        "margin": coverage.SLICE_MARGIN,
        "familywise_false_flag": false_flags / replicates,
        "false_flag_bound": bound,
        "detection_by_slice_rows": detection,
        "min_certified_rows": min(certified) if certified else None,
        "method_hash": coverage_slices.Gate.fingerprint(),
        "passed": bool(false_flags / replicates <= bound and certified),
    }


def gate_g6(replicates: int, base: int = 0) -> dict[str, Any]:
    """Weighted conformal under a known and an estimated ratio.

    Args:
        replicates: Replicates for the known ratio (the estimated ratio uses
            `ESTIMATED_RATIO_REPLICATES`).
        base: Seed offset (0 for certification).

    Returns:
        Results for the known and the estimated ratio, `passed` for the
        known ratio and `estimated_passed` for the estimated one.
    """
    mu = numpy.array([1.0, 0.5, 0.5])

    def world(
        rng: numpy.random.Generator, n: int, shift: bool
    ) -> tuple[Any, Any]:
        """Features and heteroscedastic errors, shifted or not.

        Args:
            rng: Random generator.
            n: Number of rows.
            shift: Whether the features have the shifted mean.

        Returns:
            The features and the errors.
        """
        x = rng.standard_normal((n, 3)) + (mu if shift else 0.0)
        return x, numpy.exp(0.6 * x[:, 0]) * rng.standard_normal(n)

    def run(estimated: bool, runs: int) -> dict[str, Any]:
        """Coverage of weighted and unweighted conformal over replicates.

        Args:
            estimated: Whether to estimate the density ratio instead of using
                the known one.
            runs: Number of replicates.

        Returns:
            The weighted coverage with its floor check, the unweighted mean
            coverage and, when estimated, the mean effective size.
        """
        weighted, plain, sizes = [], [], []
        for index in range(runs):
            rng = numpy.random.default_rng(base + index)
            xc, ec = world(rng, 1000, shift=False)
            xt, et = world(rng, 3000, shift=True)
            score = numpy.abs(ec)
            if estimated:
                unlabeled, ignored = world(rng, 1000, shift=True)
                est = shift_weights.Ratios.weigh(xc, unlabeled)
                wc = est.calibration
                wt = est.ratio(xt)
                sizes.append(est.effective)
            else:
                wc = numpy.exp(xc @ mu - mu @ mu / 2)
                wt = numpy.exp(xt @ mu - mu @ mu / 2)
            margins = conformal.Weighted(
                scores=score, weights=wc, coverage=LEVEL
            ).quantiles(ratios=wt)
            weighted.append(numpy.mean(numpy.abs(et) <= margins))
            plain.append(
                numpy.mean(
                    numpy.abs(et) <= conformal.Calibrator.cutoff(score, LEVEL)
                )
            )
        out = {
            "replicates": runs,
            "weighted": mean_floor(numpy.array(weighted)),
            "unweighted": float(numpy.mean(plain)),
        }
        if sizes:
            out["effective_size_mean"] = float(numpy.mean(sizes))
        return out

    known = run(estimated=False, runs=replicates)
    estimated = run(estimated=True, runs=ESTIMATED_RATIO_REPLICATES)
    return {
        "known_ratio": known,
        "estimated_ratio": estimated,
        "passed": bool(
            known["weighted"]["meets_floor"]
            and known["unweighted"] < known["weighted"]["floor"]
        ),
        "estimated_passed": bool(estimated["weighted"]["meets_floor"]),
    }


def gate_g9(replicates: int, base: int = 0) -> dict[str, Any]:
    """MinT against bottom-up on a non-diagonal error covariance.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The mean squared-error difference, its 95 percent upper limit, the
        worst coherence residual and `passed`.
    """
    summing = numpy.array(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    rng0 = numpy.random.default_rng(12345)
    factor = rng0.standard_normal((7, 7)) * 0.5
    truth_cov = factor @ factor.T + numpy.diag([0.2, 1, 1, 1.5, 1.5, 1.5, 1.5])
    chol = numpy.linalg.cholesky(truth_cov)
    diffs = numpy.empty(replicates)
    worst = 0.0
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        train = rng.standard_normal((150, 7)) @ chol.T
        w = reconcile.Hierarchy.shrink(train)
        hierarchy = reconcile.Hierarchy(summing=summing)
        bottom = rng.standard_normal((20, 4)) * 3
        truth = bottom @ summing.T
        base_f = truth + rng.standard_normal((20, 7)) @ chol.T
        mint = hierarchy.mint(base_f, w)
        bu = hierarchy.aggregate(base_f[:, 3:])
        worst = max(worst, hierarchy.incoherence(mint))
        diffs[index] = ((mint - truth) ** 2).mean() - ((bu - truth) ** 2).mean()
    upper = float(
        diffs.mean() + 1.645 * diffs.std(ddof=1) / math.sqrt(replicates)
    )
    return {
        "replicates": replicates,
        "mean_difference": float(diffs.mean()),
        "upper_95": upper,
        "coherence_residual": worst,
        "passed": bool(upper < 0 and worst < COHERENCE_TOLERANCE),
    }


def survival_world(
    rng: numpy.random.Generator, n: int, censor: bool
) -> tuple[numpy.ndarray, ...]:
    """Weibull PH events; censoring rate depends on the covariates.

    Args:
        rng: Random generator.
        n: Number of rows.
        censor: Whether to apply covariate-dependent censoring.

    Returns:
        The covariates, the true risk score, the event times, the observed
        times and the event indicators (all ones when not censored).
    """
    x = rng.standard_normal((n, 2))
    risk = x @ numpy.array([0.8, -0.6])
    event_time = (rng.exponential(size=n) / numpy.exp(risk)) ** (1 / 1.5)
    if not censor:
        return x, risk, event_time, event_time, numpy.ones(n)
    rate = 0.35 * numpy.exp(-1.2 * risk)
    cut = rng.exponential(size=n) / rate
    return (
        x,
        risk,
        event_time,
        numpy.minimum(event_time, cut),
        (event_time <= cut).astype(float),
    )


def gate_g11i(replicates: int, base: int = 0) -> dict[str, Any]:
    """Covariate-dependent IPCW concordance against the truth.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The truncation time, the true concordance, the bias of the
        covariate-censoring and of the marginal estimates, their standard
        errors, the mean floored share and `passed`.
    """
    rng = numpy.random.default_rng(999_999)
    ignored, risk, full, ignored, ignored = survival_world(
        rng, 6000, censor=False
    )
    tau = float(numpy.quantile(full, 0.7))
    flat = ipcw.Censoring(
        weights=numpy.ones(len(full)), floor=0.05, floored=0, dependent=False
    )
    truth = flat.uno(full, numpy.ones(len(full)), risk, tau)
    cox, marginal, share = [], [], []
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        x, risk, ignored, time, event = survival_world(rng, 1500, censor=True)
        wc = ipcw.Censoring.reweight(time, event, x)
        wm = ipcw.Censoring.reweight(time, event, None)
        cox.append(wc.uno(time, event, risk, tau))
        marginal.append(wm.uno(time, event, risk, tau))
        share.append(wc.floored / len(time))
    cox_a, marginal_a = numpy.array(cox), numpy.array(marginal)
    se_cox = float(cox_a.std(ddof=1) / math.sqrt(replicates))
    se_marginal = float(marginal_a.std(ddof=1) / math.sqrt(replicates))
    cox_bias = float(cox_a.mean() - truth)
    marginal_bias = float(marginal_a.mean() - truth)
    return {
        "replicates": replicates,
        "tau": tau,
        "true_concordance": truth,
        "covariate_censoring_bias": cox_bias,
        "marginal_km_bias": marginal_bias,
        "se": [se_cox, se_marginal],
        "mean_floored_share": float(numpy.mean(share)),
        "passed": bool(
            abs(cox_bias) <= 3 * se_cox and abs(marginal_bias) > 3 * se_marginal
        ),
    }


def gate_g13(replicates: int, base: int = 0) -> dict[str, Any]:
    """Entity-wise against row-wise calibration for a new entity.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The design, the coverage floor checks of entity-wise and row-wise
        calibration, and `passed` (entity-wise only).
    """
    entities, per = 30, 40
    entity_hits, row_hits = [], []
    for index in range(replicates):
        rng = numpy.random.default_rng(base + index)
        u = rng.standard_normal(entities)
        resid = numpy.abs(u[:, None] + rng.standard_normal((entities, per)))
        row_margin = conformal.Calibrator.cutoff(resid.ravel(), LEVEL)
        pick = rng.integers(0, per, entities)
        entity_margin = conformal.Calibrator.cutoff(
            resid[numpy.arange(entities), pick], LEVEL
        )
        new = numpy.abs(rng.standard_normal() + rng.standard_normal(4000))
        entity_hits.append(numpy.mean(new <= entity_margin))
        row_hits.append(numpy.mean(new <= row_margin))
    entity = mean_floor(numpy.array(entity_hits))
    return {
        "replicates": replicates,
        "entities": entities,
        "rows_per_entity": per,
        "entity_wise": entity,
        "row_wise": mean_floor(numpy.array(row_hits)),
        "passed": bool(entity["meets_floor"]),
    }


RUNNERS = {
    "G1": (gate_g1, REPLICATES),
    "G2": (gate_g2, REPLICATES),
    "G3": (gate_g3, CQR_REPLICATES),
    "G4": (gate_g4, 300),
    "G5": (gate_g5, REPLICATES),
    "G5b": (gate_g5b, REPLICATES),
    "G6": (gate_g6, REPLICATES),
    "G9": (gate_g9, REPLICATES),
    "G11i": (gate_g11i, SURVIVAL_REPLICATES),
    "G13": (gate_g13, REPLICATES),
}


def sources() -> dict[str, list[Any]]:
    """Code each gate rests on (hashed so a change makes it stale).

    Returns:
        Mapping of gate key to the functions its certificate covers.
    """
    return {
        "G1": [conformal.Calibrator.cutoff, gate_g1],
        "G2": [conformal.Plus.bounds, gate_g2, cv_plus_replicate],
        "G3": [quantile.Band, gate_g3],
        "G4": [
            conformal.Calibrator,
            conformal.Classification,
            gate_g4,
            class_world,
        ],
        "G5": [coverage.Coverage.stratify, coverage.Holm.rejected, gate_g5],
        "G5b": [
            coverage.Coverage.undercovered,
            coverage.Holm.rejected,
            coverage.Binomial.deficit,
            gate_g5b,
        ],
        "G6": [
            conformal.Weighted.quantiles,
            conformal.Weighted.quantile,
            shift_weights.Ratios.weigh,
            gate_g6,
        ],
        "G9": [reconcile.Hierarchy.mint, reconcile.Hierarchy.shrink, gate_g9],
        "G11i": [ipcw.Censoring.reweight, ipcw.Censoring.uno, gate_g11i],
        "G13": [conformal.Calibrator.cutoff, gate_g13],
    }


def current_digests() -> dict[str, str]:
    """Code hash of every gate.

    Returns:
        Mapping of gate key to its current code hash.
    """
    return {
        k: hashing.Code(objects=tuple(v)).digest() for k, v in sources().items()
    }


def certify_all() -> dict[str, Any]:
    """Runs every gate on certification seeds.

    Returns:
        The certificate document: version, development seed base, what was
        not measured and, per gate, the measurement with its code hash and
        seed range.
    """
    document: dict[str, Any] = {
        "version": 1,
        "dev_seed_base": DEV_SEED_BASE,
        "not_measured": list(NOT_MEASURED),
        "gates": {},
    }
    digests = current_digests()
    for name, (runner, runs) in RUNNERS.items():
        measured = runner(runs, 0)
        measured["code_hash"] = digests[name]
        measured["seeds"] = [0, runs]
        document["gates"][name] = measured
        print(name, measured["passed"], file=sys.stderr)
    return document


def problems(document: dict[str, Any] | None = None) -> list[str]:
    """Why the stored certificates cannot be trusted (empty when current).

    Args:
        document: The certificate document; read from `STORE_PATH` when
            None.

    Returns:
        Messages for a missing file, a gate without a certificate and a
        gate whose code hash differs from the current code.
    """
    if document is None:
        if not STORE_PATH.exists():
            return ["uncertainty_certificates.json is missing"]
        document = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    found = []
    digests = current_digests()
    for name in GATES:
        entry = document.get("gates", {}).get(name)
        if entry is None:
            found.append(f"{name}: no certificate")
        elif entry.get("code_hash") != digests[name]:
            found.append(f"{name}: stale (code changed since measurement)")
    return found


def passed_gates(document: dict[str, Any]) -> list[str]:
    """Gates that met their pre-registered floors.

    Args:
        document: The certificate document.

    Returns:
        The keys of gates whose `passed` is true.
    """
    return [k for k, v in document["gates"].items() if v["passed"]]


def descriptive_only(document: dict[str, Any] | None = None) -> list[str]:
    """Gates that missed their floors; their methods stay descriptive.

    Args:
        document: The certificate document; read from `STORE_PATH` when
            None.

    Returns:
        The keys of gates that did not pass; every gate when the file is
        missing.
    """
    if document is None:
        if not STORE_PATH.exists():
            return list(GATES)
        document = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    return [k for k, v in document["gates"].items() if not v["passed"]]


def main(arguments: list[str] | None = None) -> int:
    """Writes or checks the certificate file.

    Args:
        arguments: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        0 after a write, or after a check that finds no problem; 1 when the
        check finds problems.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    if options.write:
        document = certify_all()
        STORE_PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"passed": passed_gates(document)}))
        return 0
    issues = problems()
    print(json.dumps({"ok": not issues, "problems": issues}, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
