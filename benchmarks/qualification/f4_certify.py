"""Certificates for the admissibility detectors.

Three admissibility checks may gate a run once certified:

* `f4-leakage-skill` (`scmle.assurance.admissibility.leakage`): the
  single-feature skill test. Defect types are leaks planted in the breast-cancer
  table that ships with scikit-learn (a copy of the target, a noisy copy, a
  threshold rule, a value recorded only for one class). The clean side is 1000
  *null worlds*: the real features with the outcome permuted, one feature tested
  per world, so a "clean row" here means a null replicate. Strong legitimate
  predictors are not in the clean side; the test is expected to call those
  suspects and the certificate says nothing about them.
* `f4-asof-reconstruction` (`...admissibility.asof`): rows whose stored value
  was overwritten after the prediction moment, on a synthetic change log
  (no real change log is available), judged row by row.
* `f4-reconciliation` (`...admissibility.reconciliation`): planted unexplained
  gaps among quantities, some of which carry correct explanations.

The settings and thresholds below were fixed before measuring and not tuned.
Plants are synthetic, so recall is optimistic. The leakage
size measured by the permutation p-value alone is also recorded against a 99
percent binomial band, in `f4_measurements.json`.

    python -m benchmarks.qualification.f4_certify --write      # measure
    python -m benchmarks.qualification.f4_certify --check      # verify file
"""

import argparse
from collections.abc import Sequence
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy
import pandas
from sklearn.datasets import load_breast_cancer

from benchmarks.qualification import certify
from benchmarks.qualification import inject
from benchmarks.qualification import simulate
from scmle.assurance.admissibility import asof
from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
import scmle.certificates
from scmle.contracts import qualification
from scmle.runtime import randomness

STORE_PATH = scmle.certificates.DIRECTORY / "f4_certificates.json"
MEASUREMENTS_PATH = Path(__file__).with_name("f4_measurements.json")
TARGET = "target"
NULL_REPLICATES = 1000
PLANT_REPLICATES = 200
SEEDS = (0, 1, 2)
Z_99 = 2.5758293035489004
# Fixed in advance: Wilson lower bound of recall at least 0.9, upper bound of
# the false-alarm rate on clean copies at most 0.05, 95 percent intervals.
LEAK_POLICY = certificates.Standard(recall=0.9, alarms=0.05, confidence=0.95)
THRESHOLD_NOISE = 0.25
NOISY_COPY_NOISE = 0.02
LOG_ROWS = 1000
OVERWRITE_RATE = 0.1
GAP_RATE = 0.1
VERSIONS = 3


def breast_cancer() -> pandas.DataFrame:
    """The table the leak plants go into.

    Returns:
        The scikit-learn breast-cancer features and `target`, with a fresh
        0..n-1 index.
    """
    frame: pandas.DataFrame = load_breast_cancer(as_frame=True).frame
    return frame.reset_index(drop=True)


def plant_leak(
    frame: pandas.DataFrame, defect: str, seed: int
) -> pandas.Series:
    """Adds one planted leak column and returns it.

    Args:
        frame: Breast-cancer table with the `target` column.
        defect: One of `leakage.LEAK_DEFECTS`.
        seed: Run seed.

    Returns:
        The leak column.
    """
    if defect == "leak_threshold":
        rng = randomness.Stream(
            seed=seed, component="f4.threshold", index=0
        ).spawn()
        values = frame[TARGET].to_numpy(dtype=float) + rng.normal(
            scale=THRESHOLD_NOISE, size=len(frame)
        )
        return pandas.Series(values, index=frame.index, name=defect)
    kinds = {
        "leak_copy": ("copy", 0.1),
        "leak_noisy_copy": ("noisy_copy", NOISY_COPY_NOISE),
        "leak_missing_for_class": ("missing_for_class", 0.1),
    }
    kind, noise = kinds[defect]
    injection = inject.inject_leak(
        frame, TARGET, kind, seed, name=defect, noise=noise
    )
    return injection.frame[defect]


def leak_detected(
    feature: pandas.Series, outcome: pandas.Series, run_seed: int
) -> tuple[bool, float]:
    """(suspect, permutation p-value) of one feature.

    Args:
        feature: The feature column.
        outcome: The outcome column.
        run_seed: Seed of the permutation test.

    Returns:
        Whether the certified skill test calls the feature a suspect, and
        the permutation p-value of its skill.
    """
    cfg = dataclasses.replace(leakage.CERTIFIED, seed=run_seed)
    result = leakage.Assessment.assess(
        feature,
        pandas.DataFrame(index=feature.index),
        outcome,
        "classification",
        cfg,
        gate=certificates.Authority.GATING,
    )
    return result.suspect, result.skill.p_value


def null_replicate(seed: int) -> tuple[bool, float]:
    """One null world: permuted outcome, one real feature tested.

    Args:
        seed: Replicate seed; it also picks the feature tested.

    Returns:
        The result of `leak_detected` on the chosen feature.
    """
    frame = breast_cancer()
    features = frame.drop(columns=TARGET)
    world = simulate.null_world(features, frame[TARGET], seed)
    column = features.columns[seed % features.shape[1]]
    return leak_detected(world.features[column], world.outcome, seed)


def plant_replicate(defect: str, seed: int) -> tuple[bool, float]:
    """One planted leak, tested on the leak column alone.

    Args:
        defect: One of `leakage.LEAK_DEFECTS`.
        seed: Replicate seed.

    Returns:
        The result of `leak_detected` on the planted column.
    """
    frame = breast_cancer()
    return leak_detected(plant_leak(frame, defect, seed), frame[TARGET], seed)


def replicate(defect: str, seed: int) -> tuple[bool, float]:
    """A planted replicate, or a null replicate when `defect` is empty.

    Args:
        defect: A leak type to plant, or `""` for a null world.
        seed: Replicate seed.

    Returns:
        The (suspect, p-value) pair of the replicate.
    """
    if defect:
        return plant_replicate(defect, seed)
    return null_replicate(seed)


def run_parallel(
    jobs: Sequence[tuple[str, int]], workers: int
) -> list[tuple[bool, float]]:
    """Runs null (`""`) and planted replicates, in order.

    Args:
        jobs: (defect, seed) pairs as accepted by `replicate`.
        workers: Number of parallel workers.

    Returns:
        The replicate results in the order of `jobs`.
    """
    from joblib import delayed
    from joblib import Parallel

    return list(
        Parallel(n_jobs=workers)(delayed(replicate)(d, s) for d, s in jobs)
    )


def band_99(alpha: float, runs: int) -> tuple[float, float]:
    """99 percent normal-approximation band for a rate of `alpha`.

    Args:
        alpha: The nominal rate.
        runs: Number of replicates the rate is observed over.

    Returns:
        The lower and upper edges of the band.
    """
    half = Z_99 * math.sqrt(alpha * (1.0 - alpha) / runs)
    return alpha - half, alpha + half


def certify_leakage(workers: int = 1) -> tuple[Any, dict[str, Any]]:
    """Measures the skill test on nulls and planted leaks.

    Args:
        workers: Number of parallel workers.

    Returns:
        (certificate, measurements) where measurements holds the size by
        p-value alone and its 99 percent band.
    """
    frame = breast_cancer()
    jobs: list[tuple[str, int]] = [("", s) for s in range(NULL_REPLICATES)]
    for defect in leakage.LEAK_DEFECTS:
        jobs += [(defect, s) for s in range(PLANT_REPLICATES)]
    outcomes = run_parallel(jobs, workers)
    nulls = outcomes[:NULL_REPLICATES]
    false_alarms = sum(item[0] for item in nulls)
    p_alone = sum(item[1] <= leakage.CERTIFIED.alpha for item in nulls)
    results = []
    recalls = {}
    for k, defect in enumerate(leakage.LEAK_DEFECTS):
        start = NULL_REPLICATES + k * PLANT_REPLICATES
        part = outcomes[start : start + PLANT_REPLICATES]
        detected = sum(item[0] for item in part)
        recalls[defect] = detected
        results.append(
            qualification.Certificate(
                detector=leakage.DETECTOR_ID,
                defect=defect,
                planted=PLANT_REPLICATES,
                detected=detected,
                clean=NULL_REPLICATES,
                alarms=false_alarms,
                seeds=randomness.Stream(
                    seed=0, component="f4.certify.leakage", index=0
                ).path(),
            )
        )
    cert = certificates.Certification.certify(
        leakage.DETECTOR_ID,
        leakage.Config.fingerprint(),
        hashing.Corpus(parts=(certify.frame_digest(frame),)).digest(),
        [0],
        results,
        LEAK_POLICY,
    )
    alpha = leakage.CERTIFIED.alpha
    low, high = band_99(alpha, NULL_REPLICATES)
    measurements = {
        "null_replicates": NULL_REPLICATES,
        "plant_replicates_per_type": PLANT_REPLICATES,
        "suspect_false_alarms": false_alarms,
        "size_by_p_value_alone": p_alone / NULL_REPLICATES,
        "alpha": alpha,
        "band_99": [low, high],
        "size_in_band": low <= p_alone / NULL_REPLICATES <= high,
        "detected": recalls,
        "settings": dataclasses.asdict(leakage.CERTIFIED),
    }
    return cert, measurements


def asof_world(seed: int) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """A synthetic table and change log whose stored values are correct.

    Each of `LOG_ROWS` entities has `VERSIONS` log entries at increasing
    times; the prediction moment falls between the first and last entry, and
    the stored value is the log value at the moment.

    Args:
        seed: Run seed.

    Returns:
        The rows (`key`, `moment`, `stored`, `backfill`, the latest log
        value) and the change log (`key`, `written_at`, `value`).
    """
    rng = randomness.Stream(
        seed=seed, component="f4.asof.world", index=0
    ).spawn()
    keys = numpy.arange(LOG_ROWS)
    times = numpy.sort(
        rng.uniform(0.0, 100.0, size=(LOG_ROWS, VERSIONS)), axis=1
    )
    values = rng.integers(0, 10**6, size=(LOG_ROWS, VERSIONS))
    moment = rng.uniform(times[:, 0] + 1e-3, times[:, -1] - 1e-3)
    log = pandas.DataFrame(
        {
            "key": numpy.repeat(keys, VERSIONS),
            "written_at": times.ravel(),
            "value": values.ravel(),
        }
    )
    rows = pandas.DataFrame({"key": keys, "moment": moment})
    index = (times <= moment[:, None]).sum(axis=1) - 1
    rows["stored"] = values[keys, index]
    rows["backfill"] = values[:, -1]
    return rows, log


def asof_detector(log: pandas.DataFrame) -> certify.Detector:
    """Row detector bound to a change log.

    Args:
        log: The change log.

    Returns:
        A function that flags the rows whose stored value differs from the
        value reconstructed from the log.
    """

    def detect(frame: pandas.DataFrame) -> pandas.Series:
        """Flags rows whose stored value does not match the log.

        Args:
            frame: Rows with `key`, `moment` and `stored`.

        Returns:
            A boolean Series with the index of `frame`.
        """
        return asof.Changelog(
            log=log, key="key", stamp="written_at", value="value"
        ).disagree(frame, "moment", "stored")

    return detect


def overwrite_plan() -> certify.DefectPlan:
    """Plants overwrites by replacing stored values with the latest one.

    Returns:
        The plan for the as-of reconstruction defect.
    """

    def plant(frame: pandas.DataFrame, seed: int) -> inject.Injection:
        """Overwrites a random tenth of the stored values.

        Args:
            frame: Rows with `stored` and `backfill`.
            seed: Run seed.

        Returns:
            The injection; only rows whose latest value differs actually change.
        """
        rng = randomness.Stream(
            seed=seed, component="f4.asof.plant", index=0
        ).spawn()
        pick = rng.random(len(frame)) < OVERWRITE_RATE
        changed = pick & (frame["backfill"] != frame["stored"]).to_numpy()
        out = frame.copy()
        out.loc[changed, "stored"] = frame.loc[changed, "backfill"]
        mask = inject.blank_mask(out)
        mask["stored"] = changed
        return inject.finish(
            out, mask, asof.DEFECT_TYPE, "f4.asof", seed, 0, {}
        )

    return certify.DefectPlan(asof.DEFECT_TYPE, plant)


def certify_asof() -> certificates.Certification:
    """Certifies the as-of reconstruction on synthetic change logs.

    Returns:
        The detector certificate.
    """
    rows, log = asof_world(0)
    return certify.certify_detector(
        asof.DETECTOR_ID,
        asof_detector(log),
        hashing.Code(objects=(asof,)).digest(),
        rows,
        [overwrite_plan()],
        SEEDS,
        LEAK_POLICY,
    )


def gap_frame(seed: int) -> pandas.DataFrame:
    """Quantities that all reconcile, a third by a correct explanation.

    Args:
        seed: Run seed.

    Returns:
        A frame with `source`, `extract` and `explained` (the signed
        difference that a correct explanation accounts for).
    """
    rng = randomness.Stream(
        seed=seed, component="f4.gap.world", index=0
    ).spawn()
    source = rng.integers(1_000, 100_000, size=LOG_ROWS).astype(float)
    explained = numpy.zeros(LOG_ROWS)
    pick = rng.random(LOG_ROWS) < 1 / 3
    explained[pick] = -numpy.round(
        source[pick] * rng.uniform(0.01, 0.1, pick.sum())
    )
    return pandas.DataFrame(
        {
            "source": source,
            "extract": source + explained,
            "explained": explained,
        }
    )


def gap_detector(frame: pandas.DataFrame) -> pandas.Series:
    """Row detector: True where the reconciliation has an unexplained gap.

    Args:
        frame: Rows with `source`, `extract` and `explained`.

    Returns:
        A boolean Series with the index of `frame`.
    """
    flags = []
    columns = zip(
        frame["extract"].tolist(),
        frame["source"].tolist(),
        frame["explained"].tolist(),
        strict=True,
    )
    for k, (extract, source, explained) in enumerate(columns):
        steps = (
            (
                reconciliation.Explanation(
                    mechanism=reconciliation.Mechanism.FILTER,
                    detail="test accounts excluded",
                    amount=float(explained),
                ),
            )
            if explained != 0
            else ()
        )
        item = reconciliation.Item(
            name=f"q{k}",
            extract=float(extract),
            source=float(source),
            origin="ledger",
            explanations=steps,
        )
        flags.append(item.settle().status is reconciliation.Status.UNEXPLAINED)
    return pandas.Series(flags, index=frame.index, dtype=bool)


def gap_plan() -> certify.DefectPlan:
    """Plants unexplained shortfalls of 1 to 10 percent.

    Returns:
        The plan for the reconciliation defect.
    """

    def plant(frame: pandas.DataFrame, seed: int) -> inject.Injection:
        """Cuts the extract of a random tenth of the rows.

        Args:
            frame: Rows with `source` and `extract`.
            seed: Run seed.

        Returns:
            The injection; the cut is 1 to 10 percent of the source.
        """
        rng = randomness.Stream(
            seed=seed, component="f4.gap.plant", index=0
        ).spawn()
        pick = rng.random(len(frame)) < GAP_RATE
        cut = numpy.round(
            frame["source"].to_numpy() * rng.uniform(0.01, 0.1, len(frame))
        )
        out = frame.copy()
        out.loc[pick, "extract"] = frame.loc[pick, "extract"] - cut[pick]
        mask = inject.blank_mask(out)
        mask["extract"] = pick
        return inject.finish(
            out, mask, reconciliation.DEFECT_TYPE, "f4.gap", seed, 0, {}
        )

    return certify.DefectPlan(reconciliation.DEFECT_TYPE, plant)


def certify_reconciliation() -> certificates.Certification:
    """Certifies reconciliation on planted unexplained gaps.

    Returns:
        The detector certificate.
    """
    return certify.certify_detector(
        reconciliation.DETECTOR_ID,
        gap_detector,
        hashing.Code(objects=(reconciliation,)).digest(),
        gap_frame(0),
        [gap_plan()],
        SEEDS,
        LEAK_POLICY,
    )


def current_digests() -> dict[str, str]:
    """Code hash of every admissibility detector as it is now.

    Returns:
        Mapping of detector id to its current code hash.
    """
    return {
        leakage.DETECTOR_ID: leakage.Config.fingerprint(),
        asof.DETECTOR_ID: hashing.Code(objects=(asof,)).digest(),
        reconciliation.DETECTOR_ID: hashing.Code(
            objects=(reconciliation,)
        ).digest(),
    }


def required_defects() -> dict[str, tuple[str, ...]]:
    """Defect types each admissibility detector must be certified for.

    Returns:
        Mapping of detector id to its defect types.
    """
    return {
        leakage.DETECTOR_ID: leakage.LEAK_DEFECTS,
        asof.DETECTOR_ID: (asof.DEFECT_TYPE,),
        reconciliation.DETECTOR_ID: (reconciliation.DEFECT_TYPE,),
    }


def audit_labels(store: certificates.Store) -> dict[str, list[str]]:
    """Detector/defect pairs by why they may not gate.

    Args:
        store: The certificate store.

    Returns:
        `missing` and `stale` are failures of the certificate file;
        `uncertified` pairs were measured and did not meet the policy, so the
        check stays descriptive (not an error).
    """
    found: dict[str, list[str]] = {
        "missing": [],
        "stale": [],
        "uncertified": [],
    }
    digests = current_digests()
    for detector, defects in required_defects().items():
        for defect in defects:
            report = store.audit({detector: (digests[detector], defect)})
            for label, entries in found.items():
                if getattr(report, label):
                    entries.append(f"{detector}/{defect}")
    return found


def problems(store: certificates.Store) -> list[str]:
    """Why the certificate file is unusable: missing or stale entries.

    Args:
        store: The certificate store.

    Returns:
        One message per missing or stale detector/defect pair.
    """
    labels = audit_labels(store)
    return [
        f"{item}: {kind}"
        for kind in ("missing", "stale")
        for item in labels[kind]
    ]


def main(arguments: list[str] | None = None) -> int:
    """Measures (`--write`) or verifies (`--check`) the certificates.

    Args:
        arguments: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        With `--check`, 1 if any certificate is missing or stale, otherwise
        0; with `--write`, always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    options = parser.parse_args(arguments)
    if options.check:
        store = certificates.Store.load(STORE_PATH)
        found = problems(store)
        report = {
            "ok": not found,
            "problems": found,
            "descriptive_only": audit_labels(store)["uncertified"],
        }
        print(json.dumps(report, indent=2))
        return 1 if found else 0
    cert, measurements = certify_leakage(options.workers)
    store = certificates.Store([cert, certify_asof(), certify_reconciliation()])
    store.save(STORE_PATH)
    MEASUREMENTS_PATH.write_text(
        json.dumps(measurements, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(measurements, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
