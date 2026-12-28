"""Measured gates for the causal identification methods.

Every floor below is fixed in this file before the first run and is not
retuned: a gate that misses is filed as measured and `passed` is false, so
that method is descriptive and cannot count toward a `confirmed` claim.
Certification seeds are `0 .. replicates - 1`; development looks use seeds
from `DEV_SEED_BASE`, which never overlap.

Every rate is decided by its one-sided exact (Clopper-Pearson) bound at
`alpha` of `acceptance.toml`, against a variable of that file: a coverage
passes when its lower bound is at least `interval_coverage_min` (0.93); a
power or a flag recall when its lower bound is at least `causal_power_min`
(0.80); a selection rate when its lower bound is at least
`causal_selection_min` (0.98); a size, false flag, false refusal or false
confirmation when its upper bound is at most `causal_false_alarm_max`
(0.05); a falsification false alarm when its upper bound is at most
`falsification_alarm_max` (0.01, the battery's own level). Below, "lower"
and "upper" are these bounds, and `R` is the replicate count each gate
runs (`RUNNERS`), which is also its recorded seed range.

All worlds are simulated (`f10_generators`), including their covariates;
real-covariate worlds, the NSW and STAR gold standards, the frozen
`rdrobust`/`sensemakr`/`EValue`/`did`/`HonestDiD` reference outputs and the
outside-party replication need data or tools this repository does not have
(`NOT_MEASURED`). Real data may violate every assumption made here.

Gates (`R` is the replicate count):

* selector: 200 charters with no eligible strategy are all refused and 200
  eligible charters are none refused; lower bound of each `>= 0.98`.
* coverage_aipw: 95 percent interval for ATE and ATT (linear learners, `R =
  2000`) and ATE with boosted learners on a nonlinear surface
  (`BOOSTED_REPLICATES = 500`); lower bound of coverage `>= 0.93` and mean
  (estimate - truth) / se within `0.1` of zero, in every world.
* coverage_randomized, coverage_did (one group and staggered), coverage_rd:
  lower bound `>= 0.93` (`R = 2000`, staggered DiD `STAGGERED_REPLICATES =
  1000`); the mean standardised error within `0.1` for DiD and RD.
* coverage_iv: headline set coverage lower bound `>= 0.93` with a strong
  instrument (`R = 2000`); the standardised-error criterion does not apply
  to IV.
* iv_strength: in a weak-instrument world (`R = 2000`) the headline set
  (Anderson-Rubin when `F < 10`) has coverage lower bound `>= 0.93`, the
  weak flag has recall lower bound `>= 0.8`, and in a strong world the
  flag's false rate has upper bound `<= 0.05`.
* size_synth: with no effect, the share of placebo-in-space rejections at
  `p <= 0.05` has upper bound `<= 0.05` (`R = 500`); power at an effect of 3
  is filed over `SYNTH_POWER_REPLICATES = 60` runs.
* overlap: the overlap gate (`aipw.Overlap.report`) refuses valid overlap
  (minimum propensity 0.5 and 0.1) with upper bound `<= 0.05` in each
  setting and flags the two worst settings (0.02 and 0.005) with recall
  lower bound `>= 0.8` (`R = 2000` per setting); coverage and effective
  sample size are reported as curves, not gated.
* battery_nco, battery_pretrend, density_rd, battery_rd: false-alarm rate
  with no violation (`R = 2000`) has upper bound `<= 0.01`; and a smallest
  planted violation `delta_min` with power lower bound `>= 0.8` exists in
  the tested grid (`POWER_REPLICATES = 500` per size). The full power curve
  is stored. A battery whose false-alarm rate equals its level 0.01 cannot
  meet this ceiling.
* sensitivity_bound: a hidden confounder planted at half the strength of the
  strongest observed covariate (inside the benchmark) is covered by the
  benchmarked interval with lower bound `>= 0.93` (`R = 1000`); the same at
  the boundary and at twice the benchmark are reported, not gated.
* sensitivity_did: with a linear differential trend, the relative-magnitudes
  interval at `M = 1` covers the truth with lower bound `>= 0.93` (`R =
  500`); `M = 0` is reported.
* false_confirm: through `Identification.identify` with every gate marked
  certified and a declared DAG, the share of runs that reach `confirmed`
  when a hidden confounder is shared with the negative control (`R = 300`)
  has upper bound `<= 0.05`. The unshared-confounder blind spot and the
  clean world are reported, not gated.

Amendment 2026-11-19. The first certificates compared point estimates
with `level + 2 sqrt(level (1 - level) / R)` (size_synth, the four alarm
gates), compared point estimates with 0.05 (iv_strength, overlap,
false_confirm) or used two-sided Wilson 95 percent bounds, and several
gates ran fewer replicates than stated here and recorded the stated range
(size_synth 125 of 500, battery_rd 1000 of 2000, sensitivity_bound 500 of
1000, sensitivity_did 125 of 500, false_confirm 300 recorded as 1800). The
rules are now the exact bounds above and every gate runs and records `R`;
the worlds, floors, ceilings and seeds are unchanged, and each result is
filed whichever way it falls.

    python -m benchmarks.qualification.f10_certify --write
    python -m benchmarks.qualification.f10_certify --check
"""

import argparse
import json
import math
import sys
from typing import Any

import numpy
import pandas

from benchmarks import acceptance
from benchmarks.qualification import f10_generators
import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.detectors import hashing
from scmle.assurance.ledger import budget
from scmle.causal.identification import aipw
from scmle.causal.identification import battery
from scmle.causal.identification import certified
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import rd
from scmle.causal.identification import select
from scmle.causal.identification import sensitivity
from scmle.causal.identification import synth
from scmle.causal.identification.run import analysis
import scmle.certificates
from scmle.evaluation import coverage

STORE_PATH = scmle.certificates.DIRECTORY / "f10_certificates.json"
DEV_SEED_BASE = 10_000
# level of the falsification battery the alarm gates run
ALPHA_FALSIFY = 0.01
LEVEL = 0.95
VARIABLES = acceptance.load()
# one-sided error rate of every verdict below
ALPHA = VARIABLES["alpha"].value
COVERAGE = acceptance.floor("interval_coverage_min", VARIABLES)
# power at the smallest planted violation, and a flag's recall
POWER = acceptance.floor("causal_power_min", VARIABLES)
SELECTION = acceptance.floor("causal_selection_min", VARIABLES)
# false flags, false refusals and false confirmations
FALSE_ALARM = acceptance.ceiling("causal_false_alarm_max", VARIABLES)
# false alarms of the falsification battery with no violation (a size gate)
FALSIFY = acceptance.sized(ALPHA_FALSIFY, VARIABLES)
# largest mean standardised error that still counts as centred
MEAN_Z_TOLERANCE = 0.1
# level of the placebo-in-space test of the synthetic control
SYNTH_LEVEL = 0.05
# size of the placebo-in-space test (a size gate)
SYNTH_SIZE = acceptance.sized(SYNTH_LEVEL, VARIABLES)
# replicates of the boosted AIPW world, the staggered DiD world, each
# planted size of an alarm gate and the filed synthetic-control power
BOOSTED_REPLICATES = 500
STAGGERED_REPLICATES = 1000
POWER_REPLICATES = 500
SYNTH_POWER_REPLICATES = 60
# effect planted in the backdoor and randomized worlds
AIPW_TRUE_EFFECT = 2.0
# effect planted in the panel worlds
DID_TRUE_EFFECT = 1.5
GATES = (
    "selector",
    "coverage_aipw",
    "coverage_randomized",
    "coverage_did",
    "coverage_iv",
    "coverage_rd",
    "size_synth",
    "iv_strength",
    "overlap",
    "battery_nco",
    "battery_pretrend",
    "density_rd",
    "battery_rd",
    "sensitivity_bound",
    "sensitivity_did",
    "false_confirm",
)
ALARM_GATES = ("battery_nco", "battery_pretrend", "density_rd", "battery_rd")
# minimum propensities where overlap is valid, and where it is poor
VALID_OVERLAP = ("0.5", "0.1")
POOR_OVERLAP = ("0.02", "0.005")
NOT_MEASURED = (
    "real-covariate worlds (plan A3: planted effect on real X)",
    "NSW with CPS/PSID comparison groups and Tennessee STAR",
    "ACIC and IHDP generators",
    "frozen reference outputs: rdrobust, sensemakr, EValue, did, HonestDiD",
    "outside-party replication of the gold-standard table",
    "battery_iv: no falsification test for a just-identified instrument",
    "battery_synth: placebo-in-space is the inference itself",
    "bit-identical reports on Python 3.11 and 3.14",
)


def stream(base: int, index: int, which: int = 0) -> numpy.random.Generator:
    """Independent random stream for one replicate.

    Args:
        base: Seed offset of the run (0 for certification).
        index: Replicate number.
        which: Distinguishes the streams drawn within one replicate.

    Returns:
        A generator seeded with `[base + index, which]`.
    """
    return numpy.random.default_rng([base + index, which])


def rate(hits: int, n: int) -> dict[str, Any]:
    """A proportion with its one-sided exact bounds at `ALPHA`.

    Args:
        hits: Number of successes.
        n: Number of trials.

    Returns:
        The counts, their ratio under `rate` and, under `exact`, the
        one-sided Clopper-Pearson lower and upper bounds at `ALPHA` (the
        two-sided interval at `1 - 2 ALPHA`).
    """
    low, high = coverage.Binomial(covered=hits, rows=n).interval(
        level=1 - 2 * ALPHA
    )
    return {
        "hits": int(hits),
        "n": int(n),
        "rate": hits / n,
        "exact": [low, high],
    }


def meets(
    rule: acceptance.Ceiling | acceptance.Floor, row: dict[str, Any]
) -> bool:
    """Whether a rate row meets a rule at `ALPHA`.

    Args:
        rule: The ceiling or floor.
        row: A row from `rate`.

    Returns:
        True when the row's exact bound at `ALPHA` is on the passing side.
    """
    return rule.passes(row["hits"], row["n"], ALPHA)


def coverage_row(
    covered: list[bool], z: list[float] | None = None
) -> dict[str, Any]:
    """Coverage with its interval and the mean standardised error.

    Args:
        covered: Whether each replicate's interval covered the truth.
        z: Standardised error `(estimate - truth) / se` of each replicate,
            or None when it does not apply; non-finite values are skipped.

    Returns:
        The `rate` row plus `meets_floor` (lower bound at least the
        `COVERAGE` floor) and, when `z` is given, `mean_z` and whether it is
        within 0.1 of zero.
    """
    row = rate(sum(covered), len(covered))
    row["meets_floor"] = meets(COVERAGE, row)
    if z is not None:
        arr = numpy.array([v for v in z if math.isfinite(v)])
        row["mean_z"] = float(arr.mean())
        row["z_within_0.1"] = bool(abs(arr.mean()) <= MEAN_Z_TOLERANCE)
    return row


def passes(row: dict[str, Any]) -> bool:
    """Whether a coverage row meets its floors.

    Args:
        row: A row from `coverage_row`.

    Returns:
        True if the coverage floor is met by the row's counts and, when
        present, the mean standardised error is within 0.1.
    """
    centred = "mean_z" not in row or abs(row["mean_z"]) <= MEAN_Z_TOLERANCE
    return bool(meets(COVERAGE, row) and centred)


def power_curve(
    grid: list[float], hits: dict[float, tuple[int, int]]
) -> dict[str, Any]:
    """Power by planted size and the smallest size meeting the power floor.

    Args:
        grid: Planted sizes; 0 is the no-violation world.
        hits: Mapping of each size to (flagged, replicates).

    Returns:
        The curve (a `rate` row per size) and `delta_min`, the smallest
        positive size whose lower bound meets the `POWER` floor (None if
        none).
    """
    curve = {}
    delta_min = None
    for delta in grid:
        h, n = hits[delta]
        row = rate(h, n)
        curve[str(delta)] = row
        if delta > 0 and delta_min is None and meets(POWER, row):
            delta_min = delta
    return {"curve": curve, "delta_min": delta_min}


def alarm_gate(
    detect: Any, grid: list[float], replicates: int, base: int
) -> dict[str, Any]:
    """False-alarm rate at 0 and power over the grid for one detector.

    `detect(delta, rng_x, rng_c)` returns True when the test flags.

    Args:
        detect: The detector, called with the planted size and two
            generators (exploration and confirmation).
        grid: Planted sizes, including 0.
        replicates: Replicates at size 0; other sizes use
            `POWER_REPLICATES` (at most `replicates`).
        base: Seed offset.

    Returns:
        The battery level, the false-alarm rate and its ceiling, the power
        curve, `delta_min` and `passed` (false alarms within the ceiling and
        some size reaching the power floor).
    """
    hits: dict[float, tuple[int, int]] = {}
    for delta in grid:
        runs = replicates if delta == 0 else min(POWER_REPLICATES, replicates)
        flagged = sum(
            bool(detect(delta, stream(base, i, 0), stream(base, i, 1)))
            for i in range(runs)
        )
        hits[delta] = (flagged, runs)
    result = {
        "alpha_falsify": ALPHA_FALSIFY,
        "false_alarm": rate(*hits[0.0]),
        "false_alarm_ceiling": FALSIFY.bound,
        **power_curve(grid, hits),
    }
    result["passed"] = alarm_verdict(result)
    return result


def alarm_verdict(result: dict[str, Any]) -> bool:
    """Whether an alarm gate passes, from its stored counts.

    Args:
        result: An `alarm_gate` result.

    Returns:
        True when the false-alarm rate meets `FALSIFY` and some planted size
        meets the `POWER` floor.
    """
    curve = result["curve"]
    reached = [
        float(k)
        for k, row in curve.items()
        if float(k) > 0 and meets(POWER, row)
    ]
    return bool(meets(FALSIFY, result["false_alarm"]) and reached)


# ---------------------------------------------------------------- selector
def gate_selector(replicates: int, base: int = 0) -> dict[str, Any]:
    """Refusal and non-refusal over generated charters.

    Args:
        replicates: Number of charters of each kind.
        base: Seed offset (0 for certification).

    Returns:
        The refusal rate when no strategy is eligible, the acceptance rate
        when one is, and `passed`.
    """
    covariates = "unconfoundedness_given:x0,x1"
    fields: dict[str, Any] = {
        "unit": "id",
        "time": "week",
        "adoption": "first",
        "instrument": "z",
        "running_variable": "r",
        "cutoff": 0.0,
    }
    names = list(select.STRATEGIES)

    def build(rng: numpy.random.Generator, eligible: bool) -> causal.Question:
        """A charter for a random strategy, made ineligible when asked.

        Args:
            rng: Random generator.
            eligible: Whether to keep every assumption and design field.

        Returns:
            The causal specification; when not eligible, one assumption word or
            one design field is dropped at random.
        """
        name = names[int(rng.integers(len(names)))]
        strategy = select.STRATEGIES[name]
        words = [
            covariates if w == "unconfoundedness_given" else w
            for w in strategy.assumptions
        ]
        kept = {k: v for k, v in fields.items() if k in strategy.design}
        if not eligible:
            pool = [(i, "") for i in range(len(words))] + [
                (-1, d) for d in strategy.design
            ]
            index, field = pool[int(rng.integers(len(pool)))]
            if index >= 0:
                words.pop(index)
            else:
                kept.pop(field)
        return causal.Question(
            treatment="t",
            outcome="y",
            estimand=strategy.estimands[0],
            assumptions=tuple(words),
            strategies=(name,),
            **kept,
        )

    refused = sum(
        select.Plan.select(build(stream(base, i), eligible=False)).status
        == select.NOT_IDENTIFIED
        for i in range(replicates)
    )
    kept_ok = sum(
        select.Plan.select(build(stream(base, i, 1), eligible=True)).status
        == select.IDENTIFIED
        for i in range(replicates)
    )
    result: dict[str, Any] = {
        "replicates": replicates,
        "refuses_when_none_eligible": rate(refused, replicates),
        "accepts_when_eligible": rate(kept_ok, replicates),
    }
    result["passed"] = verdict("selector", result)
    return result


# ---------------------------------------------------------------- coverage
def aipw_world(
    name: str,
    estimand: str,
    learner: str,
    nonlinear: bool,
    runs: int,
    base: int,
) -> tuple[str, dict[str, Any]]:
    """Coverage of one AIPW configuration.

    Args:
        name: Label of the configuration.
        estimand: `ATE` or `ATT`.
        learner: Nuisance learner, `linear` or `boosted`.
        nonlinear: Whether the outcome surface is nonlinear.
        runs: Number of replicates.
        base: Seed offset.

    Returns:
        The label and the coverage row of the 95 percent interval for the
        true effect 2.0.
    """
    covered, z = [], []
    cols = tuple(f"x{j}" for j in range(f10_generators.COVARIATES))
    for i in range(runs):
        x = f10_generators.backdoor(
            stream(base, i, 0), 1000, nonlinear=nonlinear
        )
        c = f10_generators.backdoor(
            stream(base, i, 1), 1500, nonlinear=nonlinear
        )
        nuisances = aipw.Nuisances.fit(x, cols, "t", "y", i, learner)
        out = nuisances.estimate(c, "t", "y", estimand, LEVEL)
        covered.append(out.low <= AIPW_TRUE_EFFECT <= out.high)
        z.append((out.estimate - AIPW_TRUE_EFFECT) / out.se)
    return name, coverage_row(covered, z)


def gate_coverage_aipw(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the AIPW interval in three worlds.

    Args:
        replicates: Replicates for the linear worlds; the boosted world
            uses `BOOSTED_REPLICATES` (at most `replicates`).
        base: Seed offset (0 for certification).

    Returns:
        The coverage row of each world and `passed`.
    """
    boosted = min(BOOSTED_REPLICATES, replicates)
    rows = dict(
        [
            aipw_world(
                "linear_ate",
                "ATE",
                "linear",
                nonlinear=False,
                runs=replicates,
                base=base,
            ),
            aipw_world(
                "linear_att",
                "ATT",
                "linear",
                nonlinear=False,
                runs=replicates,
                base=base,
            ),
            aipw_world(
                "boosted_ate",
                "ATE",
                "boosted",
                nonlinear=True,
                runs=boosted,
                base=base,
            ),
        ]
    )
    result: dict[str, Any] = {"worlds": rows}
    result["passed"] = verdict("coverage_aipw", result)
    return result


def gate_coverage_randomized(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the difference in means.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The coverage row and `passed`.
    """
    covered = []
    for i in range(replicates):
        frame = f10_generators.randomized(stream(base, i), 800)
        out = aipw.Difference.contrast(frame, "t", "y", LEVEL)
        covered.append(out.low <= AIPW_TRUE_EFFECT <= out.high)
    result: dict[str, Any] = {"coverage": coverage_row(covered)}
    result["passed"] = verdict("coverage_randomized", result)
    return result


def gate_coverage_did(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the group-time ATT, one group and staggered.

    Args:
        replicates: Replicates for the single-group world; the staggered
            world uses `STAGGERED_REPLICATES` (at most `replicates`).
        base: Seed offset (0 for certification).

    Returns:
        The coverage row of each world and `passed`.
    """
    rows = {}
    for name, second, runs in (
        ("single_group", False, replicates),
        ("staggered", True, min(STAGGERED_REPLICATES, replicates)),
    ):
        covered, z = [], []
        for i in range(runs):
            frame = f10_generators.panel(
                stream(base, i), 100, 100, second_group=second
            )
            out = did.Estimate.fit(frame, "id", "t", "g", "y", LEVEL)
            covered.append(out.low <= DID_TRUE_EFFECT <= out.high)
            z.append((out.estimate - DID_TRUE_EFFECT) / out.se)
        rows[name] = coverage_row(covered, z)
    result: dict[str, Any] = {"worlds": rows}
    result["passed"] = verdict("coverage_did", result)
    return result


def gate_coverage_iv(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the headline set with a strong instrument.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The coverage row, the number of weak-instrument flags and `passed`.
    """
    covered = []
    weak = 0
    for i in range(replicates):
        out = iv.Estimate.fit(
            f10_generators.iv(stream(base, i), 500, 1.0), "d", "y", "z"
        )
        covered.append(not out.region().excludes(2.0))
        weak += out.weak
    result: dict[str, Any] = {
        "coverage": coverage_row(covered),
        "weak_flags": weak,
    }
    result["passed"] = verdict("coverage_iv", result)
    return result


def gate_coverage_rd(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the bias-corrected interval.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The coverage row and `passed`.
    """
    covered, z = [], []
    for i in range(replicates):
        out = rd.Estimate.fit(
            f10_generators.discontinuity(stream(base, i), 1500), "x", "y", 0.0
        )
        covered.append(out.low <= 1.0 <= out.high)
        z.append((out.corrected - 1.0) / out.se)
    result: dict[str, Any] = {"coverage": coverage_row(covered, z)}
    result["passed"] = verdict("coverage_rd", result)
    return result


def gate_iv_strength(replicates: int, base: int = 0) -> dict[str, Any]:
    """Weak-instrument handling: AR coverage, flag recall, false flags.

    Args:
        replicates: Number of replicates in each world.
        base: Seed offset (0 for certification).

    Returns:
        The headline coverage and weak-flag recall in the weak world, the
        false weak flags in the strong world and `passed`.
    """
    covered, flagged = [], 0
    for i in range(replicates):
        out = iv.Estimate.fit(
            f10_generators.iv(stream(base, i), 300, 0.08), "d", "y", "z"
        )
        covered.append(not out.region().excludes(2.0))
        flagged += out.weak
    strong = sum(
        iv.Estimate.fit(
            f10_generators.iv(stream(base, i, 1), 500, 1.0), "d", "y", "z"
        ).weak
        for i in range(replicates)
    )
    result: dict[str, Any] = {
        "weak_world_headline_coverage": coverage_row(covered),
        "weak_flag_recall": rate(flagged, replicates),
        "strong_world_false_weak": rate(strong, replicates),
    }
    result["passed"] = verdict("iv_strength", result)
    return result


def gate_size_synth(replicates: int, base: int = 0) -> dict[str, Any]:
    """Rejection rate of placebo-in-space with no effect.

    Args:
        replicates: Number of replicates with no effect.
        base: Seed offset (0 for certification).

    Returns:
        The size with its ceiling, the power at an effect of 3 over
        `SYNTH_POWER_REPLICATES` replicates and `passed`.
    """
    runs = replicates
    rejected = 0
    for i in range(runs):
        frame = f10_generators.synthetic(stream(base, i), tau=0.0)
        out = synth.Estimate.fit(frame, "u", "t", "y", 0, 12)
        rejected += out.p_value <= SYNTH_LEVEL
    power_runs = min(SYNTH_POWER_REPLICATES, replicates)
    detected = sum(
        synth.Estimate.fit(
            f10_generators.synthetic(stream(base, i, 1), tau=3.0),
            "u",
            "t",
            "y",
            0,
            12,
        ).p_value
        <= SYNTH_LEVEL
        for i in range(power_runs)
    )
    result: dict[str, Any] = {
        "replicates": runs,
        "size": rate(int(rejected), runs),
        "size_ceiling": SYNTH_SIZE.bound,
        "power_at_effect_3": rate(int(detected), power_runs),
    }
    result["passed"] = verdict("size_synth", result)
    return result


def gate_overlap(replicates: int, base: int = 0) -> dict[str, Any]:
    """False refusals, recall and coverage curves over planted overlap.

    Args:
        replicates: Number of replicates per setting.
        base: Seed offset (0 for certification).

    Returns:
        Per minimum propensity the gate-fire rate, coverage, mean estimated
        minimum propensity and effective sample size share; the worst false
        refusal upper bound and worst recall lower bound; and `passed`.
    """
    runs = replicates
    cols = tuple(f"x{j}" for j in range(f10_generators.COVARIATES))
    curves: dict[str, dict[str, Any]] = {}
    for p_min in (float(k) for k in (*VALID_OVERLAP, *POOR_OVERLAP)):
        flagged, covered, ess, lowest = 0, [], [], []
        for i in range(runs):
            x = f10_generators.backdoor(stream(base, i, 0), 1000, p_min=p_min)
            c = f10_generators.backdoor(stream(base, i, 1), 1500, p_min=p_min)
            nuisances = aipw.Nuisances.fit(x, cols, "t", "y", i)
            e = nuisances.predict(x)[0]
            t = x["t"].to_numpy()
            report = aipw.Overlap(e=e, t=t).report()
            flagged += not report["passed"]
            lowest.append(report["min_propensity"])
            out = nuisances.estimate(c, "t", "y", "ATE", LEVEL)
            covered.append(out.low <= AIPW_TRUE_EFFECT <= out.high)
            ess.append(out.overlap["ess_treated"] / out.n)
        curves[str(p_min)] = {
            "gate_fires": rate(flagged, runs),
            "coverage_when_untrimmed": rate(sum(covered), runs),
            "mean_min_estimated_propensity": float(numpy.mean(lowest)),
            "mean_ess_treated_over_n": float(numpy.mean(ess)),
        }
    valid = [curves[k]["gate_fires"] for k in VALID_OVERLAP]
    bad = [curves[k]["gate_fires"] for k in POOR_OVERLAP]
    result: dict[str, Any] = {
        "replicates": runs,
        "eps": aipw.OVERLAP_EPS,
        "share_gate": aipw.OVERLAP_SHARE,
        "curves": curves,
        "false_refuse_upper_worst": max(v["exact"][1] for v in valid),
        "recall_lower_worst": min(v["exact"][0] for v in bad),
    }
    result["passed"] = verdict("overlap", result)
    return result


# ----------------------------------------------------------------- battery
def gate_battery_nco(replicates: int, base: int = 0) -> dict[str, Any]:
    """Negative-control outcome against a shared hidden confounder.

    Args:
        replicates: Replicates at the no-violation size.
        base: Seed offset (0 for certification).

    Returns:
        The `alarm_gate` result over confounder strengths 0 to 0.8.
    """
    cols = tuple(f"x{j}" for j in range(f10_generators.COVARIATES))

    def detect(delta: float, rx: Any, rc: Any) -> bool:
        """Whether the negative-control test flags a world.

        Args:
            delta: Strength of the shared hidden confounder.
            rx: Generator for the exploration sample.
            rc: Generator for the confirmation sample.

        Returns:
            True if the falsification battery on the negative-control outcome
            fails.
        """
        x = f10_generators.backdoor(
            rx, 1000, hidden_d=delta, hidden_y=delta, hidden_nco=delta
        )
        c = f10_generators.backdoor(
            rc, 3000, hidden_d=delta, hidden_y=delta, hidden_nco=delta
        )
        nuisances = aipw.Nuisances.fit(x, cols, "t", "nco")
        out = nuisances.estimate(c, "t", "nco", "ATE", LEVEL)
        test = battery.Test.wald(
            "nco", "negative_outcome", out.estimate, out.se
        )
        return not battery.Battery.correct([test], ALPHA_FALSIFY).passed

    return alarm_gate(detect, [0.0, 0.1, 0.2, 0.3, 0.5, 0.8], replicates, base)


def gate_battery_pretrend(replicates: int, base: int = 0) -> dict[str, Any]:
    """Pre-period Wald test against a differential linear trend.

    Args:
        replicates: Replicates at the no-violation size.
        base: Seed offset (0 for certification).

    Returns:
        The `alarm_gate` result over trends 0 to 0.3 per period.
    """

    def detect(delta: float, rx: Any, rc: Any) -> bool:  # noqa: ARG001 -- alarm_gate calls detect(delta, rng_x, rng_c)
        """Whether the pre-trend test flags a world.

        Args:
            delta: Differential linear trend per period.
            rx: Generator for the panel.
            rc: Unused.

        Returns:
            True if the falsification battery on the pre-trend p-value fails.
        """
        frame = f10_generators.panel(rx, 150, 150, drift=delta)
        out = did.Estimate.fit(frame, "id", "t", "g", "y")
        test = battery.Test(
            name="pretrend", kind="placebo", p_value=float(out.pretrend or 1.0)
        )
        return not battery.Battery.correct([test], ALPHA_FALSIFY).passed

    return alarm_gate(
        detect, [0.0, 0.05, 0.1, 0.15, 0.2, 0.3], replicates, base
    )


def gate_density_rd(replicates: int, base: int = 0) -> dict[str, Any]:
    """Binomial density check against sorting across the cutoff.

    Args:
        replicates: Replicates at the no-violation size.
        base: Seed offset (0 for certification).

    Returns:
        The `alarm_gate` result over sorting shares 0 to 0.7.
    """

    def detect(delta: float, rx: Any, rc: Any) -> bool:  # noqa: ARG001 -- alarm_gate calls detect(delta, rng_x, rng_c)
        """Whether the density check flags a world.

        Args:
            delta: Share of units just below the cutoff that move above it.
            rx: Generator for the world.
            rc: Unused.

        Returns:
            True if the density p-value is below `ALPHA_FALSIFY`.
        """
        out = rd.Estimate.fit(
            f10_generators.discontinuity(rx, 1500, sorting=delta), "x", "y", 0.0
        )
        return out.density < ALPHA_FALSIFY

    return alarm_gate(detect, [0.0, 0.1, 0.2, 0.3, 0.5, 0.7], replicates, base)


def gate_battery_rd(replicates: int, base: int = 0) -> dict[str, Any]:
    """Placebo cutoffs and covariate balance against a covariate jump.

    Args:
        replicates: Replicates at the no-violation size.
        base: Seed offset (0 for certification).

    Returns:
        The `alarm_gate` result over covariate jumps 0 to 0.5.
    """

    def detect(delta: float, rx: Any, rc: Any) -> bool:  # noqa: ARG001 -- alarm_gate calls detect(delta, rng_x, rng_c)
        """Whether the placebo and balance tests flag a world.

        Args:
            delta: Jump of the predetermined covariate at the cutoff.
            rx: Generator for the world.
            rc: Unused.

        Returns:
            True if the falsification battery over the placebo cutoffs and the
            covariate balance fails.
        """
        out = rd.Estimate.fit(
            f10_generators.discontinuity(rx, 1500, jump=delta),
            "x",
            "y",
            0.0,
            covariates=("z",),
        )
        tests = [
            battery.Test(
                name=f"placebo:{k}", kind="placebo", p_value=float(v["p"])
            )
            for k, v in out.placebos.items()
        ] + [
            battery.Test(
                name=f"balance:{k}",
                kind="negative_outcome",
                p_value=float(v["p"]),
            )
            for k, v in out.balance.items()
        ]
        return not battery.Battery.correct(tests, ALPHA_FALSIFY).passed

    return alarm_gate(detect, [0.0, 0.05, 0.1, 0.2, 0.3, 0.5], replicates, base)


# ------------------------------------------------------------- sensitivity
def sensitivity_world(
    rng: numpy.random.Generator, n: int, multiple: float
) -> pandas.DataFrame:
    """Hidden `u` at `multiple` times the strongest covariate's strength.

    Args:
        rng: Random generator.
        n: Number of rows.
        multiple: Strength of the hidden confounder relative to the
            strongest observed covariate.

    Returns:
        A frame with covariates `x0`..`x2`, treatment `d` and outcome `y`
        (true effect 1.0).
    """
    x = rng.standard_normal((n, 3))
    u = rng.standard_normal(n)
    d = (
        0.5 * x[:, 0]
        + 0.2 * x[:, 1]
        + 0.5 * multiple * u
        + rng.standard_normal(n)
    )
    y = (
        1.0 * d
        + 1.0 * x[:, 0]
        + 0.4 * x[:, 1]
        + 1.0 * multiple * u
        + rng.standard_normal(n)
    )
    return pandas.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "d": d, "y": y}
    )


def gate_sensitivity_bound(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the benchmarked interval inside, at and beyond the bound.

    Args:
        replicates: Number of replicates in each world.
        base: Seed offset (0 for certification).

    Returns:
        For hidden confounders at half, once and twice the benchmark, the
        coverage and the share of runs where the claim still holds, and
        `passed` (the inside-the-benchmark coverage floor).
    """
    runs = replicates
    rows = {}
    for name, multiple in (
        ("inside_half", 0.5),
        ("boundary", 1.0),
        ("beyond_2x", 2.0),
    ):
        covered, holds = [], 0
        for i in range(runs):
            frame = sensitivity_world(stream(base, i), 1500, multiple)
            report = sensitivity.Sensitivity.assess(
                frame, "d", "y", ("x0", "x1", "x2"), "strongest_observed", 1.0
            )
            covered.append(report.low <= 1.0 <= report.high)
            holds += report.holds
        rows[name] = {
            "coverage": rate(sum(covered), runs),
            "claim_still_holds": rate(holds, runs),
        }
    result: dict[str, Any] = {"replicates": runs, "worlds": rows}
    result["passed"] = verdict("sensitivity_bound", result)
    return result


def gate_sensitivity_did(replicates: int, base: int = 0) -> dict[str, Any]:
    """Coverage of the relative-magnitudes interval under a linear trend.

    Args:
        replicates: Number of replicates.
        base: Seed offset (0 for certification).

    Returns:
        The coverage rows of the sensitivity interval at M = 1 and of the
        plain interval, the drift and `passed`.
    """
    runs = replicates
    covered_m1, covered_m0 = [], []
    for i in range(runs):
        frame = f10_generators.panel(stream(base, i), 150, 150, drift=0.1)
        out = did.Estimate.fit(frame, "id", "t", "g", "y")
        low, high = out.sensitivity(1.0)
        covered_m1.append(low <= DID_TRUE_EFFECT <= high)
        covered_m0.append(out.low <= DID_TRUE_EFFECT <= out.high)
    result: dict[str, Any] = {
        "replicates": runs,
        "drift_per_period": 0.1,
        "m1_coverage": coverage_row(covered_m1),
        "m0_coverage": rate(sum(covered_m0), runs),
    }
    result["passed"] = verdict("sensitivity_did", result)
    return result


# ------------------------------------------------------------ false confirm
def confirm_world(kind: str, runs: int, base: int) -> dict[str, Any]:
    """Share of end-to-end runs that reach `confirmed` in one world.

    Args:
        kind: `shared_confounder`, `unshared_confounder` or `clean`.
        runs: Number of end-to-end runs.
        base: Seed offset.

    Returns:
        The rate of runs whose claim tier is `confirmed` and of those whose
        tier is `attested`.
    """
    knobs: dict[str, Any] = {
        "shared_confounder": {"hidden_d": 0.8, "hidden_y": 0.8},
        "unshared_confounder": {
            "hidden_d": 0.8,
            "hidden_y": 0.8,
            "hidden_nco": 0.0,
        },
        "clean": {},
    }[kind]
    graph = scmle.assurance.admissibility.dag.Dag.build(
        source="certificate",
        edges=(
            *(
                e
                for j in range(f10_generators.COVARIATES)
                for e in ((f"x{j}", "t"), (f"x{j}", "y"), (f"x{j}", "nco"))
            ),
            ("t", "y"),
        ),
    )
    columns = ",".join(f"x{j}" for j in range(f10_generators.COVARIATES))
    spec = causal.Question(
        treatment="t",
        outcome="y",
        estimand="ATE",
        assumptions=(
            f"unconfoundedness_given:{columns}",
            "positivity",
            "no_interference",
        ),
        strategies=("backdoor_aipw",),
        controls=(causal.Control(kind="outcome", variable="nco"),),
        strata=("region",),
        sensitivity=causal.Confounding(
            benchmark="strongest_observed", strength=0.2
        ),
    )
    named = dict.fromkeys(spec.assumptions, "certificate harness, 2026-11-04")
    error_budget = budget.Alpha.create(0.05, 0.1)
    confirmed = tiers_attested = 0
    for i in range(runs):
        x = f10_generators.backdoor(stream(base, i, 0), 1200, **knobs)
        c = f10_generators.backdoor(stream(base, i, 1), 3000, **knobs)
        out = analysis.Identification(
            spec=spec, x=x, budget=error_budget, dag=graph, seed=i
        ).identify(c, attestors=named, certified=GATES_FOR_RUN)
        tier = out.documents["causal_claims.json"]["tier"]
        confirmed += tier == "confirmed"
        tiers_attested += tier == "attested"
    return {
        "confirmed": rate(confirmed, runs),
        "attested": rate(tiers_attested, runs),
    }


GATES_FOR_RUN = tuple(
    g for g in GATES if g not in ("selector", "false_confirm")
)


def gate_false_confirm(replicates: int, base: int = 0) -> dict[str, Any]:
    """The tier rule end to end against shared and unshared confounding.

    Args:
        replicates: Number of runs in each world.
        base: Seed offset (0 for certification).

    Returns:
        The confirmation rates in the three worlds, a note and `passed`
        (the upper bound of shared-confounder confirmation within the
        `FALSE_ALARM` ceiling).
    """
    runs = replicates
    rows = {
        kind: confirm_world(kind, runs, base)
        for kind in ("shared_confounder", "unshared_confounder", "clean")
    }
    result: dict[str, Any] = {
        "replicates": runs,
        "worlds": rows,
        "note": (
            "all other gates were marked certified for this run; the "
            "unshared-confounder row is the known blind spot"
        ),
    }
    result["passed"] = verdict("false_confirm", result)
    return result


def checks() -> dict[str, tuple[tuple[Any, tuple[str, ...]], ...]]:
    """The rules of every gate but the alarm gates, by where their rows sit.

    Returns:
        Gate name to its checks: a rule (None for a coverage row, decided
        by `passes`) and the keys that lead from the gate's entry to the
        row it decides.
    """
    aipw_worlds = ("linear_ate", "linear_att", "boosted_ate")
    return {
        "selector": (
            (SELECTION, ("refuses_when_none_eligible",)),
            (SELECTION, ("accepts_when_eligible",)),
        ),
        "coverage_aipw": tuple((None, ("worlds", w)) for w in aipw_worlds),
        "coverage_randomized": ((None, ("coverage",)),),
        "coverage_did": (
            (None, ("worlds", "single_group")),
            (None, ("worlds", "staggered")),
        ),
        "coverage_iv": ((None, ("coverage",)),),
        "coverage_rd": ((None, ("coverage",)),),
        "size_synth": ((SYNTH_SIZE, ("size",)),),
        "iv_strength": (
            (None, ("weak_world_headline_coverage",)),
            (POWER, ("weak_flag_recall",)),
            (FALSE_ALARM, ("strong_world_false_weak",)),
        ),
        "overlap": (
            *(
                (FALSE_ALARM, ("curves", k, "gate_fires"))
                for k in VALID_OVERLAP
            ),
            *((POWER, ("curves", k, "gate_fires")) for k in POOR_OVERLAP),
        ),
        "sensitivity_bound": (
            (COVERAGE, ("worlds", "inside_half", "coverage")),
        ),
        "sensitivity_did": ((None, ("m1_coverage",)),),
        "false_confirm": (
            (FALSE_ALARM, ("worlds", "shared_confounder", "confirmed")),
        ),
    }


def verdict(name: str, entry: dict[str, Any]) -> bool:
    """Decides one gate from its counts, as measured or as stored.

    Args:
        name: The gate.
        entry: The gate's measurement (without or with `passed`).

    Returns:
        Whether every rule of the gate is met at `ALPHA`.

    Raises:
        KeyError: For an unknown gate or a missing row.
    """
    if name in ALARM_GATES:
        return alarm_verdict(entry)
    found = []
    for rule, path in checks()[name]:
        row = entry
        for key in path:
            row = row[key]
        found.append(passes(row) if rule is None else meets(rule, row))
    return all(found)


RUNNERS = {
    "selector": (gate_selector, 200),
    "coverage_aipw": (gate_coverage_aipw, 2000),
    "coverage_randomized": (gate_coverage_randomized, 2000),
    "coverage_did": (gate_coverage_did, 2000),
    "coverage_iv": (gate_coverage_iv, 2000),
    "coverage_rd": (gate_coverage_rd, 2000),
    "size_synth": (gate_size_synth, 500),
    "iv_strength": (gate_iv_strength, 2000),
    "overlap": (gate_overlap, 2000),
    "battery_nco": (gate_battery_nco, 2000),
    "battery_pretrend": (gate_battery_pretrend, 2000),
    "density_rd": (gate_density_rd, 2000),
    "battery_rd": (gate_battery_rd, 2000),
    "sensitivity_bound": (gate_sensitivity_bound, 1000),
    "sensitivity_did": (gate_sensitivity_did, 500),
    "false_confirm": (gate_false_confirm, 300),
}


def runner_objects() -> dict[str, list[Any]]:
    """Harness code each gate rests on, besides the package methods.

    Returns:
        Mapping of gate name to the runner, the generators and the shared
        helpers.
    """
    shared = [
        f10_generators,
        alarm_gate,
        alarm_verdict,
        power_curve,
        coverage_row,
        passes,
        rate,
        meets,
        checks,
        verdict,
    ]
    return {name: [entry[0], *shared] for name, entry in RUNNERS.items()}


def terms() -> dict[str, Any]:
    """The rules and replicate counts the certificates are measured under.

    Returns:
        `alpha`, every floor and ceiling, the battery level and every
        replicate count.
    """
    return {
        "alpha": ALPHA,
        "interval_coverage_min": COVERAGE.bound,
        "causal_power_min": POWER.bound,
        "causal_selection_min": SELECTION.bound,
        "causal_false_alarm_max": FALSE_ALARM.bound,
        "size_margin": VARIABLES["size_margin"].value,
        "falsification_ceiling": FALSIFY.bound,
        "synth_size_ceiling": SYNTH_SIZE.bound,
        "alpha_falsify": ALPHA_FALSIFY,
        "mean_z_tolerance": MEAN_Z_TOLERANCE,
        "replicates": {name: runs for name, (ignored, runs) in RUNNERS.items()},
        "boosted_replicates": BOOSTED_REPLICATES,
        "staggered_replicates": STAGGERED_REPLICATES,
        "power_replicates": POWER_REPLICATES,
        "synth_power_replicates": SYNTH_POWER_REPLICATES,
    }


def current_digests() -> dict[str, dict[str, str]]:
    """Method and harness hashes of every gate.

    Returns:
        Mapping of gate name to its `method_hash` and `code_hash`.
    """
    methods = certified.Certificates.checksum()
    harness = runner_objects()
    return {
        name: {
            "method_hash": methods[name],
            "code_hash": hashing.Code(
                objects=(*certified.METHOD_SOURCES[name], *harness[name])
            ).digest(),
        }
        for name in GATES
    }


def certify_all(only: tuple[str, ...] = ()) -> dict[str, Any]:
    """Runs the gates on certification seeds.

    Args:
        only: Names of the gates to run; all when empty.

    Returns:
        The certificate document: version, development seed base, what was
        not measured and, per gate, the measurement with its hashes and seed
        range.
    """
    document: dict[str, Any] = {
        "version": 1,
        "dev_seed_base": DEV_SEED_BASE,
        "not_measured": list(NOT_MEASURED),
        "terms": terms(),
        "gates": {},
    }
    digests = current_digests()
    for name, (runner, runs) in RUNNERS.items():
        if only and name not in only:
            continue
        measured = runner(runs, 0)
        measured.update(digests[name])
        measured["seeds"] = [0, runs]
        document["gates"][name] = measured
        print(name, measured["passed"], file=sys.stderr)
    return document


def load() -> dict[str, Any] | None:
    """The stored certificates, or None.

    Returns:
        The parsed certificate file, or None when it does not exist.
    """
    if not STORE_PATH.exists():
        return None
    stored: dict[str, Any] = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    return stored


def problems(document: dict[str, Any] | None = None) -> list[str]:
    """Why the stored certificates cannot be trusted (empty when current).

    Args:
        document: The certificate document; loaded from `STORE_PATH` when
            None.

    Returns:
        Messages for a missing file, rules or replicate counts other than
        the current ones, a gate without a certificate, a gate whose code
        hash differs from the current code and a gate whose `passed` does
        not follow from its stored counts.
    """
    if document is None:
        document = load()
        if document is None:
            return ["f10_certificates.json is missing"]
    found = []
    if document.get("gates") and document.get("terms") != terms():
        found.append(
            "terms: rule or replicate counts changed since measurement"
        )
    digests = current_digests()
    for name in GATES:
        entry = document.get("gates", {}).get(name)
        if entry is None:
            found.append(f"{name}: no certificate")
        elif entry.get("code_hash") != digests[name]["code_hash"]:
            found.append(f"{name}: stale (code changed since measurement)")
        elif entry.get("passed") is not verdict(name, entry):
            found.append(f"{name}: passed does not follow from its counts")
    return found


def descriptive_only(document: dict[str, Any] | None = None) -> list[str]:
    """Gates that missed their floors; their methods stay descriptive.

    Args:
        document: The certificate document; loaded from `STORE_PATH` when
            None.

    Returns:
        The names of gates that did not pass; every gate when the file is
        missing.
    """
    document = document or load()
    if document is None:
        return list(GATES)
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
    parser.add_argument("--only", nargs="*", default=[])
    options = parser.parse_args(arguments)
    if options.write:
        document = certify_all(tuple(options.only))
        if options.only and STORE_PATH.exists():
            merged = json.loads(STORE_PATH.read_text(encoding="utf-8"))
            merged["gates"].update(document["gates"])
            merged["terms"] = document["terms"]
            document = merged
        STORE_PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"descriptive_only": descriptive_only(document)}))
        return 0
    issues = problems()
    print(
        json.dumps(
            {
                "ok": not issues,
                "problems": issues,
                "descriptive_only": descriptive_only(),
            },
            indent=2,
        )
    )
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
