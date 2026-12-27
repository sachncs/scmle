"""Claim C3: every interval and test nominal by simulation-based calibration.

Each `checks.Scenario` simulates data from a known truth, runs one interval
or test of the product exactly as a user would call it, and records what
the product reported against that truth. Its `checks.Check`s judge the
records:

* `checks.Rate` of kind `coverage`: the share of intervals holding the
  truth; nominal is the level the product promises (for conformal margins
  the finite-sample rank `intervals.attained`, for class-conditional sets
  its mixture over class sizes, `intervals.mondrian`).
* `checks.Rate` of kind `size`: the share of rejections when the null
  holds; nominal is the level of the test, or for a Holm family the exact
  chance that any exact test of the family rejects (`intervals.holm`).
* `checks.Uniform` (rank): the null p-value's complement, or the rank of a
  new conformal score among the calibration scores, binned into
  `checks.BINS` equal-probability bins; a calibrated procedure fills every
  bin evenly.

Exact bounds. Every rate gets a two-sided Clopper-Pearson interval at
confidence `1 - level`, and every bin of a rank one at `1 - level / BINS`,
with `level = alpha / family` (Bonferroni over every check of every
scenario, `alpha` from acceptance.toml), so a registry of perfectly nominal
procedures reports a miscalibration with chance at most `alpha`. A check is
`nominal` when its interval holds the nominal value; otherwise it is
`liberal` (intervals too narrow, tests too ready to reject), `conservative`
(the reverse) or `nonuniform`. A trial the product refuses counts against
it: a miss for coverage, a rejection for size, and `errored` for a rank.

Promises. Most rates are promised exactly, so either side is a failure. A
`checks.Rate` with `exact=False` judges a procedure whose guarantee is
one-sided by construction: a test valid by Ville's inequality (betting,
mixtures, e-processes), an FDR rule (`FDR <= alpha`), a worst-case
sensitivity set, a time-uniform sequence or bound, or a Clopper-Pearson
bound. Its record says `promise: bound`; it is still `conservative` when
it is, and `checks.accepted` passes that state while `liberal` still fails
it.

Sample. `checks.DELTA` is the miscalibration every check must detect with
chance `power` (acceptance.toml): a coverage that far below nominal, a size
that far above it, or a rank bin that much heavier than its share.
`planned` finds that count by an exact search over the binomial
(`checks.chance`, `checks.search`).

The row passes only when every check is nominal and
`scenarios.NOT_MEASURED` names no product interval or test; with every
check nominal but some surface still unmeasured it is `partial`. Any other
state goes to the document's `miscalibrated` list with the product
location it measured. A field a trial ran but did not report counts against
the product like a refusal and is named in the scenario's messages.

The package: `checks` (the judgements), `intervals`, `effects`,
`resampling` and `targets` (the simulated worlds, with
`benchmarks.evidence.worlds`),
`scenarios` (the registry) and this module (running, storing, deciding).

NOT measured: the product surfaces in `scenarios.NOT_MEASURED`, by path;
`scenarios.LIMITS`.

    python -m benchmarks.evidence.calibration --write
    python -m benchmarks.evidence.calibration --check
"""

import argparse
from collections.abc import Sequence
from concurrent import futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import zlib

import numpy

from benchmarks import acceptance
from benchmarks import evidence
from benchmarks.evidence import coverage
from benchmarks.evidence import worlds
from benchmarks.evidence.calibration import checks
from benchmarks.evidence.calibration import effects
from benchmarks.evidence.calibration import intervals
from benchmarks.evidence.calibration import resampling
from benchmarks.evidence.calibration import scenarios
from benchmarks.evidence.calibration import targets
from scmle.assurance.detectors import hashing
from scmle.contracts import errors

# The stored measurement, beside the package: `calibration.json`.
PATH = Path(__file__).parent.with_suffix(".json")
PACKAGE = Path(__file__).resolve().parents[3] / "scmle"
# Every product package a scenario runs; a change to any file in them can
# move a record, so the stored result goes stale.
PRODUCT = (
    "assurance",
    "causal",
    "contracts",
    "decision",
    "evaluation",
    "models",
    "monitoring",
    "pipeline",
    "preparation",
    "runtime",
)
STREAM = 3


def lookup(name: str) -> checks.Scenario:
    """The scenario of a name.

    Args:
        name: A `Scenario.name`.

    Returns:
        The scenario.

    Raises:
        InputError: For an unknown name.
    """
    for scenario in scenarios.SCENARIOS:
        if scenario.name == name:
            return scenario
    raise errors.InputError(f"unknown scenario {name!r}")


def family() -> int:
    """Checks over every scenario, the Bonferroni family."""
    return sum(len(s.checks) for s in scenarios.SCENARIOS)


def level() -> float:
    """Error rate of each check's exact bound: `alpha / family`."""
    return acceptance.load()["alpha"].value / family()


def planned(scenario: checks.Scenario) -> int:
    """Trials of a scenario at which every check reaches `power`.

    It starts at the most any check needs alone; the chance is a saw-tooth
    in the count, so a check planned lower can dip below `power` there, and
    the count then grows until none does.
    """
    chosen = level()
    power = acceptance.load()["power"].value
    count = max(check.plan(chosen) for check in scenario.checks)
    while min(check.chance(count, chosen) for check in scenario.checks) < (
        power
    ):
        count += 1
    return count


def run(name: str, trial: int) -> dict[str, Any]:
    """One trial of a scenario.

    Args:
        name: The scenario.
        trial: Trial number; seeds `default_rng([trial, crc32(name),
            STREAM])`.

    Returns:
        The records, or `error` with the type and message of a typed
        refusal by the product (ValueError, arithmetic and linear-algebra
        failures).
    """
    scenario = lookup(name)
    rng = numpy.random.default_rng([trial, zlib.crc32(name.encode()), STREAM])
    try:
        return scenario.draw(rng)
    except (ValueError, ArithmeticError, numpy.linalg.LinAlgError) as error:
        # handled: a refusal is recorded and counted against the product
        return {"error": f"{type(error).__name__}: {error}"}


def tally(
    scenario: checks.Scenario, outcomes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Judges every check of a scenario.

    Args:
        scenario: The scenario.
        outcomes: What `run` returned for each trial.

    Returns:
        The name, location, trials, planned trials, failed trials (refused,
        or missing a judged field) with up to five distinct refusals and
        one note per missing field, and
        one judgement per check, each with its `absent` count: trials that
        ran but did not report the field, counted against the product.
    """
    chosen = level()
    judgements = []
    failed = {i for i, o in enumerate(outcomes) if "error" in o}
    notes = []
    for check in scenario.checks:
        absent = [
            i
            for i, o in enumerate(outcomes)
            if "error" not in o and check.field not in o
        ]
        if absent:
            failed.update(absent)
            notes.append(f"{check.field} not reported in {len(absent)} trials")
        values = [
            None if "error" in o else o.get(check.field) for o in outcomes
        ]
        found = check.judge(values, chosen)
        found["absent"] = len(absent)
        found["location"] = check.location or scenario.location
        judgements.append(found)
    refusals = sorted({o["error"] for o in outcomes if "error" in o})
    return {
        "name": scenario.name,
        "location": scenario.location,
        "trials": len(outcomes),
        "planned": planned(scenario),
        "errors": len(failed),
        "messages": refusals[:5] + notes,
        "checks": judgements,
    }


def digest() -> str:
    """Hash of this package, its draws, the bootstrap trial and the product."""
    own = hashing.Code(
        objects=(
            sys.modules[__name__],
            checks,
            intervals,
            effects,
            resampling,
            scenarios,
            targets,
            worlds,
            coverage.run,
            coverage.simulate,
        )
    ).digest()
    product = evidence.source(PRODUCT, PACKAGE)
    return hashlib.sha256(f"{own}{product}".encode()).hexdigest()


def measure(
    trials: int | None = None,
    workers: int | None = None,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Runs the scenarios and builds the stored document.

    Args:
        trials: Trials per scenario; None runs each scenario's `planned`.
        workers: Worker processes; None uses every core, 1 runs in this
            process.
        names: Scenarios to run; None runs all.

    Returns:
        The JSON-ready document.
    """
    started = time.monotonic()
    chosen = [lookup(n) for n in names] if names else list(scenarios.SCENARIOS)
    jobs = [
        (s.name, t)
        for s in chosen
        for t in range(trials if trials is not None else planned(s))
    ]
    if workers == 1:
        done = [run(n, t) for n, t in jobs]
    else:
        with futures.ProcessPoolExecutor(workers or os.cpu_count()) as pool:
            done = list(pool.map(run, *zip(*jobs, strict=True), chunksize=4))
    tallied = [
        tally(
            s,
            [
                o
                for (n, ignored), o in zip(jobs, done, strict=True)
                if n == s.name
            ],
        )
        for s in chosen
    ]
    return {
        "claim": "C3",
        "clause": "every interval and test nominal by simulation-based "
        "calibration",
        "alpha": acceptance.load()["alpha"].value,
        "power": acceptance.load()["power"].value,
        "family": family(),
        "level": level(),
        "delta": checks.DELTA,
        "bins": checks.BINS,
        "seeds": "default_rng([trial, crc32(name), 3])",
        "scenarios": tallied,
        "miscalibrated": [
            {
                "scenario": s["name"],
                **{k: c[k] for k in ("field", "kind", "state", "location")},
                **{k: c[k] for k in ("nominal", "rate", "low", "high")},
            }
            for s in tallied
            for c in s["checks"]
            if not checks.accepted(c)
        ],
        "not_measured": [
            {"location": location, "what": what}
            for location, what in scenarios.NOT_MEASURED
        ],
        "limits": list(scenarios.LIMITS),
        "code": digest(),
        "seconds": round(time.monotonic() - started, 1),
    }


def read(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """The given document, or the stored one (None when nothing is)."""
    if document is not None:
        return document
    if not PATH.exists():
        return None
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def problems(document: dict[str, Any] | None = None) -> list[str]:
    """Why the document cannot decide the row.

    Args:
        document: The document; read from `PATH` when None.

    Returns:
        Messages for a missing file, other code, another family, a missing
        scenario, other checks, or fewer trials than planned; empty when the
        document decides.
    """
    found = read(document)
    if found is None:
        return [f"{PATH.name} is missing"]
    issues = []
    if found.get("code") != digest():
        issues.append("calibration: measured with other code")
    if found.get("family") != family():
        issues.append(
            f"calibration: family of {found.get('family')} checks is not "
            f"{family()}"
        )
    stored = {s.get("name"): s for s in found.get("scenarios", [])}
    for scenario in scenarios.SCENARIOS:
        record = stored.get(scenario.name)
        if record is None:
            issues.append(f"calibration: scenario {scenario.name} not measured")
            continue
        fields = [c.get("field") for c in record.get("checks", [])]
        if fields != [c.field for c in scenario.checks]:
            issues.append(f"calibration: {scenario.name} has other checks")
        count, least = record.get("trials", 0), planned(scenario)
        if count < least:
            issues.append(
                f"calibration: {scenario.name} has {count} trials, fewer "
                f"than the {least} planned"
            )
    return issues


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The scorecard's value and verdict for the clause.

    Args:
        document: The document; read from `PATH` when None.

    Returns:
        The count of nominal checks, of conservative ones within a
        one-sided promise (`accepted`), the miscalibrated ones by name and
        state, and the count of product intervals and tests not measured;
        `fail` when any check is not `accepted`, `partial` when every check
        is but `NOT_MEASURED` names any product interval or test, `pass`
        only when neither; `not measured` when nothing is stored or
        `problems` finds any.
    """
    found = read(document)
    if found is None or not found.get("scenarios"):
        return "no measurement", "not measured"
    judged = [
        (f"{s['name']}.{c['field']}", c)
        for s in found["scenarios"]
        for c in s["checks"]
    ]
    bad = [
        f"{name} ({c['state']})" for name, c in judged if not checks.accepted(c)
    ]
    kept = sum(c["state"] == "nominal" for ignored, c in judged)
    text = f"{kept}/{len(judged)} checks nominal"
    if kept + len(bad) < len(judged):
        text += (
            f", {len(judged) - kept - len(bad)} conservative within its "
            "promised bound"
        )
    if bad:
        text += "; miscalibrated: " + ", ".join(bad)
    if scenarios.NOT_MEASURED:
        text += (
            f"; {len(scenarios.NOT_MEASURED)} product intervals and tests "
            "not measured"
        )
    if problems(found):
        return text, "not measured"
    if bad:
        return text, "fail"
    return text, "partial" if scenarios.NOT_MEASURED else "pass"


def main(arguments: list[str] | None = None) -> int:
    """Writes (`--write`) or checks (`--check`) the stored measurement.

    Args:
        arguments: Command-line arguments; None reads `sys.argv`.

    Returns:
        0 after `--write`; for `--check`, 0 when `problems` is empty and 1
        otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    options = parser.parse_args(arguments)
    if options.write:
        document = measure(workers=options.workers)
        PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary(document)))
        return 0
    issues = problems()
    print(json.dumps({"ok": not issues, "problems": issues}, indent=2))
    return 0 if not issues else 1
