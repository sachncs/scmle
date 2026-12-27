"""Claim C14: the product refuses only when it should.

Criterion (plan section 5, `acceptance.toml`): on in-envelope tasks of every
kind the refusal-rate upper bound is at most `refusal_rate_max`, and of the
refusals reviewed the justified share has a lower bound of at least
`refusal_precision_min`. Both are decided by the rules of
`benchmarks.acceptance`, which refuse a pass on fewer trials than the rule's
minimum (59 tasks for the rate, 29 reviewed refusals for the precision).

What is run. Each task is one end-to-end `Project(...).run()` through the
public API with the product's defaults, a short `trial.BUDGET` and only the
declarations its kind needs (the task, the event, treatment or query column,
the ordinal order, the forecast horizon). Each run is a separate process with
the network cut (a dead proxy), so only data already on this machine is
read. A run ends in one of three ways:

* `model`: it returned a run with a selected model;
* `refused`: it raised `BlockedError` or `LeakageError`; the refusing gate
  is the innermost frame of the traceback that `gates.toml` registers;
* `failed`: any other exception (a crash, a bad option, all trials failed).

The tasks are of three groups:

* `real`: public tables already cached on this laptop (scikit-learn's
  bundled sets and the OpenML cache, extended by the `openml.EXTRA` tables
  listed in `data/refusal/README.md`), each with the task a practitioner
  would declare. No real survival, ranking, forecast or uplift table is
  cached, so those kinds are simulated only. Every OpenML table is pinned:
  `cache.fetch` refuses one whose ARFF file, as OpenML serves it, does not
  have the SHA-256 of `openml.PINS`.

Selection rule for the tables added in the second round (fixed before any
of them was run, so the set is not chosen by the product's results): every
dataset of four published OpenML suites, in this order, OpenML-CC18 (study
99) and the AutoML benchmark's classification suite (study 271) declared
`classification`, OpenML-CTR23 (study 353) and the AutoML benchmark's
regression suite (study 269) declared `regression`, each with OpenML's
default target, except a dataset that

1. is already in the catalog (by data id);
2. is a copy of a table already used by an evidence set (refusal, leakage
   or quality) under another id, or another feature view or labelling of
   the same objects: `openml.COPIES` names each with the table it repeats;
3. has more than `cache.CELLS` cells (rows times features), the memory bound
   below;
4. states no licence on OpenML (`colleges`, 42727, says "NA");
5. is a copy of a table of the sealed TabArena-v0.1 hold-out
   (`benchmarks/sota/split.json`), which no development or evidence run may
   read: `openml.SEALED` names each with the hold-out table it repeats
   (credit-g, diabetes, diamonds, Amazon_employee_access, Diabetes130US,
   KDDCup09_appetency, physiochemical_protein and QSAR-TID-11 were in the
   catalog until this rule removed them);
6. is deactivated on OpenML.

Third round (`openml.FURTHER`). With rule 5 applied, custody
(`benchmarks.evidence.custody`) gave validation and acceptance fewer than
the rate's minimum of real tasks, and the four suites hold no further
admissible table. The datasets of OpenML100 (study 14) are then taken in
the study's order, declared `classification` with OpenML's default target,
under rules 1 to 6, until custody gives each of validation and acceptance
the minimum. These tables are not screened by the leakage set (C2), so
custody places them by this set's needs.

The suites hold binary, multiclass and regression tables and the awkward
cases with them: wide (Bioresponse, Internet-Advertisements, arcene),
imbalanced (APSFailure, shuttle), many categories (black_friday,
Click_prediction_small), missing values (sick, okcupid-stem,
house_prices_nominal, soybean) and dates turned into numbers
(nyc-taxi-green-dec-2016, kick). None of them stores a date as a
calendar value, so a date column is not covered by real tables.
* `simulated`: clean generated tasks of every kind, several sizes and shapes
  (plain, mixed types with missing values, wide with noise columns):
  `roster.worlds()` of them, world `i` the layout
  `roster.LAYOUTS[i % len(roster.LAYOUTS)]`
  with seed `i`, twice the rate's minimum so custody can give each of
  validation and acceptance the minimum.
* `planted`: tasks built to be refused (a constant or identifier target,
  missing labels, a class of one row, too few rows, a planted leak under
  `leakage_policy="block"`, malformed event, treatment or label columns, too
  few queries). Each names the gates that may refuse it.

Rate: the plan's criterion is about real datasets, so only `real` runs of
tasks that `benchmarks.evidence.custody` places in the `validation` split
decide the row (acceptance items are sealed for stage D, development items
decide nothing); every other run, and the simulated group, is reported
beside it. Each such run is a trial, and every trial that did not return a
model is a hit: a refusal, a crash and a run past `trial.TIMEOUT` all count
against the claim, never as a refusal-free trial.
Precision is computed with an automated rubric (a refusal is justified when
its task was planted and its gate is one the task names); the plan asks for
a validator's review against a written rubric on the acceptance split, so it
is reported as automated.

Seal. A task custody places in the `acceptance` split is not run before
stage D: `measure` withholds it (`withhold`) and lists it as `sealed`, and a
single `--task` run of it is refused, unless `--acceptance` opens the split.

Time. The tasks run in order, `PARALLEL` at a time, until `SECONDS` of wall
clock have passed; tasks not started are listed as not run, and a run past
`trial.TIMEOUT` is killed and listed as unfinished. When fewer trials than the
rule's minimum finish, the verdict is `not measured` with the trials still
needed.

    python -m benchmarks.evidence.refusal --write
    python -m benchmarks.evidence.refusal --check

Modules: `openml` (the OpenML lists, copies and pins), `simulation`
(generated and planted tasks), `cache` (offline, pinned real tables),
`roster` (the task catalog) and `trial` (one run and its refusing gate); this
package counts the runs and decides the verdict.
"""

import argparse
import concurrent.futures
import functools
import json
import logging
import pathlib
import sys
import tempfile
import time
from typing import Any
import warnings

from benchmarks import acceptance
from benchmarks.evidence.refusal import cache
from benchmarks.evidence.refusal import openml
from benchmarks.evidence.refusal import roster
from benchmarks.evidence.refusal import simulation
from benchmarks.evidence.refusal import trial
from scmle.assurance.detectors import hashing
from scmle.contracts import errors

PATH = pathlib.Path(__file__).parent.with_suffix(".json")
# Policy: wall clock for the whole measurement. Every validation task must
# run for the rate to be decided; about 285 tasks (the simulated ones take
# some 10 s, the rest at most the 30 s budget), `PARALLEL` at a time, take
# about 25 minutes on an idle laptop, and twice that allows a loaded one.
SECONDS = 3000
# Policy: runs at once. Each holds at most `cache.CELLS` cells as float64
# (about 2 GB with pandas' copies for four), an eighth of a 16 GB laptop.
PARALLEL = 4
GROUPS = ("real", "simulated", "planted")
# The split whose items decide a row before the sealed acceptance run.
DECIDING = "validation"
# The split custody seals for stage D: its items are not run (`withhold`)
# unless the run opens it (`--acceptance`, stage D only).
ACCEPTANCE = "acceptance"


def tally(
    records: list[dict[str, Any]], tasks: dict[str, roster.Task]
) -> dict[str, Any]:
    """Counts the outcomes the criterion is decided on.

    Args:
        records: One record per task run.
        tasks: As returned by `roster.catalog`.

    Returns:
        Per group: runs, models, refusals, failures, unfinished and refusals
        by gate, and `deciding`: the runs of the group's `DECIDING`-split
        items and their hits, every run that did not return a model (a
        refusal, a crash or a run past the timeout all count against the
        claim); and the precision counts: refusals, and those justified (a
        planted task refused by one of the gates it names).
    """
    counts: dict[str, Any] = {}
    placed = splits()
    for group in GROUPS:
        mine = [r for r in records if tasks[r["name"]].group == group]
        gates: dict[str, int] = {}
        for record in mine:
            if record["outcome"] == "refused":
                gates[record["gate"]] = gates.get(record["gate"], 0) + 1
        finished = [r for r in mine if r["outcome"] != "unfinished"]
        held = [r for r in mine if placed.get(r["name"]) == DECIDING]
        counts[group] = {
            "trials": len(finished),
            "models": sum(r["outcome"] == "model" for r in mine),
            "refusals": sum(r["outcome"] == "refused" for r in mine),
            "failures": sum(r["outcome"] == "failed" for r in mine),
            "unfinished": len(mine) - len(finished),
            "gates": dict(sorted(gates.items())),
            "deciding": {
                "trials": len(held),
                "hits": sum(r["outcome"] != "model" for r in held),
            },
        }
    refused = [r for r in records if r["outcome"] == "refused"]
    counts["precision"] = {
        "refusals": len(refused),
        "justified": sum(
            r.get("gate") in tasks[r["name"]].expected for r in refused
        ),
        "rubric": "automated: justified when the task was planted and the "
        "refusing gate is one the task names; not validator-reviewed",
    }
    return counts


@functools.cache
def splits() -> dict[str, str]:
    """The custody split of each refusal task, as custody assigns it today.

    Like the seal `withhold` reads (`custody.sealed()`), the placement is
    derived from the catalogs, never the stored custody record: a record
    that lags the catalogs would let a run outside the deciding split decide
    the rate, or keep one inside it from deciding.

    Returns:
        Task name to split for every real and simulated task; planted tasks
        are in no custody set, so they have no split.
    """
    # custody imports this package, so it is imported only when called.
    from benchmarks.evidence import custody

    return dict(custody.assign(custody.catalog())["refusal"])


def withhold(
    names: list[str], opened: bool = False
) -> tuple[list[str], list[str]]:
    """Separates the tasks that may run from those sealed for stage D.

    The seal is `custody.sealed()`, derived from the catalogs, never the
    stored custody record: a record that lags the catalogs would let a task
    custody seals today run before stage D.

    Args:
        names: Task names, in run order.
        opened: Whether the acceptance split is open (stage D).

    Returns:
        The names that may run, in order, and those withheld because
        custody seals their source in `ACCEPTANCE` (none when `opened`).
    """
    if opened:
        return list(names), []
    # custody imports this package, so it is imported only when called.
    from benchmarks.evidence import custody

    tasks = roster.catalog()
    seals = custody.sealed()
    sealed = [
        n for n in names if n in tasks and custody.identify(tasks[n]) in seals
    ]
    return [n for n in names if n not in sealed], sealed


def fingerprint() -> str:
    """Hash of the code and data that decide what is measured.

    The tables (`openml.FIRST`, the lists, copies and pins), the planted
    defects with their expected gates (`simulation.DEFECTS`), the layouts
    and the cache limits are module-level data, which a function's source
    does not include, so the whole modules that hold them are hashed.

    Returns:
        The combined source hash.
    """
    return hashing.Code(
        objects=(
            openml,
            simulation,
            roster,
            cache,
            trial.locate,
            trial.attempt,
            tally,
            splits,
            withhold,
        )
    ).digest()


def schedule(
    names: list[str], deadline: float, parallel: int, budget: int, opened: bool
) -> list[dict[str, Any]]:
    """Launches tasks in order, `parallel` at a time, until the deadline.

    Args:
        names: The tasks that may run, in run order.
        deadline: `time.monotonic()` after which no new task starts; the
            tasks already started run to their end or `trial.TIMEOUT`.
        parallel: Tasks run at once.
        budget: Training budget of each run.
        opened: Whether the acceptance split is open (stage D only).

    Returns:
        The record of every task started, in the order they finished.
    """
    records: list[dict[str, Any]] = []
    with (
        tempfile.TemporaryDirectory() as folder,
        concurrent.futures.ThreadPoolExecutor(parallel) as pool,
    ):
        running: set[concurrent.futures.Future[dict[str, Any]]] = set()
        queue = list(names)
        while queue or running:
            while (
                queue
                and len(running) < parallel
                and time.monotonic() < deadline
            ):
                name = queue.pop(0)
                running.add(
                    pool.submit(
                        trial.launch, name, pathlib.Path(folder), budget, opened
                    )
                )
                print(f"refusal: started {name}", file=sys.stderr)
            if not running:
                break
            done, running = concurrent.futures.wait(
                running, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                record = future.result()
                records.append(record)
                print(
                    f"refusal: {record['name']} {record['outcome']} "
                    f"{record.get('gate', '')}",
                    file=sys.stderr,
                )
    return records


def measure(
    seconds: float = SECONDS,
    parallel: int = PARALLEL,
    budget: int = trial.BUDGET,
    opened: bool = False,
) -> dict[str, Any]:
    """Runs the tasks in order until the wall clock runs out.

    Tasks custody places in the sealed acceptance split are not run unless
    `opened` (stage D); they are listed as `sealed`.

    Args:
        seconds: Wall clock after which no new task starts.
        parallel: Tasks run at once.
        budget: Training budget of each run.
        opened: Whether the acceptance split is open (stage D only).

    Returns:
        The document written to `refusal.json`: the settings, every task
        with its group and, for planted ones, the gates it names; the run
        records; the counts; the tasks not run; the sealed tasks withheld;
        the code hash and duration.

    Raises:
        InputError: If `seconds`, `parallel` or `budget` is not positive.
    """
    if seconds <= 0 or parallel < 1 or budget < 1:
        raise errors.InputError("seconds, parallel and budget must be > 0")
    started = time.monotonic()
    tasks = roster.catalog()
    names = list(tasks)
    allowed, sealed = withhold(names, opened)
    records = schedule(allowed, started + seconds, parallel, budget, opened)
    ran = {r["name"] for r in records}
    records.sort(key=lambda r: names.index(r["name"]))
    return {
        "version": 1,
        "claim": "C14",
        "settings": {
            "budget": budget,
            "seconds": seconds,
            "parallel": parallel,
            "timeout": trial.TIMEOUT,
            "acceptance": "opened (stage D)" if opened else "sealed",
            "api": "scmle.api.project.Project(...).run(), defaults",
            "network": "cut in each run (dead proxy); local caches only",
        },
        "tasks": {
            n: {
                "kind": t.kind,
                "group": t.group,
                "expected": list(t.expected),
                "cause": t.cause,
            }
            for n, t in tasks.items()
        },
        "sources": {
            str(i): {"name": n, "version": v, "licence": lic}
            for i, (n, v, lic) in openml.SOURCES.items()
        },
        "records": records,
        "counts": tally(records, tasks),
        "not_run": [n for n in allowed if n not in ran],
        "sealed": sealed,
        "not_measured": [
            (
                "real survival, ranking, forecast and uplift tables (none "
                "is cached offline; those kinds are simulated only)"
            ),
            (
                "the sealed acceptance split and the validator's review of "
                "each refusal against a written rubric (plan section 6)"
            ),
            "budgets other than the short one used here",
        ],
        "code_hash": fingerprint(),
        "seconds": round(time.monotonic() - started, 1),
    }


def needed(
    rule: acceptance.Ceiling, hits: int, trials: int, alpha: float
) -> int | None:
    """Further trials, all without a refusal, before the rate can pass.

    Args:
        rule: The ceiling.
        hits: Refusals so far.
        trials: Trials so far.
        alpha: One-sided error rate.

    Returns:
        The number of further trials; None if none up to the acceptance
        search limit would do.
    """
    total = max(trials, rule.minimum(alpha))
    while not rule.passes(hits, total, alpha):
        total += 1
        if total > acceptance.LIMIT:
            return None
    return total - trials


def decide(
    rate: acceptance.Ceiling, deciding: dict[str, int], alpha: float
) -> tuple[str, str]:
    """The verdict and text of the refusal rate.

    Args:
        rate: The ceiling of `refusal_rate_max`.
        deciding: The `DECIDING`-split trials and their hits, every run
            without a model (a refusal, a crash or a timeout) being a hit.
        alpha: One-sided error rate.

    Returns:
        `pass` or `fail` from at least the rule's minimum trials, otherwise
        `not measured`; and the text, with the further trials needed.
    """
    hits, trials = deciding["hits"], deciding["trials"]
    held = f"{DECIDING} split: {hits}/{trials} without a model"
    if trials >= rate.minimum(alpha):
        passed = rate.passes(hits, trials, alpha)
        return (
            "pass" if passed else "fail",
            f"rate {'passes' if passed else 'fails'} ({held})",
        )
    more = needed(rate, hits, trials, alpha)
    return "not measured", (
        f"rate not measured ({held}): {more} more real {DECIDING} trials "
        f"that return a model needed (minimum {rate.minimum(alpha)})"
    )


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The scorecard value and verdict of claim C14.

    The rate is decided on the real validation-split trials only (`decide`);
    the others are reported beside it. The verdict is `pass` only when the
    rate and the precision both pass on at least their rules' minimum
    samples, `fail` when either is decided and fails, and `not measured`
    otherwise.

    Args:
        document: The stored document; read from `PATH` when None.

    Returns:
        The value text and the verdict.

    Raises:
        InputError: If the document lacks the counts or the deciding counts.
    """
    if document is None:
        if not PATH.exists():
            return "no refusal measurements", "not measured"
        document = json.loads(PATH.read_text(encoding="utf-8"))
    counts = document.get("counts")
    if not isinstance(counts, dict) or "real" not in counts:
        raise errors.InputError("refusal document has no counts")
    variables = acceptance.load()
    alpha = variables["alpha"].value
    rate = variables["refusal_rate_max"].rule
    floor = variables["refusal_precision_min"].rule
    if not isinstance(rate, acceptance.Ceiling) or not isinstance(
        floor, acceptance.Floor
    ):
        raise errors.InputError(
            "refusal_rate_max must be a ceiling and refusal_precision_min "
            "a floor"
        )
    real, simulated = counts["real"], counts["simulated"]
    precision = counts["precision"]
    verdicts = []
    if "deciding" not in real:
        raise errors.InputError("refusal document has no deciding counts")
    verdict, rate_text = decide(rate, real["deciding"], alpha)
    verdicts.append(verdict)
    if precision["refusals"] >= floor.minimum(alpha):
        passed = floor.passes(
            precision["justified"], precision["refusals"], alpha
        )
        verdicts.append("pass" if passed else "fail")
        precision_text = f"precision {'passes' if passed else 'fails'}"
    else:
        verdicts.append("not measured")
        precision_text = (
            f"precision not measured ({precision['refusals']} of "
            f"{floor.minimum(alpha)} refusals)"
        )
    gates = dict(real["gates"])
    for gate, count in simulated["gates"].items():
        gates[gate] = gates.get(gate, 0) + count
    planted = counts["planted"]
    text = (
        f"real: {real['refusals']}/{real['trials']} refused, "
        f"{real['failures']} failed; simulated (not the real criterion): "
        f"{simulated['refusals']}/{simulated['trials']} refused, "
        f"{simulated['failures']} failed; in-envelope refusals by gate "
        f"{gates or 'none'}; planted: {planted['refusals']}/"
        f"{planted['trials']} refused, {precision['justified']}/"
        f"{precision['refusals']} refusals justified (automated rubric, "
        f"not validator-reviewed); {rate_text}; {precision_text}; budget "
        f"{document['settings']['budget']} s"
    )
    if "fail" in verdicts:
        return text, "fail"
    if all(v == "pass" for v in verdicts):
        return text, "pass"
    return text, "not measured"


def problems(document: dict[str, Any] | None = None) -> list[str]:
    """Why the stored measurements are not for the current code.

    Args:
        document: The measurements; read from `PATH` when None.

    Returns:
        A message for a missing file, a code hash that differs from the
        current code, or tasks the current catalog does not have; empty
        when current.
    """
    if document is None:
        if not PATH.exists():
            return ["refusal.json is missing"]
        document = json.loads(PATH.read_text(encoding="utf-8"))
    found = []
    if document.get("code_hash") != fingerprint():
        found.append("refusal: measurements are for other code")
    unknown = set(document.get("tasks", {})) ^ set(roster.catalog())
    if unknown:
        found.append(f"refusal: task catalog differs: {sorted(unknown)}")
    return found


def main(arguments: list[str] | None = None) -> int:
    """Writes (`--write`) or checks (`--check`) the measurements.

    `--task NAME --out FILE` runs one task and writes its record; it is how
    `measure` runs each task in its own process.

    Args:
        arguments: Command-line arguments; None reads `sys.argv`.

    Returns:
        0 for `--write` and `--task`; for `--check`, 0 when the stored
        measurements are for the current code and 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--task")
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="open the sealed acceptance split (stage D only)",
    )
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--parallel", type=int, default=PARALLEL)
    parser.add_argument("--budget", type=int, default=trial.BUDGET)
    options = parser.parse_args(arguments)
    if options.task:
        if options.out is None:
            raise errors.InputError("--task needs --out")
        ignored, sealed = withhold([options.task], options.acceptance)
        if sealed:
            raise errors.InputError(
                f"{options.task} is in the sealed {ACCEPTANCE} split; it "
                "runs only in stage D (--acceptance)"
            )
        # Quiet the run, then restore the caller's logging and warnings: a
        # test that calls `main` in process must not lose its log records.
        logging.disable(logging.WARNING)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                task = roster.catalog()[options.task]
                record = trial.attempt(task, options.budget)
        finally:
            logging.disable(logging.NOTSET)
        options.out.write_text(json.dumps(record), encoding="utf-8")
        return 0
    if options.write:
        document = measure(
            options.seconds,
            options.parallel,
            options.budget,
            options.acceptance,
        )
        PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True, default=float)
            + "\n",
            encoding="utf-8",
        )
        value, verdict = summary(document)
        print(json.dumps({"value": value, "verdict": verdict}, indent=2))
        return 0
    issues = problems()
    print(json.dumps({"ok": not issues, "problems": issues}, indent=2))
    return 0 if not issues else 1
