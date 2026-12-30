"""Claim C7 in part: runs keep their time budget and survive a hard kill.

Three measurements, each run in child processes started from this module:

* Budget compliance on real tables (the deciding family). Every table of
  `tables()`: the OpenML tasks of `quality.TASKS` cached for C4
  (`quality.load`, training rows only, C4's metric) and the OpenML tables
  of C14's `EXTRA` list (`refusal.cache.table`, at most 4,000 rows), less every
  table `benchmarks.evidence.custody` seals for stage D (`custody.sealed`:
  the catalogs' assignment places its source in `acceptance`, and a source
  is never split, so a C4 or C14 table sealed there is sealed here): 20 of
  35 and 16 of 31, 36 in all, as `tables()` returns them (a test holds
  these counts to the code), run through `Project(...).run()`
  with hard enforcement, each in its own process with `OMP_NUM_THREADS=1`,
  `WORKERS` at a time. The tables are run in passes, as many as start
  inside `REAL_SECONDS`; pass `k` gives a table the seed
  `scmle_runner.seed_for(id, 0, k)` (pass 0 is C4's seed), so every pass is
  a distinct run, and the seed is filed with the run. The budget is set
  from the table's size by `allot`: `BASE_SECONDS` up to `BASE_CELLS`
  cells, doubled for every tenfold more, because tree-model search time
  grows with the cells while a user's budget grows much more slowly. The
  clock starts before `Project` is built. A run is compliant when it
  completes within its allowance, the budget plus `limits.SLACK_SECONDS`
  (the poll interval plus the kill time: the only excess the product
  allows itself, since it reserves the refit, diagnostics and packaging
  inside the budget). A run the product refuses before starting
  (`BlockedError`: its minimum cannot fit the budget) is filed as refused:
  neither compliant nor over, and left out of the floor's count. A run
  still going at `TIMEOUT_FACTOR` times its allowance is killed and
  counted as over; one that ends with any other error is counted as over
  (crashed). A run starts only if its kill time falls inside
  `REAL_SECONDS`, so the measurement cannot overrun its window; runs of a
  started pass that did not fit are listed.
* Budget compliance on the practice project, reported but never deciding.
  `RUNS_MAX` small runs (`reliability.fast_project` on
  `reliability.binary_data`, a different data seed each, hard enforcement)
  with a `BUDGET_SECONDS` time budget, one after another, each in its own
  process with the environment inherited unchanged, compliant within the
  same allowance. The stored runs were measured under the old rule (budget
  plus a grace of `max(0.1 B, 1 s)`, 2 s at 20 s, since removed from the
  product); `--write` keeps them and files their rule beside them, and
  only `--write --practice` remeasures them under the current rule.

The row is the `budget_compliance_min` floor of `acceptance.toml`, decided
by its `Floor` rule at `alpha` on the real family alone. Fewer real-table
runs (refusals excluded) than the rule's minimum is "not measured", never
a pass, whatever the practice project shows.
* Kill and resume. One uninterrupted run with a budget large enough that
  every candidate runs (`RESUME_BUDGET_SECONDS`), then `len(KILL_POINTS)`
  runs of the same project, each killed with SIGKILL (its whole process
  group, so trial workers die too) once `k` trial checkpoints exist for
  `k` in `KILL_POINTS`, and continued in a new process with
  `Project.resume`. Each resumed result is compared field by field with the
  uninterrupted one: selection, scores, test metrics and the trial list,
  and its event log must show exactly one creation and one resume.
  These children run with `OMP_NUM_THREADS=1` so the run is quick on a
  shared machine; the comparison does not depend on timing.

The real family, the stored document and the command line are here; the
practice family, kill and resume, and the child processes every run starts
(`spawn`, `finish`, `child`) are in `benchmarks.evidence.budget.practice`.

Both stored families are fingerprinted with the product code they run
(`product`: every Python file of the `PRODUCT` packages), so any change to
the pipeline, runtime, models or the rest of a run's path makes them stale.

Every run's one-minute load average is filed, because the laptop running
this is shared and compliance depends on it.

NOT measured: the memory budget, budgets other than the stated ones, real
tables above 52,035 training rows, kills outside the training stage, and
journal and lease operations.

`--write` reruns the real family only and keeps the stored practice runs;
`--write --practice` reruns everything (about 70 minutes more).

    python -m benchmarks.evidence.budget --write
    python -m benchmarks.evidence.budget --check
"""

import argparse
from concurrent import futures
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from benchmarks import acceptance
from benchmarks.evidence import custody
from benchmarks.evidence import quality
from benchmarks.evidence.budget import practice
from benchmarks.evidence.refusal import cache
from benchmarks.evidence.refusal import openml
from benchmarks.sota import scmle_runner
import scmle.api.project
from scmle.assurance.detectors import hashing
from scmle.contracts import errors
from scmle.runtime import limits

PATH = Path(__file__).parent.with_suffix(".json")
VARIABLE = "budget_compliance_min"
TABLE_ARGUMENTS = 5
# Budget of a real table: 30 s up to 10,000 cells (rows times features),
# doubled for every tenfold more. The practice project (600 rows, 20 s)
# sits on this line; C4's 60 s budget is its second step. Fixed before any
# real-table run of this module and not tuned to the outcomes.
BASE_SECONDS = 30
BASE_CELLS = 10_000
# The real family's window. A run starts only when its kill time
# (`TIMEOUT_FACTOR` times its allowance) still falls inside the window, so
# the measurement itself cannot overrun it. One pass takes about 1,400 s
# at two workers, so an hour holds two passes and part of a third.
REAL_SECONDS = 3600.0
WORKERS = 2
# Passes queued over the real tables; the window, not this, ends the
# measurement. `len(tables())` tables per pass, 36 (20 + 16, the sealed
# tables left out); the floor needs 299 runs, so ceil(299 / 36) = 9 full
# passes with distinct seeds would be needed to decide it.
PASSES = 9


def allot(cells: int) -> int:
    """The budget a table of the real family is given.

    Args:
        cells: Training rows times feature columns.

    Returns:
        `BASE_SECONDS` up to `BASE_CELLS` cells, doubled for every tenfold
        more cells (module docstring).
    """
    steps = max(0, math.ceil(math.log10(max(cells, 1) / BASE_CELLS)))
    return int(BASE_SECONDS * 2**steps)


def locate(source: str, ident: int) -> str:
    """The custody source key of a real table.

    Args:
        source: `quality` or `refusal`.
        ident: The OpenML task id (quality) or data id (refusal).

    Returns:
        The key custody assigns the table's split by.
    """
    if source == "quality":
        return custody.locate(ident)
    return custody.origin(ident)


def tables() -> list[tuple[str, int]]:
    """Every table of the real family, in the order they are run.

    Returns:
        (source, id) pairs: `quality` for the OpenML tasks cached for C4,
        `refusal` for the OpenML tables of C14's `EXTRA` list, less those
        custody seals for stage D (`custody.sealed`).
    """
    found = [("quality", t) for ids in quality.TASKS.values() for t in ids]
    found += [("refusal", t) for t in openml.EXTRA]
    sealed = custody.sealed()
    return [t for t in found if locate(*t) not in sealed]


def seeded(source: str, ident: int, number: int) -> int:
    """The seed a table is run with in one pass.

    Args:
        source: `quality` or `refusal`.
        ident: The table's id.
        number: The pass, from 0.

    Returns:
        `scmle_runner.seed_for(ident, 0, number)`, so pass 0 of a quality
        table is C4's seed and every pass is a distinct run.
    """
    del source  # both sources draw from the same seed line
    return scmle_runner.seed_for(ident, 0, number)


def load(source: str, ident: int) -> tuple[Any, str, dict[str, Any]]:
    """One real table with its target and declared task.

    Args:
        source: `quality` or `refusal`.
        ident: The OpenML task id (quality) or data id (refusal).

    Returns:
        The training frame, the target and the `Project` arguments that
        declare the task (and, for quality tables, C4's metric).

    Raises:
        InputError: For an unknown source.
    """
    if source == "quality":
        frame, ignored, target = quality.load(ident)
        name = quality.kind(ident)
        options = {
            "task": "regression" if name == "regression" else "classification",
            "metric": scmle_runner.METRICS[name],
        }
        return frame, target, options
    if source == "refusal":
        ignored, ignored, column, task = openml.EXTRA[ident]
        frame, target, options = cache.table(ident, column, task)()
        return frame, target, options
    raise errors.InputError(f"unknown table source {source!r}")


@functools.cache
def size(source: str, ident: int) -> tuple[int, int]:
    """Rows and cells of one real table, loaded once per process.

    Args:
        source: `quality` or `refusal`.
        ident: The table's id.

    Returns:
        Training rows, and rows times feature columns.
    """
    frame, ignored, ignored = load(source, ident)
    return len(frame), len(frame) * (frame.shape[1] - 1)


def table(arguments: list[str]) -> int:
    """Runs one real table inside a child process and prints one line.

    The clock starts before `Project` is built: what the user waits for. A
    run the product refuses before starting prints `blocked` and its
    message instead of a model.

    Args:
        arguments: `SOURCE ID DIRECTORY BUDGET SEED`.

    Returns:
        0 once the line is printed.

    Raises:
        InputError: For the wrong number of arguments.
    """
    if len(arguments) != TABLE_ARGUMENTS:
        raise errors.InputError(f"unknown table arguments {arguments}")
    source, ident, directory, budget, seed = arguments
    frame, target, options = load(source, int(ident))
    options["seed"] = int(seed)
    started = time.monotonic()
    try:
        run = scmle.api.project.Project(
            data=frame,
            target=target,
            budget=int(budget),
            enforcement="hard",
            directory=Path(directory),
            **options,
        ).run()
    except errors.BlockedError as caught:
        seconds = time.monotonic() - started
        print(json.dumps({"seconds": seconds, "blocked": str(caught)}))
        return 0
    seconds = time.monotonic() - started
    print(json.dumps({"seconds": seconds, "model": run.model}))
    return 0


def judge(found: dict[str, Any], limit: float) -> str:
    """The outcome of one real-table run.

    Args:
        found: What `finish` read from the child.
        limit: The run's allowance in seconds.

    Returns:
        `compliant` (completed within the allowance), `refused` (blocked
        before starting), `over` (completed past the allowance), `killed`
        (at the timeout) or `crashed` (any other end without a result).
    """
    if "blocked" in found:
        return "refused"
    if "model" in found:
        return "compliant" if found["seconds"] <= limit else "over"
    return "killed" if found["timed_out"] else "crashed"


def attempt(
    number: int, source: str, ident: int, directory: Path, end: float
) -> dict[str, Any]:
    """One real-table run, started only if its kill time fits the window.

    Args:
        number: The pass, from 0.
        source: `quality` or `refusal`.
        ident: The table's id.
        directory: Scratch output directory.
        end: Monotonic time by which every run must have ended.

    Returns:
        The pass, table, seed, size, budget, allowance, wall time, load
        average and outcome; `started` False when it did not fit.

    Raises:
        InputError: If custody seals the table for stage D.
    """
    if locate(source, ident) in custody.sealed():
        raise errors.InputError(
            f"{source} table {ident} is sealed for acceptance (stage D)"
        )
    rows, cells = size(source, ident)
    budget = allot(cells)
    limit = practice.allowance(budget)
    seed = seeded(source, ident, number)
    record: dict[str, Any] = {
        "pass": number,
        "source": source,
        "id": ident,
        "seed": seed,
        "rows": rows,
        "cells": cells,
        "budget": budget,
        "allowance": limit,
        "started": time.monotonic() + practice.TIMEOUT_FACTOR * limit <= end,
    }
    if not record["started"]:
        return record
    record["load"] = round(os.getloadavg()[0], 1)
    begun = time.monotonic()
    process = practice.spawn(
        ["table", source, str(ident), str(directory), str(budget), str(seed)],
        quiet=True,
    )
    found = practice.finish(process, practice.TIMEOUT_FACTOR * limit)
    seconds = found.get("seconds")
    result = judge(found, limit)
    record.update(
        process_seconds=round(time.monotonic() - begun, 2),
        run_seconds=None if seconds is None else round(seconds, 2),
        over_seconds=(None if seconds is None else round(seconds - limit, 2)),
        outcome=result,
        completed="model" in found,
        refused=result == "refused",
        timed_out=found["timed_out"],
        error=found.get("error", found.get("blocked", "")),
        compliant=result == "compliant",
    )
    print(json.dumps(record), file=sys.stderr, flush=True)
    return record


def realistic(scratch: Path) -> dict[str, Any]:
    """Runs the real family in passes, `WORKERS` at a time, in the window.

    Args:
        scratch: Directory for the runs.

    Returns:
        The runs that started, the counts (refusals apart) and the runs of
        a started pass that did not fit.
    """
    order = [(n, *t) for n in range(PASSES) for t in tables()]
    for ignored, source, ident in order[: len(tables())]:
        size(source, ident)
    end = time.monotonic() + REAL_SECONDS
    with futures.ThreadPoolExecutor(WORKERS) as pool:
        records = list(
            pool.map(
                lambda item: attempt(
                    item[1][0],
                    item[1][1],
                    item[1][2],
                    scratch / f"real_{item[0]}",
                    end,
                ),
                enumerate(order),
            )
        )
    runs = [r for r in records if r["started"]]
    passes = sorted({r["pass"] for r in runs})
    decided = [r for r in runs if not r["refused"]]
    return {
        "passes": len(passes),
        "complete_passes": sum(
            sum(r["pass"] == n for r in runs) == len(tables()) for n in passes
        ),
        "trials": len(decided),
        "hits": sum(r["compliant"] for r in decided),
        "refused": len(runs) - len(decided),
        "skipped": [
            [r["pass"], r["source"], r["id"]]
            for r in records
            if not r["started"] and r["pass"] in passes
        ],
        "runs": runs,
    }


def realsettings() -> dict[str, Any]:
    """The fixed design of the real family.

    Returns:
        Every constant that changes what the real family measures.
    """
    return {
        "base_seconds": BASE_SECONDS,
        "base_cells": BASE_CELLS,
        "slack_seconds": limits.SLACK_SECONDS,
        "rule": practice.RULE,
        "real_seconds": REAL_SECONDS,
        "workers": WORKERS,
        "passes": PASSES,
        "timeout_factor": practice.TIMEOUT_FACTOR,
        "tables": [list(t) for t in tables()],
    }


def realcode() -> str:
    """Hash of the code that decides what the real family measures.

    Returns:
        The combined hash of this module's measuring code and of the
        product code it runs (`product`).
    """
    own = hashing.Code(
        objects=(
            practice.allowance,
            allot,
            locate,
            tables,
            custody.sources,
            seeded,
            load,
            size,
            table,
            judge,
            attempt,
            realistic,
            realsettings,
            practice.finish,
            practice.spawn,
            quality.load,
            cache.table,
            cache.fetch,
            scmle_runner.seed_for,
            practice.product,
        )
    ).digest()
    return hashlib.sha256(f"{own}{practice.product()}".encode()).hexdigest()


def measure(
    rerun: bool = False, stored: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Runs the real family and, when asked, the practice measurements.

    Args:
        rerun: Whether to rerun the practice family and kill and resume
            under the current rule (about 70 minutes); otherwise they are
            reused from `stored` with the rule they were measured under.
        stored: The stored document, read from `PATH` when None.

    Returns:
        The JSON-ready document: both families, kill and resume, the
        practice runs' settings, code and rule, what was not measured, the
        code hashes and the duration.

    Raises:
        InputError: If the practice runs are to be reused but the stored
            ones were measured under the current rule with other code or
            settings.
    """
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="scmle-budget-") as name:
        scratch = Path(name)
        if rerun:
            found = practice.compliance(scratch)
            resumed = practice.resumption(scratch)
            fixed, code = practice.settings(), practice.current()
            rule = practice.RULE
        else:
            old = read(stored)
            rule = old.get("practicerule", practice.OLDRULE)
            if rule == practice.RULE and (
                old.get("code") != practice.current()
                or old.get("settings") != practice.settings()
            ):
                raise errors.InputError(
                    "the stored practice runs are stale; pass --practice"
                )
            found, resumed = old["compliance"], old["resume"]
            fixed, code = old["settings"], old["code"]
        real = realistic(scratch)
    return {
        "version": 3,
        "claim": "C7",
        "variable": VARIABLE,
        "settings": fixed,
        "practicerule": rule,
        "compliance": found,
        "resume": resumed,
        "realsettings": realsettings(),
        "real": real,
        "not_measured": [
            "the memory budget",
            "budgets other than the stated ones",
            "real tables above 52,035 training rows",
            "kills outside the training stage",
            "journal and lease operations",
        ],
        "code": code,
        "realcode": realcode(),
        "seconds": round(time.monotonic() - started, 1),
    }


def read(document: dict[str, Any] | None) -> dict[str, Any]:
    """The given document, or the stored one.

    Args:
        document: A measurement document, or None to read `PATH`.

    Returns:
        The document.

    Raises:
        InputError: If `PATH` is missing when no document is given.
    """
    if document is not None:
        return document
    if not PATH.exists():
        raise errors.InputError(f"{PATH.name} is missing")
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def problems(document: dict[str, Any] | None = None) -> list[str]:
    """Why the stored measurements are not for the current code.

    Practice runs filed under the old rule are not checked against the
    current code: they are kept as they were measured and never decide.

    Args:
        document: The measurements; read from `PATH` when None.

    Returns:
        A message for a missing file, other code or other settings, or
        stored real runs on tables custody seals for stage D; empty when
        current.
    """
    if document is None and not PATH.exists():
        return [f"{PATH.name} is missing"]
    document = read(document)
    found = []
    if document.get("practicerule", practice.OLDRULE) == practice.RULE:
        if document.get("code") != practice.current():
            found.append("budget: measurements are for other code")
        if document.get("settings") != practice.settings():
            found.append("budget: measurements are for other settings")
    if "real" not in document:
        found.append("budget: the real family is not measured")
        return found
    sealed = custody.sealed()
    opened = [
        r
        for r in document["real"].get("runs", [])
        if locate(r["source"], r["id"]) in sealed
    ]
    if opened:
        found.append(
            f"budget: {len(opened)} stored real runs are on tables sealed "
            f"for acceptance ({len({(r['source'], r['id']) for r in opened})}"
            " tables)"
        )
    if document.get("realcode") != realcode():
        found.append("budget: real tables were measured with other code")
    if document.get("realsettings") != realsettings():
        found.append("budget: real tables were measured with other settings")
    return found


def counts(family: dict[str, Any]) -> tuple[int, int]:
    """Hits and trials of one family, checked.

    Args:
        family: The `compliance` or `real` part of a document.

    Returns:
        Runs within their allowance, and runs (refusals apart).

    Raises:
        InputError: If the counts are missing or inconsistent.
    """
    try:
        hits, trials = int(family["hits"]), int(family["trials"])
    except (KeyError, TypeError, ValueError) as caught:
        raise errors.InputError(
            f"malformed budget document: {caught}"
        ) from None
    if not 0 <= hits <= trials:
        raise errors.InputError("counts must lie between 0 and the trials")
    return hits, trials


def overruns(family: dict[str, Any]) -> str:
    """The runs of a family over their allowance, worst first.

    Args:
        family: The `real` part of a document.

    Returns:
        `id +seconds` for each over run, `id killed` for one killed at the
        timeout and `id crashed` for one that ended without a result,
        joined by commas, worst first; refused runs are not over. A run
        of a pass after the first is named `id/pass`. Empty when none.
    """
    over = [
        r
        for r in family.get("runs", [])
        if not r.get("compliant") and not r.get("refused")
    ]
    over.sort(key=lambda r: -(r.get("over_seconds") or math.inf))
    names = [
        f"{r['id']}/{r['pass']}" if r.get("pass") else f"{r['id']}"
        for r in over
    ]
    return ", ".join(
        f"{name} +{r['over_seconds']:g} s"
        if r.get("over_seconds") is not None
        else f"{name} killed"
        if r.get("timed_out")
        else f"{name} crashed"
        for name, r in zip(names, over, strict=True)
    )


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The scorecard's value and verdict for the measured part of C7.

    A kill whose resume differs from the uninterrupted run fails the claim
    whatever the compliance counts. Otherwise the real family alone is
    decided by the `budget_compliance_min` floor; refused runs are counted
    apart and fewer real runs than the floor's minimum is "not measured".
    The practice family is reported with its rule and never decides.

    Args:
        document: The measurements; read from `PATH` when None.

    Returns:
        The value text and "pass", "fail" or "not measured".

    Raises:
        InputError: If the document lacks the counts.
    """
    if document is None and problems():
        return ("; ".join(problems()), "not measured")
    document = read(document)
    hits, trials = counts(document.get("compliance", {}))
    real = document.get("real", {"hits": 0, "trials": 0})
    good, runs = counts(real)
    try:
        same = int(document["resume"]["identical"])
        cases = int(document["resume"]["trials"])
        budget = float(document["settings"]["budget_seconds"])
        refused = int(real.get("refused", 0))
    except (KeyError, TypeError, ValueError) as caught:
        raise errors.InputError(
            f"malformed budget document: {caught}"
        ) from None
    if not 0 <= same <= cases:
        raise errors.InputError("counts must lie between 0 and the trials")
    variables = acceptance.load()
    alpha = variables["alpha"].value
    rule = variables[VARIABLE].rule
    if not isinstance(rule, acceptance.Floor):
        raise errors.InputError(f"{VARIABLE} must be a floor")
    least = rule.minimum(alpha)
    over = overruns(real)
    old = document.get("practicerule", practice.OLDRULE) != practice.RULE
    value = (
        f"real tables: {good} of {runs} runs within budget + "
        f"{limits.SLACK_SECONDS:g} s"
        + (f" (over: {over})" if over else "")
        + f", {refused} refused before starting"
        + f"; practice project ({'old rule, ' if old else ''}not deciding): "
        f"{hits} of {trials} within {budget:g} s + "
        + (
            f"{float(document['settings'].get('grace_seconds', 0)):g} s grace"
            if old
            else f"{limits.SLACK_SECONDS:g} s"
        )
        + f"; kill and resume identical in {same} of {cases}"
    )
    if cases == 0 or same < cases:
        return (value, "fail")
    if runs < least:
        return (
            (
                f"{value}; {least - runs} more real runs needed "
                f"(minimum {least} at alpha {alpha:g})"
            ),
            "not measured",
        )
    return (value, "pass" if rule.passes(good, runs, alpha) else "fail")


def main(arguments: list[str] | None = None) -> int:
    """Writes (`--write`) or checks (`--check`) the measurements.

    Args:
        arguments: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        0 for `--write`; for `--check`, 0 when the measurements are for the
        current code and 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument(
        "--practice",
        action="store_true",
        help="with --write, also rerun the practice family (70 minutes)",
    )
    options = parser.parse_args(arguments)
    if options.child and options.child[0] == "table":
        return table(options.child[1:])
    if options.child:
        return practice.child(options.child)
    if options.write:
        document = measure(rerun=options.practice)
        PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        value, verdict = summary(document)
        print(json.dumps({"value": value, "verdict": verdict}))
        return 0
    issues = problems()
    print(json.dumps({"ok": not issues, "problems": issues}, indent=2))
    return 0 if not issues else 1
