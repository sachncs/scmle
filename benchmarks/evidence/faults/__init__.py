"""Claim C1: no silent wrong outcome; every registered gate blocks its fault.

Criterion (plan section 5, `acceptance.toml`): every gate registered in
`gates.toml` (loaded by `benchmarks.registry`) has a pass, a block and an
override path, and of the injected failures the share that blocks or ends
in a recorded override is at least `gate_fault_block_min`.

What is run. For each registered gate this module injects the condition
the gate guards (`injections`) and records how the call ended:

* `blocked`: it raised `BlockedError` or `LeakageError`; the gate that
  raised is the innermost traceback frame `gates.toml` registers
  (`benchmarks.evidence.refusal.trial.locate`), so a block by another gate is
  visible as such;
* `override`: the documented override was applied and the run continued
  with the override recorded (a logged warning, a curation note, a
  decision-log entry, or the setting in the run's `config.json`);
* `silent`: it continued and nothing records the fault;
* `failed`: another exception ended it;
* `not injected`: no injection was built; the reason is stored.

An injection is either `run` level, one public entry point executed end
to end (`Project(...).run()`, `Project.resume` or a `scmle` command on
files) with fast settings (no tuning,
ensembles or deep learning), or `site` level, a direct call of the gate's
function (or the command or stage function that contains it). Each gate's
pass path is run too (`control`) where a clean input is cheap to build; it
decides nothing. A path whose gate sits behind an optional extra this
interpreter cannot import (`EXTRAS`: the ONNX divergence gate has no
onnxruntime wheel on free-threaded 3.14t) runs under `INTERPRETER` with the
extra installed, and its record names that interpreter.

Two parts are measured and kept apart:

* `real` (`public.REAL`): the fault is planted in a public table read from the
  local caches (`refusal.cache.fetch`: scikit-learn's bundled sets and the
  OpenML cache; nothing is downloaded) and reaches the gate through a run.
  Survival and uplift faults use the real churn table (OpenML 40701:
  account length and leaving; the international plan as the arm), ranking
  faults the real house sales with each zip code a query (OpenML 42731),
  and the ingest gates a SQLite source of those sales by zip code. Faults
  of the test-set custody are planted by a stage enrolled through the
  public plugin registry. A gate no run reaches has no real injection: it
  is recorded `not injected` with the reason and counts against the claim;
* `simulated` (`simulated.INJECTIONS`): the faults planted in simulated 400-row
  tables and synthetic inputs, through runs and direct gate calls.

The share counts one unit per gate (its fault) and one per gate whose
override is not `none` (its fault under the override). A unit not injected
counts against the claim, and in the real part so does a unit not injected
through a run. A fault blocked by another gate is listed (`elsewhere`) and
does not count for the gate injected. The claim is about real use, so its
injected-failure clause is decided on the real part: the row passes when
the real share and the simulated share are both at least the floor and
every registered gate was attempted in both parts; with no real part it
is `not measured`. `acceptance.toml` gives this policy variable no
statistical rule, so the minimum sample is the whole registry.

NOT measured: faults reached through every code path to a gate (one
injection per gate and part), tables published as survival, ranking or
uplift data and sources published as relational (none is cached).

The package: `common` (settings, tables, the runner, `Injection`),
`sources`, `policies`, `splits`, `sealing` and `folds` (the functions that
plant each fault), `simulated` and `public` (the two parts' tables),
`criteria` (the registration and certificate clauses); this module runs and
decides.

    python -m benchmarks.evidence.faults --write
    python -m benchmarks.evidence.faults --check
"""

import argparse
from concurrent import futures
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import pkgutil
import subprocess
import sys
import time
from typing import Any

from benchmarks import acceptance
from benchmarks import registry
from benchmarks.evidence.faults import common
from benchmarks.evidence.faults import criteria
from benchmarks.evidence.faults import public
from benchmarks.evidence.faults import simulated
from benchmarks.evidence.refusal import trial
from scmle.contracts import errors

PATH = Path(__file__).resolve().parent.with_suffix(".json")


VARIABLE = "gate_fault_block_min"


WORKERS = 2


OUTCOMES = ("blocked", "override", "silent", "failed", "not injected")


SATISFIED = frozenset({"blocked", "override"})


# The real part first: it decides the claim's injected-failure clause.
PARTS = ("real", "simulated")


NOT_MEASURED = (
    "more than one injection per gate and part or per code path to a gate",
    (
        "tables published as survival, uplift or ranking data (none is "
        "cached; the real churn and house sales tables serve those kinds)"
    ),
    (
        "a source published as relational (the ingest gates read the real "
        "house sales split into zip codes and sales)"
    ),
    (
        "that a module naming a certificate store reads it on its gate's "
        "path at run time (the reader check is static: a string literal "
        "outside docstrings)"
    ),
    "whether GitHub runs the CI workflow on every pull request",
)


# Optional extras a gate's paths need, by extra: the modules that must
# import for a path to reach its gate rather than fail on the import.
EXTRAS = {"onnx": ("skl2onnx", "onnxruntime")}


# The interpreter that runs a path whose extra this one cannot import: the
# newest CPython every extra has wheels for (onnxruntime has none for the
# free-threaded 3.14t), the one the CI `onnx` job runs on.
INTERPRETER = "3.13"


# Seconds to build that interpreter's isolated environment, on top of the
# path's own `BUDGET`: 42 s measured cold on 2026-11-19, about three times.
SETUP = 120


def injections(part: str) -> dict[str, common.Injection]:
    """The injections of one part.

    Args:
        part: `real` or `simulated`.

    Returns:
        `public.REAL` or `simulated.INJECTIONS`.

    Raises:
        InputError: For an unknown part.
    """
    if part not in PARTS:
        raise errors.InputError(f"unknown part {part!r}")
    return public.REAL if part == "real" else simulated.INJECTIONS


def overridable(gate: registry.Gate) -> bool:
    """Whether the registry documents a way to proceed past the gate.

    Args:
        gate: The registered gate.

    Returns:
        False when its override text starts with `none`.
    """
    return not gate.override.strip().lower().startswith("none")


def attempt(name: str, path: str, part: str = "simulated") -> dict[str, Any]:
    """Runs one path of one gate's injection and records how it ended.

    Args:
        name: The gate.
        path: `fault`, `override` or `control`.
        part: `simulated` or `real`.

    Returns:
        The gate, path, part, level, cause, outcome, the gate that blocked
        (if any, raised or `common.Recorded` by the run) with its message,
        the override's record, the error of a failure, seconds; a path with
        nothing built is `not injected` with the reason.

    Raises:
        InputError: For an unknown gate, path or part.
    """
    table = injections(part)
    if name not in table or path not in ("fault", "override", "control"):
        raise errors.InputError(f"no injection {name!r} / {path!r}")
    injection = table[name]
    action = getattr(injection, path)
    record: dict[str, Any] = {
        "gate": name,
        "path": path,
        "part": part,
        "level": injection.level,
        "cause": injection.cause,
    }
    if action is None:
        reason = injection.reason or f"no {path} path built for this gate"
        record.update(outcome="not injected", reason=reason)
        return record
    started = time.monotonic()
    try:
        returned = action()
    except (errors.BlockedError, errors.LeakageError) as error:
        gate, site = trial.locate(error, trial.registry())
        record.update(
            outcome="blocked",
            by=gate,
            site=site,
            error=type(error).__name__,
            message=str(error)[:300],
        )
    except Exception as error:  # noqa: BLE001 -- every ending is recorded
        record.update(
            outcome="failed",
            error=type(error).__name__,
            message=str(error)[:300],
        )
    else:
        recorded = returned if path == "override" else None
        if isinstance(returned, common.Recorded):
            record.update(
                outcome="blocked",
                by=returned.gate,
                site=returned.site,
                error="recorded",
                message=returned.message[:300],
            )
        elif path == "override" and isinstance(recorded, str) and recorded:
            record.update(outcome="override", record=recorded)
        elif path == "control":
            record["outcome"] = "passed"
        else:
            record["outcome"] = "silent"
    record["seconds"] = round(time.monotonic() - started, 2)
    return record


def jobs(gates: dict[str, registry.Gate]) -> list[tuple[str, str, str]]:
    """Every path to run, part by part and gate by gate.

    Args:
        gates: The registry.

    Returns:
        (gate, path, part) triples: in each part the fault of every gate,
        the override of every overridable gate and the control where one
        is built.
    """
    found = []
    for part in PARTS:
        table = injections(part)
        for name, gate in gates.items():
            found.append((name, "fault", part))
            if overridable(gate):
                found.append((name, "override", part))
            injection = table.get(name)
            if injection is not None and injection.control is not None:
                found.append((name, "control", part))
    return found


def installed(extra: str) -> bool:
    """Whether every module of an optional extra imports here.

    Args:
        extra: A key of `EXTRAS`.

    Returns:
        True when each of its modules imports.
    """
    for name in EXTRAS[extra]:
        try:
            importlib.import_module(name)
        except ImportError:
            # handled: the extra is reported absent and the path delegated
            return False
    return True


def delegate(name: str, path: str, part: str, extra: str) -> dict[str, Any]:
    """Runs one path under `INTERPRETER` with its extra installed.

    The path runs in an isolated environment of this project with the
    extra (`uv run --isolated`), through this module's `--attempt` mode,
    and its record comes back as the last line printed.

    Args:
        name: The gate.
        path: The path.
        part: The part.
        extra: The extra the path needs.

    Returns:
        The path's record with the interpreter and extra it ran under, or
        `failed` with the reason when that environment could not run it.
    """
    command = [
        "uv",
        "run",
        "--isolated",
        "--python",
        INTERPRETER,
        "--extra",
        extra,
        "python",
        "-m",
        "benchmarks.evidence.faults",
        "--attempt",
        name,
        path,
        part,
    ]
    environment = {
        k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"
    } | {"OMP_NUM_THREADS": "1"}
    record: dict[str, Any] = {
        "gate": name,
        "path": path,
        "part": part,
        "level": injections(part)[name].level,
        "cause": injections(part)[name].cause,
    }
    started = time.monotonic()
    try:
        done = subprocess.run(
            command,
            cwd=common.ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=common.BUDGET + SETUP,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        record.update(
            outcome="failed",
            error=type(error).__name__,
            message=f"{INTERPRETER} with the {extra} extra: {error}"[:300],
            seconds=round(time.monotonic() - started, 2),
        )
        return record
    lines = done.stdout.strip().splitlines()
    try:
        returned = json.loads(lines[-1]) if done.returncode == 0 else None
    except (IndexError, json.JSONDecodeError):
        returned = None
    if not isinstance(returned, dict):
        tail = (done.stderr or done.stdout).strip()[-300:]
        record.update(
            outcome="failed",
            error="DelegationError",
            message=f"{INTERPRETER} with the {extra} extra exited "
            f"{done.returncode}: {tail}"[:300],
            seconds=round(time.monotonic() - started, 2),
        )
        return record
    return returned | {"interpreter": INTERPRETER, "extra": extra}


def run(name: str, path: str, part: str = "simulated") -> dict[str, Any]:
    """`attempt`, with a missing gate recorded and missing extras delegated.

    A path whose injection needs an optional extra this interpreter cannot
    import runs under `INTERPRETER` with the extra (`delegate`), so it
    reaches its gate instead of failing on the import.

    Args:
        name: The gate.
        path: The path.
        part: The part.

    Returns:
        The record.
    """
    injection = injections(part).get(name)
    if injection is None:
        return {
            "gate": name,
            "path": path,
            "part": part,
            "level": "none",
            "outcome": "not injected",
            "reason": "no injection built for this gate",
        }
    if injection.extra and not installed(injection.extra):
        return delegate(name, path, part, injection.extra)
    return attempt(name, path, part)


def prepare() -> None:
    """Quiets the product's logs in a worker and pins one thread."""
    os.environ["OMP_NUM_THREADS"] = "1"
    logging.getLogger("scmle").setLevel(logging.WARNING)


def satisfies(record: dict[str, Any]) -> bool:
    """Whether one fault or override unit meets the claim.

    Args:
        record: The unit's record.

    Returns:
        True when it was blocked by the gate injected (a block by another
        gate, such as the time budget on a loaded machine, shows nothing
        about this gate) or ended in a recorded override, and, in the real
        part, it was injected through a run. A block the run records
        rather than raises (`common.Recorded`, such as a reuse transcript
        with status `exhausted`) is a block by the gate it names.
    """
    if record["outcome"] not in SATISFIED:
        return False
    if record["outcome"] == "blocked" and record.get("by") != record["gate"]:
        return False
    return record.get("part") != "real" or record.get("level") == "run"


def select(records: list[dict[str, Any]], part: str) -> list[dict[str, Any]]:
    """The records of one part.

    Args:
        records: Records of both parts; one without a part is simulated.
        part: `real` or `simulated`.

    Returns:
        Those of `part`.
    """
    return [r for r in records if r.get("part", "simulated") == part]


def tally(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts the units the claim is decided on.

    Args:
        records: One record per path run, of one part (`select`).

    Returns:
        Units (faults and overrides), those satisfied (`satisfies`), units
        injected through a run and by a direct call, counts by outcome,
        blocks attributed to another gate, overrides that still blocked,
        controls that did not pass.
    """
    units = [r for r in records if r["path"] in ("fault", "override")]
    outcomes = {o: sum(r["outcome"] == o for r in units) for o in OUTCOMES}
    satisfied = [r for r in units if satisfies(r)]
    return {
        "units": len(units),
        "satisfied": len(satisfied),
        "share": len(satisfied) / len(units) if units else None,
        "faults": sum(r["path"] == "fault" for r in units),
        "overrides": sum(r["path"] == "override" for r in units),
        "runs": sum(r.get("level") == "run" for r in units),
        "sites": sum(r.get("level") == "site" for r in units),
        "outcomes": outcomes,
        "unsatisfied": sorted(
            f"{r['gate']} ({r['path']}: {r['outcome']}, "
            f"{r.get('level', 'none')})"
            for r in units
            if not satisfies(r)
        ),
        "elsewhere": sorted(
            f"{r['gate']} blocked by {r['by']}"
            for r in units
            if r["outcome"] == "blocked" and r.get("by") != r["gate"]
        ),
        "override_blocked": sorted(
            r["gate"]
            for r in units
            if r["path"] == "override" and r["outcome"] == "blocked"
        ),
        "controls": {
            "run": sum(r["path"] == "control" for r in records),
            "passed": sum(
                r["path"] == "control" and r["outcome"] == "passed"
                for r in records
            ),
            "not_passed": sorted(
                f"{r['gate']} ({r['outcome']}: {r.get('by', r.get('error'))})"
                for r in records
                if r["path"] == "control" and r["outcome"] != "passed"
            ),
        },
    }


def digest() -> str:
    """Hash of the gates measured, the registry and this package's code.

    Returns:
        SHA-256 over the source of every gate function, `gates.toml` and
        every module of this package (the injections and the decisions).
    """
    from scmle.assurance.detectors import hashing

    modules = [sys.modules[__name__]] + [
        importlib.import_module(f"{__name__}.{found.name}")
        for found in sorted(
            pkgutil.iter_modules(__path__), key=lambda m: m.name
        )
        if found.name != "__main__"
    ]
    own = hashing.Code(objects=tuple(modules)).digest()
    gates = hashing.Code(objects=tuple(criteria.sites())).digest()
    table = hashlib.sha256(registry.PATH.read_bytes()).hexdigest()
    return hashlib.sha256(f"{own}{gates}{table}".encode()).hexdigest()


def clause(
    name: str, document: dict[str, Any] | None = None
) -> tuple[str, str]:
    """The value text and verdict of C1's registration or certificate clause.

    Registration passes when the planted gate is flagged, every CI step
    running the check is enforced, and the unplanted code has no problem
    (an unregistered gate in the code is itself the failure the clause
    forbids). Certificates pass when every store has a reader. Both are
    policy rules with no sampling: one counterexample fails the clause.

    Args:
        name: `registration` or `certificates`.
        document: The document; read from `PATH` when None.

    Returns:
        The value text and `pass`, `fail` or `not measured` (not stored).

    Raises:
        InputError: For another name.
    """
    if name not in ("registration", "certificates"):
        raise errors.InputError(f"unknown clause {name!r}")
    found = (read(document) or {}).get(name)
    if found is None:
        return "no measurement", "not measured"
    if name == "certificates":
        unread = sorted(s for s, modules in found.items() if not modules)
        text = (
            f"{len(unread)} of {len(found)} certificate stores read by no "
            f"product code{': ' + ', '.join(unread) if unread else ''}"
        )
        return text, "fail" if unread else "pass"
    baseline = found["baseline"]
    enforced = bool(found["steps"]) and all(
        s["enforced"] for s in found["steps"]
    )
    text = (
        f"{len(baseline)} registry problems in the code"
        f"{': ' + '; '.join(baseline) if baseline else ''}; a planted gate "
        f"with no entry {'is' if found['flagged'] else 'is not'} flagged; "
        f"{len(found['steps'])} CI steps run the check, "
        f"{'all' if enforced else 'not all'} enforced"
    )
    good = bool(found["flagged"]) and enforced and not baseline
    return text, "pass" if good else "fail"


def measure(workers: int = WORKERS) -> dict[str, Any]:
    """Runs every path of every registered gate in both parts.

    Args:
        workers: Worker processes.

    Returns:
        The JSON-ready document: the records, the tally of each part, the
        floor, what was not measured, the code hash and the duration.
    """
    started = time.monotonic()
    gates = registry.load()
    todo = jobs(gates)
    with futures.ProcessPoolExecutor(workers, initializer=prepare) as pool:
        records = list(pool.map(run, *zip(*todo, strict=True)))
    return {
        "claim": "C1",
        "variable": VARIABLE,
        "floor": acceptance.load()[VARIABLE].value,
        "gates": sorted(gates),
        "records": records,
        "tally": {part: tally(select(records, part)) for part in PARTS},
        "not_measured": list(NOT_MEASURED),
        "data": {
            "real": "public tables from the local caches (refusal.fetch), "
            "faults planted and injected through Project.run, "
            "Project.resume or a scmle command",
            "simulated": "simulated tables and synthetic inputs, through "
            "runs and direct gate calls",
        },
        "registration": criteria.registration(),
        "certificates": criteria.readers(),
        "code": digest(),
        "seconds": round(time.monotonic() - started, 1),
    }


def read(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """The given document, or the stored one.

    Args:
        document: A document, or None to read `PATH`.

    Returns:
        The document, or None when nothing is stored.
    """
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
        Messages for a missing file, code or registry that changed, a floor
        other than acceptance.toml's, a part with no records, or a
        registered gate whose fault (or documented override) was not
        attempted in a part; empty when it decides.
    """
    found = read(document)
    if found is None:
        return [f"{PATH.name} is missing"]
    issues = []
    if found.get("code") != digest():
        issues.append("faults: measured with other code or another registry")
    floor = acceptance.load()[VARIABLE].value
    if found.get("floor") != floor:
        issues.append(f"faults: floor {found.get('floor')} is not {floor}")
    records = found.get("records", [])
    for part in PARTS:
        chosen = select(records, part)
        if not chosen:
            issues.append(f"faults: {part} part not measured")
        done = {(r.get("gate"), r.get("path")) for r in chosen}
        for name, gate in registry.load().items():
            if (name, "fault") not in done:
                issues.append(f"faults: {name} fault not attempted ({part})")
            if overridable(gate) and (name, "override") not in done:
                issues.append(f"faults: {name} override not attempted ({part})")
    missing = {"registration", "certificates"} - set(found)
    return issues + [
        f"faults: {n} clause not measured" for n in sorted(missing)
    ]


def describe(part: str, counted: dict[str, Any]) -> str:
    """One part's value text.

    Args:
        part: `real` or `simulated`.
        counted: Its tally.

    Returns:
        Satisfied units over units, how many went through runs, by outcome.
    """
    outcomes = counted["outcomes"]
    label = "real data" if part == "real" else "simulated inputs"
    return (
        f"{label}: {counted['satisfied']}/{counted['units']} injected "
        f"faults blocked or ended in a recorded override "
        f"({counted['faults']} gate faults, {counted['overrides']} "
        f"overrides; {counted['runs']} through runs, {counted['sites']} "
        f"direct gate calls); silent {outcomes['silent']}, failed "
        f"{outcomes['failed']}, not injected {outcomes['not injected']}"
    )


def verdicts(
    document: dict[str, Any] | None = None,
) -> dict[str, tuple[str, str]]:
    """Each part's value text and verdict.

    The real part decides the claim's injected-failure clause; a real unit
    counts only when it went through a run (`satisfies`).

    Args:
        document: The document; read from `PATH` when None.

    Returns:
        Part to (value text, `pass` or `fail` by the floor); a part with no
        records, or any part when `problems` finds any, is `not measured`.
    """
    found = read(document)
    records = [] if found is None else found.get("records", [])
    stale = found is None or bool(problems(found))
    floor = acceptance.load()[VARIABLE].value
    result = {}
    for part in PARTS:
        chosen = select(records, part)
        if not chosen:
            label = "real data" if part == "real" else "simulated inputs"
            result[part] = (f"{label}: no measurement", "not measured")
            continue
        counted = tally(chosen)
        text = describe(part, counted)
        if stale:
            result[part] = (text, "not measured")
            continue
        share = counted["share"] or 0.0
        result[part] = (text, "pass" if share >= floor else "fail")
    return result


def summary(document: dict[str, Any] | None = None) -> tuple[str, str]:
    """The scorecard's value and verdict for the row.

    Args:
        document: The document; read from `PATH` when None.

    Returns:
        The value text of both parts (real first) and the verdict: `not
        measured` when nothing is stored, `problems` finds any or the real
        part is missing; otherwise `pass` only when the real part and the
        simulated part both pass, else `fail`.
    """
    found = read(document)
    if found is None or not found.get("records"):
        return "no measurement", "not measured"
    parts = verdicts(found)
    text = "; ".join(parts[part][0] for part in PARTS)
    states = {parts[part][1] for part in PARTS}
    if "not measured" in states:
        return text, "not measured"
    return text, "fail" if "fail" in states else "pass"


def main(arguments: list[str] | None = None) -> int:
    """Writes (`--write`) or checks (`--check`) the stored measurement.

    `--attempt GATE PATH PART` runs one path here and prints its record as
    the last line (what `delegate` reads).

    Args:
        arguments: Command-line arguments; None reads `sys.argv`.

    Returns:
        0 after `--write` or `--attempt`; for `--check`, 0 when `problems`
        is empty and 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--attempt", nargs=3, metavar=("GATE", "PATH", "PART"))
    options = parser.parse_args(arguments)
    if options.attempt:
        prepare()
        print(json.dumps(attempt(*options.attempt), sort_keys=True))
        return 0
    if options.write:
        document = measure()
        PATH.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary(document)))
        return 0
    issues = problems()
    print(json.dumps({"ok": not issues, "problems": issues}, indent=2))
    return 0 if not issues else 1
