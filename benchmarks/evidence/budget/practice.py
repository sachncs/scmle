"""Claim C7, the practice family and kill and resume, in child processes.

The child-process plumbing every budget measurement shares (`spawn`,
`finish`, `kill`, and `child`, the entry point a child runs through
`python -m benchmarks.evidence.budget --child`), the practice project's
budget-compliance runs (`compliance`) and the kill-and-resume runs
(`resumption`), as `benchmarks.evidence.budget` describes them. `current`
hashes this code with the product code it runs, so a stored practice
measurement goes stale with either.
"""

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess  # nosec B404
import sys
import time
from typing import Any

from benchmarks import evidence
from benchmarks import reliability
import scmle.api.project
from scmle.assurance.detectors import hashing
from scmle.contracts import errors
from scmle.pipeline.stages import cost
from scmle.runtime import limits

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "scmle"
# The product packages a `Project(...).run()` executes, from the call to the
# packaged model: what C7 times and kills. A change to any file in them can
# change a run's time, so the stored measurements go stale with it.
PRODUCT = (
    "api",
    "artifacts",
    "contracts",
    "data",
    "evaluation",
    "explainability",
    "models",
    "pipeline",
    "preparation",
    "runtime",
)
MODULE = "benchmarks.evidence.budget"
# Small enough to repeat, large enough that an unloaded laptop finishes the
# preparation, the search and the test inside it (about 8 s on 600 rows).
BUDGET_SECONDS = 20
# Wall time spent on compliance runs before the module stops starting new
# ones. The floor needs at least 299 runs at alpha 0.05; an unloaded run
# takes about 10 s, so 299 runs need about 3,000 s, and 4,200 s leaves room
# to reach RUNS_MAX. A write takes about 70 minutes on an unloaded laptop.
COMPLIANCE_SECONDS = 4200.0
RUNS_MAX = 400
# Past the allowance a run is already over; three times the allowance tells
# a slow run from a stalled one without waiting for a stall to end.
TIMEOUT_FACTOR = 3.0
# Every candidate of the quick project runs well inside this budget, so the
# result does not depend on how fast the machine is.
RESUME_BUDGET_SECONDS = 600
KILL_POINTS = (1, 2, 3)
RESUME_SEED = 0
POLL_SECONDS = 0.02
CHILD_SECONDS = 900.0
# a child mode word and its operands
RUN_ARGUMENTS = 4
RESUME_ARGUMENTS = 3
# Rule of the practice runs stored before the grace was removed, and of
# runs measured now.
OLDRULE = "budget + max(0.1 B, 1 s) grace (removed from the product)"
RULE = "budget + limits.SLACK_SECONDS"


def allowance(budget: float) -> float:
    """The latest wall time a compliant run may take.

    Args:
        budget: The declared time budget in seconds.

    Returns:
        The budget plus the product's enforcement slack, the poll interval
        plus the kill time (`limits.SLACK_SECONDS`).
    """
    return budget + limits.SLACK_SECONDS


def settings() -> dict[str, Any]:
    """The fixed design of the measurement.

    Returns:
        Every constant that changes what is measured.
    """
    return {
        "budget_seconds": BUDGET_SECONDS,
        "allowance_seconds": allowance(BUDGET_SECONDS),
        "slack_seconds": limits.SLACK_SECONDS,
        "diagnostic_allowance_seconds": cost.DIAGNOSTIC_MIN_SECONDS,
        "compliance_seconds": COMPLIANCE_SECONDS,
        "runs_max": RUNS_MAX,
        "timeout_factor": TIMEOUT_FACTOR,
        "resume_budget_seconds": RESUME_BUDGET_SECONDS,
        "kill_points": list(KILL_POINTS),
        "resume_seed": RESUME_SEED,
    }


def project(
    directory: Path, budget: int, seed: int
) -> scmle.api.project.Project:
    """The quick project every child runs.

    Args:
        directory: Output directory of the run.
        budget: Time budget in seconds.
        seed: Seed of the generated data.

    Returns:
        The configured project, hard enforcement.
    """
    return reliability.fast_project(
        reliability.binary_data(seed=seed),
        "y",
        directory,
        budget=budget,
        enforcement="hard",
    )


def clean(value: Any) -> Any:
    """Replaces NaN, which never equals itself, by None, recursively.

    Args:
        value: A JSON-ready value.

    Returns:
        The value with every NaN float replaced by None.
    """
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [clean(item) for item in value]
    return value


def outcome(run: Any) -> dict[str, Any]:
    """The parts of a finished run a resume must reproduce.

    Args:
        run: A completed `results.Run`.

    Returns:
        Selection, scores, test metrics and the trial list.
    """
    evaluation = run.evaluation
    found: dict[str, Any] = clean(
        {
            "selected_model": run.model,
            "selected_params": evaluation["selected"]["params"],
            "selected_cv_score": evaluation["selected"]["score"],
            "test_metrics": evaluation["metrics"],
            "trials": [
                [t.identifier, t.model, str(t.status), t.score]
                for t in run.trials
            ],
        }
    )
    return found


def child(arguments: list[str]) -> int:
    """Runs inside a child process and prints one JSON line.

    Args:
        arguments: `run DIRECTORY BUDGET SEED` or `resume RUN_DIRECTORY
            SEED`.

    Returns:
        0 once the line is printed.

    Raises:
        InputError: For an unknown mode or the wrong number of arguments.
    """
    if arguments[:1] == ["run"] and len(arguments) == RUN_ARGUMENTS:
        directory, budget, seed = arguments[1:]
        built = project(Path(directory), int(budget), int(seed))
        started = time.monotonic()
        run = built.run()
    elif arguments[:1] == ["resume"] and len(arguments) == RESUME_ARGUMENTS:
        frame = reliability.binary_data(seed=int(arguments[2]))
        started = time.monotonic()
        run = scmle.api.project.Project.resume(arguments[1], data=frame)
    else:
        raise errors.InputError(f"unknown child arguments {arguments}")
    seconds = time.monotonic() - started
    print(json.dumps({"seconds": seconds, "outcome": outcome(run)}))
    return 0


def spawn(arguments: list[str], *, quiet: bool) -> subprocess.Popen[str]:
    """Starts this module as a child in its own process group.

    Args:
        arguments: The child's arguments.
        quiet: Whether to cap the child's math libraries at one thread.

    Returns:
        The started process, its output piped.
    """
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), environment.get("PYTHONPATH", "")]
    )
    if quiet:
        environment["OMP_NUM_THREADS"] = "1"
    command = [sys.executable, "-m", MODULE, "--child", *arguments]
    return subprocess.Popen(  # nosec B603
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def kill(process: subprocess.Popen[str]) -> None:
    """Kills a child and every process it started, then reaps it.

    Args:
        process: A child started by `spawn`.
    """
    # the group may already have exited
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.communicate()


def finish(process: subprocess.Popen[str], timeout: float) -> dict[str, Any]:
    """Waits for a child and reads its line.

    Args:
        process: A child started by `spawn`.
        timeout: Seconds to wait before killing it.

    Returns:
        `seconds` and `outcome` from the child, or `error` with the tail
        of its output, and `timed_out`.
    """
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill(process)
        return {"timed_out": True, "error": f"killed after {timeout:.0f} s"}
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if process.returncode != 0 or not lines:
        return {"timed_out": False, "error": err[-600:]}
    found: dict[str, Any] = json.loads(lines[-1])
    found["timed_out"] = False
    return found


def comply(seed: int, directory: Path) -> dict[str, Any]:
    """One budget-compliance run.

    Args:
        seed: Data seed of the run.
        directory: Scratch directory for the run.

    Returns:
        The seed, wall time, load average, outcome and whether it is
        compliant.
    """
    limit = allowance(BUDGET_SECONDS)
    load = os.getloadavg()[0]
    started = time.monotonic()
    process = spawn(
        ["run", str(directory), str(BUDGET_SECONDS), str(seed)], quiet=False
    )
    found = finish(process, TIMEOUT_FACTOR * limit)
    seconds = found.get("seconds")
    return {
        "seed": seed,
        "load": round(load, 1),
        "process_seconds": round(time.monotonic() - started, 2),
        "run_seconds": None if seconds is None else round(seconds, 2),
        "completed": "outcome" in found,
        "timed_out": found["timed_out"],
        "error": found.get("error", ""),
        "compliant": seconds is not None and seconds <= limit,
    }


def compliance(scratch: Path) -> dict[str, Any]:
    """Runs compliance runs until the time or run limit.

    Args:
        scratch: Directory for the runs.

    Returns:
        The runs, the counts and the allowance.
    """
    started = time.monotonic()
    runs: list[dict[str, Any]] = []
    while len(runs) < RUNS_MAX:
        if time.monotonic() - started >= COMPLIANCE_SECONDS:
            break
        seed = len(runs)
        runs.append(comply(seed, scratch / f"comply_{seed}"))
        print(f"budget run {seed}: {runs[-1]['run_seconds']}", file=sys.stderr)
    limit = allowance(BUDGET_SECONDS)
    lenient = limit + cost.DIAGNOSTIC_MIN_SECONDS
    return {
        "allowance_seconds": limit,
        "trials": len(runs),
        "hits": sum(r["compliant"] for r in runs),
        "within_allowance_plus_diagnostics": sum(
            r["run_seconds"] is not None and r["run_seconds"] <= lenient
            for r in runs
        ),
        "runs": runs,
    }


def checkpoints(directory: Path) -> int:
    """Trial checkpoints written so far under an output directory.

    Args:
        directory: The output directory of one run.

    Returns:
        The number of `trial_*.json` files.
    """
    return len(list(directory.glob("run_*/trials/trial_*.json")))


def differences(
    reference: dict[str, Any], resumed: dict[str, Any]
) -> list[str]:
    """Fields of a resumed outcome that differ from the reference.

    Args:
        reference: The uninterrupted run's outcome.
        resumed: The resumed run's outcome.

    Returns:
        One message per differing field; empty when identical.
    """
    keys = sorted(set(reference) | set(resumed))
    return [
        f"{key}: {reference.get(key)!r} != {resumed.get(key)!r}"
        for key in keys
        if reference.get(key) != resumed.get(key)
    ]


def interrupt(
    point: int, directory: Path, reference: dict[str, Any]
) -> dict[str, Any]:
    """Kills one run after `point` checkpoints and resumes it.

    Args:
        point: Trial checkpoints to wait for before the kill.
        directory: Scratch output directory of this run.
        reference: The uninterrupted run's outcome.

    Returns:
        How many checkpoints existed at the kill, whether the run had
        already finished, the resume's error if any, the differences and
        whether the resumed result is identical.
    """
    process = spawn(
        [
            "run",
            str(directory),
            str(RESUME_BUDGET_SECONDS),
            str(RESUME_SEED),
        ],
        quiet=True,
    )
    deadline = time.monotonic() + CHILD_SECONDS
    while checkpoints(directory) < point and process.poll() is None:
        if time.monotonic() > deadline:
            break
        time.sleep(POLL_SECONDS)
    early = process.poll() is not None
    kill(process)
    killed = checkpoints(directory)
    runs = sorted(directory.glob("run_*"))
    if early or not runs:
        return {
            "point": point,
            "checkpoints_at_kill": killed,
            "finished_before_kill": early,
            "error": "the run ended before the kill point",
            "differences": [],
            "identical": False,
        }
    found = finish(
        spawn(["resume", str(runs[-1]), str(RESUME_SEED)], quiet=True),
        CHILD_SECONDS,
    )
    differ = (
        differences(reference, found["outcome"]) if "outcome" in found else []
    )
    created = history(runs[-1])
    if created != ["run created", "run resumed"]:
        differ.append(f"run history {created!r}")
    return {
        "point": point,
        "checkpoints_at_kill": killed,
        "finished_before_kill": False,
        "error": found.get("error", ""),
        "created": created,
        "differences": differ,
        "identical": "outcome" in found and not differ,
    }


def history(run: Path) -> list[str]:
    """The reasons of every `state.CREATED` event of a run.

    Args:
        run: A run directory.

    Returns:
        The reasons in order; a killed and resumed run has `run created`
        then `run resumed`.
    """
    path = run / "events.jsonl"
    if not path.exists():
        return []
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [e["reason"] for e in events if e["kind"] == "state.CREATED"]


def resumption(scratch: Path) -> dict[str, Any]:
    """The uninterrupted reference run and every kill and resume.

    Args:
        scratch: Directory for the runs.

    Returns:
        The reference outcome, the cases and the count of identical ones.

    Raises:
        ScmleError: If the uninterrupted reference run fails.
    """
    reference = finish(
        spawn(
            [
                "run",
                str(scratch / "reference"),
                str(RESUME_BUDGET_SECONDS),
                str(RESUME_SEED),
            ],
            quiet=True,
        ),
        CHILD_SECONDS,
    )
    if "outcome" not in reference:
        raise errors.ScmleError(
            "the uninterrupted reference run failed",
            {"error": reference.get("error", "")},
        )
    cases = [
        interrupt(point, scratch / f"kill_{point}", reference["outcome"])
        for point in KILL_POINTS
    ]
    return {
        "reference": reference["outcome"],
        "cases": cases,
        "identical": sum(c["identical"] for c in cases),
        "trials": len(cases),
    }


def current() -> str:
    """Hash of the code that decides what is measured.

    Returns:
        The combined hash of this module's practice and resume code and of
        the product code they run (`product`).
    """
    own = hashing.Code(
        objects=(
            allowance,
            settings,
            project,
            clean,
            outcome,
            child,
            finish,
            comply,
            compliance,
            checkpoints,
            differences,
            interrupt,
            history,
            resumption,
            reliability.fast_project,
            reliability.binary_data,
            product,
        )
    ).digest()
    return hashlib.sha256(f"{own}{product()}".encode()).hexdigest()


def product(package: Path = PACKAGE) -> str:
    """Hash of the product code a run executes.

    Args:
        package: The `scmle` package directory.

    Returns:
        `benchmarks.evidence.source` of the `PRODUCT` packages.
    """
    return evidence.source(PRODUCT, package)
