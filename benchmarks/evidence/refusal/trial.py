"""One C14 run: the product end to end, and the gate that refused it."""

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

from benchmarks.evidence.refusal import roster
from scmle.contracts import errors

ROOT = pathlib.Path(__file__).resolve().parents[3]
GATES = ROOT / "gates.toml"
# Policy: seconds of training budget per run; short, as a quick first look.
BUDGET = 30
# Policy: a run is killed past this; 12 times the budget allows a loaded
# laptop (one run at a 60 s budget took 514 s with load average 60).
TIMEOUT = 360
DEAD = "http://127.0.0.1:9"


def registry(path: pathlib.Path = GATES) -> dict[str, str]:
    """Raising site to gate name, from the gate registry.

    Args:
        path: The registry file.

    Returns:
        Each `module:qualified.name` site mapped to its gate's dotted name.
    """

    def walk(tree: dict[str, Any], prefix: tuple[str, ...]) -> dict[str, str]:
        """Flattens the nested tables of dotted gate names.

        Args:
            tree: A table of the registry.
            prefix: The names above it.

        Returns:
            Site to gate for every gate below it.
        """
        found: dict[str, str] = {}
        for key, value in tree.items():
            if isinstance(value, dict) and "site" in value:
                found[str(value["site"])] = ".".join((*prefix, key))
            elif isinstance(value, dict):
                found.update(walk(value, (*prefix, key)))
        return found

    return walk(tomllib.loads(path.read_text(encoding="utf-8")), ())


def locate(error: BaseException, sites: dict[str, str]) -> tuple[str, str]:
    """The registered gate that raised a refusal.

    Args:
        error: The refusal raised by the run.
        sites: As returned by `registry`.

    Returns:
        The gate and its site, from the innermost traceback frame that the
        registry lists; `unregistered` and the innermost frame when none is.
    """
    frames = []
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        module = frame.f_globals.get("__name__", "")
        frames.append(f"{module}:{frame.f_code.co_qualname}")
        trace = trace.tb_next
    for site in reversed(frames):
        if site in sites:
            return sites[site], site
    return "unregistered", frames[-1] if frames else ""


def attempt(task: roster.Task, budget: int = BUDGET) -> dict[str, Any]:
    """Runs one task end to end and records how it ended.

    Args:
        task: The task.
        budget: Training budget in seconds.

    Returns:
        The task's name, kind and group; the outcome (`model`, `refused`
        or `failed`); for a refusal, the gate, site and message; for a
        failure, the error type and message; the selected model; seconds.
    """
    import scmle.api.project

    started = time.monotonic()
    record: dict[str, Any] = {
        "name": task.name,
        "kind": task.kind,
        "group": task.group,
    }
    try:
        frame, target, options = task.build()
        record["rows"] = len(frame)
        with tempfile.TemporaryDirectory() as folder:
            result = scmle.api.project.Project(
                data=frame,
                target=target,
                budget=budget,
                directory=folder,
                **options,
            ).run()
            record["outcome"] = "model"
            record["model"] = result.model
    except (errors.BlockedError, errors.LeakageError) as error:
        gate, site = locate(error, registry())
        record.update(
            outcome="refused",
            gate=gate,
            site=site,
            error=type(error).__name__,
            message=str(error)[:500],
        )
    except Exception as error:  # noqa: BLE001 -- every ending is recorded
        record.update(
            outcome="failed",
            error=type(error).__name__,
            category=getattr(error, "category", ""),
            message=str(error)[:500],
        )
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def launch(
    name: str, folder: pathlib.Path, budget: int, opened: bool = False
) -> dict[str, Any]:
    """Runs one task in a fresh process with the network cut.

    Args:
        name: The task's name.
        folder: Where the process writes its record.
        budget: Training budget in seconds.
        opened: Whether the acceptance split is open (stage D); passed on
            so the child admits an acceptance task.

    Returns:
        The record; `unfinished` when the process outlives `TIMEOUT` or
        writes nothing.
    """
    output = folder / f"{name}.json"
    environment = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        environment[key] = DEAD
    environment["HF_HUB_OFFLINE"] = "1"
    command = [
        sys.executable,
        "-m",
        "benchmarks.evidence.refusal",
        "--task",
        name,
        "--out",
        str(output),
        "--budget",
        str(budget),
        *(["--acceptance"] if opened else []),
    ]
    started = time.monotonic()
    with contextlib.suppress(subprocess.TimeoutExpired):
        subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT,
            check=False,
        )
    if output.exists():
        return dict(json.loads(output.read_text(encoding="utf-8")))
    return {
        "name": name,
        "outcome": "unfinished",
        "seconds": round(time.monotonic() - started, 1),
    }
