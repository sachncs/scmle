"""Rebuilds a bundle's environment from its manifest and retrains it.

`Rebuilt.rebuild` first requires the bundle to trace (`origin.Report.trace`),
so the data and configuration it retrains from are the ones the manifest
names. Then, from the manifest alone, it:

1. creates a fresh virtual environment with ``uv`` at the manifest's Python
   version and installs exactly the manifest's pins (``--no-deps``: a pin
   the manifest forgot fails the rebuild rather than being resolved);
2. installs scmle editable from a fresh clone of the repository checked out
   at the manifest's commit (never the working tree), so the retrained
   bundle records that commit too;
3. retrains in a new process of that environment, isolated from the caller's
   ``sys.path``, with the run's stored configuration, the manifest's thread
   counts and the data staged where the configuration names it;
4. compares every bundle member byte for byte and the locked-test metrics
   within a relative tolerance.
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import tempfile
import time
from typing import Any

from scmle.contracts import errors
from scmle.trail import origin

logger = logging.getLogger(__name__)

# Policy: the relative metric tolerance when bundle bytes differ. The
# summation-order error of a float64 reduction over n terms is at most
# n * eps relative (Higham, Accuracy and Stability, 2nd ed., section 4.2);
# n = 2**32 terms bounds every metric a run computes, so 2**32 * 2.2e-16 =
# 9.5e-7, rounded up to 1e-6 (also `cross_platform_tol` in acceptance.toml).
TOLERANCE = 1e-6
# Policy: one retraining of a run may take its own time budget; installing
# and training a quick project took under five minutes when measured, so an
# hour bounds a hung process, not a slow one.
SECONDS = 3600.0
RUNS = "runs"
# uv's names for the operating system and the machine that `platform.platform`
# records in the manifest (for example `macOS-26.7.6-arm64-arm-64bit-Mach-O`),
# so the rebuilt interpreter has the architecture the bundle was trained on
# and not merely its version.
SYSTEMS = {"macos": "macos", "linux": "linux", "windows": "windows"}
MACHINES = {
    "arm64": "aarch64",
    "aarch64": "aarch64",
    "x86_64": "x86_64",
    "amd64": "x86_64",
}
# Thread variables set from the manifest's thread counts, by library.
THREADS = {
    "openmp": "OMP_NUM_THREADS",
    "openblas": "OPENBLAS_NUM_THREADS",
    "mkl": "MKL_NUM_THREADS",
}
# Retrains a stored configuration with the rebuilt scmle: the arguments are
# the configuration file and the output directory.
PROGRAM = """
import pathlib, sys
from scmle.contracts import tasks
from scmle.pipeline import orchestrator
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
run = orchestrator.Orchestrator(tasks.Config.model_validate_json(text)).run(
    sys.argv[2]
)
sys.stdout.write(f"{run.directory}\\n")
"""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Replica:
    """Rebuilds one bundle's environment from its manifest.

    Attributes:
        manifest: The bundle's parsed manifest.
        seconds: The time budget of one command of the rebuild.
    """

    manifest: Mapping[str, Any]
    seconds: float = SECONDS

    def execute(
        self,
        command: list[str],
        what: str,
        cwd: Path | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> str:
        """Runs one command of the rebuild.

        Args:
            command: The command and its arguments.
            what: What it does, for the error message.
            cwd: Its working directory.
            environment: Its environment variables; the caller's when None.

        Returns:
            Its standard output.

        Raises:
            ArtifactError: If it cannot start, times out or fails.
        """
        try:
            done = subprocess.run(  # noqa: S603 -- arguments built here  # nosec B603
                command,
                cwd=cwd,
                env=dict(environment) if environment is not None else None,
                capture_output=True,
                text=True,
                timeout=self.seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            logger.debug("%s did not finish: %s", what, type(error).__name__)
            raise errors.ArtifactError(f"{what} failed: {error}") from error
        if done.returncode != 0:
            logger.debug("%s exited with %d", what, done.returncode)
            raise errors.ArtifactError(
                f"{what} failed ({done.returncode}):\n{done.stderr[-4000:]}"
            )
        return done.stdout

    def requirements(self) -> list[str]:
        """The pins of the bundle's environment, without scmle itself.

        Returns:
            One ``name==version`` line per pinned distribution, sorted.

        Raises:
            ArtifactError: If the manifest records no environment.
        """
        pins = dict(self.manifest.get("environment") or {})
        if not pins:
            logger.debug("refused a manifest without an environment")
            raise errors.ArtifactError("the manifest records no environment")
        return sorted(
            f"{name}=={version}"
            for name, version in pins.items()
            if origin.Environment.normalize(name) != "scmle"
        )

    @staticmethod
    def interpreter(directory: Path) -> Path:
        """The Python executable of a virtual environment.

        Args:
            directory: The environment directory.

        Returns:
            ``Scripts/python.exe`` on Windows, else ``bin/python``.
        """
        if os.name == "nt":
            return directory / "Scripts" / "python.exe"
        return directory / "bin" / "python"

    def checkout(self, repository: Path, target: Path) -> Path:
        """Clones a repository and checks the manifest's commit out.

        The repository is left untouched.

        Args:
            repository: The repository holding the commit.
            target: The directory to clone into (must not exist).

        Returns:
            `target`.

        Raises:
            ArtifactError: If git is missing or the clone or checkout fails.
        """
        commit = str(self.manifest["commit"])
        executable = shutil.which("git")
        if executable is None:
            logger.debug("refused to check out without git")
            raise errors.ArtifactError("git is not installed; cannot check out")
        self.execute(
            [
                executable,
                "clone",
                "--quiet",
                "--no-checkout",
                str(repository),
                str(target),
            ],
            "cloning the repository",
        )
        self.execute(
            [
                executable,
                "-C",
                str(target),
                "checkout",
                "--quiet",
                "--detach",
                commit,
            ],
            f"checking out {commit}",
        )
        return target

    def provision(self, directory: Path, repository: Path) -> Path:
        """Builds a fresh environment from the manifest alone.

        The interpreter is asked for by version, and by operating system and
        architecture when the manifest's platform names them (`SYSTEMS`,
        `MACHINES`), so a machine holding interpreters of two architectures
        rebuilds with the one the bundle was trained on.

        Args:
            directory: A new directory for the environment, the pins and the
                checked-out source.
            repository: The repository holding the manifest's commit.

        Returns:
            The environment's Python executable.

        Raises:
            ArtifactError: If uv is missing or any step fails.
        """
        uv = shutil.which("uv")
        if uv is None:
            logger.debug("refused to rebuild without uv")
            raise errors.ArtifactError("uv is not installed; cannot rebuild")
        parts = str(self.manifest.get("platform", "")).lower().split("-")
        system = SYSTEMS.get(parts[0])
        machine = next((MACHINES[p] for p in parts if p in MACHINES), None)
        wanted = str(self.manifest["python"])
        if system is not None and machine is not None:
            wanted = f"cpython-{wanted}-{system}-{machine}"
        environment = directory / "environment"
        self.execute(
            [uv, "venv", "--python", wanted, str(environment)],
            "creating the environment",
        )
        python = self.interpreter(environment)
        pins = directory / "requirements.txt"
        pins.write_text(
            "\n".join(self.requirements()) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        self.execute(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "-r",
                str(pins),
            ],
            "installing the pinned environment",
        )
        code = self.checkout(repository, directory / "source")
        self.execute(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "-e",
                str(code),
            ],
            "installing scmle at the commit",
        )
        logger.info("provisioned the environment of a bundle")
        return python

    def threads(self, key: str | bytes | None = None) -> dict[str, str]:
        """The caller's environment with the manifest's thread counts.

        Args:
            key: The signing key the retraining signs with, if any.

        Returns:
            The variables for the retraining process: the caller's, without
            ``PYTHONPATH`` and ``VIRTUAL_ENV``, one thread variable per
            library in the manifest's `threads`, and ``SCMLE_SIGNING_KEY``
            when a key is given.
        """
        variables = {
            name: value
            for name, value in os.environ.items()
            if name not in {"PYTHONPATH", "VIRTUAL_ENV"}
        }
        for library, count in dict(self.manifest.get("threads") or {}).items():
            if library in THREADS:
                variables[THREADS[library]] = str(count)
        if key is not None:
            variables["SCMLE_SIGNING_KEY"] = (
                key.decode() if isinstance(key, bytes) else key
            )
        return variables

    def retrain(
        self,
        python: Path,
        config: Path,
        workspace: Path,
        variables: Mapping[str, str],
    ) -> Path:
        """Trains the stored configuration again with the rebuilt environment.

        Args:
            python: The rebuilt environment's Python.
            config: The run's ``config.json``.
            workspace: The working directory, holding the staged data.
            variables: The process environment.

        Returns:
            The new run directory.

        Raises:
            ArtifactError: If the training fails or names no run directory.
        """
        printed = self.execute(
            [str(python), "-I", "-c", PROGRAM, str(config), RUNS],
            "retraining",
            cwd=workspace,
            environment=variables,
        )
        lines = printed.strip().splitlines()
        run = Path(lines[-1]) if lines else Path()
        if not run.is_absolute():
            run = workspace / run
        if not lines or not (run / "model").is_dir():
            logger.debug("the retraining named no run directory")
            raise errors.ArtifactError(
                f"the retraining named no run: {printed!r}"
            )
        return run


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metrics:
    """The locked-test metrics of one run.

    Attributes:
        values: Metric name to value; an undefined metric is NaN.
    """

    values: Mapping[str, float]

    @classmethod
    def read(cls, run: Path) -> "Metrics":
        """Reads the locked-test metrics of a run.

        Args:
            run: The run directory.

        Returns:
            The metrics from its ``evaluation.json``; a metric stored as null
            (undefined) is NaN.

        Raises:
            ArtifactError: If the run has no readable evaluation.
        """
        path = run / origin.EVALUATION
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.debug("refused a run without a readable evaluation")
            raise errors.ArtifactError(
                f"{path} is not readable: {error}"
            ) from error
        values = found.get("metrics") if isinstance(found, dict) else None
        if not isinstance(values, dict) or not all(
            value is None or isinstance(value, int | float)
            for value in values.values()
        ):
            logger.debug("refused an evaluation without numeric metrics")
            raise errors.ArtifactError(f"{path} records no numeric metrics")
        return cls(
            values={
                name: math.nan if value is None else float(value)
                for name, value in values.items()
            }
        )

    def gap(self, other: "Metrics") -> dict[str, float]:
        """The largest absolute and relative gap to another set of metrics.

        Args:
            other: The metrics compared with.

        Returns:
            `absolute` and `relative`; a pair's relative gap is its absolute
            gap over the larger magnitude (zero when both are zero). A metric
            only one side has, or that is not finite, gives an infinite gap.
        """
        first, second = self.values, other.values
        largest, ratio = 0.0, 0.0
        for name in sorted(set(first) | set(second)):
            if name not in first or name not in second:
                return {"absolute": float("inf"), "relative": float("inf")}
            one, two = float(first[name]), float(second[name])
            if math.isnan(one) or math.isnan(two):
                if not (math.isnan(one) and math.isnan(two)):
                    return {"absolute": float("inf"), "relative": float("inf")}
                continue
            difference = abs(one - two)
            scale = max(abs(one), abs(two))
            largest = max(largest, difference)
            ratio = max(ratio, difference / scale if scale else 0.0)
        return {"absolute": largest, "relative": ratio}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rebuilt:
    """The outcome of rebuilding one bundle.

    Attributes:
        bundle: The original bundle directory.
        python: The rebuilt interpreter's version text.
        pins: The number of distributions installed from the manifest.
        commit: The commit scmle was installed from.
        members: The members compared.
        differing: Members whose bytes differ, or that only one side has.
        original: The original run's locked-test metrics.
        replayed: The rebuilt run's locked-test metrics.
        gap: The largest absolute and relative metric gap.
        tolerance: The relative metric tolerance.
        seconds: Wall-clock seconds the rebuild took.
    """

    bundle: str
    python: str
    pins: int
    commit: str
    members: tuple[str, ...]
    differing: tuple[str, ...]
    original: dict[str, float]
    replayed: dict[str, float]
    gap: dict[str, float]
    tolerance: float
    seconds: float

    @property
    def identical(self) -> bool:
        """Whether every compared member is byte-identical."""
        return not self.differing

    @property
    def within(self) -> bool:
        """Whether the metrics agree within the tolerance."""
        return self.gap["relative"] <= self.tolerance

    @property
    def reproduced(self) -> bool:
        """Whether the bytes are identical or the metrics agree."""
        return self.identical or self.within

    def encode(self) -> dict[str, Any]:
        """A JSON-ready record.

        Returns:
            The attributes with `identical`, `within` and `reproduced`.
        """
        record = dataclasses.asdict(self)
        record["members"] = list(self.members)
        record["differing"] = list(self.differing)
        record["identical"] = self.identical
        record["within"] = self.within
        record["reproduced"] = self.reproduced
        return record

    @staticmethod
    def retrace(
        bundle: str | Path,
        *,
        run: str | Path | None,
        repository: str | Path | None,
        data: str | Path | None,
        key: str | bytes | None,
    ) -> origin.Report:
        """Traces a bundle and refuses one that does not trace.

        Args:
            bundle: The bundle directory.
            run: The run directory that built it.
            repository: The git repository holding the bundle's commit.
            data: The data file, when the recorded source cannot be found.
            key: The signing key.

        Returns:
            The trace, which traces.

        Raises:
            ArtifactError: If the bundle does not trace.
        """
        report = origin.Report.trace(
            bundle, run=run, repository=repository, data=data, key=key
        )
        if not report.traced:
            logger.debug("refused to rebuild a bundle that does not trace")
            raise errors.ArtifactError(
                "the bundle does not trace, so it cannot be rebuilt: "
                + "; ".join(report.problems())
            )
        return report

    @classmethod
    def rebuild(
        cls,
        bundle: str | Path,
        *,
        run: str | Path | None = None,
        repository: str | Path | None = None,
        data: str | Path | None = None,
        key: str | bytes | None = None,
        workspace: str | Path | None = None,
        tolerance: float = TOLERANCE,
    ) -> "Rebuilt":
        """Rebuilds a bundle's environment from its manifest and retrains it.

        Args:
            bundle: The bundle directory.
            run: The run directory that built it (see `origin.Report.trace`).
            repository: The git repository holding the bundle's commit.
            data: The data file, when the recorded source cannot be found.
            key: The signing key; the retraining signs with it too.
            workspace: A directory for the environment and the retraining; a
                temporary one, removed afterwards, when None.
            tolerance: The relative metric tolerance (see `TOLERANCE`).

        Returns:
            The comparison of the rebuilt bundle with the original.

        Raises:
            ArtifactError: If the bundle does not trace, or a rebuild step
                fails.
            InputError: If the run read an in-memory frame or its data cannot
                be staged where its configuration names it.
        """
        started = time.monotonic()
        report = cls.retrace(
            bundle, run=run, repository=repository, data=data, key=key
        )
        folder = origin.Bundle(path=Path(bundle))
        replica = Replica(manifest=folder.manifest())
        source = (
            Path(repository)
            if repository is not None
            else origin.Repository.running().path
        )
        with tempfile.TemporaryDirectory(prefix="scmle-rebuild-") as scratch:
            root = Path(workspace) if workspace is not None else Path(scratch)
            root.mkdir(parents=True, exist_ok=True)
            python = replica.provision(root / "build", source)
            version = replica.execute(
                [str(python), "-I", "-VV"], "reading the interpreter"
            )
            config = Path(report.run) / origin.CONFIG
            uri = str(
                json.loads(config.read_text(encoding="utf-8"))["data"]["uri"]
                or ""
            )
            work = root / "work"
            work.mkdir(parents=True, exist_ok=True)
            report.stage(uri, work)
            replayed = replica.retrain(
                python, config, work, replica.threads(key)
            )
            names = folder.members(replica.manifest)
            original = Metrics.read(Path(report.run))
            again = Metrics.read(replayed)
            rebuilt = cls(
                bundle=str(folder.path),
                python=version.strip(),
                pins=len(replica.requirements()),
                commit=str(replica.manifest["commit"]),
                members=tuple(names),
                differing=folder.compare(replayed / "model", names),
                original=dict(original.values),
                replayed=dict(again.values),
                gap=original.gap(again),
                tolerance=tolerance,
                seconds=round(time.monotonic() - started, 1),
            )
        logger.info("rebuilt a bundle: reproduced %s", rebuilt.reproduced)
        return rebuilt
