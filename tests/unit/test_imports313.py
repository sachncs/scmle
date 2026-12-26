"""Every scmle module imports under Python 3.13, the oldest interpreter checked.

The suite runs on the free-threaded 3.14 build, so syntax or standard-library
use that 3.13 lacks would pass here and break for a user on 3.13
(`requires-python = ">=3.11"`). This test imports every module of the package
in one fresh 3.13 process, made by `uv run --isolated --python 3.13`, which
installs the project's locked core dependencies into a throwaway
environment and leaves the repository's `.venv` alone. It is skipped where
`uv` or a 3.13 interpreter is not available.

A module that needs an optional extra (its import raises
`ModuleNotFoundError` for a package outside scmle) is logged and not counted
as a failure: the extras are not installed in the throwaway environment, and
whether an extra installs on 3.13 is the release check's question, not this
one. Every other error fails the test.
"""

import json
import logging
import pathlib
import shutil
import subprocess

import pytest

logger = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "scmle"
VERSION = "3.13"
# Seconds for the whole child: creating the throwaway environment took under
# 1 s from uv's cache and importing all 861 modules about 50 s on an M3 Pro
# (2026-12-26); about ten times that leaves room for a cold cache and a busy
# machine without letting a hung import stall the suite.
TIMEOUT = 600
# The child reads module names from stdin and prints, as one JSON object,
# each module that failed with its error type, message and, for a missing
# module, the missing name.
CHILD = """
import importlib
import json
import sys
import traceback

failed = {}
for name in json.load(sys.stdin):
    try:
        importlib.import_module(name)
    except BaseException as error:
        failed[name] = {
            "type": type(error).__name__,
            "message": str(error),
            "missing": getattr(error, "name", None),
            "trace": traceback.format_exc(limit=3),
        }
print(json.dumps({"version": sys.version, "failed": failed}))
"""


class TestImports313:
    """Every scmle module imports in a fresh Python 3.13 process."""

    @classmethod
    def available(cls) -> bool:
        """Whether `uv` is on the PATH and finds a 3.13 interpreter.

        Returns:
            True when `uv python find 3.13` succeeds.
        """
        if shutil.which("uv") is None:
            return False
        found = subprocess.run(
            ["uv", "python", "find", VERSION],
            capture_output=True,
            text=True,
            check=False,
        )
        return found.returncode == 0

    @classmethod
    def modules(cls) -> list[str]:
        """The dotted name of every module of the package.

        Returns:
            Sorted names; `__main__` modules are left out, because importing
            one runs the command line.
        """
        names = []
        for path in PACKAGE.rglob("*.py"):
            if "__pycache__" in path.parts or path.stem == "__main__":
                continue
            parts = path.relative_to(ROOT).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            names.append(".".join(parts))
        return sorted(names)

    @classmethod
    def optional(cls, failure: dict[str, str | None]) -> bool:
        """Whether a failure is only an optional extra that is not installed.

        Args:
            failure: One entry of the child's `failed` map.

        Returns:
            True for a `ModuleNotFoundError` naming a package outside scmle.
        """
        missing = failure.get("missing") or ""
        return (
            failure["type"] == "ModuleNotFoundError"
            and bool(missing)
            and missing.split(".")[0] != "scmle"
        )

    def test_the_module_list_holds_the_package(self):
        names = self.modules()
        assert "scmle" in names
        assert not any(n.endswith("__main__") for n in names)

    def test_every_module_imports_under_python_313(self):
        if not self.available():
            pytest.skip(
                f"uv with a Python {VERSION} interpreter is not available"
            )
        names = self.modules()
        done = subprocess.run(
            [
                "uv",
                "run",
                "--isolated",
                "--no-dev",
                "--python",
                VERSION,
                "python",
                "-c",
                CHILD,
            ],
            cwd=ROOT,
            input=json.dumps(names),
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        result = json.loads(done.stdout.strip().splitlines()[-1])
        assert result["version"].startswith(VERSION)
        failed = result["failed"]
        extras = sorted(n for n, f in failed.items() if self.optional(f))
        broken = {
            n: f"{f['type']}: {f['message']}"
            for n, f in failed.items()
            if not self.optional(f)
        }
        logger.info(
            "imported %d of %d modules under %s; %d need an extra: %s",
            len(names) - len(failed),
            len(names),
            result["version"].split()[0],
            len(extras),
            ", ".join(extras),
        )
        assert broken == {}
