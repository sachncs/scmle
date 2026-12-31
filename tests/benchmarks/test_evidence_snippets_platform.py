"""A page runs on the measuring interpreter, and a missing tool is not run.

The C12 run of 2026-12 failed snippets for the harness's own environment, not
the docs: on an arm64 machine whose interpreter is free-threaded CPython 3.14,
`uv venv` without `--python` chose an x86_64 CPython 3.14 that uv also
manages, so LightGBM could not load the arm64 `libomp` (README.md:49), uv
resolved `ray` for `macosx_26_0_x86_64` (docs/RELEASING.md:26), and no
`torch` or `onnxruntime` wheel existed for that interpreter; a page whose
install failed then failed every later block for the missing `numpy` and
`sklearn`. Each page now gets an environment of the measuring interpreter,
and uv inside a page finds that interpreter only; a block that needs a tool
or a wheel this machine lacks is `skipped` with the reason, which counts
against the clause and never as run.
"""

import json
import platform
import shutil
import subprocess
import sys
import sysconfig
import textwrap

import pytest

from benchmarks.evidence import snippets
from benchmarks.evidence.snippets import availability
from benchmarks.evidence.snippets import extraction
from benchmarks.evidence.snippets import terminal

uv = shutil.which("uv")
needs = pytest.mark.skipif(uv is None, reason="the bench needs uv")
PROBE = (
    "import json, platform, sys, sysconfig; print(json.dumps(["
    "platform.machine(), sys.version_info[:2], "
    "bool(sysconfig.get_config_var('Py_GIL_DISABLED'))]))"
)
TORCH = (
    "ERROR: Could not find a version that satisfies the requirement "
    'torch>=2.8; extra == "deeplearning" (from scmle[deeplearning]) '
    "(from versions: none)\n"
    'ERROR: No matching distribution found for torch>=2.8; extra == "deeplearning"'
)
RAY = (
    "error: Distribution `ray==2.59.0 @ registry+https://pypi.org/simple` "
    "can't be installed because it doesn't have a source distribution or "
    "wheel for the current platform\n\n"
    "hint: You're on macOS (`macosx_26_0_arm64`), but `ray` (v2.59.0) only "
    "has wheels for the following platforms: `manylinux2014_x86_64`"
)


class TestEvidenceSnippetsPlatform:
    """The evidence snippets platform tests."""

    @staticmethod
    def expected():
        """What `PROBE` prints for the measuring interpreter."""
        return [
            platform.machine(),
            list(sys.version_info[:2]),
            bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        ]

    @staticmethod
    def project(folder):
        """A one-module project with a lock file, committed like a snapshot."""
        folder.mkdir()
        (folder / "pyproject.toml").write_text(
            textwrap.dedent(
                """\
            [project]
            name = "probe"
            version = "1.0"
            requires-python = ">=3.11"
            dependencies = []

            [build-system]
            requires = ["hatchling"]
            build-backend = "hatchling.build"
            """
            ),
            encoding="utf-8",
        )
        package = folder / "probe"
        package.mkdir()
        (package / "__init__.py").write_text(
            "NAME = 'probe'\n", encoding="utf-8"
        )
        subprocess.run(
            [uv, "lock", "--quiet"], cwd=folder, check=True, capture_output=True
        )
        return folder

    @staticmethod
    def run(page, tmp_path, name="docs/PAGE.md"):
        return terminal.follow(extraction.extract(page, name), tmp_path, 120.0)

    @needs
    def test_the_page_environment_is_the_measuring_interpreter(self, tmp_path):
        bench = terminal.furnish(self.project(tmp_path / "source"), tmp_path)
        folder = terminal.install(bench, tmp_path / "environment")

        done = subprocess.run(
            [str(folder / "python"), "-c", PROBE],
            capture_output=True,
            text=True,
            check=True,
        )

        assert json.loads(done.stdout) == self.expected()

    @needs
    def test_uv_inside_a_page_finds_the_measuring_interpreter(self, tmp_path):
        # A page's own `uv venv`, `uv sync --python X.Y` or `uv run --python X.Y`
        # must not reach another architecture the machine also has installed.
        bench = terminal.furnish(self.project(tmp_path / "source"), tmp_path)
        version = "{}.{}".format(*sys.version_info[:2])
        page = (
            "```bash\n"
            f'"$(uv python find {version})" -c "{PROBE}" > found.json\n'
            "uv venv --quiet fresh\n"
            f'fresh/bin/python -c "{PROBE}" >> found.json\n'
            "```\n"
        )

        records = terminal.follow(
            extraction.extract(page, "docs/PAGE.md"),
            tmp_path,
            120.0,
            bench=bench,
        )

        assert [r["status"] for r in records] == ["ran"], records
        home = next(tmp_path.glob("page-*"))
        lines = (home / "found.json").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == [
            self.expected(),
            self.expected(),
        ]

    @pytest.mark.parametrize(
        ("output", "reason"),
        [
            (TORCH, "no wheel of torch"),
            (RAY, "no wheel of ray"),
            (
                (
                    "ERROR: Could not find a version that satisfies the "
                    "requirement onnxruntime>=1.20 (from scmle[onnx]) "
                    "(from versions: none)"
                ),
                "no wheel of onnxruntime",
            ),
            (
                "/bin/sh: docker: command not found\nmake: *** [image] Error 127",
                "needs docker",
            ),
            (
                "Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
                "docker engine is not running",
            ),
        ],
    )
    def test_what_the_machine_lacks_is_named(self, output, reason):
        assert reason in availability.diagnose(output)

    @pytest.mark.parametrize(
        "output",
        [
            # A name the page itself got wrong is the page's failure.
            (
                "ERROR: Could not find a version that satisfies the requirement "
                "scmle-typo (from versions: none)"
            ),
            # A command the docs invented is not a tool the machine lacks.
            "bash: line 3: scmle-nonexistent: command not found",
            # An index the machine cannot reach says nothing about the platform.
            "WARNING: Retrying after connection broken by "
            "'NewConnectionError'\n" + TORCH,
            "Traceback (most recent call last):\nKeyError: 'skill_ceiling'",
        ],
    )
    def test_a_real_failure_is_not_excused(self, output):
        assert availability.diagnose(output) == ""

    def test_a_block_needing_a_missing_tool_is_skipped_not_run(self, tmp_path):
        page = (
            "```bash\necho '/bin/sh: docker: command not found' >&2\nexit 127\n```\n"
            "```bash\necho 'bash: scmle-nonexistent: command not found' >&2\n"
            "exit 127\n```\n"
        )

        records = self.run(page, tmp_path)

        assert [r["status"] for r in records] == ["skipped", "failed"]
        assert records[0]["reason"].startswith("not run: needs docker")
        counts = snippets.tally(records)
        assert (counts["ran"], counts["skipped"], counts["failed"]) == (0, 1, 1)

    def test_an_install_with_no_wheel_skips_what_needed_it(self, tmp_path):
        # The install installs nothing, so a later block's import of what it
        # would have brought is not run either; a missing `scmle` module is the
        # page's own failure and stays one.
        install = TORCH.replace("'", "'\\''")
        page = (
            f"```bash\nprintf '%s\\n' '{install}' >&2\nexit 1\n```\n"
            "```python\nimport sklearn_absent_here\n```\n"
            "```python\nimport scmle.no_such_module\n```\n"
        )

        records = self.run(page, tmp_path)

        assert [r["status"] for r in records] == [
            "skipped",
            "skipped",
            "failed",
        ]
        assert "no wheel of torch" in records[0]["reason"]
        assert "line 1" in records[1]["reason"]
        assert "sklearn_absent_here" in records[1]["reason"]

    def test_a_missing_module_without_a_skipped_install_fails(self, tmp_path):
        (record,) = self.run(
            "```python\nimport sklearn_absent_here\n```\n", tmp_path
        )
        assert record["status"] == "failed"

    def test_a_skip_for_a_missing_tool_still_fails_the_clause(self):
        # docs/preregistration/c12.md: a skip counts against the clause.
        counts = {"ran": 3, "failed": 0, "skipped": 1, "outputs": 0}
        counts["snippets"] = 4
        value, verdict = snippets.summary({"counts": counts})
        assert verdict == "fail"
        assert "1 skipped" in value

    def test_the_definition_names_the_interpreter(self):
        text = availability.interpreter()
        assert sys.executable in text
        assert platform.machine() in text
        assert platform.python_version() in text
