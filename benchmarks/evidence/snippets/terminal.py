"""A reader's terminal: one page's snippets run top to bottom.

What every page is given (`Bench`: a snapshot of the working tree installed
in a fresh environment, and the tools of `TOOLS`), the terminal that runs a
page's snippets in order (`Terminal`, `follow`) and the snapshot `ORIGIN`
reaches (`snapshot`), as `benchmarks.evidence.snippets` describes them.
"""

import dataclasses
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

from benchmarks.evidence.snippets import availability
from benchmarks.evidence.snippets import extraction
from scmle.contracts import errors

# A documented service imports the package and verifies the bundle before it
# listens; that took under 5 s on the author's machine, doubled for a loaded
# CI runner.
SETTLE = 10.0
# Bytes of a failing snippet's output kept as its reason.
TAIL = 600
# The repository's published URL, as the pages clone and install it.
ORIGIN = "https://github.com/sachncs/scmle"
# The tools a page finds besides its own environment and `os.defpath`: the
# pages clone with git and develop with uv. Anything else a page runs (a
# container engine, PowerShell) must be on `os.defpath` of every machine
# alike, or its block fails or is skipped the same everywhere.
TOOLS = ("uv", "git")
# Variables that only point the tools at caches the machine already holds:
# they change how fast a page runs, never what it finds. The machine's
# uv-managed Pythons are not one of them: uv picks among every one it finds
# (an x86_64 CPython 3.14.8 under Rosetta over the arm64 free-threaded 3.14.7
# that measures), so a page finds only the measuring interpreter (`pythons`).
CACHES = {
    "UV_CACHE_DIR": ("cache", "dir"),
}
PREAMBLE = (
    "set -o pipefail\n"
    'trap \'printf "%s %s\\n" "$LINENO" "$?" >> "$SNIPPET_STATE/errors"\' ERR\n'
    'trap \'pwd > "$SNIPPET_STATE/cwd"; env -0 > "$SNIPPET_STATE/env"\' EXIT\n'
)


@dataclasses.dataclass(frozen=True)
class Bench:
    """What every page is given, the same on every machine.

    Attributes:
        source: The working-tree snapshot (`snapshot`) each page installs
            and `ORIGIN` reaches.
        tools: A folder of links to the tools of `TOOLS`.
        variables: The cache locations of `CACHES`, and uv's managed-Python
            folder (`pythons`).
    """

    source: Path
    tools: Path
    variables: tuple[tuple[str, str], ...] = ()


def furnish(source: Path, base: Path) -> Bench:
    """Gathers the tools and caches every page is given.

    Args:
        source: The working-tree snapshot.
        base: A scratch directory.

    Returns:
        The bench.

    Raises:
        InputError: If a tool of `TOOLS` is not installed.
    """
    tools = base / "tools"
    tools.mkdir()
    for name in TOOLS:
        found = shutil.which(name)
        if found is None:
            message = f"snippets: the pages need {name}, which is not installed"
            raise errors.InputError(message)
        (tools / name).symlink_to(found)
    variables = []
    for variable, arguments in CACHES.items():
        done = subprocess.run(
            [str(tools / "uv"), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode == 0 and done.stdout.strip():
            variables.append((variable, done.stdout.strip()))
    folder = pythons(tools / "uv", base / "pythons")
    variables.append(("UV_PYTHON_INSTALL_DIR", str(folder)))
    return Bench(source, tools, tuple(variables))


def pythons(uv: Path, target: Path) -> Path:
    """A uv managed-Python folder holding only the measuring interpreter.

    When `sys.executable` runs on a Python uv manages, that installation is
    linked in under its own name, so a page's `uv venv`, `uv sync --python
    X.Y` or `uv run --python X.Y` finds it and no other architecture,
    version or build the machine also holds. Any other request downloads
    uv's build for this platform into the folder, as on a reader's machine.

    Args:
        uv: The uv program.
        target: The folder (created).

    Returns:
        The folder.
    """
    target.mkdir()
    done = subprocess.run(
        [str(uv), "python", "dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    installed = Path(sys.base_prefix).resolve()
    managed = (
        Path(done.stdout.strip()).resolve() if done.stdout.strip() else None
    )
    if done.returncode == 0 and installed.parent == managed:
        link = target / installed.name
        link.mkdir()
        for entry in installed.iterdir():
            (link / entry.name).symlink_to(entry)
    return target


def install(bench: Bench, target: Path) -> Path:
    """A fresh environment holding the snapshot and its locked dependencies.

    `uv venv --seed --python` the measuring interpreter (`sys.executable`),
    then `uv sync --frozen --no-dev --no-editable`: like a reader's virtual
    environment it has `pip`, and its Python is the one that measures (the
    same version, build and architecture); the lock file decides every
    other version, the snapshot is installed as a wheel (so nothing reads
    another checkout), and no extra or development tool is in it.

    Args:
        bench: The bench.
        target: The environment's folder (created).

    Returns:
        Its folder of programs, to put first on `PATH`.

    Raises:
        InputError: If the snapshot cannot be installed.
    """
    variables = {
        "HOME": str(target.parent),
        "PATH": os.pathsep.join([str(bench.tools), os.defpath]),
        "UV_PROJECT_ENVIRONMENT": str(target),
        **dict(bench.variables),
    }
    uv = str(bench.tools / "uv")
    for command in (
        [
            uv,
            "venv",
            "--seed",
            "--allow-existing",
            "--python",
            sys.executable,
            str(target),
        ],
        [uv, "sync", "--frozen", "--no-dev", "--no-editable", "--inexact"],
    ):
        done = subprocess.run(
            [*command, "--quiet", "--project", str(bench.source)],
            cwd=bench.source,
            env=variables,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            message = (
                f"snippets: cannot install the snapshot: {done.stderr[-TAIL:]}"
            )
            raise errors.InputError(message)
    return target / ("Scripts" if os.name == "nt" else "bin")


class Terminal:
    """A reader's terminal: one page, followed top to bottom.

    Attributes:
        home: The empty folder the page starts in (also `HOME`).
        state: Where each snippet leaves its working directory and
            exported variables.
        cwd: The working directory the next snippet starts in.
        env: The exported variables the next snippet starts with.
        limit: The time cap in seconds.
        services: Background services still running.
        saved: Python files saved but not yet run, by name, with the
            snippet and the path they were saved at.
        lacking: The page's installs skipped for a missing wheel, as
            (line, reason) (`availability.judge`).
    """

    def __init__(
        self,
        base: Path,
        limit: float,
        source: Path | None = None,
        bench: Bench | None = None,
    ) -> None:
        """Opens a terminal in a fresh folder under `base`.

        Args:
            base: A scratch directory.
            limit: The time cap in seconds.
            source: A git repository that `ORIGIN` reaches from this
                terminal (`snapshot`), or None to leave `ORIGIN` alone.
            bench: What the page is given (its own environment and the
                tools); None gives the measuring interpreter's folder
                instead, for a test of the terminal itself.
        """
        if bench is not None:
            source = bench.source
        self.home = Path(tempfile.mkdtemp(dir=base, prefix="page-"))
        if source is not None:
            redirect = "".join(
                f'[url "{source.as_uri()}"]\n\tinsteadOf = {url}\n'
                for url in (ORIGIN, ORIGIN + ".git")
            )
            (self.home / ".gitconfig").write_text(redirect, encoding="utf-8")
        self.state = Path(tempfile.mkdtemp(dir=base, prefix="state-"))
        self.cwd = self.home
        if bench is None:
            found = [str(Path(sys.executable).parent)]
            variables: dict[str, str] = {}
        else:
            target = Path(tempfile.mkdtemp(dir=base, prefix="environment-"))
            found = [str(install(bench, target)), str(bench.tools)]
            variables = dict(bench.variables)
        self.env = {
            **variables,
            "HOME": str(self.home),
            "PATH": os.pathsep.join([*found, os.defpath]),
            "LANG": "C.UTF-8",
            "TMPDIR": str(self.state),
            "SNIPPET_STATE": str(self.state),
        }
        self.limit = limit
        self.services: list[subprocess.Popen[bytes]] = []
        self.saved: dict[str, tuple[extraction.Snippet, Path]] = {}
        self.lacking: list[tuple[int, str]] = []

    def run(self, snippet: extraction.Snippet) -> dict[str, Any]:
        """Runs one snippet as its language says.

        Args:
            snippet: The snippet.

        Returns:
            Its record: `doc`, `line`, `language`, `status` (`ran`,
            `failed`, `skipped`, `output`, `synopsis` or `saved`),
            `seconds` and `reason`. A failure for what the machine lacks is
            `skipped` (`availability.judge`).
        """
        started = time.monotonic()
        kind = snippet.kind
        if kind == "output":
            status, reason = "output", ""
        elif snippet.synopsis and extraction.PLACEHOLDER.search(snippet.text):
            status, reason = "synopsis", "a usage pattern, not run"
        elif snippet.synopsis:
            status, reason = "failed", "a synopsis shows no placeholder"
        elif kind == "":
            status = "failed"
            reason = f"undeclared or unknown language {snippet.language!r}"
        elif kind == "shell":
            status, reason = self.shell(snippet)
        elif kind == "powershell":
            status, reason = self.powershell(snippet)
        else:
            status, reason = self.document(snippet)
        status, reason = availability.judge(
            status, reason, self.lacking, snippet.line
        )
        return {
            "doc": snippet.doc,
            "line": snippet.line,
            "language": snippet.language,
            "status": status,
            "seconds": round(time.monotonic() - started, 1),
            "reason": reason[-TAIL:],
        }

    def execute(self, command: list[str]) -> tuple[int | None, str]:
        """Runs a command in the terminal, within the time cap.

        Args:
            command: The program and its arguments.

        Returns:
            The exit code (None when the cap was reached) and the output.
        """
        try:
            done = subprocess.run(
                command,
                cwd=self.cwd if self.cwd.is_dir() else self.home,
                env=self.env,
                capture_output=True,
                timeout=self.limit,
                check=False,
                start_new_session=True,
            )
        except subprocess.TimeoutExpired as expired:
            output = (expired.stdout or b"") + (expired.stderr or b"")
            return None, output.decode("utf-8", "replace")
        output = done.stdout + done.stderr
        return done.returncode, output.decode("utf-8", "replace")

    def shell(self, snippet: extraction.Snippet) -> tuple[str, str]:
        """Runs a shell snippet, or starts it as a background service.

        Args:
            snippet: A snippet of kind `shell`.

        Returns:
            The status and the reason.
        """
        script = self.state / f"snippet-{snippet.line}.sh"
        script.write_text(PREAMBLE + snippet.text, encoding="utf-8")
        trapped = self.state / "errors"
        trapped.unlink(missing_ok=True)
        if snippet.background:
            return self.start(script)
        code, output = self.execute(["bash", str(script)])
        self.carry()
        for name in list(self.saved):
            pattern = r"\bpython3?\s+[\w./-]*\b" + re.escape(name)
            if re.search(pattern, snippet.text):
                del self.saved[name]
        failures = []
        if trapped.exists():
            failures = judge(snippet, trapped.read_text(encoding="utf-8"))
        if code is None or not snippet.refused:
            return self.verdict(
                code if code or not failures else 1, output, failures
            )
        if code != 0:
            return "ran", ""
        return "failed", "the page shows a refusal, but it exited 0"

    def verdict(
        self, code: int | None, output: str, failures: list[str] | None = None
    ) -> tuple[str, str]:
        """The status and reason of a finished process.

        Args:
            code: Its exit code, None when the cap stopped it.
            output: What it printed.
            failures: The failing commands found inside it, if any.

        Returns:
            `ran` for exit code 0, else `failed` with why and the output.
        """
        if code is None:
            return (
                "failed",
                f"still running at the {self.limit:.0f} s cap\n" + output,
            )
        if code == 0:
            return "ran", ""
        return "failed", (
            "; ".join(failures or []) or f"exited {code}"
        ) + "\n" + output

    def start(self, script: Path) -> tuple[str, str]:
        """Starts a background service and checks that it stays up.

        Args:
            script: The snippet's script.

        Returns:
            `ran` when it is alive after `SETTLE` seconds, else `failed`
            with its output.
        """
        log = self.state / f"{script.stem}.log"
        with log.open("wb") as sink:
            service = subprocess.Popen(
                ["bash", str(script)],
                cwd=self.cwd,
                env=self.env,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        time.sleep(SETTLE)
        if service.poll() is not None:
            return "failed", "exited on start\n" + log.read_text(
                encoding="utf-8", errors="replace"
            )
        self.services.append(service)
        return "ran", ""

    def powershell(self, snippet: extraction.Snippet) -> tuple[str, str]:
        """Runs a PowerShell snippet where `pwsh` is installed.

        Args:
            snippet: A snippet of kind `powershell`.

        Returns:
            The status and the reason; `skipped` without `pwsh`.
        """
        program = shutil.which("pwsh", path=self.env["PATH"])
        if program is None:
            return "skipped", "pwsh is not installed on this platform"
        code, output = self.execute(
            [program, "-NoProfile", "-NonInteractive", "-Command", snippet.text]
        )
        return self.verdict(code, output)

    def document(self, snippet: extraction.Snippet) -> tuple[str, str]:
        """Saves a named block, parses a document, or runs a Python block.

        Args:
            snippet: A snippet of kind `python`, `json` or `toml`.

        Returns:
            The status and the reason.
        """
        name = snippet.name
        if name:
            target = self.cwd / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(snippet.text, encoding="utf-8")
        if snippet.kind != "python":
            return parse(snippet)
        if name:
            self.saved[name] = (snippet, self.cwd / name)
            return "saved", ""
        script = self.state / f"snippet-{snippet.line}.py"
        script.write_text(snippet.text, encoding="utf-8")
        return self.python(script)

    def python(self, script: Path) -> tuple[str, str]:
        """Runs a Python file with the `python` on the page's `PATH`.

        Args:
            script: The file.

        Returns:
            The status and the reason.
        """
        program = shutil.which("python", path=self.env["PATH"]) or "python"
        return self.verdict(*self.execute([program, str(script)]))

    def carry(self) -> None:
        """Takes the working directory and variables the last snippet left."""
        cwd = self.state / "cwd"
        if cwd.exists():
            self.cwd = Path(cwd.read_text(encoding="utf-8").strip())
        dump = self.state / "env"
        if dump.exists():
            pairs = dump.read_bytes().decode("utf-8", "replace").split("\0")
            carried = dict(p.split("=", 1) for p in pairs if "=" in p)
            carried.pop("PWD", None)
            carried.pop("OLDPWD", None)
            carried.pop("SHLVL", None)
            carried["SNIPPET_STATE"] = str(self.state)
            self.env = carried

    def close(self) -> None:
        """Stops every background service the page left running."""
        for service in self.services:
            try:
                os.killpg(service.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            try:
                service.wait(timeout=SETTLE)
            except subprocess.TimeoutExpired:
                os.killpg(service.pid, signal.SIGKILL)
        self.services.clear()


def judge(snippet: extraction.Snippet, trapped: str) -> list[str]:
    """The commands of a shell snippet that failed when they should not.

    Args:
        snippet: The shell snippet.
        trapped: What its `ERR` trap wrote: one `line status` per failure,
            the line counted in the script with its preamble.

    Returns:
        `line N exited S` for each failure the next command does not read
        (`deliberate`).
    """
    offset = PREAMBLE.count("\n")
    found = []
    for record in trapped.splitlines():
        number, ignored, status = record.partition(" ")
        line = int(number) - offset
        if not extraction.deliberate(snippet.text, line):
            found.append(f"line {line} exited {status}")
    return found


def parse(snippet: extraction.Snippet) -> tuple[str, str]:
    """Parses a JSON or TOML snippet.

    Args:
        snippet: A snippet of kind `json` or `toml`.

    Returns:
        `ran` when it parses, else `failed` with the parser's message.
    """
    try:
        if snippet.kind == "json":
            json.loads(snippet.text)
        else:
            tomllib.loads(snippet.text)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
        return "failed", f"not {snippet.kind.upper()}: {error}"
    return "ran", ""


def follow(
    snippets: list[extraction.Snippet],
    base: Path,
    limit: float,
    source: Path | None = None,
    bench: Bench | None = None,
) -> list[dict[str, Any]]:
    """Runs one page's snippets in order in a fresh terminal.

    Args:
        snippets: The page's snippets.
        base: A scratch directory.
        limit: The time cap in seconds.
        source: The working-tree snapshot `ORIGIN` reaches, or None.
        bench: What the page is given (`Terminal`).

    Returns:
        One record per snippet. A saved Python file that no later shell
        snippet ran is run directly at the end of the page.
    """
    terminal = Terminal(base, limit, source, bench)
    records: list[dict[str, Any]] = []
    try:
        records.extend(terminal.run(snippet) for snippet in snippets)
        for snippet, path in terminal.saved.values():
            status, reason = availability.judge(
                *terminal.python(path), terminal.lacking, snippet.line
            )
            for record in records:
                if (record["doc"], record["line"]) == (
                    snippet.doc,
                    snippet.line,
                ):
                    record.update(status=status, reason=reason[-TAIL:])
    finally:
        terminal.close()
    for record in records:
        if record["status"] == "saved":
            record["status"] = "ran"
    return records


def snapshot(root: Path, base: Path) -> Path:
    """A git repository of the working tree, for `ORIGIN` to reach.

    Every file git tracks or would track (ignored files left out) is copied
    as it is on disk and committed once, so uncommitted edits are in it.

    Args:
        root: Repository root.
        base: A scratch directory.

    Returns:
        The snapshot repository's folder.
    """
    target = base / "source"
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    for name in filter(None, listed.split("\0")):
        path = root / name
        if path.is_file():
            copy = target / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
    author = ["-c", "user.name=snippets", "-c", "user.email=snippets@localhost"]
    for command in (
        ["init", "-q"],
        ["add", "-A"],
        [*author, "commit", "-q", "-m", "working tree"],
    ):
        subprocess.run(["git", *command], cwd=target, check=True)
    return target
