"""Why a failed snippet could not run here: what this machine lacks.

A block can fail for the page or for the machine. The page's failures stay
`failed`. A block that needs something the machine running the measurement
does not have is `skipped` with the reason (`not run: ...`), which
`benchmarks.evidence.snippets` counts against the clause and never as run:

* a tool of `ENGINES` that is not on the page's `PATH` (the page finds only
  its environment, the tools of `terminal.TOOLS` and `os.defpath`), or a
  container engine that is installed but not running;
* a dependency the package declares (pulled in through an extra, or resolved
  by uv from the lock file) that has no wheel for the measuring interpreter
  and platform (`machine`).

Nothing else is excused: a requirement the page names itself, a command the
page invents, and any install that could not reach its index (`OFFLINE`)
stay failures, because the page or the network, not the platform, decides
them.
"""

import platform
import re
import sys
import sysconfig

# Programs a page may run that a measuring machine need not have. A page
# that runs one where it is missing cannot be measured there.
ENGINES = ("docker", "podman", "kubectl", "helm", "pwsh")
MISSING = re.compile(
    r"(?m)\b(?P<tool>[\w.-]+): (?:command not found|not found)$"
)
STOPPED = re.compile(
    r"Cannot connect to the Docker daemon|"
    r"Is the docker daemon running\?|"
    r"Cannot connect to Podman"
)
# pip, for a requirement an extra of a package brings in (the page names
# the extra, the package names the requirement): no candidate at all.
UNBUILT = re.compile(
    r"Could not find a version that satisfies the requirement "
    r"(?P<package>[A-Za-z0-9][\w.-]*)[^\n]*"
    r"\(from [\w.-]+\[[\w,.-]+\]\)[^\n]*\(from versions: none\)"
)
# uv, for a locked distribution with no wheel or sdist for this platform.
UNSHIPPED = re.compile(
    r"Distribution `(?P<package>[\w.-]+)==[^`]*` can't be installed because "
    r"it doesn't have a source distribution or wheel for the current platform"
)
# An install that could not reach its index says nothing about wheels.
OFFLINE = re.compile(
    r"NewConnectionError|Temporary failure in name resolution|"
    r"Failed to establish a new connection|Could not fetch URL|"
    r"Failed to fetch|dns error|Network is unreachable"
)
IMPORT = re.compile(
    r"ModuleNotFoundError: No module named '(?P<module>[\w.]+)'"
)


def machine() -> str:
    """The measuring interpreter and platform, as a page's wheels see them.

    Returns:
        For example `CPython 3.14.7 free-threaded, macosx-11.0-arm64
        (arm64)`.
    """
    threading = (
        " free-threaded" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    )
    return (
        f"{platform.python_implementation()} {platform.python_version()}"
        f"{threading}, {sysconfig.get_platform()} ({platform.machine()})"
    )


def diagnose(output: str) -> str:
    """What the machine lacks, judging by a failed block's output.

    Args:
        output: Everything the block printed.

    Returns:
        The reason (`needs docker, ...`, `no wheel of torch ...`), or ``
        when the failure is not the machine's.
    """
    for found in MISSING.finditer(output):
        if found.group("tool") in ENGINES:
            return (
                f"needs {found.group('tool')}, which is not on the page's "
                "PATH on this machine"
            )
    if STOPPED.search(output):
        return "the docker engine is not running on this machine"
    if OFFLINE.search(output):
        return ""
    unbuilt = UNBUILT.search(output) or UNSHIPPED.search(output)
    if unbuilt is not None:
        return f"no wheel of {unbuilt.group('package')} for {machine()}"
    return ""


def cascade(output: str, lacking: list[tuple[int, str]]) -> str:
    """Whether a failed block only missed what a skipped install lacked.

    A failed install installs nothing, so a later block importing what it
    would have brought fails for the same reason. A missing module of the
    measured package itself (`scmle`) is never excused: the install of the
    package does not depend on an extra.

    Args:
        output: Everything the failed block printed.
        lacking: The page's skipped installs so far, as (line, reason).

    Returns:
        The reason naming the install, or `` when none applies.
    """
    found = IMPORT.search(output)
    if not lacking or found is None:
        return ""
    module = found.group("module")
    if module.partition(".")[0] == "scmle":
        return ""
    line, reason = lacking[-1]
    return (
        f"needs {module}, which the skipped install at line {line} would "
        f"have installed ({reason})"
    )


def judge(
    status: str, output: str, lacking: list[tuple[int, str]], line: int
) -> tuple[str, str]:
    """A block's status, with what the machine lacks taken out of `failed`.

    Args:
        status: The status the block ran to.
        output: Its reason: why it failed and what it printed.
        lacking: The page's skipped installs so far, as (line, reason); a
            skipped install of this block is appended.
        line: The block's line on its page.

    Returns:
        `skipped` with `not run: <reason>` and the output when the machine
        lacks what the block needs; otherwise the status and output as
        they were.
    """
    if status != "failed":
        return status, output
    reason = diagnose(output)
    if reason:
        if reason.startswith("no wheel"):
            lacking.append((line, reason))
        return "skipped", f"not run: {reason}\n{output}"
    reason = cascade(output, lacking)
    if reason:
        return "skipped", f"not run: {reason}\n{output}"
    return status, output


def interpreter() -> str:
    """The interpreter every page's environment is built with.

    Returns:
        Its path and `machine()`.
    """
    return f"{sys.executable} ({machine()})"
