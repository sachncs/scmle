"""Probes of the environment a bundle is built in."""

import dataclasses
import importlib
import importlib.metadata
import logging
import pathlib
import shutil
import subprocess  # nosec B404
from typing import Self

import threadpoolctl

import scmle

logger = logging.getLogger(__name__)

# Policy: `git rev-parse` answers in milliseconds; a hung git (a lock, a
# network filesystem) must not stall packaging, so give up after this long.
GIT_SECONDS = 5.0
# A full SHA-1 commit id; anything else is not a commit.
COMMIT_LENGTH = 40
# The state of the source tree that built a bundle. Only a clean tree at a
# known commit can be rebuilt from that commit; a dirty tree holds code the
# commit lacks, and an unknown one (no git, an installed wheel, a git that
# failed) is recorded as such and never guessed.
CLEAN = "clean"
DIRTY = "dirty"
UNKNOWN = "unknown"
TRACKED_LIBRARIES = (
    "numpy",
    "scipy",
    "joblib",
    "lightgbm",
    "xgboost",
    "catboost",
    "imblearn",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Environment:
    """The source tree and the process a bundle is built in.

    Attributes:
        root: The source tree whose git commit and state are probed.
    """

    root: pathlib.Path

    @classmethod
    def current(cls) -> Self:
        """The environment of the running scmle source.

        Returns:
            An environment rooted at the parent of the `scmle` package
            directory.
        """
        return cls(root=pathlib.Path(scmle.__file__).resolve().parent.parent)

    def git(self, *arguments: str) -> subprocess.CompletedProcess[str] | None:
        """Runs git on the tree, bounded by `GIT_SECONDS`.

        Args:
            *arguments: The git arguments after `-C <root>`.

        Returns:
            The finished process, or None when the tree is not a git
            checkout, git is not installed, or git fails to start or times
            out.
        """
        executable = shutil.which("git")
        if executable is None or not (self.root / ".git").exists():
            return None
        try:
            return subprocess.run(  # noqa: S603 -- fixed arguments  # nosec B603
                [executable, "-C", str(self.root), *arguments],
                capture_output=True,
                text=True,
                timeout=GIT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            # handled: provenance is best effort; the caller records unknown
            logger.debug("git %s failed or timed out", arguments[0])
            return None

    def revision(self) -> str:
        """The git commit of the tree, if known.

        Returns:
            The 40-character commit of the repository at `root`, or an empty
            string when scmle runs from an installed wheel (its version then
            names the code) or git is unavailable.
        """
        done = self.git("rev-parse", "HEAD")
        if done is None:
            return ""
        commit = done.stdout.strip()
        return (
            commit
            if done.returncode == 0 and len(commit) == COMMIT_LENGTH
            else ""
        )

    def state(self) -> str:
        """Whether the tree matches its commit, as git reports it.

        Untracked files that git does not ignore count as changes: a new
        module the commit lacks changes what runs as much as an edited one
        does.

        Returns:
            `CLEAN` when git reports no change, `DIRTY` when it reports any,
            and `UNKNOWN` when the tree is not a git checkout, git is not
            installed, or git fails or times out (see `GIT_SECONDS`).
        """
        done = self.git("status", "--porcelain")
        if done is None or done.returncode != 0:
            return UNKNOWN
        return DIRTY if done.stdout.strip() else CLEAN

    @staticmethod
    def inventory() -> dict[str, str]:
        """Lists every installed distribution and its version (for the lock).

        Returns:
            A mapping from normalized distribution name (lower case, with `_`
            replaced by `-`) to version, sorted by name.
        """
        found = {}
        for distribution in importlib.metadata.distributions():
            name = distribution.metadata["Name"]
            if name:
                found[name.lower().replace("_", "-")] = distribution.version
        return dict(sorted(found.items()))

    @staticmethod
    def pools() -> tuple[dict[str, int], str]:
        """The math-library thread pools loaded now and the BLAS in use.

        Returns:
            The thread count per loaded library (`openmp`, `openblas`, `mkl`,
            ...) and the BLAS implementation's name, empty if none is loaded.
        """
        info = threadpoolctl.threadpool_info()
        threads = {
            str(pool["internal_api"]): int(pool["num_threads"]) for pool in info
        }
        blas = next(
            (
                str(pool["internal_api"])
                for pool in info
                if pool.get("user_api") == "blas"
            ),
            "",
        )
        return dict(sorted(threads.items())), blas

    @staticmethod
    def detect() -> dict[str, str]:
        """Reports the versions of the tracked libraries that are installed.

        Returns:
            A mapping from library name in `TRACKED_LIBRARIES` to its version
            (`unknown` if it has none); libraries that cannot be imported are
            left out.
        """
        found = {}
        for name in TRACKED_LIBRARIES:
            try:
                module = importlib.import_module(name)
            except ImportError:
                # handled: unimportable library left out of mapping, as
                # docstring states
                continue
            found[name] = str(getattr(module, "__version__", "unknown"))
        return found
