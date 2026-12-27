"""The multiprocessing context every supervised trial process starts from.

`limits.Supervisor` starts each trial from it: a forkserver that preloads
the heavy modules (`spawn` on Windows), with a fork-safe BLAS setting on
macOS, refusing first a main script that would re-run in every child.
"""

import ast
from collections.abc import Generator
import contextlib
import dataclasses
import inspect
import logging
import multiprocessing
import os
import pathlib
import sys
import threading
from typing import Any
from typing import ClassVar

from scmle.contracts import errors

logger = logging.getLogger(__name__)

WINDOWS = sys.platform == "win32"
PRELOAD_MODULES = ["numpy", "pandas", "sklearn"]
ACCELERATE_THREADS = "VECLIB_MAXIMUM_THREADS"
# A plain constant, so type checkers on Linux do not treat the macOS branch
# below as unreachable.
ON_MACOS = sys.platform == "darwin"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Launcher:
    """The multiprocessing context every supervised process starts from.

    Attributes:
        context: The multiprocessing context.
        lock: Serialises changes to the BLAS variable (`preforked`).
        users: How many threads are inside `preforked`.
        saved: The variable's value before the first of them changed it.
    """

    context: Any
    lock: ClassVar[threading.Lock] = threading.Lock()
    users: ClassVar[int] = 0
    saved: ClassVar[str | None] = None

    @classmethod
    def prepare(cls) -> "Launcher":
        """Builds the launcher, refusing an unguarded main script first.

        `spawn` on Windows; elsewhere the forkserver, preloading
        `PRELOAD_MODULES` so a process starts without importing them again.
        An unguarded main script that would re-run in each process is
        refused first (`guard`).

        Returns:
            The launcher.

        Raises:
            errors.InputError: If the main script would re-run the training.
        """
        if WINDOWS:
            context = multiprocessing.get_context("spawn")
        else:
            context = multiprocessing.get_context("forkserver")
            context.set_forkserver_preload(PRELOAD_MODULES)
        launcher = cls(context=context)
        launcher.guard()
        return launcher

    @classmethod
    @contextlib.contextmanager
    def preforked(cls) -> Generator[None, None, None]:
        """Starts the forkserver with a fork-safe BLAS configuration.

        On macOS the Accelerate library parallelises large matrix products
        with Grand Central Dispatch, whose thread pool does not survive
        `fork()`: a trial process forked from the warmed-up server crashes
        on its first big product. Accelerate reads `VECLIB_MAXIMUM_THREADS`
        when it loads, so the server (which loads numpy) is started with it
        set to 1. Trials are already single-threaded; parallelism comes from
        running several. The variable is restored afterwards so this process
        is unaffected. Threads share one change: the first in saves the
        original value and the last out restores it, so overlapping uses
        cannot leave the "1" behind.

        Yields:
            None, with the variable set while the block runs.
        """
        if not ON_MACOS:
            yield
            return
        with cls.lock:
            if cls.users == 0:
                cls.saved = os.environ.get(ACCELERATE_THREADS)
                os.environ[ACCELERATE_THREADS] = "1"
            cls.users += 1
        try:
            yield
        finally:
            with cls.lock:
                cls.users -= 1
                if cls.users == 0:
                    previous = cls.saved
                    if previous is None:
                        os.environ.pop(ACCELERATE_THREADS, None)
                    else:
                        os.environ[ACCELERATE_THREADS] = previous

    @staticmethod
    def guarded(path: str, line: int) -> bool:
        """Whether `line` of the script at `path` sits under the main guard.

        The guard is any `if` whose test reads `__name__`: `==`, `!=` with
        the call under `else`, `in`, and compound tests all count. The check
        errs toward not refusing, so a script that cannot be read or parsed
        also counts as guarded and the check never refuses on a guess.

        Args:
            path: The main script's file.
            line: The line its module-level code is executing.

        Returns:
            True if the line is inside a guard, or the source is unavailable.
        """
        try:
            tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            # handled: unreadable source; no refusal without evidence
            return True
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            named = any(
                isinstance(part, ast.Name) and part.id == "__name__"
                for part in ast.walk(node.test)
            )
            end = node.end_lineno or node.lineno
            if named and node.lineno <= line <= end:
                return True
        return False

    def guard(self) -> None:
        """Refuses to start processes that would re-run an unguarded script.

        With `spawn` or `forkserver`, multiprocessing re-imports the main
        script (as `__mp_main__`) in every child, unless it has no file or
        is a package's `__main__` run with `python -m`. A script that starts
        the training at module level, outside `if __name__ == "__main__":`,
        would start it again in each child, which dies while bootstrapping
        and leaves only "trial process died". The refusal holds only when
        the call is being made from the main script's own module-level code
        (found on the frame stack, compiled from the script's file) on a
        line outside a guard, so `python -m` packages, `-c`, notebooks,
        interactive input and test runners are never refused.

        Raises:
            errors.InputError: If the main script would re-run the training.
        """
        method = self.context.get_start_method()
        main = sys.modules.get("__main__")
        path = getattr(main, "__file__", None)
        if method not in ("spawn", "forkserver") or main is None or not path:
            return
        spec = getattr(main, "__spec__", None)
        name = getattr(spec, "name", None) or ""
        if name == "__main__" or name.endswith(".__main__"):
            return
        frame = inspect.currentframe()
        namespace = vars(main)
        while frame is not None and not (
            frame.f_globals is namespace and frame.f_code.co_name == "<module>"
        ):
            frame = frame.f_back
        if frame is None:
            return
        script = os.path.realpath(path)
        if os.path.realpath(frame.f_code.co_filename) != script:
            return
        if self.guarded(script, frame.f_lineno):
            return
        logger.debug(
            "%s starts the training at module level (line %s)",
            path,
            frame.f_lineno,
        )
        raise errors.InputError(
            f"{path} starts the training at module level (line "
            f"{frame.f_lineno}); trial processes start with `{method}`, which "
            "re-imports the script in each and would start the training again "
            "there. Put the call in a function and run it under "
            '`if __name__ == "__main__":`'
        )
