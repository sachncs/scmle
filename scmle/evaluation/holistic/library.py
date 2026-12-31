"""Libraries imported without torch, TensorFlow or Keras entering the process.

The framework process never imports torch (`scmle.runtime.worker`): torch's
OpenMP runtime crashes a later LightGBM fit in the same process. ART imports
torch whenever it is installed (it is, for tabpfn), and so does POT, which
`aif360.sklearn.metrics` imports for its optimal-transport distance. Every
ART module and `aif360.sklearn.metrics` the holistic probes use is
therefore imported through `Library.load`, lazily inside the method that
needs it. While it imports, a `sys.meta_path` finder refuses the top-level
names in `Library.blocked` and `importlib.util.find_spec` (which ART asks
before importing a backend) answers None for them, so the libraries take
their numpy-only paths. Both are restored afterwards, under a lock, and
nothing changes when a blocked library is already loaded.
"""

from collections.abc import Callable
from collections.abc import Sequence
import importlib
import importlib.machinery
import importlib.util
import logging
import sys
import threading
import types
from typing import ClassVar

logger = logging.getLogger(__name__)


class Library:
    """The importer that keeps the blocked backends out of the process.

    Attributes:
        blocked: Top-level module names refused while an ART module loads:
            the deep-learning backends ART and POT probe for.
        lock: Serialises the temporary import hooks across threads.
        original: The `importlib.util.find_spec` the hooks replaced.
    """

    blocked: ClassVar[frozenset[str]] = frozenset(
        {"torch", "tensorflow", "keras"}
    )
    lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, original: Callable[..., object]) -> None:
        """Keeps the lookup the hooks stand in for.

        Args:
            original: The `importlib.util.find_spec` in place before.
        """
        self.original = original

    @classmethod
    def load(cls, name: str) -> types.ModuleType:
        """Imports a module with the blocked backends hidden.

        Args:
            name: The dotted module name, such as "art.attacks.evasion" or
                "aif360.sklearn.metrics".

        Returns:
            The module.
        """
        loaded = sys.modules.get(name)
        if loaded is not None:
            return loaded
        if any(module in sys.modules for module in cls.blocked):
            logger.debug("a blocked backend is loaded; importing %s", name)
            return importlib.import_module(name)
        with cls.lock:
            guard = cls(importlib.util.find_spec)
            # A meta path finder is any object with a `find_spec` callable.
            finder = types.SimpleNamespace(find_spec=guard.refuse)
            sys.meta_path.insert(0, finder)  # pyright: ignore[reportArgumentType]  # typeshed gives SimpleNamespace no attributes, so it cannot meet MetaPathFinderProtocol
            importlib.util.find_spec = guard.hide
            try:
                module = importlib.import_module(name)
            finally:
                importlib.util.find_spec = guard.original
                sys.meta_path.remove(finder)  # pyright: ignore[reportArgumentType]  # typeshed gives SimpleNamespace no attributes, so it cannot meet MetaPathFinderProtocol
        logger.debug("imported %s without %s", name, sorted(cls.blocked))
        return module

    def refuse(
        self,
        fullname: str,
        path: Sequence[str] | None = None,  # noqa: ARG002 -- protocol
        target: types.ModuleType | None = None,  # noqa: ARG002 -- protocol
    ) -> importlib.machinery.ModuleSpec | None:
        """The finder's `find_spec`: refuses a blocked backend, defers others.

        Args:
            fullname: The module being imported.
            path: The parent package's path (unused).
            target: The module being reloaded (unused).

        Returns:
            None, so the next finder handles the module.

        Raises:
            ModuleNotFoundError: For a blocked top-level name or its
                submodules.
        """
        top = fullname.partition(".")[0]
        if top in Library.blocked:
            logger.debug("refused: %s while importing a library", fullname)
            raise ModuleNotFoundError(f"No module named {fullname!r}")
        return None

    def hide(self, name: str, package: str | None = None) -> object:
        """`importlib.util.find_spec` with the blocked backends absent.

        Args:
            name: The module name asked for.
            package: The anchor of a relative name.

        Returns:
            None for a blocked name, else what the original lookup returns.
        """
        if name.partition(".")[0] in Library.blocked:
            return None
        return self.original(name, package)
