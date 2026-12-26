"""The optional extras of scmle, as the golden tests see them.

A golden must record the same value whichever extras are installed. A test
whose output enumerates adapters, candidates or availability therefore runs
with every optional module hidden (`Extras.hide`), so it records what a
core-only install does, and a separate per-extra test records what the extra
adds: it asks for the extra (`Extras.need`, a skip when it is absent) and
hides every other one.

Hiding answers the two ways scmle asks whether an extra is there: `import`
raises `ModuleNotFoundError` and `importlib.util.find_spec` returns `None`.
The hidden modules also leave `sys.modules` for the test, since libraries
such as scikit-learn read a module there when its name is present.
"""

import importlib.util
import sys

import pytest


class Blind:
    """A finder that refuses the hidden modules, and a `find_spec` that
    does not see them.

    Attributes:
        hidden: Top-level names of the hidden modules.
        original: The `importlib.util.find_spec` it stands in for.
    """

    def __init__(self, hidden, original):
        self.hidden = frozenset(hidden)
        self.original = original

    def covers(self, name):
        """Whether the module `name` belongs to a hidden module."""
        return name.split(".")[0] in self.hidden

    def find_spec(self, name, path=None, target=None):
        """Refuses a hidden module; leaves every other to the next finder.

        Raises:
            ModuleNotFoundError: If `name` is hidden.
        """
        if self.covers(name):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    def locate(self, name, package=None):
        """`importlib.util.find_spec`, with the hidden modules not found."""
        if self.covers(name):
            return None
        return self.original(name, package)


class Extras:
    """The optional extras and the top-level modules each one installs."""

    MODULES = {
        "benchmarks": ("huggingface_hub",),
        "boosting": ("lightgbm", "xgboost"),
        "catboost": ("catboost",),
        "deeplearning": ("torch", "keras"),
        "distributed": ("ray",),
        "documents": ("pypdf",),
        "embeddings": ("sentence_transformers",),
        "multimodal": ("PIL",),
        "onnx": ("skl2onnx", "onnxruntime", "onnxmltools"),
        "optimization": ("optuna",),
        "polars": ("polars",),
        "sampling": ("imblearn",),
        "sota": ("openml",),
        "spreadsheets": ("openpyxl",),
        "tabpfn": ("tabpfn",),
        "tracing": ("opentelemetry",),
        "tracking": ("mlflow",),
    }

    # Extras whose libraries import another extra's modules: an extra kept
    # visible keeps these too. sentence-transformers runs on PyTorch and
    # fetches its models with huggingface_hub; MLflow imports OpenTelemetry.
    CARRIES = {
        "embeddings": ("deeplearning", "benchmarks"),
        "tracking": ("tracing",),
    }

    @classmethod
    def hide(cls, patch, keep=()):
        """Hides the modules of every extra but those named in `keep`.

        Args:
            patch: A `pytest.MonkeyPatch`; undoing it shows them again.
            keep: Names of the extras left visible, with what they carry.
        """
        kept = set(keep)
        for extra in keep:
            kept.update(cls.CARRIES.get(extra, ()))
        hidden = [
            module
            for extra, modules in cls.MODULES.items()
            if extra not in kept
            for module in modules
        ]
        blind = Blind(hidden, importlib.util.find_spec)
        for name in [name for name in sys.modules if blind.covers(name)]:
            patch.delitem(sys.modules, name)
        patch.setattr(sys, "meta_path", [blind, *sys.meta_path])
        patch.setattr(importlib.util, "find_spec", blind.locate)

    @classmethod
    def need(cls, *names):
        """Skips the test unless every module of the extras `names` is found.

        Found means what scmle checks, `importlib.util.find_spec`; Keras, for
        one, imports only once scmle has chosen its backend.

        Args:
            *names: Names of the extras the test records.
        """
        for extra in names:
            for module in cls.MODULES[extra]:
                if importlib.util.find_spec(module) is None:
                    pytest.skip(f"records the '{extra}' extra, not installed")

    @classmethod
    def owner(cls, module):
        """The name of the extra that installs the top-level `module`.

        Args:
            module: An importable module name.

        Returns:
            The extra's name, or None for a module every install has.
        """
        top = module.split(".")[0]
        for extra, modules in cls.MODULES.items():
            if top in modules:
                return extra
        return None
