"""The public surface of every module in the models group.

For each module listed in `plan/census/models.json` the record holds every
public name the module defines, with its kind, its signature (functions and
public methods), its fields (dataclasses and pydantic models), its bases
and, for plain constants, its value. A refactor that moves, renames or
re-signs a public name shows up here; re-record this file deliberately when
that is the intent.

`scmle.models.deeplearning.__main__` is left out: importing it starts the
PyTorch worker.
"""

import dataclasses
import enum
import importlib
import inspect
import json
import pathlib

import pydantic
import pytest

from tests.golden.models import conftest

ROOT = pathlib.Path(__file__).parents[3]
CENSUS = json.loads(
    (ROOT / "plan" / "census" / "models.json").read_text(encoding="utf-8")
)
MODULES = sorted(
    path[:-3].replace("/", ".").removesuffix(".__init__")
    for path in CENSUS["files"]
    if not path.endswith("__main__.py")
)
SCALARS = (str, int, float, bool, type(None))
PARAMS = [
    pytest.param(
        module,
        marks=conftest.Golden.defer(
            f"surface.{module}", f"{module} is being edited"
        ),
    )
    if module in conftest.DEFERRED
    else module
    for module in MODULES
]


class TestSurface:
    """One record per module of its public names."""

    @staticmethod
    def signature(call):
        """The signature text of `call`, or a marker when it has none."""
        try:
            return str(inspect.signature(call))
        except (TypeError, ValueError):
            return "<no signature>"

    @classmethod
    def members(cls, kind):
        """The public attributes a class defines itself, by name."""
        found = {}
        for name, value in sorted(vars(kind).items()):
            if name.startswith("_"):
                continue
            if isinstance(value, staticmethod):
                found[name] = {
                    "kind": "staticmethod",
                    "signature": cls.signature(value.__func__),
                }
            elif isinstance(value, classmethod):
                found[name] = {
                    "kind": "classmethod",
                    "signature": cls.signature(value.__func__),
                }
            elif isinstance(value, property):
                found[name] = {"kind": "property"}
            elif inspect.isfunction(value):
                found[name] = {
                    "kind": "method",
                    "signature": cls.signature(value),
                }
            elif isinstance(value, enum.Enum):
                found[name] = {"kind": "member", "value": value.value}
            elif isinstance(value, SCALARS):
                found[name] = {"kind": "constant", "value": value}
            elif inspect.isclass(value):
                found[name] = {"kind": "class"}
            else:
                found[name] = {"kind": type(value).__name__}
        return found

    @classmethod
    def describe(cls, value):
        """The record of one public name."""
        if inspect.isclass(value):
            entry = {
                "kind": "class",
                "bases": [
                    f"{base.__module__}.{base.__qualname__}"
                    for base in value.__bases__
                ],
                "members": cls.members(value),
            }
            if issubclass(value, pydantic.BaseModel):
                entry["fields"] = sorted(value.model_fields)
            elif dataclasses.is_dataclass(value):
                entry["fields"] = [f.name for f in dataclasses.fields(value)]
            if not issubclass(value, enum.Enum):
                entry["signature"] = cls.signature(value)
            return entry
        if inspect.isfunction(value):
            return {"kind": "function", "signature": cls.signature(value)}
        if isinstance(value, SCALARS):
            return {"kind": "constant", "value": value}
        if isinstance(value, (tuple, frozenset, set, list)) and all(
            isinstance(item, SCALARS) for item in value
        ):
            items = list(value)
            if isinstance(value, (frozenset, set)):
                items = sorted(items, key=repr)
            return {"kind": type(value).__name__, "value": items}
        return {"kind": type(value).__name__}

    @pytest.mark.parametrize("module", PARAMS)
    def test_surface(self, module, golden):
        found = importlib.import_module(module)
        names = {}
        for name, value in sorted(vars(found).items()):
            if name.startswith("_") or inspect.ismodule(value):
                continue
            home = getattr(value, "__module__", module)
            if (inspect.isclass(value) or inspect.isfunction(value)) and (
                home != module
            ):
                continue
            if not (inspect.isclass(value) or inspect.isfunction(value)):
                annotated = name in getattr(found, "__annotations__", {})
                if not (name.isupper() or annotated):
                    continue
            names[name] = self.describe(value)
        golden.check(f"surface.{module}", names)
