"""The public surface of every module of the governance group.

Each module's public functions, classes (with their public methods, fields
and enum members) and plain constants are snapshotted by signature, so a
refactor that renames, drops or re-types an entry point shows up here. The
causal package and the vulnerability gate are deferred: their tests exist
but record nothing until their files are written.
"""

import dataclasses
import enum
import importlib
import inspect
import json
import os
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
CENSUS = ROOT / "plan" / "census" / "governance.json"
DATA = pathlib.Path(__file__).parent / "data"
DEFERRED = os.environ.get("SCMLE_GOLDEN_DEFERRED") == "1"
HELD = ("scmle/causal/", "scmle/deploy/vuln_gate.py")


class Surface:
    """Reads a module's public entry points into plain data."""

    def __init__(self, prefix, held=HELD):
        self.prefix = prefix
        self.held = held

    def modules(self):
        """The dotted names of the group's modules under the prefix."""
        files = json.loads(CENSUS.read_text(encoding="utf-8"))["files"]
        names = []
        for file in files:
            if not file.startswith(self.prefix) or file.endswith("__main__.py"):
                continue
            if self.prefix != "scmle/causal/" and file.startswith(self.held):
                continue
            name = file[:-3].replace("/", ".")
            names.append(name.removesuffix(".__init__"))
        return sorted(names)

    def signature(self, thing):
        """A signature as text, without memory addresses."""
        try:
            text = str(inspect.signature(thing))
        except (TypeError, ValueError):
            return None
        return re.sub(r" at 0x[0-9a-f]+", "", text)

    def constant(self, value):
        """A plain constant's value, or None when it is not plain."""
        if isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (tuple, list, frozenset)) and all(
            isinstance(v, (str, int, float, bool)) for v in value
        ):
            items = list(value)
            return sorted(items) if isinstance(value, frozenset) else items
        return None

    def kind(self, thing):
        """The entry of one class."""
        entry = {
            "bases": [b.__name__ for b in thing.__bases__],
            "signature": self.signature(thing),
            "methods": {},
        }
        for key, raw in vars(thing).items():
            if key.startswith("_"):
                continue
            member = raw
            if isinstance(raw, (staticmethod, classmethod)):
                tag = type(raw).__name__
                member = raw.__func__
            elif isinstance(raw, property):
                entry["methods"][key] = "property"
                continue
            else:
                tag = "method"
            if callable(member):
                entry["methods"][key] = f"{tag} {self.signature(member)}"
        if issubclass(thing, enum.Enum):
            entry["members"] = {m.name: repr(m.value) for m in thing}
        if dataclasses.is_dataclass(thing):
            entry["fields"] = [f.name for f in dataclasses.fields(thing)]
        return entry

    def read(self, dotted):
        """The public surface of one module."""
        module = importlib.import_module(dotted)
        functions, classes, constants = {}, {}, {}
        for name, thing in sorted(vars(module).items()):
            if name.startswith("_"):
                continue
            home = getattr(thing, "__module__", None)
            if inspect.isfunction(thing) and home == dotted:
                functions[name] = self.signature(thing)
            elif inspect.isclass(thing) and home == dotted:
                classes[name] = self.kind(thing)
            elif name.isupper():
                value = self.constant(thing)
                if value is not None:
                    constants[name] = value
        exported = getattr(module, "__all__", None)
        return {
            "all": sorted(exported) if exported is not None else None,
            "functions": functions,
            "classes": classes,
            "constants": constants,
        }

    def snapshot(self):
        """The surface of every module under the prefix."""
        return {name: self.read(name) for name in self.modules()}


class TestSurface:
    """The deploy, governance and operations packages' public surface."""

    def test_deploy(self, golden):
        golden.check("surface_deploy", Surface("scmle/deploy/").snapshot())

    def test_governance(self, golden):
        snapshot = Surface("scmle/governance/").snapshot()
        golden.check("surface_governance", snapshot)

    def test_operations(self, golden):
        snapshot = Surface("scmle/operations/").snapshot()
        golden.check("surface_operations", snapshot)


class TestDeferredSurface:
    """Surfaces of the deferred modules, recorded once they settle."""

    @pytest.mark.skipif(
        not (DATA / "surface_causal.json").exists() and not DEFERRED,
        reason="deferred: scmle/causal is being edited",
    )
    def test_causal(self, golden):
        golden.check("surface_causal", Surface("scmle/causal/").snapshot())

    @pytest.mark.skipif(
        not (DATA / "surface_vulngate.json").exists() and not DEFERRED,
        reason="deferred: scmle/deploy/vuln_gate.py is being edited",
    )
    def test_vulngate(self, golden):
        surface = Surface("scmle/deploy/", held=())
        golden.check("surface_vulngate", surface.read("scmle.deploy.vuln_gate"))
