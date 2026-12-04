"""No class field's annotation names a module its own field name shadows.

Python 3.11 to 3.13 evaluate a class body's annotations eagerly, after the
field's default is bound, so `capabilities: capabilities.Registry = ...`
reads the attribute off the default (a `dataclasses.Field`) and the module
fails to import. Python 3.14 evaluates them lazily and hides the fault.
"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "scmle"
# Open, owned outside this change: `Diagnostic.tasks` is annotated
# `ClassVar[frozenset[tasks.Task]]` with the default `EVERYTHING`, so the
# module fails to import on Python 3.11 to 3.13. Remove it once fixed.
OPEN = ["scmle/evaluation/diagnostics.py:177 tasks"]


def roots(node: ast.AST) -> set[str]:
    """The leading names of every dotted name in an annotation."""
    found = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute):
            base = item
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                found.add(base.id)
    return found


def shadowed(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for item in cls.body:
            if (
                isinstance(item, ast.AnnAssign)
                and item.value is not None
                and isinstance(item.target, ast.Name)
                and item.target.id in roots(item.annotation)
            ):
                name = path.relative_to(ROOT).as_posix()
                found.append(f"{name}:{item.lineno} {item.target.id}")
    return found


def test_no_class_field_shadows_the_module_its_annotation_names():
    found = [s for p in sorted(PACKAGE.rglob("*.py")) for s in shadowed(p)]
    assert found == OPEN
