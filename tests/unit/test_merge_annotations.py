"""No class field's annotation names a module its own field name shadows.

Python 3.11 to 3.13 evaluate a class body's annotations eagerly, after the
field's default is bound, so `capabilities: capabilities.Registry = ...`
reads the attribute off the default (a `dataclasses.Field`) and the module
fails to import. Python 3.14 evaluates them lazily and hides the fault.
"""

import ast
import pathlib
import typing

from scmle.contracts import tasks
from scmle.evaluation import diagnostics

ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "scmle"
# Sites known to break the rule; none is left.
OPEN = []


class TestMergeAnnotations:
    """The merge annotations tests."""

    @staticmethod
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

    @staticmethod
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
                    and item.target.id
                    in TestMergeAnnotations.roots(item.annotation)
                ):
                    name = path.relative_to(ROOT).as_posix()
                    found.append(f"{name}:{item.lineno} {item.target.id}")
        return found

    def test_no_class_field_shadows_the_module_its_annotation_names(self):
        found = [
            s for p in sorted(PACKAGE.rglob("*.py")) for s in self.shadowed(p)
        ]
        assert found == OPEN

    def test_diagnostic_hints_resolve(self):
        """The deferred hints of `Diagnostic` read the task type, not a field.

        The ONNX fault paths ran under Python 3.13 and failed with
        "'frozenset' object has no attribute 'Task'" while `Diagnostic.tasks`
        was annotated `frozenset[tasks.Task]`.
        """
        hints = typing.get_type_hints(diagnostics.Diagnostic)
        assert hints["tasks"] == typing.ClassVar[frozenset[tasks.Task]]
