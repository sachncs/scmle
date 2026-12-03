"""The modality lifecycle raises scmle errors, never bare built-ins."""

import ast
import pathlib

from scmle.pipeline import modality_lifecycle

BUILTINS = {"ValueError", "TypeError", "RuntimeError"}


def test_no_modality_lifecycle_module_raises_a_bare_builtin():
    folder = pathlib.Path(modality_lifecycle.__file__).parent
    found = []
    for path in sorted(folder.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            exc = node.exc
            called = exc.func if isinstance(exc, ast.Call) else exc
            if isinstance(called, ast.Name) and called.id in BUILTINS:
                found.append(f"{path.name}:{node.lineno}")
    assert found == []
