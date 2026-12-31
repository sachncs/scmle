"""The in-memory preparers raise scmle errors, never bare built-ins."""

import ast
import pathlib

from scmle.pipeline.kinds import preparers

BUILTINS = {"ValueError", "TypeError", "RuntimeError"}


class TestMergeRaises:
    """The merge raises tests."""

    def test_no_preparer_module_raises_a_bare_builtin(self):
        folder = pathlib.Path(preparers.__file__).parent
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
