"""Test file basenames are unique across the tests tree.

The tests tree has no `__init__.py` files, so pytest imports each test file
by its basename. Two files with the same basename in different folders make
collection stop with an import file mismatch, which skips every test in the
run rather than failing one.
"""

import collections
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestBasenames:
    """Every `test_*.py` basename appears once under `tests/`."""

    def test_unique(self):
        """No two test files share a basename."""
        seen = collections.defaultdict(list)
        for path in ROOT.rglob("test_*.py"):
            if "__pycache__" not in path.parts:
                seen[path.name].append(path.relative_to(ROOT).as_posix())
        clashes = {
            name: paths for name, paths in seen.items() if len(paths) > 1
        }
        assert not clashes, clashes
