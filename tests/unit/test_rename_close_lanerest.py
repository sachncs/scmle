"""The phase 6 close map for the rest lane is well formed and complete.

`scripts/renames/close_lanerest.toml` renames the compound names left in
every scmle package outside lanes 3.1 to 3.3, and lists in `[review]`
every one it keeps, old name first, with a reason. These checks are
static: they read the source, not rename.py's index, so they catch a new
name that clashes with a name its scope already binds, though not one
that clashes only through inheritance; rename.py's dry run is the full
proof.
"""

import ast
import builtins
import collections
import importlib.util
import keyword
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MAP = SCRIPTS / "renames" / "close_lanerest.toml"
OTHERS = (
    "data",
    "assurance",
    "evaluation",
    "models",
    "inference",
    "serving",
    "pipeline",
    "runtime",
    "workflow",
    "operations",
    "monitoring",
)
SHADOWS = set(dir(builtins)) | set(keyword.kwlist) | set(keyword.softkwlist)


class TestRenameCloseLanerest:
    """The rename close lanerest tests."""

    @staticmethod
    def structure():
        """Imports `scripts/structure.py`, which owns the naming rule."""
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        spec = importlib.util.spec_from_file_location(
            "structure", SCRIPTS / "structure.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def document():
        """The map, split into its entries and its review table."""
        found = tomllib.loads(MAP.read_text("utf-8"))
        review = found.pop("review", {})
        return found, review

    @staticmethod
    def mine(path):
        """Whether a dotted path is in this lane's packages."""
        return path.split(".")[1] not in OTHERS

    @staticmethod
    def counted(rule):
        """Every compound name structure.py counts in this lane, dotted.

        Classes and functions by their definition; attributes per class, as
        `structure.attributes` finds them.
        """
        found = set()

        def visit(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    dotted = f"{prefix}.{child.name}"
                    if rule.counted(child.name):
                        found.add(dotted)
                    found.update(
                        f"{dotted}.{name}"
                        for name in rule.attributes(child)
                        if rule.counted(name)
                    )
                    visit(child, dotted)
                elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    dotted = f"{prefix}.{child.name}"
                    if rule.counted(child.name):
                        found.add(dotted)
                    visit(child, dotted)
                else:
                    visit(child, prefix)

        for path in sorted((ROOT / "scmle").rglob("*.py")):
            parts = path.relative_to(ROOT).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if TestRenameCloseLanerest.mine(f"{module}.x"):
                visit(ast.parse(path.read_text("utf-8")), module)
        return found

    @staticmethod
    def bound(node):
        """The names one statement binds in the scope that holds it."""
        if isinstance(
            node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            return {node.name}
        if isinstance(node, ast.Import | ast.ImportFrom):
            return {
                (alias.asname or alias.name).split(".")[0]
                for alias in node.names
            }
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign | ast.AugAssign):
            targets = [node.target]
        return {
            leaf.id
            for target in targets
            for leaf in ast.walk(target)
            if isinstance(leaf, ast.Name)
        }

    @staticmethod
    def scopes(rule):
        """The names each module and class of this lane binds, by dotted path.

        A module binds its top-level definitions, assignments and imports
        (also those under a top-level `if` or `try`); a class binds its body's
        definitions and assignments plus the instance attributes
        `structure.attributes` finds.
        """
        found = collections.defaultdict(set)

        def body(statements):
            for node in statements:
                if isinstance(node, ast.If | ast.Try):
                    yield from body(node.body)
                    yield from body(node.orelse)
                    yield from body(getattr(node, "finalbody", []))
                    for handler in getattr(node, "handlers", []):
                        yield from body(handler.body)
                else:
                    yield node

        def visit(node, dotted):
            for child in body(node.body):
                found[dotted].update(TestRenameCloseLanerest.bound(child))
                if isinstance(child, ast.ClassDef):
                    inner = f"{dotted}.{child.name}"
                    found[inner].update(rule.attributes(child))
                    visit(child, inner)

        for path in sorted((ROOT / "scmle").rglob("*.py")):
            parts = path.relative_to(ROOT).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if TestRenameCloseLanerest.mine(f"{module}.x"):
                visit(ast.parse(path.read_text("utf-8")), module)
        return found

    def test_every_new_name_is_one_word(self):
        rule = self.structure()
        entries = self.document()[0]
        bad = {
            old: new
            for old, new in entries.items()
            if not isinstance(new, str)
            or not new.isidentifier()
            or new.startswith("_")
            or rule.compound(new)
            or new in SHADOWS
        }
        assert not bad

    def test_every_old_name_is_compound_and_in_the_lane(self):
        rule = self.structure()
        entries, review = self.document()
        bad = [
            old
            for old in [*entries, *review]
            if not self.mine(old)
            or not rule.compound(old.rpartition(".")[2])
            or old.rpartition(".")[2] in rule.EXEMPT
        ]
        assert not bad

    def test_kept_names_come_first_with_a_reason(self):
        entries, review = self.document()
        assert not set(entries) & set(review)
        assert all(
            candidates and candidates[0] == old.rpartition(".")[2]
            for old, candidates in review.items()
        )
        lines = MAP.read_text("utf-8").split("\n[review]\n", 1)[1].splitlines()
        kept = [line for line in lines if line.startswith('"')]
        assert len(kept) == len(review)
        assert all("  # " in line and line.split("  # ", 1)[1] for line in kept)

    def test_no_two_entries_share_a_new_name_in_one_scope(self):
        entries = self.document()[0]
        pairs = collections.Counter(
            (old.rpartition(".")[0], new) for old, new in entries.items()
        )
        assert not [pair for pair, count in pairs.items() if count > 1]

    @staticmethod
    def former(name, entries):
        """A dotted path as it was before the map renamed a class on it.

        Once the map is applied, a member of a renamed class is counted under
        the class's new name; this spells it under the old one the map and the
        review table use.
        """
        for old, new in entries.items():
            scope, word = old.rsplit(".", 1)
            renamed = f"{scope}.{new}."
            if word[:1].isupper() and name.startswith(renamed):
                return f"{old}.{name[len(renamed) :]}"
        return name

    def test_no_new_name_is_already_bound_in_its_scope(self):
        """A new name may not shadow a binding; an applied entry is not a clash.

        Once the map is applied, its scope binds the new name in place of the
        old one, which is the rename itself; `rename.py --verify` proves it.
        """
        entries = self.document()[0]
        binds = self.scopes(self.structure())
        unknown = sorted(
            old for old in entries if old.rpartition(".")[0] not in binds
        )
        clashes = sorted(
            f"{old} -> {new}"
            for old, new in entries.items()
            if new in binds.get(old.rpartition(".")[0], set())
            and old.rpartition(".")[2] in binds[old.rpartition(".")[0]]
        )
        assert not unknown
        assert not clashes

    def test_every_counted_name_is_mapped_or_kept(self):
        entries, review = self.document()
        left = {
            self.former(name, entries)
            for name in self.counted(self.structure())
        }
        assert not sorted(left - set(entries) - set(review))
