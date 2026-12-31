"""Restyles test modules into pytest classes, so tests/ meets the style rule.

The style rule (plan section 3a) puts every `def` in a class, tests
included. This codemod moves a test module's module-level definitions into
classes and rewrites every reference to them, by libcst's scope and
qualified-name resolution:

- module-level tests go into one class, `Test<Stem>` (the file stem in
  CapWords), or into the existing class of that name; classes the file
  already has stay as they are;
- a module-level fixture goes, scope and autouse kept, into the one test
  class that requests it; one that several classes request (or an autouse
  one, with several classes) goes into a shared class, `<Stem>`, that
  those classes inherit;
- a module-level helper becomes a `@staticmethod` of the one class that
  uses it, called as `self.name` from its instance methods and as
  `Owner.name` elsewhere; one that several classes share, that module-level
  code calls at import time, or that another file imports goes into the
  shared class, and the other files' imports and calls follow it;
- `pytest.mark` decorators, `parametrize` and fixture arguments are kept;
  leading-underscore names are renamed (`_x` to `x`, a bare `_` to
  `unused`);
- a `conftest.py` keeps its fixtures and `pytest_*` hooks at module level,
  since pytest finds them there only (the one exception `scripts/rules.py`
  records); its helpers go into a class `Conftest`;
- a citation of a moved test, `path::test_name`, in docs, tests, scripts,
  the website and benchmark inputs becomes `path::Test<Stem>::test_name`
  (frozen records, `FROZEN`, are not edited).

A module it cannot place safely (a class must be defined after the names
its decorators read and before the code that calls it, and a helper another
file imports must not move under a kept file) is refused and left
unchanged, with the reason; it is restyled by hand. A second run changes
nothing. The changed files are formatted with ruff.

    uv run python scripts/restyle.py tests/property tests/statistics
    uv run python scripts/restyle.py tests/unit --keep 'tests/unit/x*.py'
    uv run python scripts/restyle.py tests/docs --dry-run
"""

import argparse
import collections
import collections.abc
import fnmatch
import logging
import pathlib
import re
import subprocess  # nosec B404
import sys

import libcst
from libcst import helpers
from libcst import matchers
from libcst import metadata
from placement import Layout
from placement import Placement
from placement import RefusalError
from placement import Survey

logger = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DUNDER = re.compile(r"^__\w+__$")
SCOPE = ("tests", "benchmarks", "scripts")
CITED = ("docs", "tests", "benchmarks", "scripts", "website", "README.md")
FROZEN = (
    "docs/preregistration/*",
    "benchmarks/evidence/*.json",
    "plan/*",
    "CHANGELOG.md",
    "docs/RENAMES.md",
)
SKIPPED = frozenset({"mutants", "__pycache__", "node_modules", "dist"})
TEXTS = frozenset(
    {".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml", ".html", ".astro"}
)


class Edit:
    """Swaps nodes of one parsed module by identity.

    Attributes:
        wrapper: The module and its metadata.
        table: The change for each node, by the node's identity.
    """

    def __init__(self, wrapper: metadata.MetadataWrapper) -> None:
        """Starts with no changes.

        Args:
            wrapper: The module and its metadata.
        """
        self.wrapper = wrapper
        self.table: dict[int, collections.abc.Callable] = {}
        self.current = 0

    def put(
        self, node: libcst.CSTNode, change: collections.abc.Callable
    ) -> None:
        """Records the change a node gets: a function of its updated form."""
        self.table[id(node)] = change

    def match(self, node: libcst.CSTNode) -> bool:
        """Whether a node (as surveyed) has a change; remembers which."""
        self.current = id(node)
        return id(node) in self.table

    def swap(self, node: libcst.CSTNode, extracted: object) -> libcst.CSTNode:
        """The change for the node `match` last accepted, made to its update.

        Args:
            node: The node's updated form.
            extracted: The matcher's captures (none are used).

        Returns:
            The changed node.
        """
        del extracted
        return self.table[self.current](node)

    def apply(self) -> libcst.Module:
        """The module with every recorded change made."""
        if not self.table:
            return self.wrapper.module
        # A lambda, not `self.swap`: `replace` takes a callable replacement
        # only when `inspect.isfunction` holds, which a bound method fails.
        changed = matchers.replace(
            self.wrapper.module,
            matchers.MatchIfTrue(self.match),
            lambda node, extracted: self.swap(node, extracted),  # noqa: PLW0108
        )
        if not isinstance(changed, libcst.Module):
            raise TypeError(type(changed).__name__)
        return changed


class Callers:
    """References other files make to the definitions being moved.

    Attributes:
        keys: Each moved definition by its qualified name (`a.b.c.name`).
        bare: The same by `stem.name`, for files in the module's folder
            that import it as a top-level module (a `sys.path` sibling).
        hits: Per referencing file, `(node, module, name, how)`, where
            `how` is `name`, `attribute` or `import`.
    """

    def __init__(self, surveys: dict[pathlib.Path, Survey]) -> None:
        """Indexes the definitions of the surveyed modules.

        Args:
            surveys: The modules being restyled.
        """
        self.keys: dict[str, tuple[pathlib.Path, str]] = {}
        self.bare: dict[tuple[pathlib.Path, str], tuple[pathlib.Path, str]] = {}
        self.hits: dict[pathlib.Path, list[tuple]] = {}
        self.surveys = surveys
        for path, survey in surveys.items():
            dotted = path.relative_to(ROOT).with_suffix("").as_posix()
            for name, member in survey.members.items():
                if member.kind != "hook":
                    self.keys[f"{dotted.replace('/', '.')}.{name}"] = (
                        path,
                        name,
                    )
                    self.bare[path.parent, f"{path.stem}.{name}"] = (path, name)

    def lookup(
        self, path: pathlib.Path, qualified: str
    ) -> tuple[pathlib.Path, str] | None:
        """The moved definition a qualified name in a file means, if any."""
        hit = self.keys.get(qualified) or self.bare.get(
            (path.parent, qualified)
        )
        return hit if hit is not None and hit[0] != path else None

    def scan(self, path: pathlib.Path, survey: Survey) -> None:
        """Records one file's references to moved definitions.

        Args:
            path: The file.
            survey: Its survey.
        """
        found = self.references(path, survey) + self.imports(path, survey)
        if found:
            self.hits[path] = found

    def references(self, path: pathlib.Path, survey: Survey) -> list[tuple]:
        """A file's names and attributes that resolve to moved definitions."""
        found = []
        names = survey.wrapper.resolve(metadata.QualifiedNameProvider)
        for node, value in names.items():
            if not isinstance(node, libcst.Name | libcst.Attribute):
                continue
            if self.imported(node, survey):
                continue
            qualified = value() if callable(value) else value
            hits = [self.lookup(path, item.name) for item in qualified]
            hit = next((hit for hit in hits if hit is not None), None)
            if hit is not None:
                how = "name" if isinstance(node, libcst.Name) else "attribute"
                found.append((node, hit[0], hit[1], how))
        return found

    def imports(self, path: pathlib.Path, survey: Survey) -> list[tuple]:
        """A file's `from module import name` lines naming moved definitions."""
        found = []
        pattern = matchers.ImportFrom(relative=[])
        for statement in matchers.findall(survey.wrapper.module, pattern):
            if not isinstance(statement, libcst.ImportFrom):
                continue
            if isinstance(statement.names, libcst.ImportStar):
                continue
            module = helpers.get_full_name_for_node(statement.module) or ""
            for alias in statement.names:
                hit = self.lookup(path, f"{module}.{alias.name.value}")
                if hit is not None:
                    found.append((statement, hit[0], hit[1], "import"))
        return found

    @staticmethod
    def imported(node: libcst.CSTNode, survey: Survey) -> bool:
        """Whether a node sits inside an import statement."""
        while node is not survey.wrapper.module:
            if isinstance(node, libcst.Import | libcst.ImportFrom):
                return True
            node = survey.parents[node]
        return False

    @staticmethod
    def rewrite(
        edit: Edit, hits: list[tuple], placements: dict[pathlib.Path, Placement]
    ) -> None:
        """Records the changes one file's references need.

        Args:
            edit: The file's edit.
            hits: Its references, from `scan`.
            placements: The placed modules, by path.
        """
        imports: dict[int, tuple[libcst.ImportFrom, dict[str, str]]] = {}
        for node, path, name, how in hits:
            placement = placements.get(path)
            if placement is None:
                continue
            shared = placement.shared
            if how == "name":
                edit.put(
                    node,
                    lambda new, shared=shared, name=name: libcst.Attribute(
                        value=libcst.Name(shared),
                        attr=libcst.Name(name),
                        lpar=new.lpar,
                        rpar=new.rpar,
                    ),
                )
            elif how == "attribute":
                edit.put(
                    node,
                    lambda new, shared=shared: new.with_changes(
                        value=libcst.Attribute(
                            value=new.value, attr=libcst.Name(shared)
                        )
                    ),
                )
            else:
                imports.setdefault(id(node), (node, {}))[1][name] = shared
        for node, renames in imports.values():
            edit.put(
                node,
                lambda new, renames=renames: Callers.retarget(new, renames),
            )

    @staticmethod
    def retarget(
        node: libcst.ImportFrom, renames: dict[str, str]
    ) -> libcst.ImportFrom:
        """An import with moved names replaced by their class, once each."""
        names: list[libcst.ImportAlias] = []
        seen = set()
        for alias in node.names:
            name = renames.get(alias.name.value, alias.name.value)
            if name not in seen:
                seen.add(name)
                names.append(alias.with_changes(name=libcst.Name(name)))
        names[-1] = names[-1].with_changes(comma=libcst.MaybeSentinel.DEFAULT)
        return node.with_changes(names=names)

    @staticmethod
    def unique(module: libcst.Module) -> libcst.Module:
        """A module whose top-level `from` imports bind each name once.

        Several imports of moved names from one module all become imports
        of its class; the repeats go.

        Args:
            module: The module.

        Returns:
            The module without repeated `from module import name` bindings.
        """
        seen: set[tuple[str, str]] = set()
        body: list[libcst.BaseStatement] = []
        for line in module.body:
            statement = (
                line.body[0]
                if isinstance(line, libcst.SimpleStatementLine)
                else None
            )
            plain = (
                isinstance(statement, libcst.ImportFrom) and len(line.body) == 1
            )
            if (
                not plain
                or statement.relative
                or isinstance(statement.names, libcst.ImportStar)
            ):
                body.append(line)
                continue
            source = helpers.get_full_name_for_node(statement.module) or ""
            names = [
                alias
                for alias in statement.names
                if (source, alias.name.value) not in seen
            ]
            seen.update((source, alias.name.value) for alias in names)
            if names:
                names[-1] = names[-1].with_changes(
                    comma=libcst.MaybeSentinel.DEFAULT
                )
                body.append(
                    line.with_changes(
                        body=[statement.with_changes(names=names)]
                    )
                )
        return module.with_changes(body=body)


class Rename:
    """Renames leading-underscore names: `_x` to `x`, a bare `_` to `unused`.

    Attributes:
        path: The file.
        text: Its source.
    """

    def __init__(self, path: pathlib.Path, text: str) -> None:
        """Keeps the source.

        Args:
            path: The file.
            text: Its source.
        """
        self.path = path
        self.text = text

    @staticmethod
    def private(name: str) -> bool:
        """Whether a name starts with an underscore and is not a dunder."""
        return name.startswith("_") and not DUNDER.match(name)

    def apply(self) -> str:
        """The source with every leading-underscore binding renamed.

        Returns:
            The renamed source (the same text when there is none).

        Raises:
            RefusalError: A private attribute, a binding kind it does not
                rename, or a new name already bound in the scope.
        """
        if not re.search(r"\b_", self.text):
            return self.text
        wrapper = metadata.MetadataWrapper(libcst.parse_module(self.text))
        edit = Edit(wrapper)
        for node in matchers.findall(wrapper.module, matchers.Attribute()):
            name = node.attr.value if isinstance(node, libcst.Attribute) else ""
            if self.private(name):
                raise RefusalError(f"private attribute {name}")
        scopes = wrapper.resolve(metadata.ScopeProvider).values()
        for scope in {scope for scope in scopes if scope is not None}:
            for assignment in scope.assignments:
                if self.private(assignment.name):
                    self.bind(edit, scope, assignment)
        return edit.apply().code

    def bind(
        self,
        edit: Edit,
        scope: metadata.Scope,
        assignment: metadata.BaseAssignment,
    ) -> None:
        """Records the renaming of one private binding and its references.

        Args:
            edit: The module's edit.
            scope: The scope binding the name.
            assignment: The binding.

        Raises:
            RefusalError: The new name is already bound, or the binding is
                not a name, function, class or parameter.
        """
        del self
        new = assignment.name.lstrip("_") or "unused"
        if assignment.name != "_" and new in scope:
            raise RefusalError(f"{assignment.name} would shadow {new}")
        node = getattr(assignment, "node", None)
        if isinstance(
            node, libcst.FunctionDef | libcst.ClassDef | libcst.Param
        ):
            node = node.name
        if not isinstance(node, libcst.Name):
            raise RefusalError(f"cannot rename the binding {assignment.name}")
        for target in (node, *(item.node for item in assignment.references)):
            if isinstance(target, libcst.Name):
                edit.put(
                    target, lambda old, new=new: old.with_changes(value=new)
                )


class Citations:
    """Rewrites citations of moved tests, `path::test` to `path::Class::test`.

    Attributes:
        moves: Each old citation and its new form.
        keep: Globs of files never edited.
    """

    def __init__(self, moves: dict[str, str], keep: list[str]) -> None:
        """Keeps the moves.

        Args:
            moves: Each old citation and its new form.
            keep: Globs of files never edited.
        """
        self.moves = moves
        self.keep = keep

    def files(self) -> list[pathlib.Path]:
        """The text files that may cite a test."""
        found = []
        for root in CITED:
            base = ROOT / root
            candidates = [base] if base.is_file() else base.rglob("*")
            for path in candidates:
                relative = path.relative_to(ROOT).as_posix()
                if path.suffix not in TEXTS or not path.is_file():
                    continue
                if set(path.parts) & SKIPPED:
                    continue
                if any(
                    fnmatch.fnmatch(relative, glob)
                    for glob in (*FROZEN, *self.keep)
                ):
                    continue
                found.append(path)
        return found

    def rewrite(self, dry: bool) -> list[pathlib.Path]:
        """Rewrites every citation of a moved test.

        Args:
            dry: Report only; write nothing.

        Returns:
            The files that change.
        """
        if not self.moves:
            return []
        files = {old.partition("::")[0] for old in self.moves}
        pattern = re.compile(
            "|".join(
                re.escape(old) + r"(?![\w])"
                for old in sorted(self.moves, key=len, reverse=True)
            )
        )
        changed = []
        for path in self.files():
            text = path.read_text(encoding="utf-8", errors="replace")
            if "::" not in text or not any(name in text for name in files):
                continue
            new = pattern.sub(lambda match: self.moves[match.group(0)], text)
            if new != text:
                changed.append(path)
                if not dry:
                    path.write_text(new, encoding="utf-8")
        return changed


class Restyle:
    """Runs the codemod over files and folders.

    Attributes:
        keep: Globs (repository-relative) of files never edited.
        dry: Report only; write nothing.
        refused: Each refused module and why.
        changed: Every file written.
    """

    def __init__(self, keep: list[str], dry: bool) -> None:
        """Keeps the options.

        Args:
            keep: Globs of files never edited.
            dry: Report only; write nothing.
        """
        self.keep = keep
        self.dry = dry
        self.refused: dict[pathlib.Path, str] = {}
        self.changed: list[pathlib.Path] = []
        self.readers: dict[pathlib.Path, Survey] = {}

    def kept(self, path: pathlib.Path) -> bool:
        """Whether a file matches a `--keep` glob."""
        relative = path.relative_to(ROOT).as_posix()
        return any(fnmatch.fnmatch(relative, glob) for glob in self.keep)

    def targets(self, paths: list[str]) -> list[pathlib.Path]:
        """The Python files named or under the folders named, less kept ones."""
        found = set()
        for name in paths:
            path = pathlib.Path(name).resolve()
            listed = sorted(path.rglob("*.py")) if path.is_dir() else [path]
            found.update(
                item
                for item in listed
                if "__pycache__" not in item.parts and not self.kept(item)
            )
        return sorted(found)

    def survey(self, paths: list[pathlib.Path]) -> dict[pathlib.Path, Survey]:
        """Renames and surveys each module that has module-level functions."""
        surveys = {}
        for path in paths:
            text = path.read_text(encoding="utf-8")
            try:
                renamed = Rename(path, text).apply()
            except RefusalError as error:
                self.refused[path] = str(error)
                continue
            survey = Survey(path, renamed)
            if any(m.kind != "hook" for m in survey.members.values()):
                surveys[path] = survey
            elif renamed != text:
                self.write(path, renamed)
        return surveys

    def scan(self, surveys: dict[pathlib.Path, Survey]) -> Callers:
        """Finds every reference other files make to the moved definitions."""
        callers = Callers(surveys)
        stems = {path.stem for path in surveys}
        for root in SCOPE:
            for path in sorted((ROOT / root).rglob("*.py")):
                if "mutants" in path.parts or "__pycache__" in path.parts:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if not any(stem in text for stem in stems):
                    continue
                survey = surveys.get(path) or Survey(path, text)
                callers.scan(path, survey)
                if path in callers.hits:
                    self.readers[path] = survey
                for node, target, name, how in callers.hits.get(path, []):
                    del node, how
                    member = surveys[target].members[name]
                    if self.kept(path) or member.kind != "helper":
                        reason = f"{path.relative_to(ROOT)} imports {name}"
                        self.refused.setdefault(target, reason)
        return callers

    def place(
        self, surveys: dict[pathlib.Path, Survey], callers: Callers
    ) -> dict[pathlib.Path, Placement]:
        """Places each module that no kept file depends on."""
        external: dict[pathlib.Path, set[str]] = collections.defaultdict(set)
        for hits in callers.hits.values():
            for ignored, target, name, how in hits:
                del ignored, how
                external[target].add(name)
        placements = {}
        for path, survey in surveys.items():
            if path in self.refused:
                continue
            try:
                placements[path] = Placement(survey, external[path])
            except RefusalError as error:
                self.refused[path] = str(error)
        return placements

    def write(self, path: pathlib.Path, text: str) -> None:
        """Writes one file (unless dry) and records it."""
        self.changed.append(path)
        if not self.dry:
            path.write_text(text, encoding="utf-8")

    @staticmethod
    def rebuild(
        survey: Survey,
        placements: dict[pathlib.Path, Placement],
        hits: list[tuple],
        moves: dict[str, str],
    ) -> str:
        """One file's new source: its own placement and its callers' edits.

        Args:
            survey: The file.
            placements: The placed modules, by path.
            hits: The file's references to other placed modules.
            moves: Filled with each moved test's old and new citation.

        Returns:
            The new source.
        """
        edit = Edit(survey.wrapper)
        placement = placements.get(survey.path)
        for site in survey.sites if placement is not None else []:
            expression = placement.reference(site)
            if expression is not None:
                edit.put(
                    site.node,
                    lambda old, new=expression: new.with_changes(
                        lpar=old.lpar, rpar=old.rpar
                    ),
                )
        Callers.rewrite(edit, hits, placements)
        module = edit.apply()
        if placement is not None:
            module = Layout(placement).build(module)
            relative = survey.path.relative_to(ROOT).as_posix()
            for member in placement.contents(placement.target):
                if member.kind == "test":
                    moves[f"{relative}::{member.name}"] = (
                        f"{relative}::{placement.target}::{member.name}"
                    )
        if any(hit[3] == "import" for hit in hits):
            module = Callers.unique(module)
        return module.code

    def run(self, paths: list[str]) -> int:
        """Restyles the named files and folders.

        Args:
            paths: Files and folders.

        Returns:
            The number of refused modules.
        """
        surveys = self.survey(self.targets(paths))
        callers = self.scan(surveys)
        placements = self.place(surveys, callers)
        moves: dict[str, str] = {}
        for path in sorted(set(placements) | set(callers.hits)):
            survey = self.readers.get(path) or surveys[path]
            hits = callers.hits.get(path, [])
            code = self.rebuild(survey, placements, hits, moves)
            if code != path.read_text(encoding="utf-8"):
                self.write(path, code)
        self.changed += Citations(moves, self.keep).rewrite(self.dry)
        python = [str(p) for p in self.changed if p.suffix == ".py"]
        if python and not self.dry:
            ruff = [sys.executable, "-m", "ruff"]
            subprocess.run(  # nosec B603
                [*ruff, "check", "--fix", "--select", "I", "--quiet", *python],
                check=False,
            )
            subprocess.run(  # nosec B603
                [*ruff, "format", "--quiet", *python], check=False
            )
        for path, reason in sorted(self.refused.items()):
            logger.warning("refused %s: %s", path.relative_to(ROOT), reason)
        return len(self.refused)

    @classmethod
    def main(cls, arguments: list[str] | None = None) -> int:
        """Parses the command line and runs the codemod.

        Args:
            arguments: Command-line arguments; `sys.argv` when `None`.

        Returns:
            The exit status: 1 when a module was refused, else 0.
        """
        parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
        parser.add_argument("paths", nargs="+", help="files and folders")
        parser.add_argument(
            "--keep",
            action="append",
            default=[],
            help="glob of repository-relative files never edited",
        )
        parser.add_argument("--dry-run", action="store_true", dest="dry")
        options = parser.parse_args(arguments)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        restyle = cls(options.keep, options.dry)
        refused = restyle.run(options.paths)
        verb = "would change" if restyle.dry else "changed"
        for path in sorted(set(restyle.changed)):
            print(f"{verb} {path.relative_to(ROOT)}")
        return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(Restyle.main())
