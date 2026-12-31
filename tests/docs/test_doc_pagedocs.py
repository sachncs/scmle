"""The Python snippets of four doc pages name only what the package has.

Covers `website/src/pages/docs/data.astro`, `capabilities.astro`,
`operations.astro` and `docs/TUTORIAL.md`. Three checks:

* every dotted name a snippet reads from an imported scmle module or class
  exists, and every keyword a snippet passes to an scmle callable is a
  parameter of it (`test_names_resolve`);
* a snippet that trains (`Project(...).run()`, `Modality(...).run()`) keeps
  the call under `if __name__ == "__main__":`, because trials run in
  forkserver or spawn processes that re-import the main module
  (`test_training_is_guarded`);
* the snippets that need no trained run execute in a fresh process in an
  empty folder (`test_snippets_run`), which also checks the instance
  attributes the static check cannot see.
"""

import ast
import importlib
import inspect
import pathlib
import subprocess
import sys

import pytest

from benchmarks.evidence.snippets import extraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGES = (
    "website/src/pages/docs/data.astro",
    "website/src/pages/docs/capabilities.astro",
    "website/src/pages/docs/operations.astro",
    "docs/TUTORIAL.md",
)
# Snippets that run alone, each named by a line its code contains. A group
# runs in one folder in order, as a reader following the page would.
RUNNABLE = {
    "website/src/pages/docs/data.astro": (
        ("catalog = Catalog.observe(",),
        ("ledger = Ledger(path=Path(",),
        ("ledger = Journal(path=Path(",),
        ("connector = Bucket(",),
        ("video_metadata = video.Metadata(",),
    ),
    "website/src/pages/docs/capabilities.astro": (
        ("registry.require(requested_capability",),
    ),
    "website/src/pages/docs/operations.astro": (
        ("target = Slo(", "alert = Alert.assemble(", "workflow = Incidents("),
    ),
}
TRAINERS = ("Project", "Modality")
# Generous for a fresh interpreter importing pandas and scmle on a loaded
# machine; the slowest of these snippets takes a few seconds alone.
TIMEOUT = 300


class TestDocPagedocs:
    """The doc pagedocs tests."""

    @staticmethod
    def snippets(page: str) -> list[extraction.Snippet]:
        """The Python snippets of a page."""
        text = (ROOT / page).read_text(encoding="utf-8")
        return [s for s in extraction.extract(text, page) if s.kind == "python"]

    @staticmethod
    def bindings(tree: ast.Module) -> dict[str, object]:
        """Maps each name a snippet imports from scmle to the object it names."""
        found: dict[str, object] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("scmle"):
                        head = alias.name.split(".")[0]
                        importlib.import_module(alias.name)
                        found[head] = importlib.import_module(head)
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("scmle")
            ):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if not hasattr(module, alias.name):
                        # `from package import submodule` loads it.
                        importlib.import_module(f"{node.module}.{alias.name}")
                    found[alias.name] = getattr(module, alias.name)
        return found

    @staticmethod
    def chain(node: ast.AST) -> list[str]:
        """The dotted parts of `a.b.c`, or an empty list for anything else."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.insert(0, node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            return [node.id, *parts]
        return []

    @staticmethod
    def resolve(found: dict[str, object], parts: list[str]) -> list[str]:
        """Problems reading `parts` through modules and classes; [] when none.

        Resolution stops at the first object that is neither a module nor a
        class: what an instance holds is checked by running the snippet.
        """
        if not parts or parts[0] not in found:
            return []
        current = found[parts[0]]
        for index, part in enumerate(parts[1:], start=1):
            if not (inspect.ismodule(current) or inspect.isclass(current)):
                return []
            if inspect.ismodule(current) and not hasattr(current, part):
                name = f"{current.__name__}.{part}"
                try:
                    current = importlib.import_module(name)
                    continue
                except ImportError:
                    pass
            if not hasattr(current, part):
                return [f"{'.'.join(parts[: index + 1])} does not exist"]
            current = getattr(current, part)
        return []

    @staticmethod
    def keywords(found: dict[str, object], call: ast.Call) -> list[str]:
        """Keywords of `call` that its scmle callable does not accept."""
        parts = TestDocPagedocs.chain(call.func)
        if (
            not parts
            or parts[0] not in found
            or TestDocPagedocs.resolve(found, parts)
        ):
            return []
        target = found[parts[0]]
        for part in parts[1:]:
            if not (inspect.ismodule(target) or inspect.isclass(target)):
                return []
            target = getattr(target, part)
        if not callable(target) or not (
            inspect.isclass(target)
            or inspect.isfunction(target)
            or inspect.ismethod(target)
        ):
            return []
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return []
        parameters = signature.parameters.values()
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
            return []
        accepted = set(signature.parameters)
        return [
            f"{'.'.join(parts)}() has no parameter {word.arg!r}"
            for word in call.keywords
            if word.arg is not None and word.arg not in accepted
        ]

    @staticmethod
    def problems(snippet: extraction.Snippet) -> list[str]:
        """Every unresolved name and unknown keyword of one snippet."""
        tree = ast.parse(snippet.text)
        found = TestDocPagedocs.bindings(tree)
        seen: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and not isinstance(
                node.ctx, ast.Store
            ):
                seen += TestDocPagedocs.resolve(
                    found, TestDocPagedocs.chain(node)
                )
            if isinstance(node, ast.Call):
                seen += TestDocPagedocs.keywords(found, node)
        return sorted(set(seen))

    @staticmethod
    def guarded(tree: ast.Module) -> set[int]:
        """Line numbers inside a top-level `if __name__ == "__main__":`."""
        lines: set[int] = set()
        for node in tree.body:
            if isinstance(node, ast.If) and "__main__" in ast.unparse(
                node.test
            ):
                for inner in ast.walk(node):
                    if hasattr(inner, "lineno"):
                        lines.add(inner.lineno)
        return lines

    @staticmethod
    def trainings(tree: ast.Module) -> list[int]:
        """Lines of `Project(...).run()` or `Modality(...).run()` calls."""
        lines = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run"
                and isinstance(node.func.value, ast.Call)
            ):
                parts = TestDocPagedocs.chain(node.func.value.func)
                if parts and parts[-1] in TRAINERS:
                    lines.append(node.lineno)
        return lines

    @pytest.mark.parametrize("page", PAGES)
    def test_names_resolve(self, page: str) -> None:
        found = {
            f"{page}:{s.line}": self.problems(s) for s in self.snippets(page)
        }
        assert {k: v for k, v in found.items() if v} == {}

    @pytest.mark.parametrize("page", PAGES)
    def test_training_is_guarded(self, page: str) -> None:
        loose = []
        for snippet in self.snippets(page):
            tree = ast.parse(snippet.text)
            inside = self.guarded(tree)
            loose += [
                f"{page}:{snippet.line} (snippet line {line})"
                for line in self.trainings(tree)
                if line not in inside
            ]
        assert loose == []

    @pytest.mark.parametrize(
        ("page", "markers"),
        [
            (page, group)
            for page, groups in RUNNABLE.items()
            for group in groups
        ],
    )
    def test_snippets_run(
        self, page: str, markers: tuple[str, ...], tmp_path: pathlib.Path
    ) -> None:
        pool = self.snippets(page)
        for marker in markers:
            chosen = [s for s in pool if marker in s.text]
            assert len(chosen) == 1, f"{page}: {marker!r} names no one snippet"
            snippet = chosen[0]
            script = tmp_path / (snippet.name or f"snippet-{snippet.line}.py")
            script.write_text(snippet.text, encoding="utf-8")
            done = subprocess.run(
                [sys.executable, script.name],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
            assert done.returncode == 0, f"{page}:{snippet.line}\n{done.stderr}"
