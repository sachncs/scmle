"""No documented Python snippet starts a run at module level (C12).

Trial processes start with `forkserver` (or `spawn`), which re-imports the
reader's script in each one, so a `.run(` call at module level starts the
training again in every trial and every trial fails ("all trials failed").
`scmle/runtime/limits.py` refuses such a script by name, but only when the
snippet is run, which the full snippet measurement does in about 1.7 h.
This scan reads every Python snippet of every scanned page in a second, so
the guard sweep cannot miss a page again (the `modalities.astro` example
was the one page the last sweep missed).
"""

import ast
import logging
import pathlib

from benchmarks.evidence.snippets import extraction

logger = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[2]
# Receivers whose `.run(` starts a child process, not a training run.
PROCESSES = frozenset({"subprocess"})


class TestSnippetGuards:
    """Every `.run(` of a Python snippet sits in a function or a main guard."""

    @classmethod
    def guard(cls, node: ast.stmt) -> bool:
        """Whether a statement is `if __name__ == "__main__":`.

        Args:
            node: A top-level statement.

        Returns:
            True for the main guard, in either operand order.
        """
        if not isinstance(node, ast.If):
            return False
        test = node.test
        if not isinstance(test, ast.Compare) or len(test.comparators) != 1:
            return False
        sides = (test.left, test.comparators[0])
        names = {s.id for s in sides if isinstance(s, ast.Name)}
        values = {s.value for s in sides if isinstance(s, ast.Constant)}
        return names == {"__name__"} and values == {"__main__"}

    @classmethod
    def calls(cls, source: str) -> list[int]:
        """Lines of the `.run(` calls that execute at import time.

        Args:
            source: A Python snippet.

        Returns:
            The 1-based lines, within the snippet, of every `.run(` call in a
            top-level statement that is not a definition or the main guard;
            empty when the snippet does not parse.
        """
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
        skipped = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        found = []
        for statement in tree.body:
            if isinstance(statement, skipped) or cls.guard(statement):
                continue
            for node in ast.walk(statement):
                if not isinstance(node, ast.Call):
                    continue
                function = node.func
                if not isinstance(function, ast.Attribute):
                    continue
                if function.attr != "run":
                    continue
                receiver = function.value
                if isinstance(receiver, ast.Name) and receiver.id in PROCESSES:
                    continue
                found.append(node.lineno)
        return found

    @classmethod
    def locate(cls, doc: str, opening: int, line: int) -> int:
        """The page line of a line of a snippet.

        Args:
            doc: The page's path relative to the repository root.
            opening: The page line of the block's fence or `<pre>`.
            line: The 1-based line within the snippet.

        Returns:
            The page line. A Markdown block's code starts on the line after
            its fence; a site block's code starts on its `<pre>` line.
        """
        return opening + line if doc.endswith(".md") else opening + line - 1

    def test_no_python_snippet_runs_at_module_level(self):
        snippets = [
            s
            for s in extraction.gather(ROOT)
            if s.kind == "python" and not s.synopsis
        ]
        assert snippets
        unguarded = [
            f"{s.doc}:{self.locate(s.doc, s.line, line)}"
            for s in snippets
            for line in self.calls(s.text)
        ]
        logger.info(
            "scanned %d Python snippets, %d unguarded runs",
            len(snippets),
            len(unguarded),
        )
        assert unguarded == [], (
            "put the call in a function and run it under "
            '`if __name__ == "__main__":`'
        )

    def test_a_module_level_run_is_flagged(self):
        source = "from scmle import Project\nProject(data).run()\n"
        assert self.calls(source) == [2]

    def test_a_run_assigned_at_module_level_is_flagged(self):
        source = "model = Modality(\n    adapter,\n).run()\n"
        assert self.calls(source) == [1]

    def test_a_run_in_a_function_under_the_guard_passes(self):
        source = (
            "def main():\n"
            "    Project(data).run()\n"
            "\n"
            'if __name__ == "__main__":\n'
            "    main()\n"
        )
        assert self.calls(source) == []

    def test_a_run_inside_the_guard_passes(self):
        source = 'if "__main__" == __name__:\n    Project(data).run()\n'
        assert self.calls(source) == []

    def test_a_subprocess_run_is_not_a_training_run(self):
        source = "import subprocess\nsubprocess.run(['ls'])\n"
        assert self.calls(source) == []
