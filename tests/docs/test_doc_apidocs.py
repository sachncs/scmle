"""The Python API page's examples run against the current API.

The snippet evidence (C12) once found sixteen api.astro examples failing:
fourteen named attributes the phase 6 renames removed, and two trained a
model at module level, so every spawned trial process re-ran the training
on import and died with "all trials failed".
"""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

from benchmarks.evidence.snippets import extraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = "website/src/pages/docs/api.astro"

# Seconds one example may take. The non-training examples finish in under
# five seconds each on an M-series laptop, dominated by importing scmle;
# twelve times that leaves room for a loaded CI runner without letting a
# hung example stall the suite.
TIMEOUT = 60.0

# Examples that train a model take about a minute each through the search
# budget; the snippet evidence (benchmarks/evidence/snippets) runs them, and
# `test_training_examples_guard_their_entry_point` covers how they failed.
TRAINING = ("project.run()",)

# Examples that import Pillow need the `multimodal` extra.
PILLOW = "from PIL import"


class TestDocApidocs:
    """The doc apidocs tests."""

    @staticmethod
    def examples() -> list[extraction.Snippet]:
        """Returns the page's runnable Python examples in page order."""
        text = (ROOT / PAGE).read_text(encoding="utf-8")
        return [
            snippet
            for snippet in extraction.extract(text, PAGE)
            if snippet.kind == "python" and not snippet.synopsis
        ]

    @staticmethod
    def training(snippet: extraction.Snippet) -> bool:
        """Whether an example trains a model through the search."""
        return any(marker in snippet.text for marker in TRAINING)

    @staticmethod
    def execute(snippets: list[extraction.Snippet], directory: pathlib.Path):
        """Runs each example in its own process in one shared directory.

        Returns:
            The failures as (line, stderr tail) pairs, in page order.
        """
        failures = []
        for snippet in snippets:
            script = directory / f"snippet-{snippet.line}.py"
            script.write_text(snippet.text, encoding="utf-8")
            finished = subprocess.run(
                [sys.executable, script.name],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
            if finished.returncode:
                failures.append((snippet.line, finished.stderr[-600:]))
        return failures

    def test_training_examples_guard_their_entry_point(self):
        """Trial processes are spawned, so training must sit under a guard."""
        unguarded = [
            snippet.line
            for snippet in self.examples()
            if self.training(snippet)
            and 'if __name__ == "__main__":' not in snippet.text
        ]
        assert not unguarded

    def test_examples_run_against_the_current_api(self, tmp_path):
        """Every non-training example exits 0 in a fresh process."""
        snippets = [
            snippet
            for snippet in self.examples()
            if not self.training(snippet) and PILLOW not in snippet.text
        ]
        assert snippets
        assert not self.execute(snippets, tmp_path)

    def test_image_examples_run_against_the_current_api(self, tmp_path):
        """The Pillow examples exit 0 when the multimodal extra is present."""
        if importlib.util.find_spec("PIL") is None:
            pytest.skip("Pillow (the multimodal extra) is not installed")
        snippets = [
            snippet
            for snippet in self.examples()
            if not self.training(snippet) and PILLOW in snippet.text
        ]
        assert snippets
        assert not self.execute(snippets, tmp_path)
