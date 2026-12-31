"""The modeling page's estimation snippets and the README's Conventions block.

Covers `website/src/pages/docs/modeling.astro` and `README.md`:

* the parameter, longitudinal, sequential and continuous-treatment snippets
  run in a fresh process in an empty folder (`test_estimation_runs`), so
  their `Estimand` and `Config` keywords match the current signatures;
* the project snippet reads the run's folder through an attribute
  `results.Run` has (`test_project_attribute`);
* the Conventions block clones the repository before it runs commands that
  need a checkout (`test_conventions_clone`).
"""

import dataclasses
import pathlib
import re
import subprocess
import sys

import pytest

from benchmarks.evidence.snippets import extraction
from scmle.artifacts import results

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = "website/src/pages/docs/modeling.astro"
# Each estimation snippet, named by a line its code contains.
ESTIMATIONS = (
    "Estimation.read(",
    "longitudinal_estimand = Estimand(",
    "sequential_estimand = Estimand(",
    'name="dose_response_slope",',
)
# Ceiling for one snippet: the slowest took about 10 s here; 30x covers a
# loaded CI runner without letting a hung snippet stall the suite.
SECONDS = 300


class TestDocMerge:
    """The doc merge tests."""

    @staticmethod
    def snippets(path: str) -> list[extraction.Snippet]:
        """Extracts the snippets of one page.

        Args:
            path: The page, relative to the repository root.

        Returns:
            Its snippets in page order.
        """
        text = (ROOT / path).read_text(encoding="utf-8")
        return extraction.extract(text, path)

    @staticmethod
    def find(marker: str) -> extraction.Snippet:
        """The modeling page's Python snippet containing a line.

        Args:
            marker: Text the snippet contains.

        Returns:
            The single matching snippet.
        """
        found = [
            snippet
            for snippet in TestDocMerge.snippets(PAGE)
            if snippet.language == "python" and marker in snippet.text
        ]
        assert len(found) == 1, (marker, [snippet.line for snippet in found])
        return found[0]

    @pytest.mark.parametrize("marker", ESTIMATIONS)
    def test_estimation_runs(self, marker: str, tmp_path: pathlib.Path) -> None:
        """Enforces website/src/pages/docs/modeling.astro:195.

        Also enforces website/src/pages/docs/modeling.astro:282,
        website/src/pages/docs/modeling.astro:328 and
        website/src/pages/docs/modeling.astro:383.
        """
        snippet = self.find(marker)
        script = tmp_path / "snippet.py"
        script.write_text(snippet.text, encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=SECONDS,
            check=False,
        )
        assert completed.returncode == 0, (
            snippet.line,
            completed.stderr[-2000:],
        )

    def test_project_attribute(self) -> None:
        """Enforces website/src/pages/docs/modeling.astro:231."""
        snippet = self.find("assert result.estimation is not None")
        fields = {field.name for field in dataclasses.fields(results.Run)}
        read = set(re.findall(r"\bresult\.(\w+)", snippet.text))
        assert read, snippet.line
        assert read <= fields, read - fields

    def test_conventions_clone(self) -> None:
        """Enforces README.md:259."""
        block = next(
            snippet
            for snippet in self.snippets("README.md")
            if "uv run pytest" in snippet.text
        )
        lines = block.text.strip().splitlines()
        assert lines[0] == "git clone https://github.com/sachncs/scmle"
        assert lines[1] == "cd scmle"
