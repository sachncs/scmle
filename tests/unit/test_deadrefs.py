"""References to the deleted modality lifecycle package are gone or repointed.

`scmle.pipeline.modality_lifecycle` was deleted; its curation record moved
to `scmle/pipeline/kinds/dossier.py`. The record-key survey, the reviewed
justification keeps and the mutation evidence must not point at it.
"""

import importlib.util
import json
import pathlib
import subprocess  # nosec B404
import sys

from benchmarks.evidence import mutation

ROOT = pathlib.Path(__file__).resolve().parents[2]
REVIEWED = ROOT / "scripts" / "justified_reviewed.txt"


class TestDeadrefs:
    """The deadrefs tests."""

    @staticmethod
    def load(name: str):
        """Imports a script under scripts/ as a module."""
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "scripts" / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_a_moved_vocabulary_kind_lands_under_its_current_module(self):
        keys = self.load("keys")
        rest = (
            "## F10 stored properties\n\n"
            "### `pipeline/modality_lifecycle/curators.py` `Curation`\n\n"
            "| Old | New | Confidence | Reason |\n"
            "|---|---|---|---|\n"
            "| `content_digest` | `digest` | clear |  |\n"
        )
        first = (
            "### `models/modality_lifecycle/curators.py` `Curation`\n\n"
            "| Old | New | Confidence | Reason |\n"
            "|---|---|---|---|\n"
            "| `sample_count` | `samples` | clear |  |\n"
        )

        assert keys.landed(rest) == {
            "pipeline/kinds/dossier.py Curation": {"content_digest": "digest"}
        }
        assert keys.parse(first) == {
            "pipeline/kinds/dossier.py Curation": {"sample_count": "samples"}
        }

    def test_every_selected_or_moved_kind_names_a_module_on_disk(self):
        keys = self.load("keys")
        kinds = set(keys.PROPERTIES) | set(keys.MOVED.values())

        missing = [
            kind
            for kind in sorted(kinds)
            if not (ROOT / "scmle" / kind.split(" ")[0]).is_file()
        ]

        assert missing == []

    def test_no_reviewed_keep_names_the_deleted_package(self):
        assert "modality_lifecycle" not in REVIEWED.read_text(encoding="utf-8")

    def test_every_engine_keep_still_suppresses_a_finding(self, tmp_path):
        empty = tmp_path / "none.txt"
        empty.write_text("", encoding="utf-8")
        report = tmp_path / "found.json"
        subprocess.run(  # nosec B603
            [
                sys.executable,
                str(ROOT / "scripts" / "check_justified.py"),
                "--reviewed",
                str(empty),
                "--json",
                str(report),
            ],
            check=True,
            capture_output=True,
            cwd=ROOT,
        )
        found = {
            (item["module"], item["name"], item["shape"])
            for item in json.loads(report.read_text(encoding="utf-8"))
        }
        checker = self.load("check_justified")
        keeps = [
            entry
            for entry in checker.reviewed(REVIEWED)
            if entry[0] == "scmle/pipeline/engine.py"
        ]

        assert keeps
        assert [entry for entry in keeps if entry not in found] == []

    def test_a_measured_module_that_was_deleted_is_reported_as_gone(
        self, tmp_path
    ):
        path = "scmle/pipeline/modality_lifecycle/predictors.py"
        document = {
            "floor": None,
            "code": None,
            "modules": [
                {
                    "module": path,
                    "tests": [],
                    "counts": {},
                    "files": mutation.fingerprint([path], tmp_path),
                }
            ],
        }

        issues = mutation.stale(document, tmp_path)

        assert f"mutation: {path} no longer exists" in issues
        assert not any("changed since run" in issue for issue in issues)
