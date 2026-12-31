"""C12: a planted false statement fails CI's `guarantees --check`.

The third clause of docs/preregistration/c12.md, measured by
`benchmarks.evidence.guarantees`: the stored result plants the development
statements (`PLANTS`) in a copy of every doc holding a guarantee and records
how many the checker flags, and `--check` fails while any guarantee is
unlinked or any planted statement goes unflagged.
"""

import json
import pathlib
import shutil

import pytest

from benchmarks.evidence import guarantees

ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestGuarantees:
    """The guarantees tests."""

    @staticmethod
    def copy(target):
        """A copy of the scanned docs, with the real `tests/` beside it.

        Args:
            target: An empty directory.

        Returns:
            The copy's root.
        """
        shutil.copy2(ROOT / "README.md", target / "README.md")
        shutil.copytree(ROOT / "docs", target / "docs")
        shutil.copytree(ROOT / "website" / "src", target / "website" / "src")
        (target / "tests").symlink_to(ROOT / "tests", target_is_directory=True)
        return target

    @pytest.fixture(scope="module")
    def tree(self, tmp_path_factory):
        return self.copy(tmp_path_factory.mktemp("docs"))

    def test_the_measurement_plants_one_statement_in_every_doc_and_catches_it(
        self,
        tree,
    ):
        before = (tree / "README.md").read_text(encoding="utf-8")
        found = guarantees.plant(tree)
        holding = {g["doc"] for g in guarantees.gather(tree)[3]}
        assert found["planted"] == len(holding) >= 10
        assert found["caught"] == found["planted"]
        assert found["missed"] == []
        # Planting works on a copy: the docs it measured are unchanged.
        assert (tree / "README.md").read_text(encoding="utf-8") == before

    def test_an_unflagged_plant_is_reported_as_missed(self, tree, monkeypatch):
        # A checker that links every guarantee would let a plant through.
        real = guarantees.links.link

        def lenient(found, records, exists):
            real(found, records, exists)
            for item in found:
                item["tests"] = item["tests"] or ["tests/anything.py::test_x"]

        monkeypatch.setattr(guarantees.links, "link", lenient)
        found = guarantees.plant(tree)
        assert found["caught"] == 0
        assert len(found["missed"]) == found["planted"]

    def test_check_fails_on_a_planted_statement_even_once_re_measured(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self.copy(tmp_path)
        readme = root / "README.md"
        readme.write_text(
            readme.read_text(encoding="utf-8")
            + "\n\nA bundle without a signature is never refused.\n",
            encoding="utf-8",
        )
        document = guarantees.measure(root)
        assert document["counts"]["unlinked"] >= 1
        # The stored result is current for the planted docs ...
        assert guarantees.problems(document, root) == []
        # ... and still fails the check that CI runs.
        issues = guarantees.audit(document, root)
        assert any("unlinked" in issue for issue in issues)
        stored = tmp_path / "guarantees.json"
        stored.write_text(json.dumps(document), encoding="utf-8")
        monkeypatch.setattr(guarantees, "RESULTS_PATH", stored)
        monkeypatch.setattr(guarantees, "ROOT", root)
        assert guarantees.main(["--check"]) == 1
        assert "unlinked" in capsys.readouterr().out

    def test_the_planted_clause_has_its_own_verdict(self, tree, monkeypatch):
        document = guarantees.measure(tree)
        # The document is current for the copy, not for the repository.
        assert guarantees.problems(document, tree) == []
        monkeypatch.setattr(guarantees, "problems", lambda document: [])
        value, verdict = guarantees.summary(document, clause="planted")
        planted = document["planted"]
        assert value == (
            f"{planted['caught']}/{planted['planted']} planted false statements "
            "flagged as unlinked guarantees"
        )
        assert verdict == "pass"
        document["planted"] = {**planted, "caught": 0, "missed": ["copy:1"]}
        assert guarantees.summary(document, clause="planted")[1] == ("fail")
        with pytest.raises(guarantees.errors.InputError, match="clause"):
            guarantees.summary(document, clause="other")
