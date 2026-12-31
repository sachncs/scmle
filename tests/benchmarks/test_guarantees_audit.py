"""C12 follow-ups: the link audit, the snippet runner and the registration.

`benchmarks.evidence.enforcement` audits a seeded sample of guarantee links
by mutation (docs/preregistration/c12.md, "Statistic"); `snippets` writes
`snippets.json`; the registration states what the scorecard reads.
"""

import json
import pathlib
import random
import re

import pytest

from benchmarks import acceptance
from benchmarks import scorecard
from benchmarks.evidence import enforcement
from benchmarks.evidence import guarantees
from benchmarks.evidence import snippets
from scmle.contracts import errors

ROOT = pathlib.Path(__file__).resolve().parents[2]
SMALL = "docs/DECISIONS.md"
LIBRARY = "def limit():\n    return 3\n"
CHECK = (
    "import library\n\n\n"
    "def test_limit():\n    assert library.limit() == 3\n\n\n"
    "def test_other():\n    assert True\n"
)


class TestGuaranteesAudit:
    """The guarantees audit tests."""

    @staticmethod
    def tree(base):
        """A tiny project: one module and the tests of it."""
        (base / "library.py").write_text(LIBRARY, encoding="utf-8")
        (base / "tests").mkdir()
        (base / "tests" / "test_library.py").write_text(CHECK, encoding="utf-8")
        return base

    @staticmethod
    def probe(test, old="return 3", new="return 4"):
        edit = enforcement.Edit("library.py", old, new)
        return enforcement.Probe(
            "docs/X.md", 1, "x", test, "limit is not 3", (edit,)
        )

    @staticmethod
    def examine(base, test, found):
        link = ("docs/X.md", 1, test)
        return enforcement.examine(link, found, base, {})

    def test_the_sample_is_the_registered_59_links(self):
        alpha = acceptance.load()["alpha"].value
        assert (
            enforcement.size() == acceptance.Ceiling(0.05).minimum(alpha) == 59
        )
        # 59 is the fewest links with which zero failures bound the share.
        assert (1 - enforcement.BOUND) ** 59 <= alpha < (1 - 0.05) ** 58

    def test_the_draw_is_seeded_sorted_and_from_the_links(self):
        document = {
            "guarantees": [
                {"doc": "d.md", "line": n, "tests": [f"t::{n}", f"u::{n}"]}
                for n in range(100)
            ]
        }
        drawn = enforcement.draw(document)
        assert drawn == enforcement.draw(document) == sorted(drawn)
        assert len(drawn) == len(set(drawn)) == 59
        links = sorted(
            (g["doc"], g["line"], t)
            for g in document["guarantees"]
            for t in g["tests"]
        )
        expected = random.Random(enforcement.SEED).sample(links, 59)
        assert drawn == sorted(expected)

    def test_a_test_that_notices_the_edit_enforces_its_guarantee(
        self, tmp_path
    ):
        base = self.tree(tmp_path)
        record = self.examine(base, "tests/test_library.py::test_limit", None)
        assert record["outcome"] == "lost"
        found = self.probe("tests/test_library.py::test_limit")
        record = self.examine(base, found.test, found)
        assert record["outcome"] == "enforcing"
        # The copy is put back after the edited run.
        assert (base / "library.py").read_text(encoding="utf-8") == LIBRARY

    def test_a_test_that_passes_with_the_guarantee_false_does_not_enforce(
        self,
        tmp_path,
    ):
        base = self.tree(tmp_path)
        found = self.probe("tests/test_library.py::test_other")
        assert (
            self.examine(base, found.test, found)["outcome"] == "not_enforcing"
        )

    def test_a_stale_edit_or_a_failing_test_counts_against_the_audit(
        self, tmp_path
    ):
        base = self.tree(tmp_path)
        stale = self.probe("tests/test_library.py::test_limit", old="return 9")
        assert self.examine(base, stale.test, stale)["outcome"] == "stale"
        assert (base / "library.py").read_text(encoding="utf-8") == LIBRARY
        (base / "library.py").write_text("def limit():\n    return 5\n")
        broken = self.probe("tests/test_library.py::test_limit", old="return 5")
        assert (
            self.examine(base, broken.test, broken)["outcome"]
            == "baseline_failed"
        )

    def test_every_outcome_but_enforcing_fails_the_audit(self):
        def document(**counts):
            return {"counts": counts, "definition": {"sample": 59}}

        assert enforcement.summary(document(enforcing=59))[1] == "pass"
        value, verdict = enforcement.summary(document(enforcing=58, stale=1))
        assert verdict == "fail" and "1 stale" in value
        assert enforcement.summary(document(enforcing=58))[1] == "fail"

    def test_a_probe_without_an_edit_is_refused(self, tmp_path):
        path = tmp_path / "p.toml"
        path.write_text(
            '[[probe]]\ndoc = "d"\nline = 1\nquote = "q"\ntest = "t"\nfalsifies = "f"\n'
            "edit = []\n",
            encoding="utf-8",
        )
        with pytest.raises(errors.InputError, match="no edit"):
            enforcement.load(path)
        path.write_text('[[probe]]\ndoc = "d"\n', encoding="utf-8")
        with pytest.raises(errors.InputError, match="lacks"):
            enforcement.load(path)

    def test_the_frozen_sample_is_complete_and_every_probe_still_applies(self):
        probes = enforcement.load()
        assert len(probes) == enforcement.size()
        assert len({(p.doc, p.line, p.test) for p in probes}) == len(probes)
        document = guarantees.measure(ROOT)
        lost = [
            p.test for p in probes if enforcement.locate(p, document) is None
        ]
        assert lost == []
        for found in probes:
            for edit in found.edits:
                text = (ROOT / edit.path).read_text(encoding="utf-8")
                assert text.count(edit.old) == 1, (found.test, edit.path)

    def test_a_probe_finds_its_link_again_when_the_line_moves(self):
        found = self.probe("tests/test_library.py::test_limit")
        moved = {
            "guarantees": [
                {
                    "doc": "docs/X.md",
                    "line": 9,
                    "text": "x",
                    "tests": [found.test],
                },
                {
                    "doc": "docs/X.md",
                    "line": 30,
                    "text": "x",
                    "tests": [found.test],
                },
                {
                    "doc": "docs/Y.md",
                    "line": 1,
                    "text": "x",
                    "tests": [found.test],
                },
            ]
        }
        assert enforcement.locate(found, moved) == 9
        moved["guarantees"] = moved["guarantees"][2:]
        assert enforcement.locate(found, moved) is None

    def test_the_snippet_runner_writes_its_result_for_a_small_sample(
        self, tmp_path, monkeypatch
    ):
        # Enforces docs/preregistration/c12.md:24-25 on one page: the runner
        # snapshots the tree, runs the page in a fresh process and writes the
        # document `--check` reads.
        real = snippets.measure
        monkeypatch.setattr(
            snippets, "RESULTS_PATH", tmp_path / "snippets.json"
        )
        monkeypatch.setattr(snippets, "measure", lambda: real(only=SMALL))
        assert snippets.main(["--write"]) == 0
        written = json.loads(snippets.RESULTS_PATH.read_text(encoding="utf-8"))
        assert {r["doc"] for r in written["snippets"]} == {SMALL}
        assert written["counts"]["snippets"] >= 1
        assert written["counts"]["failed"] == written["counts"]["skipped"] == 0
        assert snippets.summary()[1] == "pass"
        assert snippets.main(["--check"]) == 0

    def test_the_registration_says_the_scorecard_reads_the_planted_clause(self):
        # Enforces docs/preregistration/c12.md:67-68.
        (row,) = [r for r in scorecard.rows() if r.claim.startswith("C12 ")]
        assert "a planted false statement fails CI" in [
            c.criterion for c in row.clauses
        ]
        text = (ROOT / "docs/preregistration/c12.md").read_text(
            encoding="utf-8"
        )
        flat = re.sub(r"\s+", " ", text)
        assert "does not read the planted clause" not in flat
        assert "there is no link audit yet" not in flat
        assert "The scorecard reads all three clauses" in flat
