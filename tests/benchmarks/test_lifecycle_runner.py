"""C15 harness: the resumable runner, the smoke run and the summary."""

import dataclasses
import json
import time

import pytest

import benchmarks.evidence.lifecycle
from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import runner
from benchmarks.evidence.lifecycle import settings

# The smoke run's budget: 3 null and 1 signal project on the four scmle
# arms must finish in two minutes (the task's bound for a development
# check); it takes about ten seconds on one thread per fit.
SMOKE = 120
NULLS = 3
SIGNALS = 1


class Counting(arms.Arm):
    """An arm that never promotes and counts its rounds."""

    name = "plain"
    calls = 0

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """A silent round."""
        Counting.calls += 1
        return analyst.Result(score=0.0, promoted=False)


class TestResume:
    """Rows are appended once; a restart skips what is done."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """Settings with every null simulated, for speed."""
        return dataclasses.replace(settings.Settings.load(), share=0.0)

    def test_restart_skips_done_rows(self, config, tmp_path, monkeypatch):
        """A second run appends nothing; a missing row is filled in."""
        monkeypatch.setitem(runner.KINDS, "plain", Counting)
        chosen = projects.Catalog(config, settings.STREAM).build(2, 0)
        work = runner.Runner(
            config, rows=tmp_path / "r.jsonl", document=tmp_path / "d.json"
        )
        assert work.run(chosen, ("plain",)) == 2
        before = Counting.calls
        assert work.run(chosen, ("plain",)) == 0
        assert Counting.calls == before
        lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
        (tmp_path / "r.jsonl").write_text(
            lines[0] + "\n" + '{"torn', encoding="utf-8"
        )
        assert work.run(chosen, ("plain",)) == 1
        assert {r["project"] for r in work.read()} == {p.name for p in chosen}

    def test_other_stream_rows_are_not_reused(
        self, config, tmp_path, monkeypatch
    ):
        """Rows of another stream do not count as done."""
        monkeypatch.setitem(runner.KINDS, "plain", Counting)
        chosen = projects.Catalog(config, settings.STREAM).build(1, 0)
        rows = tmp_path / "r.jsonl"
        runner.Runner(config, rows=rows, document=tmp_path / "d.json").run(
            chosen, ("plain",)
        )
        other = runner.Runner(
            config, "lifecycle.other", rows, tmp_path / "e.json"
        )
        assert other.run(chosen, ("plain",)) == 1


class TestSmoke:
    """Three null and one signal project on the four scmle arms."""

    def test_smoke_run_finishes_in_time(self, tmp_path):
        """The run finishes, writes every row and a verdict, in time."""
        config = dataclasses.replace(settings.Settings.load(), share=0.0)
        catalog = projects.Catalog(config, settings.STREAM)
        chosen = catalog.build(NULLS, SIGNALS)
        work = runner.Runner(
            config, rows=tmp_path / "r.jsonl", document=tmp_path / "d.json"
        )
        start = time.perf_counter()
        work.run(chosen, settings.NATIVE)
        document = work.write(chosen, settings.NATIVE, catalog.exclusions)
        assert time.perf_counter() - start < SMOKE
        assert len(document["rows"]) == (NULLS + SIGNALS) * len(settings.NATIVE)
        assert not document["registered"]
        for name in settings.NATIVE:
            assert document["arms"][name]["false_promotion"]["n"] == NULLS
            assert document["arms"][name]["true_promotion"]["n"] == SIGNALS
        assert all(r["crashes"] == 0 for r in document["rows"])
        text, verdict = benchmarks.evidence.lifecycle.Summary(
            tmp_path / "d.json"
        )("null")
        assert verdict == "not measured"
        assert "development run" in text
        written = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
        assert list(written)[:3] == ["claim", "failures", "exclusions"]
        assert written["verdict"] == document["verdict"]

    def test_summary_without_a_document_is_unmeasured(self, tmp_path):
        """The scorecard reads a missing document as an error it reports."""
        with pytest.raises(ValueError, match="has not been written"):
            benchmarks.evidence.lifecycle.Summary(tmp_path / "none.json")(
                "null"
            )
