"""Typed helpers the structure budget asked for: profiler and journal."""

import numpy
import pandas

from scmle.assurance.custody import journal
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.data.validation import target
from scmle.pipeline import profiler


class TestMergeStructure:
    """The merge structure tests."""

    def test_withhold_keeps_levels_at_the_floor_and_counts_the_rest(self):
        top = {"common": artifacts.FLOOR, "rare": artifacts.FLOOR - 1, "x": 1}
        kept, count = profiler.Assay.withhold(top)
        assert kept == {"common": artifacts.FLOOR}
        assert count == 2

    def test_withhold_counts_nothing_when_every_level_is_frequent(self):
        kept, count = profiler.Assay.withhold({"a": artifacts.FLOOR + 3})
        assert kept == {"a": artifacts.FLOOR + 3}
        assert count == 0

    def test_a_blocked_journal_names_its_path_and_line(self, tmp_path):
        book = journal.Journal(
            tmp_path / "journal.jsonl", "run", location=tmp_path / "counters"
        )
        error = book.refuse("is broken", line=3)
        assert isinstance(error, errors.BlockedError)
        assert error.details == {"journal": str(book.path), "line": 3}

    def test_a_profile_withholds_rare_levels_of_a_listed_column(self):
        rng = numpy.random.default_rng(0)
        rows = 300
        level = numpy.array(["a"] * (rows - 2) + ["rare1", "rare2"])
        frame = pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "cat": rng.permutation(level),
                "y": rng.integers(0, 2, rows),
            }
        )
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        resolved = target.Resolver.choose(spec).resolve(frame["y"])
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        result = profiler.Profiler(spec).profile(frame, manifest, resolved)
        described = result.statistics["cat"]
        assert set(described["top"]) == {"a"}
        assert described["withheld"] == 2
