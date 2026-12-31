"""A failing diagnostic never writes its exception message to the run.

Library errors quote cell values (pandas, numpy and sklearn name the
offending value), so a diagnostic that fails on a row would otherwise copy
raw data into `diagnostics/<name>.json`. The suite keeps the exception type,
the diagnostic name and the stack frames (file, line, function) and withholds
every message.
"""

import pathlib

import numpy
import pandas
import pytest

from scmle.api import project
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
import scmle.pipeline.suite
from tests.unit.test_diagnostics import Diagnostics

PLANTED = "zq7-planted-cell-value-4815162342"
"""A value no run writes unless it copies a failure's message."""


class Leaky(diagnostics.Diagnostic):
    """Fails the way a library does: its message quotes a cell and a cause."""

    name = "leaky"
    tasks = frozenset(tasks.Task)

    def compute(self, inputs):
        try:
            raise KeyError(PLANTED)
        except KeyError as cause:
            raise ValueError(
                f"could not convert string to float: '{PLANTED}'"
            ) from cause


class TestDiagnosticPrivacy:
    """The diagnostic privacy tests."""

    def test_a_failing_diagnostic_records_its_type_and_frames_not_its_message(
        self,
    ):
        reports = scmle.pipeline.suite.Suite(members=(Leaky(),)).run(
            Diagnostics.make_inputs(tasks.Task.BINARY)
        )

        report = reports["leaky"]
        assert PLANTED not in repr(report)
        assert report["error"].startswith("ValueError")
        failure = report["failure"]
        assert failure["kind"] == "ValueError"
        assert failure["withheld"] is True
        assert failure["diagnostic"] == "leaky"
        assert failure["causes"] == ["KeyError"]
        innermost = failure["frames"][-1]
        assert set(innermost) == {"file", "line", "function"}
        assert innermost["function"] == "compute"
        assert innermost["file"].endswith("test_diagnostic_privacy.py")

    @pytest.mark.parametrize("enforcement", ["cooperative", "hard"])
    def test_a_planted_value_in_a_failing_diagnostic_reaches_no_run_file(
        self, tmp_path, monkeypatch, enforcement
    ):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"feature": rng.normal(size=200), "y": [0, 1] * 100}
        )
        lineup = scmle.pipeline.suite.Suite.lineup
        monkeypatch.setattr(
            scmle.pipeline.suite.Suite,
            "lineup",
            classmethod(
                lambda cls, **limits: cls(
                    members=(*lineup().members, Leaky()), **limits
                )
            ),
        )
        run = project.Project(
            data=frame,
            target="y",
            directory=tmp_path,
            budget=30,
            enforcement=enforcement,
        )

        run.run()

        written = [
            path for path in pathlib.Path(tmp_path).rglob("*") if path.is_file()
        ]
        assert any(path.name == "leaky.json" for path in written)
        carrying = [
            str(path)
            for path in written
            if PLANTED.encode() in path.read_bytes()
        ]
        assert carrying == []
