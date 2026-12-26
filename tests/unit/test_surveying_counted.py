"""The leakage screen's duplication test counts every row the split saw.

Enforces plan/claims/c2.md (duplicates that straddle the split): the
whole frame reaches `profiler.Profiler.profile` as `counted`, through
`Surveying.survey` and the kind's `survey`.
"""

import types
from typing import Any

import pandas
import pytest

from scmle.contracts import tasks
from scmle.pipeline import kinds
from scmle.pipeline import profiler
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import profiling


class Spy:
    """A kind that records what its `survey` was given."""

    def __init__(self) -> None:
        """Starts with nothing recorded."""
        self.seen: dict[str, Any] = {}

    def survey(
        self,
        spec: Any,
        frame: pandas.DataFrame,
        manifest: Any,
        task: tasks.Task,
        seconds: float = 0.0,
        total: int | None = None,
        counted: pandas.DataFrame | None = None,
    ) -> Any:
        """Records the frames and returns a portrait with an empty plan."""
        self.seen = {"frame": frame, "total": total, "counted": counted}
        return types.SimpleNamespace(
            plan=types.SimpleNamespace(numeric=(), categorical=()),
            quality=(),
        )


class Board:
    """A board that serves the intake and the resolution."""

    def __init__(self, kind: Spy) -> None:
        """Holds the stand-ins.

        Args:
            kind: The kind the intake names.
        """
        self.parts = {
            ingestion.Intake: types.SimpleNamespace(
                kind=kind, manifest=None, read=0.0
            ),
            labelling.Resolution: types.SimpleNamespace(notes=[]),
        }

    def get(self, part: type) -> Any:
        """Returns the stand-in of a board part."""
        return self.parts[part]


class TestSurveying:
    """`Surveying.survey` (inherited by `Profiling`) hands the whole frame on."""

    def test_the_whole_frame_is_counted(self) -> None:
        """Development rows are profiled; all rows are counted."""
        frame = pandas.DataFrame({"a": range(10), "y": [0, 1] * 5})
        split = types.SimpleNamespace(
            features=frame[["a"]].iloc[:6], target=frame["y"].iloc[:6]
        )
        spec = types.SimpleNamespace(
            data=types.SimpleNamespace(target="y", reference=None),
            derivation=types.SimpleNamespace(nodes=()),
        )
        kind = Spy()
        profiling.Profiling().survey(
            Board(kind), spec, tasks.Task.REGRESSION, frame, split
        )
        assert len(kind.seen["frame"]) == 6
        assert kind.seen["counted"] is frame
        assert kind.seen["total"] == 10


class TestTabular:
    """`Tabular.survey` passes `counted` on to the profiler."""

    def test_counted_reaches_the_profiler(self) -> None:
        """The profiler receives the counted rows unchanged."""
        seen: dict[str, Any] = {}

        def profile(
            self: Any,
            frame: Any,
            manifest: Any,
            task: Any,
            seconds: float = 0.0,
            total: int | None = None,
            counted: Any = None,
        ) -> Any:
            """Records the counted rows."""
            seen["counted"] = counted
            return None

        counted = pandas.DataFrame({"a": [1]})
        spec = types.SimpleNamespace()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(profiler.Profiler, "__init__", lambda *a: None)
            patch.setattr(profiler.Profiler, "profile", profile)
            kinds.Tabular().survey(
                spec,
                pandas.DataFrame(),
                None,
                tasks.Task.REGRESSION,
                counted=counted,
            )
        assert seen["counted"] is counted
