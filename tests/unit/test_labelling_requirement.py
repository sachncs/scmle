"""Each task checks the columns it needs through its registered `Requirement`.

`labelling.Requirement.of` replaced the survival, uplift and multitarget
ladder of the labelling stage: a survival task needs its event column, an
uplift task its treatment column, a task with several targets every target
column, and any other task nothing more.
"""

import types

import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.pipeline.stages import labelling

FRAME = pandas.DataFrame({"y": [0.0, 1.0, 0.0, 1.0]})

SPEC = types.SimpleNamespace(
    data=types.SimpleNamespace(
        event="event", treatment="treated", targets=["first", "second"]
    )
)


class TestLabellingRequirement:
    """The labelling requirement tests."""

    @pytest.mark.parametrize(
        ("task", "kind", "message"),
        [
            (tasks.Task.SURVIVAL, labelling.Survival, "event column"),
            (tasks.Task.UPLIFT, labelling.Uplift, "treatment column"),
            (tasks.Task.MULTILABEL, labelling.Multitarget, "target column"),
            (tasks.Task.MULTIOUTPUT, labelling.Multitarget, "target column"),
            (tasks.Task.FORECAST, labelling.Multitarget, "target column"),
        ],
    )
    def test_a_task_refuses_rows_without_its_columns(
        self, task: tasks.Task, kind: type, message: str
    ) -> None:
        """A covered task is checked by its subclass and refuses missing columns.

        Args:
            task: The resolved task.
            kind: The requirement class registered for it.
            message: Part of the refusal naming the missing column.
        """
        requirement = labelling.Requirement.of(task)
        assert type(requirement) is kind
        with pytest.raises(errors.BlockedError, match=message):
            requirement.check(SPEC, FRAME, task)  # type: ignore[arg-type]

    def test_an_uncovered_task_needs_nothing_more(self) -> None:
        """A task no subclass covers is checked by the base, which needs nothing."""
        requirement = labelling.Requirement.of(tasks.Task.REGRESSION)
        assert type(requirement) is labelling.Requirement
        requirement.check(SPEC, FRAME, tasks.Task.REGRESSION)  # type: ignore[arg-type]
