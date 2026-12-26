"""Training checks the minimum run at measured preparation before a trial.

Enforces plan/claims/c14.md, fix 1: admission up front may rest on the
point estimate of preparation, so the measured seconds decide before the
first chunk starts.
"""

import types
from typing import Any

import pytest

from scmle.contracts import errors
from scmle.pipeline import trials
from scmle.pipeline.stages import training


class Reserve:
    """A provisioned reserve that refuses at the measured seconds."""

    shape = (100, 4, 2)

    def __init__(self) -> None:
        """Starts with no admission asked."""
        self.asked: list[Any] = []

    def admit(self, prepared: Any = None, central: Any = None) -> None:
        """Records the measured seconds and refuses."""
        self.asked.append(prepared)
        raise errors.BlockedError("the minimum run does not fit")


class TestAdmission:
    """`Training.execute` asks the reserve at the measured seconds."""

    def test_a_refusal_comes_before_any_trial(self) -> None:
        """The reserve is asked with `elapsed()` and no runner is built."""
        reserve = Reserve()
        services = types.SimpleNamespace(
            governor=types.SimpleNamespace(reserve=reserve),
            elapsed=lambda: 12.5,
        )
        board = types.SimpleNamespace(
            services=services, get=lambda part: types.SimpleNamespace()
        )

        def refuse(*args: Any) -> None:
            """Fails the test if a runner is built."""
            raise AssertionError("a runner was built")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(trials.Runner, "__init__", refuse)
            with pytest.raises(errors.BlockedError, match="does not fit"):
                training.Training().execute(board)
        assert reserve.asked == [12.5]
