"""A post-selection diagnostic whose refits raise is skipped, not fatal."""

from typing import Any

import pytest

from scmle.pipeline.stages import packaging


class TestGuard:
    """`Diagnosis.guard` (plan/claims/c3.md, R2)."""

    board: Any = object()
    selected: Any = object()

    def refuse(self, board: Any, selected: Any) -> dict[str, Any] | None:
        """A diagnostic whose refit scikit-learn refuses."""
        raise ValueError("The test_size = 3 should be greater or equal to 4")

    def crash(self, board: Any, selected: Any) -> dict[str, Any] | None:
        """A diagnostic with a defect."""
        raise KeyError("missing")

    def finish(self, board: Any, selected: Any) -> dict[str, Any] | None:
        """A diagnostic that completes."""
        return {"mean": 1.0}

    def test_a_refused_refit_becomes_a_skipped_record(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stage = packaging.Packaging()
        with caplog.at_level("WARNING"):
            found = stage.guard(
                "sensitivity", self.refuse, self.board, self.selected
            )
        assert found is not None
        assert found["skipped"].startswith("failed: ValueError: The test_size")
        assert "sensitivity skipped" in caplog.text

    def test_a_failed_learning_curve_is_a_skipped_record(self) -> None:
        stage = packaging.Packaging()
        found = stage.guard(
            "learning curve", self.refuse, self.board, self.selected
        )
        assert found is not None
        assert found["skipped"].startswith("failed: ValueError")

    def test_a_defect_still_propagates(self) -> None:
        with pytest.raises(KeyError):
            packaging.Packaging().guard(
                "nested validation", self.crash, self.board, self.selected
            )

    def test_a_result_passes_through(self) -> None:
        found = packaging.Packaging().guard(
            "bias-variance", self.finish, self.board, self.selected
        )
        assert found == {"mean": 1.0}
