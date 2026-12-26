"""A pipeline run anchors its ledger head beside its run directories.

`Exploration.explore` (run here through `Profiling`, which inherits it)
passes the folder above the run directory to `governed.scout` as
`registry`, so the head lives outside the run directory and a truncated
ledger or a fresh run directory cannot restore the exploration wealth
(`ledger.Anchor`).
"""

import pathlib
import types
from typing import Any

import pandas
import pytest

from scmle.assurance.ledger import governed
from scmle.contracts import tasks
from scmle.pipeline.stages import profiling


class TestRegistry:
    """`Exploration.explore` names the registry from the run's store."""

    def scouted(self, store: Any) -> dict[str, Any]:
        """Runs `explore` with `governed.scout` replaced by a recorder.

        Args:
            store: The run's store, or None for a run without one.

        Returns:
            The keyword arguments `governed.scout` was called with.
        """
        seen: dict[str, Any] = {}

        def scout(**arguments: Any) -> None:
            """Records the arguments."""
            seen.update(arguments)

        view = types.SimpleNamespace(
            features=pandas.DataFrame({"a": [0.0, 1.0]}),
            target=pandas.Series([0.0, 1.0]),
        )
        services = types.SimpleNamespace(
            store=store,
            spec=types.SimpleNamespace(
                data=types.SimpleNamespace(group=None, time=None),
                ledger="e-lond",
                failure="unconfirmed",
            ),
        )
        board = types.SimpleNamespace(
            services=services,
            get=lambda part: types.SimpleNamespace(
                outcome=types.SimpleNamespace(view=view)
            ),
        )
        charter = types.SimpleNamespace(rules=None)
        found = types.SimpleNamespace(quarantined=(), checks=())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(governed, "scout", scout)
            profiling.Profiling().explore(
                board, tasks.Task.REGRESSION, charter, ((), found, None)
            )
        return seen

    def test_the_registry_is_the_folder_above_the_run(self) -> None:
        """The head is anchored outside the run directory."""
        run = pathlib.Path("/runs/first")
        seen = self.scouted(types.SimpleNamespace(directory=run))
        assert seen["run_dir"] == run
        assert seen["registry"] == pathlib.Path("/runs")

    def test_a_run_without_a_store_has_no_registry(self) -> None:
        """No run directory, so nothing is anchored."""
        seen = self.scouted(None)
        assert seen["registry"] is None
