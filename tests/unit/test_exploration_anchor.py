"""A pipeline run anchors its ledger head in the ledger home by data identity.

`Exploration.explore` (run here through `Profiling`, which inherits it)
passes the ledger home (`Config.home`, else `$SCMLE_LEDGER_HOME`, see
`home.Home`) to `governed.Explored.scout` as `registry` under the default
`full` ledger mode, and the data identity built from the custody content hash
of the registered data, the target and the task as `identity`, so the head
lives outside every output folder and a fresh run directory continues the
exploration wealth instead of restoring it (`ledger.Anchor`).
"""

import pathlib
import types
from typing import Any

import pandas
import pytest

from scmle.assurance.ledger import governed
from scmle.assurance.ledger import home
import scmle.assurance.ledger.ledger
from scmle.contracts import tasks
from scmle.pipeline.stages import profiling

DATA = "registered-data-hash"


class TestRegistry:
    """`Exploration.explore` names the ledger home and the data identity."""

    def scouted(self, store: Any, configured: str | None = None) -> dict:
        """Runs `explore` with `governed.Explored.scout` replaced by a recorder.

        Args:
            store: The run's store, or None for a run without one.
            configured: The ledger home the specification names, or None.

        Returns:
            The keyword arguments `governed.Explored.scout` was called with.
        """
        seen: dict[str, Any] = {}

        def scout(**arguments: Any) -> None:
            """Records the arguments."""
            seen.update(arguments)

        view = types.SimpleNamespace(
            features=pandas.DataFrame({"a": [0.0, 1.0]}),
            target=pandas.Series([0.0, 1.0]),
        )
        outcome = types.SimpleNamespace(
            view=view,
            manifest=types.SimpleNamespace(
                digests=types.SimpleNamespace(data=DATA)
            ),
        )
        services = types.SimpleNamespace(
            store=store,
            spec=types.SimpleNamespace(
                data=types.SimpleNamespace(group=None, time=None, target="y"),
                ledger="e-lond",
                failure="unconfirmed",
                mode="full",
                home=configured,
            ),
        )
        board = types.SimpleNamespace(
            services=services,
            get=lambda part: types.SimpleNamespace(outcome=outcome),
        )
        charter = types.SimpleNamespace(rules=None)
        found = types.SimpleNamespace(quarantined=(), checks=())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(governed.Explored, "scout", scout)
            profiling.Profiling().explore(
                board, tasks.Task.REGRESSION, charter, ((), found, None)
            )
        return seen

    def test_the_registry_is_the_ledger_home(self, tmp_path, monkeypatch):
        """The head is anchored in the home, not beside the run."""
        monkeypatch.setenv(home.VARIABLE, str(tmp_path / "ledgers"))
        run = pathlib.Path("/runs/first")
        seen = self.scouted(types.SimpleNamespace(directory=run))
        assert seen["run_dir"] == run
        assert seen["registry"] == tmp_path / "ledgers"

    def test_the_configured_home_wins(self, tmp_path, monkeypatch):
        """`Config.home` names the home before the environment does."""
        monkeypatch.setenv(home.VARIABLE, str(tmp_path / "ignored"))
        seen = self.scouted(
            types.SimpleNamespace(directory=tmp_path / "run"),
            str(tmp_path / "chosen"),
        )
        assert seen["registry"] == tmp_path / "chosen"

    def test_the_identity_is_the_data_target_and_task(self) -> None:
        """The anchor key is the custody data hash, target and task."""
        seen = self.scouted(None)
        assert seen["identity"] == (
            scmle.assurance.ledger.ledger.Anchor.identify(
                DATA, "y", "regression"
            )
        )

    def test_a_run_without_a_store_has_no_registry(self) -> None:
        """No run directory, so nothing is anchored."""
        seen = self.scouted(None)
        assert seen["registry"] is None


class TestHome:
    """`home.Home.locate`: configured, environment, beside the register."""

    def test_the_default_sits_beside_the_confirmation_register(self):
        """With nothing set, the home is `ledgers` beside the register."""
        environ = {"SCMLE_CONFIRMATIONS": "/state/confirmations"}
        assert home.Home.locate(None, environ) == pathlib.Path("/state/ledgers")
        state = {"SCMLE_STATE": "/state"}
        assert home.Home.locate(None, state) == pathlib.Path("/state/ledgers")

    def test_the_environment_names_the_home(self):
        """`$SCMLE_LEDGER_HOME` wins over the default."""
        environ = {home.VARIABLE: "/elsewhere", "SCMLE_STATE": "/state"}
        assert home.Home.locate(None, environ) == pathlib.Path("/elsewhere")

    def test_the_configured_folder_wins(self):
        """A configured folder wins over the environment."""
        environ = {home.VARIABLE: "/elsewhere"}
        assert home.Home.locate("/chosen", environ) == pathlib.Path("/chosen")
