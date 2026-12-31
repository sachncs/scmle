"""Claim C1: every gate in the code is registered and injected (task gates).

The registry check used to miss gates added since it was last brought up to
date (spatial and grouped temporal splits, the cohort purge, the forecast
backtest, the ONNX row floor, the geospatial block design) and to call the
custody journal's gate stale because it raises an error built by a helper
(`Journal.refuse`). These tests hold the registry, the scanner and both parts
of the faults evidence to the code.
"""

import pathlib

import pytest

from benchmarks import registry
from benchmarks.evidence import faults
from benchmarks.evidence.faults import public
from benchmarks.evidence.faults import simulated

# Gates registered by this change; each must block its own simulated fault.
ADDED = (
    "export.onnx.rows",
    "forecast.gather",
    "forecast.origins",
    "geospatial.blocks",
    "split.cohorts.purge",
    "split.resident.anchor",
    "split.resident.lines",
    "split.spatial.columns",
    "split.spatial.points",
    "split.succession.labels",
    "split.succession.partition",
)
# The modules of the faults package may not exceed the module limit.
LIMIT = 800


class TestEvidenceFaultsGates:
    """The evidence faults gates tests."""

    def test_the_registry_and_the_code_agree(self) -> None:
        assert registry.compare(registry.load(), registry.scan()) == []

    def test_a_raise_of_an_error_built_by_a_helper_is_a_gate(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        package = tmp_path / "scmle"
        package.mkdir()
        (package / "planted.py").write_text(
            "from scmle.contracts import errors\n\n"
            "class Door:\n"
            "    def refuse(self, why: str) -> errors.BlockedError:\n"
            "        return errors.BlockedError(why)\n\n"
            "    def open(self):\n"
            "        raise self.refuse('shut')\n",
            encoding="utf-8",
        )
        assert registry.scan(package) == {
            "scmle.planted:Door.open": "BlockedError"
        }

    def test_a_helper_of_another_module_is_not_taken_for_a_gate(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        package = tmp_path / "scmle"
        package.mkdir()
        (package / "first.py").write_text(
            "from scmle.contracts import errors\n\n"
            "def refuse() -> errors.BlockedError:\n"
            "    return errors.BlockedError('no')\n",
            encoding="utf-8",
        )
        (package / "second.py").write_text(
            "def refuse():\n"
            "    return ValueError('no')\n\n"
            "def open():\n"
            "    raise refuse()\n",
            encoding="utf-8",
        )
        assert registry.scan(package) == {}

    @pytest.mark.parametrize("gate", ADDED)
    def test_every_added_gate_is_registered_and_injected(
        self, gate: str
    ) -> None:
        assert gate in registry.load()
        assert gate in simulated.INJECTIONS
        assert gate in public.REAL

    def test_the_stale_entries_point_at_their_raising_sites(self) -> None:
        gates = registry.load()
        assert gates["ingest.stage.run"].site == (
            "scmle.pipeline.synthesis:Recipe.synthesis"
        )
        assert gates["split.resident.journal"].site == (
            "scmle.assurance.custody.journal:Journal.read"
        )

    def test_the_package_modules_fit_the_module_limit(self) -> None:
        folder = pathlib.Path(faults.__file__).parent
        sizes = {
            path.name: len(path.read_text(encoding="utf-8").splitlines())
            for path in folder.glob("*.py")
        }
        assert sizes and max(sizes.values()) <= LIMIT, sizes

    def test_the_measurement_is_still_stored_beside_the_package(self) -> None:
        assert (
            pathlib.Path(faults.__file__).parent.with_suffix(".json")
            == faults.PATH
        )
        assert faults.PATH.name == "faults.json"

    @pytest.mark.parametrize(
        "gate",
        [
            "forecast.gather",
            "forecast.origins",
            "split.cohorts.purge",
            "split.resident.anchor",
            "split.resident.journal",
            "split.resident.lines",
            "split.spatial.columns",
            "split.spatial.points",
            "split.succession.labels",
            "split.succession.partition",
            "geospatial.blocks",
        ],
    )
    def test_the_simulated_fault_is_blocked_by_its_gate(
        self, gate: str
    ) -> None:
        faults.prepare()
        record = faults.attempt(gate, "fault", "simulated")
        assert (record["outcome"], record.get("by")) == ("blocked", gate), (
            record
        )
        injection = simulated.INJECTIONS[gate]
        if injection.control is not None:
            control = faults.attempt(gate, "control", "simulated")
            assert control["outcome"] == "passed", control

    @pytest.mark.parametrize(
        "gate",
        [
            "split.cohorts.purge",
            "split.resident.anchor",
            "split.resident.lines",
            "split.spatial.columns",
            "split.spatial.points",
            "split.succession.labels",
            "split.succession.partition",
            "geospatial.blocks",
        ],
    )
    def test_the_real_fault_is_blocked_by_its_gate_through_a_run(
        self,
        gate: str,
    ) -> None:
        faults.prepare()
        record = faults.attempt(gate, "fault", "real")
        assert (record["outcome"], record.get("by"), record["level"]) == (
            "blocked",
            gate,
            "run",
        ), record
