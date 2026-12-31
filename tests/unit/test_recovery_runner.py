"""A project job reads its run result by the names `results.Run` defines."""

import dataclasses
import pathlib
import types

import scmle
from scmle.artifacts import results
from scmle.contracts import experiments
from scmle.rehearsal import demo
from scmle.rehearsal.demo import client
from scmle.rehearsal.faults import harness
from scmle.runners import project

# ---- the rehearsal children run the harness's own scmle ---------------------

SNOOP = """\
import pathlib
import scmle
pathlib.Path("seen.txt").write_text(str(pathlib.Path(scmle.__file__).resolve()))
"""


class TestRecoveryRunner:
    """The recovery runner tests."""

    @staticmethod
    def finished():
        """A finished run carrying exactly the fields `results.Run` declares."""
        values = {field.name: None for field in dataclasses.fields(results.Run)}
        trial = types.SimpleNamespace(
            model="logistic", status=experiments.Termination.OK
        )
        values.update(
            identifier="run_1",
            state="completed",
            model="logistic",
            trials=[trial],
            evaluation={
                "metric": "roc_auc",
                "selected": {"score": 0.8},
                "metrics": {"roc_auc": 0.79},
            },
        )
        return types.SimpleNamespace(**values, summary=lambda: "done")

    def test_the_summary_records_the_run_identifier(self):
        summary = project.Workload.summarize(self.finished(), resumed=False)
        assert summary["run_id"] == "run_1"
        assert summary["selected_model"] == "logistic"
        assert summary["trials"] == [{"model": "logistic", "status": "ok"}]

    @staticmethod
    def decoy(tmp_path):
        """A directory holding a stand-in `scmle` package that must never load."""
        (tmp_path / "decoy" / "scmle").mkdir(parents=True)
        (tmp_path / "decoy" / "scmle" / "__init__.py").write_text("")
        return tmp_path / "decoy"

    def test_a_fleet_service_imports_the_same_scmle_as_the_harness(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("PYTHONPATH", str(self.decoy(tmp_path)))
        folder = tmp_path / "svc"
        folder.mkdir()
        (folder / "serve.py").write_text(SNOOP)
        fleet = harness.Fleet()
        try:
            fleet.start(harness.Folder(path=folder)).process.wait(timeout=60)
        finally:
            fleet.close()
        seen = pathlib.Path((folder / "seen.txt").read_text())
        assert seen == pathlib.Path(scmle.__file__).resolve()

    def test_a_launched_demo_service_imports_the_same_scmle(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("PYTHONPATH", str(self.decoy(tmp_path)))
        folder = tmp_path / "svc"
        folder.mkdir()
        (folder / "serve.py").write_text(SNOOP)
        process = client.Child.launch(folder, demo.Child.unused()).process
        process.wait(timeout=60)
        process.stderr.close()
        seen = pathlib.Path((folder / "seen.txt").read_text())
        assert seen == pathlib.Path(scmle.__file__).resolve()

    def test_a_fleet_child_imports_the_same_scmle(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", str(self.decoy(tmp_path)))
        monkeypatch.chdir(tmp_path)
        fleet = harness.Fleet()
        try:
            child = fleet.child(
                "import pathlib, scmle;"
                "print(pathlib.Path(scmle.__file__).resolve())"
            )
            seen, ignored = child.communicate(timeout=60)
        finally:
            fleet.close()
        assert (
            pathlib.Path(seen.strip()) == pathlib.Path(scmle.__file__).resolve()
        )
