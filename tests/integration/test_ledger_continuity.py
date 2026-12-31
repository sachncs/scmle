"""Consecutive charter runs on the same data spend one exploration budget.

The product anchors each run's exploration ledger in the ledger home, keyed
by the data identity (`ledger.Anchor`): a second `Project` run on the same
data, in a new run directory or another output folder, under another seed
or charter, continues with the wealth the first left; only another ledger
home starts afresh. A truncated ledger still cannot restore the wealth.
"""

import json
import pathlib

import pytest
import support

from scmle.assurance.charter import sealing
import scmle.assurance.ledger.ledger
from scmle.pipeline.stages import modes
from tests.unit.test_charter_contracts import CharterContracts

KEY = "integration-key"
# The resolved task of `binary_frame` (`tasks.Task.BINARY`).
TASK = "binary_classification"


class Runs:
    """Charter runs of one dataset."""

    @classmethod
    def charter(cls, folder, seed):
        """Signs a charter with `seed` in `folder`."""
        path = folder / f"charter{seed}.json"
        charter = CharterContracts.make_charter(effect=0.5, quota=3, seed=seed)
        sealing.File(path=path).inscribe(charter, signing_key=KEY)
        return path

    @classmethod
    def run(cls, frame, folder, output, seed, home):
        """Runs the project under a charter with `seed`."""
        return support.make_project(
            frame,
            "y",
            budget=300,
            directory=output,
            charter=cls.charter(folder, seed),
            home=home,
        ).run()

    @classmethod
    def ledger(cls, result):
        """The run's exploration ledger."""
        return scmle.assurance.ledger.ledger.Ledger.load(
            pathlib.Path(result.directory)
            / scmle.assurance.ledger.ledger.FILE_NAME
        )

    @classmethod
    def continues(cls, first, second):
        """Requires the second ledger to start where the first stopped."""
        carried = second.header["carried"]
        assert carried["previous"] == first.head
        opening = next(iter(second.results.values()))
        assert opening.wealth_before == first.wealth
        assert second.wealth < first.wealth


class TestContinuity:
    """Two `Project` runs on the same data share one budget."""

    def test_the_second_run_sees_the_reduced_wealth(
        self, binary_frame, tmp_path
    ):
        home = tmp_path / "home"
        first = Runs.run(binary_frame, tmp_path, tmp_path / "out", 7, home)
        second = Runs.run(binary_frame, tmp_path, tmp_path / "out", 8, home)
        assert first.directory != second.directory
        Runs.continues(Runs.ledger(first), Runs.ledger(second))
        identity = modes.Account.identify(second.directory, "y", TASK)
        stored = json.loads((home / identity / "head.json").read_text())
        assert stored["ledger"].startswith(str(second.directory))
        assert stored["segments"][0]["head"] == Runs.ledger(first).head

    def test_another_output_folder_does_not_reset_the_budget(
        self, binary_frame, tmp_path
    ):
        home = tmp_path / "home"
        first = Runs.run(binary_frame, tmp_path, tmp_path / "one", 7, home)
        second = Runs.run(binary_frame, tmp_path, tmp_path / "two", 8, home)
        Runs.continues(Runs.ledger(first), Runs.ledger(second))

    def test_another_ledger_home_starts_afresh(self, binary_frame, tmp_path):
        Runs.run(binary_frame, tmp_path, tmp_path / "one", 7, tmp_path / "a")
        other = Runs.run(
            binary_frame, tmp_path, tmp_path / "two", 8, tmp_path / "b"
        )
        assert "carried" not in Runs.ledger(other).header

    def test_truncation_cannot_restore_the_wealth(self, binary_frame, tmp_path):
        home = tmp_path / "home"
        first = Runs.run(binary_frame, tmp_path, tmp_path / "out", 7, home)
        spent = Runs.ledger(first)
        path = pathlib.Path(first.directory) / (
            scmle.assurance.ledger.ledger.FILE_NAME
        )
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(lines[0] + "\n", encoding="utf-8")
        identity = modes.Account.identify(first.directory, "y", TASK)
        charter = (
            sealing.File(path=str(Runs.charter(tmp_path, 7))).read().charter
        )
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="shorter"
        ):
            scmle.assurance.ledger.ledger.Ledger.open(
                first.directory,
                charter,
                anchor=scmle.assurance.ledger.ledger.Anchor.place(
                    home, first.directory, identity
                ),
            )
        second = Runs.run(binary_frame, tmp_path, tmp_path / "out", 8, home)
        Runs.continues(spent, Runs.ledger(second))
