"""C14 evidence: the rate is decided on the split custody derives today."""

import inspect
import json
import pathlib

from benchmarks.evidence import custody
from benchmarks.evidence import refusal
from benchmarks.evidence.refusal import openml
from benchmarks.evidence.refusal import roster
from benchmarks.evidence.refusal import simulation

LIMIT = 800


class TestEvidenceRefusalTally:
    """The evidence refusal tally tests."""

    @staticmethod
    def derived() -> dict[str, str]:
        """Refusal task to split, as custody assigns the catalogs today."""
        return custody.assign(custody.catalog())["refusal"]

    def test_tally_reads_the_derived_split_not_the_stored_record(
        self, monkeypatch, tmp_path
    ):
        # A stored record that lags the catalogs must not change which runs
        # decide the rate: here it swaps a validation and an acceptance task.
        placed = self.derived()
        tasks = roster.catalog()
        real = [n for n, t in tasks.items() if t.group == "real"]
        held = next(n for n in real if placed[n] == custody.VALIDATION)
        sealed = next(n for n in real if placed[n] == custody.ACCEPTANCE)
        stale = tmp_path / "custody.json"
        record = {held: custody.DEVELOPMENT, sealed: custody.VALIDATION}
        stale.write_text(
            json.dumps({"sets": [{"name": "refusal", "items": record}]}),
            encoding="utf-8",
        )
        monkeypatch.setattr(refusal, "CUSTODY", stale, raising=False)
        records = [
            {"name": held, "outcome": "failed"},
            {"name": sealed, "outcome": "model"},
        ]

        deciding = refusal.tally(records, tasks)["real"]["deciding"]

        assert deciding == {"trials": 1, "hits": 1}

    def test_a_missing_stored_record_still_leaves_the_rate_decidable(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(
            refusal,
            "CUSTODY",
            pathlib.Path("/nonexistent/custody.json"),
            raising=False,
        )
        placed = self.derived()
        tasks = roster.catalog()
        held = next(
            n
            for n, t in tasks.items()
            if t.group == "real" and placed[n] == custody.VALIDATION
        )

        counts = refusal.tally([{"name": held, "outcome": "model"}], tasks)

        assert counts["real"]["deciding"] == {"trials": 1, "hits": 0}

    def test_the_split_of_every_task_is_custody_s_assignment(self):
        assert refusal.splits() == self.derived()

    def test_the_refusal_package_keeps_every_module_within_the_limit(self):
        folder = pathlib.Path(refusal.__file__).parent
        assert folder.name == "refusal"
        assert not folder.with_suffix(".py").exists()
        sizes = {
            path.name: len(path.read_text(encoding="utf-8").splitlines())
            for path in folder.glob("*.py")
        }
        assert sizes
        assert all(size <= LIMIT for size in sizes.values()), sizes

    def test_the_code_hash_covers_the_tables_and_planted_defects(
        self, monkeypatch
    ):
        # The hand-picked tables (openml.FIRST) and the planted defects with
        # their expected gates (simulation.DEFECTS) decide what is measured, so
        # an edit to either data block must move the stored code hash.
        original = inspect.getsource
        before = refusal.fingerprint()

        def edited(item):
            text = original(item)
            if item in (openml, simulation):
                return text + "\nEDITED = ('bogus.gate',)\n"
            return text

        monkeypatch.setattr(inspect, "getsource", edited)

        assert refusal.fingerprint() != before
