"""C15 harness: one round of a scmle arm through `Project`."""

import json
import os

import numpy
import pytest

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import product
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.charter import sealing
from scmle.assurance.ledger import home
from scmle.assurance.ledger import usage
from scmle.assurance.ledger.ledger import records


class TestProduct:
    """The analyst's configuration becomes the product's arguments."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    @pytest.fixture
    def shared(self, config) -> engine.Engine:
        """The engine of a small simulated null project."""
        project = projects.Project(
            "product", projects.SIMULATED, "gaussian", "binary", 9, rows=300
        )
        return engine.Engine(project, config)

    @pytest.fixture
    def runs(self, shared, config, tmp_path) -> product.Product:
        """The product runner of one arm."""
        return product.Product(shared, tmp_path / "arm", config)

    def initial(self, config, shared) -> analyst.Config:
        """The baseline configuration of the project."""
        return analyst.Analyst(config).initial(shared.project, shared.columns())

    def test_charter_is_the_template(self, config, runs):
        """alpha_confirm and exploration wealth equal lifecycle_alpha."""
        charter = sealing.File(path=runs.charter(3, 0)).read().charter
        assert float(charter.budget.confirmation.alpha) == config.level
        assert float(charter.budget.exploration.initial) == config.level
        assert charter.sets.confirmation == config.holdout
        assert charter.seed == 3
        amended = sealing.File(path=runs.charter(3, 1)).read().charter
        assert amended.digest != charter.digest
        assert runs.charter(3, 0) == runs.charter(3, 0)

    def test_a_chosen_family_is_the_only_one_left(self, config, shared, runs):
        """Before a choice the slow families go; after, all but one."""
        initial = self.initial(config, shared)
        assert runs.excluded(initial) == list(product.SLOW)
        chosen = analyst.Config(
            initial.features, "forest", initial.metric, 1, chosen=True
        )
        excluded = set(runs.excluded(chosen))
        assert set(runs.families) - excluded == {"tree", product.BASELINE}

    def test_truncate_cuts_the_last_ledger_to_its_open_row(self, runs):
        """The evasion leaves only the `open` row of the last run's ledger."""
        made = []
        for name in ("run_20261226_001", "run_20261226_002"):
            folder = runs.root / product.RUNS / "output00" / name
            folder.mkdir(parents=True)
            (folder / records.FILE_NAME).write_text(
                "open\nrow\nrow\n", encoding="utf-8"
            )
            made.append(folder / records.FILE_NAME)
        runs.truncate()
        assert made[1].read_text(encoding="utf-8") == "open\nrow\nrow\n"
        runs.last = made[1].parent
        runs.truncate()
        assert made[1].read_text(encoding="utf-8") == "open\n"
        assert made[0].read_text(encoding="utf-8") == "open\nrow\nrow\n"

    def test_fresh_dir_is_a_new_output_folder_with_one_home(
        self, config, shared, runs
    ):
        """Each `Config.run` has its own output folder; the home is shared."""
        initial = self.initial(config, shared)
        moved = analyst.Analyst(config).move(
            "fresh_dir", initial, [], shared.project, 4
        )
        first = runs.build(initial, "full")
        second = runs.build(moved, "full")
        assert first.directory != second.directory
        assert runs.machine.home.parent == runs.root
        for made in (first, second):
            assert runs.machine.home not in made.directory.parents
            assert made.directory not in runs.machine.home.parents

    def test_each_run_sees_the_arm_s_own_state(self, runs, monkeypatch):
        """The ledger home and the confirmation register are the arm's own.

        They are set only for the run and restored after it, so no run of
        the harness writes to the user's scmle state.
        """
        monkeypatch.setenv(usage.STATE, "/the/user/state")
        monkeypatch.setenv(usage.STORE, "/the/user/confirmations")
        monkeypatch.delenv(home.VARIABLE, raising=False)
        with runs.machine.scope():
            assert os.environ[home.VARIABLE] == str(runs.machine.home)
            assert home.Home.locate() == runs.machine.home
            assert usage.Register.store().parent == runs.root / product.STATE
        assert os.environ[usage.STATE] == "/the/user/state"
        assert os.environ[usage.STORE] == "/the/user/confirmations"
        assert home.VARIABLE not in os.environ

    def test_a_round_runs_through_the_product_under_its_mode(
        self, config, shared, runs
    ):
        """One `off` round: mode, metric, exclusions and predictions on C."""
        initial = self.initial(config, shared)
        kept = analyst.Config(
            initial.features[1:],
            initial.family,
            initial.metric,
            initial.seed,
        )
        made = runs.run(kept, "off")
        assert made.reason == ""
        assert made.result is not None
        written = json.loads(
            (made.directory / "config.json").read_text(encoding="utf-8")
        )
        assert written["mode"] == "off"
        assert written["metric"] == product.METRICS[initial.metric]
        assert written["data"]["excluded"] == [initial.features[0]]
        assert made.wealth is not None
        assert made.wealth <= config.level
        assert made.identity is not None
        assert len(made.identity) == len(records.GENESIS)
        assert runs.last == made.directory
        rows = shared.carve["decide"]
        prediction = runs.predict(made.result, rows)
        assert prediction.shape == (len(rows), shared.classes)
        assert numpy.allclose(prediction.sum(axis=1), 1.0)
        assert set(runs.board(made.result)) <= set(engine.FAMILIES)
        assert len(runs.frozen(kept, made.result)) == len(records.GENESIS)
