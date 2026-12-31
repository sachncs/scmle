"""`sequester`: the three-way split over a real `Splitter` result."""

import typing

import numpy
import pandas
import pytest

from scmle.assurance.charter import feasibility
from scmle.assurance.custody import carve
from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from tests.unit.test_charter_contracts import CharterContracts

DATA_HASH = "9" * 64


class CustodyPipeline:
    """Fixtures and helpers the custody pipeline tests share."""

    @staticmethod
    def make_spec(**data):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data),
            validation=tasks.Validation(strategy="stratified", seed=5),
        )

    @staticmethod
    def make_frame(rows=2000, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "x": rng.normal(size=rows),
                "z": rng.normal(size=rows),
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )

    @staticmethod
    def run(frame, charter=None, spec=None):
        spec = spec or CustodyPipeline.make_spec()
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(frame)
        log = sealed.Journal()
        vault = sealed.Vault(log)
        outcome = pipeline.Sealing(
            charter=charter
            or CharterContracts.make_charter(effect=0.3, quota=5),
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            digest=DATA_HASH,
            vault=vault,
        ).sequester()
        return Ran(outcome, split, vault)


class Ran(typing.NamedTuple):
    outcome: pipeline.Outcome
    original: splitters.Split
    vault: sealed.Vault


class TestCustodyPipeline:
    """The custody pipeline tests."""

    def test_three_sets_partition_every_row_and_c_is_sealed(self):
        # Enforces docs/GLOSSARY.md:313.
        # Enforces website/src/learn/glossary.html:159.
        frame = CustodyPipeline.make_frame()
        outcome, original, vault = CustodyPipeline.run(frame)
        manifest = outcome.manifest
        x = set(manifest.sets.exploration)
        c = set(manifest.sets.confirmation)
        e = set(manifest.sets.embargo)
        final = set(manifest.sets.final)
        assert x | c | e | final == set(range(len(frame)))
        assert not (x & c) and not (x & final) and not (c & final)
        assert final == set(original.manifest.test)
        assert outcome.feasibility.verdict is feasibility.Verdict.FEASIBLE
        assert manifest.scope == "confirmatory"
        assert set(vault.sets) == {"C"}
        held = vault.sets["C"]
        assert held.ids == manifest.sets.confirmation
        held.commit("c", "l")
        rows = held.open(held.mint(), "test", claims="c", ledger="l")
        assert numpy.allclose(
            rows[0]["x"].to_numpy(), frame["x"].iloc[list(held.ids)].to_numpy()
        )
        vault.close()

    def test_the_development_data_is_exploration_only(self):
        # Enforces docs/GLOSSARY.md:313.
        # Enforces website/src/learn/glossary.html:159.
        # Enforces website/src/pages/docs/qualification.astro:7.
        frame = CustodyPipeline.make_frame()
        ran = CustodyPipeline.run(frame)
        outcome, vault = ran.outcome, ran.vault
        x = list(outcome.manifest.sets.exploration)
        assert len(outcome.split.features) == len(x)
        assert outcome.split.manifest.training == tuple(x)
        assert numpy.allclose(
            outcome.split.features["x"].to_numpy(), frame["x"].iloc[x]
        )
        assert outcome.view.ids == tuple(x)
        for fit, held in outcome.split.manifest.folds:
            assert max(fit + held) < len(x)
        vault.close()

    def test_too_few_rows_leave_no_confirmation_set(self):
        frame = CustodyPipeline.make_frame(rows=120)
        outcome, original, vault = CustodyPipeline.run(frame)
        assert outcome.manifest.sets.confirmation == ()
        assert outcome.manifest.scope == "exploratory_unconfirmed"
        assert outcome.feasibility.verdict is feasibility.Verdict.INFEASIBLE
        assert set(outcome.manifest.sets.exploration) == set(
            original.manifest.training
        )
        assert not vault.sets
        vault.close()

    def test_an_underpowered_confirmation_set_is_kept_but_capped(self):
        frame = CustodyPipeline.make_frame(rows=1200)
        charter = CharterContracts.make_charter(effect=0.05, quota=10)
        ran = CustodyPipeline.run(frame, charter)
        outcome, vault = ran.outcome, ran.vault
        assert outcome.feasibility.verdict is feasibility.Verdict.DOWNGRADE
        assert len(outcome.manifest.sets.confirmation) > 0
        assert outcome.manifest.scope == "exploratory_unconfirmed"
        vault.close()

    def test_the_carve_is_reproducible_for_the_same_inputs(self):
        frame = CustodyPipeline.make_frame()
        ran_a, ran_b = CustodyPipeline.run(frame), CustodyPipeline.run(frame)
        first, second = ran_a.outcome, ran_b.outcome
        vault_a, vault_b = ran_a.vault, ran_b.vault
        assert first.manifest.sha256 == second.manifest.sha256
        vault_a.close()
        vault_b.close()

    def test_the_group_column_keeps_groups_out_of_both_sets(self):
        frame = CustodyPipeline.make_frame()
        frame["g"] = numpy.arange(len(frame)) // 5
        spec = CustodyPipeline.make_spec(group="g")
        split = splitters.Splitter(spec, tasks.Task.BINARY).split(frame)
        log = sealed.Journal()
        vault = sealed.Vault(log)
        outcome = pipeline.Sealing(
            charter=CharterContracts.make_charter(effect=0.3, quota=5),
            split=split,
            frame=frame,
            spec=spec,
            task=tasks.Task.BINARY,
            digest=DATA_HASH,
            vault=vault,
        ).sequester()
        groups = frame["g"].to_numpy()
        c = groups[list(outcome.manifest.sets.confirmation)]
        x = groups[list(outcome.manifest.sets.exploration)]
        assert len(c) > 0 and set(c).isdisjoint(x)
        vault.close()

    def test_isolation_is_recorded_for_every_sealed_set(self):
        ran = CustodyPipeline.run(CustodyPipeline.make_frame())
        outcome, vault = ran.outcome, ran.vault
        assert dict(outcome.manifest.isolation)["C"] == "vault process"
        vault.close()

    def test_a_refused_carve_becomes_a_run_with_no_confirmation_set(
        self, monkeypatch
    ):
        def refuse(*args, **kwargs):
            raise errors.ConfigError(
                "carving the confirmation set left a validation fold empty"
            )

        monkeypatch.setattr(carve.Carve, "divide", refuse)
        frame = CustodyPipeline.make_frame()
        ran = CustodyPipeline.run(frame)
        manifest = ran.outcome.manifest

        assert manifest.sets.confirmation == ()
        assert manifest.sets.embargo == ()
        assert manifest.scope == "exploratory_unconfirmed"
        assert set(manifest.sets.exploration) == set(
            ran.original.manifest.training
        )
        assert any("not carved" in note for note in manifest.notes)
        assert ran.outcome.split.manifest.folds == ran.original.manifest.folds
        assert not ran.vault.sets
        ran.vault.close()

    def test_the_manifest_commits_to_the_row_content_of_each_set(self):
        frame = CustodyPipeline.make_frame()
        manifest = CustodyPipeline.run(frame).outcome.manifest
        assert [name for name, ignored in manifest.roots] == [
            "exploration",
            "confirmation",
            "final_test",
        ]
        manifest.verify(frame)
        edited = frame.copy()
        edited.loc[manifest.sets.confirmation[0], "x"] += 1e-9
        with pytest.raises(errors.ArtifactError, match="confirmation"):
            manifest.verify(edited)

    @staticmethod
    def temporal_frame(phi, rows=1500):
        rng = numpy.random.default_rng(4)
        noise = rng.normal(size=rows)
        target = numpy.zeros(rows)
        for i in range(1, rows):
            target[i] = phi * target[i - 1] + noise[i]
        return pandas.DataFrame(
            {"t": numpy.arange(rows), "x": rng.normal(size=rows), "y": target}
        )

    @staticmethod
    def run_temporal(frame, charter):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", time="t"),
            validation=tasks.Validation(strategy="temporal", seed=5),
        )
        task = tasks.Task.REGRESSION
        split = splitters.Splitter(spec, task).split(frame)
        vault = sealed.Vault(sealed.Journal(), process=False)
        return pipeline.Sealing(
            charter=charter,
            split=split,
            frame=frame,
            spec=spec,
            task=task,
            digest=DATA_HASH,
            vault=vault,
        ).sequester()

    def test_a_serially_dependent_target_raises_the_embargo_above_the_charter(
        self,
    ):
        outcome = self.run_temporal(
            self.temporal_frame(0.9),
            CharterContracts.make_charter(effect=0.3, quota=5),
        )
        manifest = outcome.manifest
        assert manifest.sets.confirmation
        assert manifest.embargo > 0
        assert manifest.sets.embargo
        assert any("autocorrelation" in note for note in manifest.notes)

    def test_an_independent_target_keeps_the_charter_embargo(self):
        outcome = self.run_temporal(
            self.temporal_frame(0.0),
            CharterContracts.make_charter(effect=0.3, quota=5),
        )
        assert outcome.manifest.embargo == 0
        assert not any("autocorrelation" in n for n in outcome.manifest.notes)

    def test_a_run_without_a_confirmation_set_says_so_loudly(self, caplog):
        # ERR-11: the run continued unconfirmed with nothing in the log.
        frame = CustodyPipeline.make_frame(rows=120)
        with caplog.at_level("WARNING", logger=pipeline.__name__):
            outcome, ignored, vault = CustodyPipeline.run(frame)
        vault.close()
        assert outcome.manifest.scope == "exploratory_unconfirmed"
        assert any(
            "no confirmation set was carved" in r.getMessage()
            and r.levelname == "WARNING"
            for r in caplog.records
        )
