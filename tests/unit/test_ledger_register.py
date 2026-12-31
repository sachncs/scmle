"""The register of spent confirmation sets outlives one output folder.

Red-team defect REGISTER: the register lived only in the output folder
(`.confirmations`), so another output folder or deleting the folder forgot
the spent sets (bypass attempts charter_rerun_elsewhere and
charter_rerun_forgotten).
"""

import json
import shutil

import pytest

from scmle.assurance.ledger import governed
from scmle.assurance.ledger import usage
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.runtime import logs
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_ledger_governed import LedgerGoverned

DIGEST = "k" * 64


class TestLedgerRegister:
    """The ledger register tests."""

    @pytest.fixture(autouse=True)
    def isolated(self, tmp_path, monkeypatch):
        """Points the durable register at a fresh folder, with no key."""
        store = tmp_path / "state" / "register"
        monkeypatch.setenv(usage.STORE, str(store))
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)
        return store

    def test_another_output_folder_sees_the_spent_set(self, tmp_path):
        assert usage.Register(tmp_path / "a", DIGEST, "one").record() is None
        reason = usage.Register(tmp_path / "b", DIGEST, "two").record()
        assert reason is not None and "run one" in reason

    def test_deleting_the_output_folder_does_not_forget_the_set(self, tmp_path):
        assert usage.Register(tmp_path / "a", DIGEST, "one").record() is None
        shutil.rmtree(tmp_path / "a")
        reason = usage.Register(tmp_path / "a", DIGEST, "two").record()
        assert reason is not None and "run one" in reason

    def test_the_owner_may_record_again(self, tmp_path):
        run = tmp_path / "a" / "runs" / "one"
        run.mkdir(parents=True)
        register = usage.Register(tmp_path / "a", DIGEST, "one", directory=run)
        assert register.record() is None
        again = usage.Register(tmp_path / "a", DIGEST, "one", directory=run)
        assert again.record() is None

    def test_a_same_named_run_in_another_output_folder_is_refused(
        self, tmp_path
    ):
        # Workspace.create names each output folder's first run of a day
        # run_<date>_001, so run names collide across output folders.
        name = "run_20261202_001"
        assert usage.Register(tmp_path / "a", DIGEST, name).record() is None
        reason = usage.Register(tmp_path / "b", DIGEST, name).record()
        assert reason is not None and f"run {name}" in reason

    def test_a_same_named_run_after_deleting_the_output_folder_is_refused(
        self,
        tmp_path,
    ):
        name = "run_20261202_001"
        assert usage.Register(tmp_path / "a", DIGEST, name).record() is None
        shutil.rmtree(tmp_path / "a")
        reason = usage.Register(tmp_path / "a", DIGEST, name).record()
        assert reason is not None and f"run {name}" in reason

    def test_a_recreated_run_directory_of_the_same_name_is_refused(
        self, tmp_path
    ):
        name = "run_20261202_001"
        run = tmp_path / "a" / "runs" / name
        run.mkdir(parents=True)
        first = usage.Register(tmp_path / "a", DIGEST, name, directory=run)
        assert first.record() is None
        shutil.rmtree(run)
        run.mkdir()
        second = usage.Register(tmp_path / "a", DIGEST, name, directory=run)
        reason = second.record()
        assert reason is not None and f"run {name}" in reason

    def test_the_default_store_is_under_the_scmle_state_directory(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv(usage.STORE)
        monkeypatch.setenv(usage.STATE, str(tmp_path / "scmle"))
        assert usage.Register.store() == tmp_path / "scmle" / usage.NAME
        monkeypatch.delenv(usage.STATE)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
        assert usage.Register.store() == tmp_path / "xdg" / "scmle" / usage.NAME
        monkeypatch.delenv("XDG_STATE_HOME")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        expected = tmp_path / "home" / ".local" / "state" / "scmle" / usage.NAME
        assert usage.Register.store() == expected

    def test_an_explicit_store_overrides_the_environment(
        self, tmp_path, isolated
    ):
        register = usage.Register(
            tmp_path / "a", DIGEST, "one", location=tmp_path / "project"
        )
        assert register.record() is None
        assert register.entry.parent == tmp_path / "project"
        assert not isolated.exists()

    def test_entries_are_signed_when_a_key_is_set(self, tmp_path, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, "secret")
        register = usage.Register(tmp_path / "a", DIGEST, "one")
        assert register.record() is None
        body = json.loads(register.entry.read_text(encoding="utf-8"))
        assert body["signature"]
        mirror = json.loads(register.path.read_text(encoding="utf-8"))
        assert mirror["signature"] == body["signature"]

    def test_an_altered_signed_entry_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, "secret")
        assert usage.Register(tmp_path / "a", DIGEST, "one").record() is None
        other = usage.Register(tmp_path / "b", DIGEST, "two")
        body = json.loads(other.entry.read_text(encoding="utf-8"))
        body["run"] = "two"
        other.entry.write_text(json.dumps(body), encoding="utf-8")
        reason = other.record()
        assert reason is not None and "altered" in reason

    def test_an_unsigned_entry_is_refused_when_a_key_is_set(
        self, tmp_path, monkeypatch
    ):
        assert usage.Register(tmp_path / "a", DIGEST, "one").record() is None
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, "secret")
        reason = usage.Register(tmp_path / "a", DIGEST, "one").record()
        assert reason is not None and "unsigned" in reason

    def test_a_signed_entry_read_without_a_key_warns(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, "secret")
        assert usage.Register(tmp_path / "a", DIGEST, "one").record() is None
        monkeypatch.delenv(signing.SIGNING_KEY_ENV)
        with pytest.warns(logs.Degraded, match="cannot be verified"):
            reason = usage.Register(tmp_path / "b", DIGEST, "two").record()
        assert reason is not None and "run one" in reason

    def test_a_removed_entry_with_a_surviving_mirror_is_refused(self, tmp_path):
        register = usage.Register(tmp_path / "a", DIGEST, "one")
        assert register.record() is None
        register.entry.unlink()
        reason = usage.Register(tmp_path / "a", DIGEST, "two").record()
        assert reason is not None and "removed" in reason

    def test_a_removed_entry_listed_in_the_journal_is_refused(self, tmp_path):
        register = usage.Register(tmp_path / "a", DIGEST, "one")
        assert register.record() is None
        register.entry.unlink()
        shutil.rmtree(tmp_path / "a")
        reason = usage.Register(tmp_path / "b", DIGEST, "two").record()
        assert reason is not None and "removed" in reason

    def test_an_unwritable_store_fails_closed(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("", encoding="utf-8")
        register = usage.Register(
            tmp_path / "a", DIGEST, "one", location=blocker
        )
        reason = register.record()
        assert reason is not None and "cannot be written" in reason

    def test_a_charter_rerun_into_another_registry_is_refused(self, tmp_path):
        features, target = LedgerGoverned.build()
        cfeatures, ctarget = LedgerGoverned.build(rows=400, seed=9)
        for name in ("one", "two"):
            source = LedgerGoverned.locate(cfeatures, ctarget)
            explored = governed.Explored.scout(
                charter=CharterContracts.make_charter(),
                features=features,
                target=target,
                classification=False,
                run_dir=tmp_path / name / name,
            )
            if name == "one":
                explored.finalise(source=source, registry=tmp_path / name)
                continue
            with pytest.raises(errors.LeakageError, match="already confirmed"):
                explored.finalise(source=source, registry=tmp_path / name)
            assert not source.opened
