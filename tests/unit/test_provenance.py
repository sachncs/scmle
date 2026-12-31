"""The bundle manifest records whether its source tree was clean (C6)."""

import shutil
import subprocess  # nosec B404

import pytest

from scmle.artifacts.bundle import environment
from scmle.artifacts.bundle import provenance

GIT = shutil.which("git")


class TestProvenance:
    """The provenance tests."""

    @staticmethod
    def run(root, *arguments):
        """Runs git in `root` with a fixed identity."""
        subprocess.run(  # nosec B603
            [GIT, "-C", str(root), *arguments],
            check=True,
            capture_output=True,
        )

    @pytest.fixture
    def repository(self, tmp_path):
        """A one-commit git repository."""
        if GIT is None:
            pytest.skip("git is not installed")
        self.run(tmp_path, "init", "-q")
        self.run(tmp_path, "config", "user.email", "test@example.com")
        self.run(tmp_path, "config", "user.name", "test")
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        self.run(tmp_path, "add", "a.py")
        self.run(tmp_path, "commit", "-q", "-m", "one")
        return tmp_path

    def test_a_committed_tree_is_clean(self, repository):
        assert (
            environment.Environment(root=repository).state()
            == environment.CLEAN
        )

    def test_an_edited_tree_is_dirty(self, repository):
        (repository / "a.py").write_text("x = 2\n", encoding="utf-8")
        assert (
            environment.Environment(root=repository).state()
            == environment.DIRTY
        )

    def test_an_untracked_file_makes_the_tree_dirty(self, repository):
        (repository / "b.py").write_text("y = 1\n", encoding="utf-8")
        assert (
            environment.Environment(root=repository).state()
            == environment.DIRTY
        )

    def test_a_tree_outside_git_is_unknown(self, tmp_path):
        assert (
            environment.Environment(root=tmp_path).state()
            == environment.UNKNOWN
        )

    def test_absent_git_is_unknown_not_guessed(self, repository, monkeypatch):
        monkeypatch.setattr(environment.shutil, "which", lambda name: None)
        assert (
            environment.Environment(root=repository).state()
            == environment.UNKNOWN
        )

    def test_a_failing_git_is_unknown(self, repository, monkeypatch):
        def hang(*arguments, **options):
            raise subprocess.TimeoutExpired("git", environment.GIT_SECONDS)

        monkeypatch.setattr(environment.subprocess, "run", hang)
        assert (
            environment.Environment(root=repository).state()
            == environment.UNKNOWN
        )

    def test_the_running_source_state_is_one_of_three(self):
        assert environment.Environment.current().state() in {
            environment.CLEAN,
            environment.DIRTY,
            environment.UNKNOWN,
        }

    def test_a_new_manifest_records_the_source_state(self):
        manifest = provenance.Manifest(model="m", version="v1", metric="f1")
        assert manifest.tree == environment.Environment.current().state()
        assert manifest.encode()["tree"] == manifest.tree

    def test_an_old_manifest_reads_as_unknown_never_the_running_state(self):
        stored = provenance.Manifest(
            model="m", version="v1", metric="f1"
        ).encode()
        del stored["tree"]
        assert provenance.Manifest.read(stored).tree == environment.UNKNOWN

    def test_a_manifest_round_trips_its_state(self):
        manifest = provenance.Manifest(
            model="m", version="v1", metric="f1", tree=environment.DIRTY
        )
        assert provenance.Manifest.read(manifest.encode()) == manifest

    @pytest.mark.parametrize(
        ("tree", "fragment"),
        [
            (environment.DIRTY, "dirty"),
            (environment.UNKNOWN, "unknown"),
            ("", "unknown"),
            ("bogus", "unknown"),
        ],
    )
    def test_a_dirty_or_unknown_build_is_not_rebuildable(self, tree, fragment):
        record = {"commit": "a" * environment.COMMIT_LENGTH, "tree": tree}
        problems = provenance.Manifest.obstacles(record)
        assert problems
        assert fragment in problems[0]

    def test_a_manifest_without_a_tree_is_not_rebuildable(self):
        assert provenance.Manifest.obstacles({"commit": "a" * 40})

    def test_a_missing_commit_is_not_rebuildable(self):
        problems = provenance.Manifest.obstacles(
            {"commit": "", "tree": environment.CLEAN}
        )
        assert problems == ["the commit that built the bundle is unknown"]

    def test_a_clean_build_with_a_commit_is_rebuildable(self):
        record = {"commit": "a" * 40, "tree": environment.CLEAN}
        assert provenance.Manifest.obstacles(record) == []

    def test_the_manifest_states_its_own_obstacles(self):
        manifest = provenance.Manifest(
            model="m",
            version="v1",
            metric="f1",
            commit="a" * 40,
            tree=environment.CLEAN,
        )
        assert provenance.Manifest.obstacles(manifest.encode()) == []
