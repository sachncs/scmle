"""`scmle.trail.origin`: a bundle traces to data, configuration, commit, env.

One real run, made by the command line in a fresh process from a CSV file,
is shared; each test copies it before changing anything.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy
import pandas
import pytest

from scmle.artifacts.bundle import layout
from scmle.artifacts.bundle import provenance
from scmle.artifacts.bundle import seal
from scmle.contracts import errors
from scmle.trail import origin

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "origin-test-key"
FIELDS = ["data hash", "configuration", "commit", "environment"]


class TrailOrigin:
    """Fixtures and helpers the trail origin tests share."""

    @staticmethod
    def checkout():
        """Whether `ROOT` is a git checkout with a commit, which tracing needs."""
        found = origin.Repository(path=ROOT).git(
            "rev-parse", "--verify", "HEAD"
        )
        return found.returncode == 0

    @staticmethod
    def environment():
        """The training process's environment, importing scmle from `ROOT`.

        The process runs in a scratch folder, so without `ROOT` first on its path
        it imports whichever scmle the interpreter has installed (an editable
        install of another checkout), and the bundle records that checkout's
        commit and tree instead of the one under test.
        """
        paths = [str(ROOT), os.environ.get("PYTHONPATH", "")]
        return {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(path for path in paths if path),
            "SCMLE_SIGNING_KEY": KEY,
            "OMP_NUM_THREADS": "1",
        }

    @staticmethod
    def train(folder):
        """Trains a small binary task with the command line inside `folder`."""
        if not TrailOrigin.checkout():
            pytest.skip(
                f"{ROOT} is not a git checkout (git rev-parse HEAD fails), so a "
                "bundle built from it records no commit to trace"
            )
        rng = numpy.random.default_rng(3)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=300), "b": rng.normal(size=300)}
        )
        frame["y"] = (frame.a + rng.normal(scale=0.5, size=300) > 0).astype(int)
        frame.to_csv(folder / "data.csv", index=False)
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "scmle",
                "run",
                "data.csv",
                "--target",
                "y",
                "--seed",
                "3",
                "--budget",
                "600",
                "--exclude-families",
                "bagging",
                "deep_learning",
                "foundation",
                "boosting",
                "--output-dir",
                "runs",
            ],
            cwd=folder,
            env=TrailOrigin.environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-3000:]
        return folder

    @staticmethod
    def bundle(folder):
        return next((folder / "runs").glob("run_*")) / "model"

    @staticmethod
    def resign(path, manifest):
        target = path / layout.MANIFEST_FILE
        target.write_text(json.dumps(manifest), encoding="utf-8")
        signature = json.loads((path / seal.SIGNATURE_FILE).read_text("utf-8"))
        signature["signature"] = seal.Signature(key=KEY.encode()).sign(
            target.read_bytes()
        )
        (path / seal.SIGNATURE_FILE).write_text(json.dumps(signature), "utf-8")


class TestTrailOrigin:
    """The trail origin tests."""

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        return TrailOrigin.train(tmp_path_factory.mktemp("trained"))

    @pytest.fixture
    def folder(self, trained, tmp_path):
        """A copy of the trained run whose manifest records a clean tree.

        The suite runs in whatever tree the developer has, often dirty; the
        tests that expect a bundle to trace state the clean tree a rebuildable
        build needs, and `test_a_dirty_or_unknown_tree_fails_only_the_commit`
        checks the other values.
        """
        copy = tmp_path / "copy"
        shutil.copytree(trained, copy)
        manifest = origin.Bundle(path=TrailOrigin.bundle(copy)).manifest()
        manifest["tree"] = "clean"
        TrailOrigin.resign(TrailOrigin.bundle(copy), manifest)
        return copy

    @staticmethod
    def check(folder, **kwargs):
        kwargs.setdefault("repository", ROOT)
        kwargs.setdefault("key", KEY)
        return origin.Report.trace(TrailOrigin.bundle(folder), **kwargs)

    def test_training_imports_the_scmle_under_test(self, tmp_path):
        done = subprocess.run(
            [sys.executable, "-c", "import scmle; print(scmle.__file__)"],
            cwd=tmp_path,
            env=TrailOrigin.environment(),
            capture_output=True,
            text=True,
            check=True,
        )
        assert pathlib.Path(done.stdout.strip()).parent == ROOT / "scmle"

    @staticmethod
    def failed(report):
        return [check.name for check in report.checks if not check.verified]

    def test_a_real_bundle_traces_to_all_four_fields(self, folder):
        report = self.check(folder)
        assert [c.name for c in report.checks] == FIELDS
        assert report.problems() == []
        assert report.traced
        assert report.signed
        assert report.data == str(folder / "data.csv")
        assert report.run == str(TrailOrigin.bundle(folder).parent)
        record = report.encode()
        assert record["traced"] is True
        assert set(record["checks"]) == set(FIELDS)
        assert record["checks"]["environment"]["value"].endswith(" pins")

    def test_the_run_directory_defaults_to_the_bundles_parent(self, folder):
        copy = folder.parent / "saved"
        shutil.copytree(TrailOrigin.bundle(folder), copy)
        alone = origin.Report.trace(copy, repository=ROOT, key=KEY)
        assert alone.run == ""
        assert self.failed(alone) == ["data hash", "configuration"]
        given = origin.Report.trace(
            copy,
            run=TrailOrigin.bundle(folder).parent,
            repository=ROOT,
            key=KEY,
        )
        assert given.traced

    def test_a_changed_data_value_fails_only_the_data_hash(self, folder):
        path = folder / "data.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        cells = lines[1].split(",")
        cells[0] = "123.5"
        lines[1] = ",".join(cells)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report = self.check(folder)
        assert self.failed(report) == ["data hash"]
        problems = report.checks[0].problems
        assert len(problems) == 2
        assert "raw source" in problems[0]
        assert "rehashes to" in problems[1]

    def test_a_missing_data_file_fails_the_data_hash(self, folder):
        (folder / "data.csv").unlink()
        report = self.check(folder)
        assert self.failed(report) == ["data hash"]
        assert report.checks[0].problems == (
            "the training data (data.csv) cannot be found",
        )

    def test_a_moved_data_file_can_be_given(self, folder):
        moved = folder.parent / "moved.csv"
        (folder / "data.csv").rename(moved)
        assert self.check(folder, data=moved).traced

    def test_a_changed_configuration_fails_only_the_configuration(self, folder):
        path = TrailOrigin.bundle(folder).parent / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["validation"]["seed"] += 1
        path.write_text(json.dumps(config), encoding="utf-8")
        report = self.check(folder)
        assert self.failed(report) == ["configuration"]
        assert "rehashes to" in report.checks[1].problems[0]

    def test_an_unknown_commit_fails_only_the_commit(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["commit"] = "0" * 40
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        report = self.check(folder)
        assert self.failed(report) == ["commit"]
        assert report.checks[2].problems == (
            f"commit {'0' * 40} is not in {ROOT}",
        )

    @pytest.mark.parametrize("tree", ["dirty", "unknown", None])
    def test_a_dirty_or_unknown_tree_fails_only_the_commit(self, folder, tree):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        if tree is None:
            del manifest["tree"]
        else:
            manifest["tree"] = tree
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        report = self.check(folder)
        assert self.failed(report) == ["commit"]
        assert not report.traced
        assert report.checks[2].problems == tuple(
            provenance.Manifest.obstacles(manifest)
        )
        assert "source tree" in report.checks[2].problems[0]

    def test_a_short_commit_is_not_a_commit(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["commit"] = manifest["commit"][:12]
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        assert self.check(folder).checks[2].problems == (
            f"{manifest['commit']!r} is not a full commit id",
        )

    def test_a_version_other_than_the_commits_fails_the_commit(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["scmle"] = "9.9.9"
        manifest["environment"]["scmle"] = "9.9.9"
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        report = self.check(folder)
        assert self.failed(report) == ["commit", "environment"]
        assert report.checks[2].problems[0].endswith(", the bundle 9.9.9")

    def test_a_pin_that_disagrees_fails_only_the_environment(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["environment"]["scikit-learn"] = "0.0.1"
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        report = self.check(folder)
        assert self.failed(report) == ["environment"]
        assert report.checks[3].problems == (
            f"scikit-learn is pinned at '0.0.1', recorded {manifest['sklearn']!r}",
            "the lock in provenance.json differs from the pins",
        )

    def test_an_absent_field_is_not_present(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["commit"] = ""
        TrailOrigin.resign(TrailOrigin.bundle(folder), manifest)
        report = self.check(folder)
        commit = report.checks[2]
        assert not commit.present
        assert commit.problems == ()
        assert not report.traced
        assert report.problems() == ["commit: absent"]

    def test_an_unsigned_edit_breaks_the_integrity(self, folder):
        manifest = origin.Bundle(path=TrailOrigin.bundle(folder)).manifest()
        manifest["dataset"] = "0" * 16
        (TrailOrigin.bundle(folder) / layout.MANIFEST_FILE).write_text(
            json.dumps(manifest)
        )
        report = self.check(folder)
        assert not report.signed
        assert len(report.integrity) == 1
        assert "signature is invalid" in report.integrity[0]
        assert not report.traced

    def test_a_corrupted_member_breaks_the_integrity(self, folder):
        path = TrailOrigin.bundle(folder) / "pipeline.joblib"
        content = bytearray(path.read_bytes())
        content[-1] ^= 0xFF
        path.write_bytes(bytes(content))
        report = self.check(folder)
        assert report.integrity == (
            "pipeline.joblib does not match its manifest digest",
        )
        assert report.signed

    def test_a_folder_without_a_manifest_is_refused(self, tmp_path):
        with pytest.raises(errors.ArtifactError, match="no readable"):
            origin.Report.trace(tmp_path)

    def test_a_missing_run_is_refused(self, folder):
        with pytest.raises(errors.InputError, match="does not exist"):
            self.check(folder, run=folder / "nowhere")

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("scikit_learn", "scikit-learn"),
            ("imblearn", "imbalanced-learn"),
            ("sklearn", "scikit-learn"),
            ("jaraco.classes", "jaraco-classes"),
            ("PyYAML", "pyyaml"),
        ],
    )
    def test_normalize(self, name, expected):
        assert origin.Environment.normalize(name) == expected
