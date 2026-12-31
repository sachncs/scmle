"""`scmle.trail.replica` and the `python -m scmle.trail` command line.

The end-to-end test rebuilds the shared real run of `test_trail_origin` in
a new virtual environment built from its manifest alone and retrains it. It
installs from PyPI (marked ``rebuild``) and checks out HEAD, so it runs only
when the tree matches HEAD as the build records it (untracked files count).
"""

import json
import math
import shutil
import subprocess
import sys

import pytest

from scmle.artifacts.bundle import environment
from scmle.contracts import errors
from scmle.trail import __main__
from scmle.trail import origin
from scmle.trail import replica
from tests.unit import test_trail_origin


class TestTrailReplica:
    """The trail replica tests."""

    @staticmethod
    def dirty():
        """Whether the tree is not clean as a build records it (`state`)."""
        tree = environment.Environment(root=test_trail_origin.ROOT).state()
        return tree != environment.CLEAN

    @staticmethod
    def repository(folder):
        """A two-commit git repository in `folder`; returns its first commit."""
        git = shutil.which("git")
        folder.mkdir()
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]

        def run(*arguments):
            return subprocess.run(
                [git, "-C", str(folder), *identity, *arguments],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        run("init", "--quiet")
        (folder / "f.txt").write_text("one", encoding="utf-8")
        run("add", "f.txt")
        run("commit", "--quiet", "-m", "one")
        first = run("rev-parse", "HEAD")
        (folder / "f.txt").write_text("two", encoding="utf-8")
        run("commit", "--quiet", "-am", "two")
        return first

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        return test_trail_origin.TrailOrigin.train(
            tmp_path_factory.mktemp("trained")
        )

    @staticmethod
    def rebuilt(**changes):
        fields = {
            "bundle": "b",
            "python": "Python 3.14.7",
            "pins": 2,
            "commit": "c" * 40,
            "members": ("a.json",),
            "differing": (),
            "original": {"auc": 0.9},
            "replayed": {"auc": 0.9},
            "gap": {"absolute": 0.0, "relative": 0.0},
            "tolerance": replica.TOLERANCE,
            "seconds": 1.0,
        }
        return replica.Rebuilt(**{**fields, **changes})

    @pytest.mark.parametrize(
        ("platform", "wanted"),
        [
            (
                "macOS-26.7.6-arm64-arm-64bit-Mach-O",
                "cpython-3.14.8-macos-aarch64",
            ),
            (
                "Linux-6.8.0-x86_64-with-glibc2.39",
                "cpython-3.14.8-linux-x86_64",
            ),
            ("", "3.14.8"),
            ("Plan9-4-mips", "3.14.8"),
        ],
    )
    def test_the_environment_has_the_recorded_architecture(
        self, monkeypatch, tmp_path, platform, wanted
    ):
        """A machine with interpreters of two architectures rebuilds on the
        one the bundle was trained on, not whichever uv finds first."""
        commands = []
        monkeypatch.setattr(
            replica.Replica,
            "execute",
            lambda self, command, what, **options: commands.append(command),
        )
        monkeypatch.setattr(
            replica.Replica, "checkout", lambda *arguments: tmp_path / "source"
        )
        manifest = {
            "python": "3.14.8",
            "platform": platform,
            "environment": {"numpy": "2.5.4"},
            "commit": "c" * 40,
        }
        replica.Replica(manifest=manifest).provision(tmp_path, tmp_path)
        venv = commands[0]
        assert venv[1:3] == ["venv", "--python"]
        assert venv[3] == wanted

    def test_requirements_pin_everything_but_scmle_sorted(self):
        manifest = {
            "environment": {
                "scmle": "0.1.0",
                "pandas": "3.0.6",
                "numpy": "2.5.4",
            }
        }
        found = replica.Replica(manifest=manifest)
        assert found.requirements() == ["numpy==2.5.4", "pandas==3.0.6"]

    def test_requirements_need_an_environment(self):
        with pytest.raises(errors.ArtifactError, match="no environment"):
            replica.Replica(manifest={"environment": {}}).requirements()

    def test_gap_is_zero_for_equal_metrics(self):
        assert replica.Metrics(values={"a": 0.5, "b": 0.0}).gap(
            replica.Metrics(values={"a": 0.5, "b": 0.0})
        ) == {
            "absolute": 0.0,
            "relative": 0.0,
        }

    def test_gap_is_relative_to_the_larger_magnitude(self):
        assert replica.Metrics(values={"a": 0.5}).gap(
            replica.Metrics(values={"a": 0.4})
        ) == pytest.approx({"absolute": 0.1, "relative": 0.2})

    def test_gap_is_infinite_for_a_metric_one_side_lacks(self):
        assert (
            replica.Metrics(values={"a": 1.0}).gap(
                replica.Metrics(values={"b": 1.0})
            )["relative"]
            == math.inf
        )

    def test_gap_skips_a_metric_undefined_on_both_sides(self):
        nan = float("nan")
        assert (
            replica.Metrics(values={"a": nan}).gap(
                replica.Metrics(values={"a": nan})
            )["relative"]
            == 0.0
        )
        assert (
            replica.Metrics(values={"a": nan}).gap(
                replica.Metrics(values={"a": 1.0})
            )["relative"]
            == math.inf
        )

    def test_members_add_the_manifest_and_a_present_signature(self, tmp_path):
        manifest = {"files": {"pipeline.joblib": "x"}}
        found = origin.Bundle(path=tmp_path)
        assert found.members(manifest) == [
            "model_manifest.json",
            "pipeline.joblib",
        ]
        (tmp_path / "signature.json").write_text("{}", encoding="utf-8")
        assert found.members(manifest)[-1] == "signature.json"

    def test_threads_follow_the_manifest_and_drop_the_callers_path(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYTHONPATH", "/elsewhere")
        monkeypatch.setenv("OMP_NUM_THREADS", "8")
        monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
        variables = replica.Replica(
            manifest={"threads": {"openmp": 1, "other": 3}},
        ).threads()
        assert variables["OMP_NUM_THREADS"] == "1"
        assert "PYTHONPATH" not in variables
        assert "OPENBLAS_NUM_THREADS" not in variables

    def test_interpreter_is_inside_the_environment(self, tmp_path):
        found = replica.Replica.interpreter(tmp_path)
        assert found.parent.parent == tmp_path
        assert found.name in {"python", "python.exe"}

    @staticmethod
    def report(data):
        return origin.Report(
            bundle="b",
            run="r",
            data=str(data),
            checks=(),
            integrity=(),
            signed=True,
        )

    def test_stage_copies_a_relative_source_into_the_workspace(self, tmp_path):
        data = tmp_path / "verified.csv"
        data.write_text("a\n1\n", encoding="utf-8")
        work = tmp_path / "work"
        self.report(data).stage("inputs/data.csv", work)
        assert (work / "inputs" / "data.csv").read_text("utf-8") == "a\n1\n"

    def test_stage_refuses_an_in_memory_run(self, tmp_path):
        with pytest.raises(errors.InputError, match="in-memory frame"):
            self.report(tmp_path / "x.csv").stage("", tmp_path)

    def test_stage_refuses_an_absolute_source_elsewhere(self, tmp_path):
        with pytest.raises(errors.InputError, match="place the verified data"):
            self.report(tmp_path / "x.csv").stage("/data/y.csv", tmp_path)

    def test_stage_keeps_an_absolute_source_that_is_the_verified_file(
        self, tmp_path
    ):
        data = tmp_path / "x.csv"
        data.write_text("a\n", encoding="utf-8")
        self.report(data).stage(str(data), tmp_path / "work")
        assert not (tmp_path / "work").exists()

    def test_checkout_clones_the_commit_and_leaves_the_repository(
        self, tmp_path
    ):
        source = tmp_path / "source"
        first = self.repository(source)
        target = replica.Replica(manifest={"commit": first}).checkout(
            source, tmp_path / "clone"
        )
        assert (target / "f.txt").read_text("utf-8") == "one"
        assert (source / "f.txt").read_text("utf-8") == "two"

    def test_checkout_of_an_unknown_commit_fails(self, tmp_path):
        self.repository(tmp_path / "source")
        with pytest.raises(errors.ArtifactError, match="checking out"):
            replica.Replica(manifest={"commit": "0" * 40}).checkout(
                tmp_path / "source", tmp_path / "clone"
            )

    def test_checkout_of_a_folder_that_is_not_a_repository_fails(
        self, tmp_path
    ):
        (tmp_path / "plain").mkdir()
        with pytest.raises(
            errors.ArtifactError, match="cloning the repository"
        ):
            replica.Replica(manifest={"commit": "0" * 40}).checkout(
                tmp_path / "plain", tmp_path / "clone"
            )

    def test_compare_names_nested_members_and_extras(self, tmp_path):
        original, rebuilt = tmp_path / "original", tmp_path / "rebuilt"
        for side in (original, rebuilt):
            (side / "parts").mkdir(parents=True)
            (side / "a.json").write_text("1", encoding="utf-8")
            (side / "parts" / "b.json").write_text("2", encoding="utf-8")
        (rebuilt / "parts" / "b.json").write_text("3", encoding="utf-8")
        (rebuilt / "parts" / "extra.bin").write_bytes(b"x")
        names = ["a.json", "parts/b.json"]
        found = origin.Bundle(path=original)
        assert found.compare(rebuilt, names) == (
            "parts/b.json",
            "parts/extra.bin",
        )
        (rebuilt / "parts" / "b.json").write_text("2", encoding="utf-8")
        (rebuilt / "parts" / "extra.bin").unlink()
        found = origin.Bundle(path=original)
        assert found.compare(rebuilt, names) == ()

    def test_reproduced_needs_identical_bytes_or_metrics_within_tolerance(self):
        assert self.rebuilt().reproduced
        moved = {"absolute": 1e-3, "relative": 1e-3}
        assert not self.rebuilt(differing=("a.json",), gap=moved).reproduced
        assert self.rebuilt(differing=("a.json",)).reproduced
        record = self.rebuilt(differing=("a.json",), gap=moved).encode()
        assert record["identical"] is False
        assert record["within"] is False
        assert record["reproduced"] is False
        assert record["differing"] == ["a.json"]

    def test_an_untraced_bundle_is_not_rebuilt(self, tmp_path):
        (tmp_path / "model_manifest.json").write_text("{}", encoding="utf-8")
        with pytest.raises(
            errors.ArtifactError, match="does not trace"
        ) as caught:
            replica.Rebuilt.rebuild(tmp_path, repository=test_trail_origin.ROOT)
        assert "data hash: absent" in str(caught.value)

    @pytest.mark.rebuild
    @pytest.mark.skipif(
        dirty(), reason="rebuild compares against HEAD; tree is dirty"
    )
    def test_a_real_bundle_rebuilds_byte_identical(self, trained, tmp_path):
        bundle = next((trained / "runs").glob("run_*")) / "model"
        tree = origin.Bundle(path=bundle).manifest().get("tree")
        if tree != environment.CLEAN:
            pytest.skip(
                f"the tree changed while the bundle trained (recorded {tree!r}), "
                "so no commit holds the code that ran"
            )
        result = replica.Rebuilt.rebuild(
            bundle,
            repository=test_trail_origin.ROOT,
            key=test_trail_origin.KEY,
            workspace=tmp_path / "rebuild",
        )
        assert result.differing == ()
        assert result.identical
        assert result.gap == {"absolute": 0.0, "relative": 0.0}
        assert result.original == result.replayed
        manifest = origin.Bundle(path=bundle).manifest()
        assert result.commit == manifest["commit"]
        assert result.pins == len(manifest["environment"]) - 1
        assert "model_manifest.json" in result.members
        assert "signature.json" in result.members

    def test_the_command_line_traces_a_bundle(
        self, trained, tmp_path, capsys, monkeypatch
    ):
        # The suite may run in a dirty tree; a bundle traces only when its
        # manifest records a clean one, so the copy states it.
        copy = tmp_path / "copy"
        shutil.copytree(trained, copy)
        bundle = next((copy / "runs").glob("run_*")) / "model"
        manifest = origin.Bundle(path=bundle).manifest()
        manifest["tree"] = "clean"
        test_trail_origin.TrailOrigin.resign(bundle, manifest)
        monkeypatch.setenv("SCMLE_SIGNING_KEY", test_trail_origin.KEY)
        code = __main__.Command.main(
            ["trace", str(bundle), "--repository", str(test_trail_origin.ROOT)]
        )
        assert code == 0
        assert json.loads(capsys.readouterr().out)["traced"] is True

    def test_the_command_line_reports_an_error_with_code_two(
        self, tmp_path, capsys
    ):
        assert __main__.Command.main(["trace", str(tmp_path)]) == 2
        assert "no readable" in capsys.readouterr().err

    def test_the_command_line_exits_one_for_an_untraced_bundle(
        self, trained, tmp_path, capsys
    ):
        copy = tmp_path / "copy"
        shutil.copytree(trained, copy)
        (copy / "data.csv").unlink()
        bundle = next((copy / "runs").glob("run_*")) / "model"
        assert (
            __main__.Command.main(
                [
                    "trace",
                    str(bundle),
                    "--repository",
                    str(test_trail_origin.ROOT),
                ]
            )
            == 1
        )
        assert json.loads(capsys.readouterr().out)["traced"] is False

    def test_the_module_runs_as_a_program(self, tmp_path):
        done = subprocess.run(
            [sys.executable, "-m", "scmle.trail", "trace", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
            cwd=test_trail_origin.ROOT,
        )
        assert done.returncode == 2
        assert done.stderr.startswith("error: ")
