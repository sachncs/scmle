"""Any model, including ones ONNX cannot express, ships as a service."""

import importlib.util
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy
import pandas
import pytest

from scmle import cli
import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.deploy import packaging
from scmle.models import registry
from scmle.preparation import preprocessing
from scmle.serving import runtime

ROOT = pathlib.Path(__file__).resolve().parents[2]


class ServicePackage:
    """Fixtures and helpers the service package tests share."""

    @pytest.fixture(scope="module")
    def boosted(self, tmp_path_factory):
        """A bundle of the model family the ONNX converter refuses."""
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=400), "b": rng.normal(size=400)}
        )
        target = (frame.a + frame.b > 0).astype(int)
        plan = data.Blueprint(numeric=("a", "b"), categorical=())
        fitted = (
            preprocessing.Candidate(plan=plan)
            .instantiate(
                registry.Catalog.stock().get("hist_gradient_boosting"),
                tasks.Task.BINARY,
                0,
            )
            .fit(frame, target)
        )
        bundle = scmle.artifacts.bundle.Bundle.create(
            fitted,
            plan,
            frame,
            "y",
            "binary_classification",
            "roc_auc",
            "boost",
        )
        return bundle, frame, tmp_path_factory.mktemp("service")


class TestServicePackage(ServicePackage):
    """The service package tests."""

    @staticmethod
    def unused():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    @staticmethod
    def start(folder, port, environment):
        env = {
            **os.environ,
            "PORT": str(port),
            "HOST": "127.0.0.1",
            "PYTHONPATH": str(ROOT),
            # Stops within the 10 s waits below: no router sends to it, so the
            # default linger (36 s) has nothing to wait out.
            runtime.LINGER: "0",
            **environment,
        }
        return subprocess.Popen(
            [sys.executable, str(folder / "serve.py")],
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def wait_for(port, process):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if process.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health"):
                    return True
            except OSError:
                time.sleep(0.3)
        return False

    def test_the_folder_holds_everything_needed_to_run_and_rebuild(
        self, boosted
    ):
        bundle, root = boosted[0], boosted[2]

        folder = packaging.Service.scaffold(bundle, root / "complete")

        for name in (
            "model",
            "serve.py",
            "Dockerfile",
            "requirements.txt",
            "environment.lock",
            "README.md",
        ):
            assert (folder / name).exists()
        pins = (folder / "requirements.txt").read_text()
        assert f"scmle=={bundle.info.scmle}" in pins
        assert f"scikit-learn=={bundle.info.sklearn}" in pins
        dockerfile = (folder / "Dockerfile").read_text()
        assert "python:" in dockerfile
        command = re.search(r'CMD \["python", "-m", "([\w.]+)"', dockerfile)
        assert command
        assert importlib.util.find_spec(command[1])
        with pytest.raises(errors.ArtifactError, match="already holds"):
            packaging.Service.scaffold(bundle, folder)

    def test_onnx_refuses_the_boosted_model_and_points_to_the_service(
        self, boosted
    ):
        bundle, frame, root = boosted

        with pytest.raises(errors.ArtifactError, match="scaffold"):
            bundle.export(root / "m.onnx", check=frame)

    def test_the_generated_server_scores_rows_like_the_bundle(self, boosted):
        bundle, frame, root = boosted
        folder = packaging.Service.scaffold(bundle, root / "running")
        port = self.unused()
        process = self.start(folder, port, {"SCMLE_TRUSTED": "1"})
        try:
            assert self.wait_for(port, process), process.stderr.read().decode()
            rows = frame.head(20).to_dict("records")
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/predict",
                json.dumps({"records": rows}).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                body = json.loads(response.read())
        finally:
            process.terminate()
            process.wait(timeout=10)

        assert body["predictions"] == bundle.predict(frame.head(20)).tolist()

    @staticmethod
    def fetch(port, path):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}{path}", timeout=5
            ) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    @staticmethod
    def wait_for_state(port, process, phases):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            assert process.poll() is None, process.stderr.read().decode()
            try:
                status, body = TestServicePackage.fetch(port, "/readyz")
            except OSError:
                time.sleep(0.3)
                continue
            if body.get("phase") in phases:
                return status, body
            time.sleep(0.3)
        raise AssertionError("service never reached " + str(phases))

    def test_the_generated_server_stays_unready_for_an_unsigned_bundle(
        self, boosted
    ):
        # Enforces docs/SECURITY.md:35.
        # Enforces docs/SERVICE_SLO.md:15.
        # Enforces website/src/pages/docs/service.astro:7.
        # Enforces website/src/pages/docs/threat-model.astro:16.
        bundle, root = boosted[0], boosted[2]
        folder = packaging.Service.scaffold(bundle, root / "untrusted")
        port = self.unused()
        process = self.start(folder, port, {})
        try:
            status, body = self.wait_for_state(port, process, {"failed"})
            assert status == 503 and "unauthenticated" in body["reason"]
            assert self.fetch(port, "/livez")[0] == 200
            assert self.fetch(port, "/health")[0] == 503
        finally:
            process.terminate()
            process.wait(timeout=10)
            process.stderr.close()

    def test_production_serves_only_a_signed_verified_folder(self, boosted):
        # Enforces docs/SECURITY.md:35.
        # Enforces website/src/pages/docs/threat-model.astro:15.
        # Enforces website/src/pages/docs/threat-model.astro:16.
        bundle, root = boosted[0], boosted[2]
        key = "package-test-key"
        folder = packaging.Service.scaffold(
            bundle, root / "production", key=key
        )
        production = {"SCMLE_ENV": "production", "SCMLE_SIGNING_KEY": key}
        port = self.unused()
        process = self.start(folder, port, production)
        try:
            status, body = self.wait_for_state(
                port, process, {"ready", "failed"}
            )
            assert status == 200, body
            assert body["model_version"] == bundle.info.version
            assert body["artifact_digest"].startswith("sha256:")
            assert "provenance=True" in body["notes"]["verifying"]
        finally:
            process.terminate()
            process.wait(timeout=10)
            process.stderr.close()

        port = self.unused()
        process = self.start(folder, port, {**production, "SCMLE_TRUSTED": "1"})
        try:
            status, body = self.wait_for_state(
                port, process, {"ready", "failed"}
            )
            assert (
                status == 503 and "SCMLE_TRUSTED=1 is refused" in body["reason"]
            )
        finally:
            process.terminate()
            process.wait(timeout=10)
            process.stderr.close()

        corrupted = packaging.Service.scaffold(
            bundle, root / "corrupted", key=key
        )
        with (corrupted / "model" / "pipeline.joblib").open("ab") as handle:
            handle.write(b"x")
        port = self.unused()
        process = self.start(corrupted, port, production)
        try:
            status, body = self.wait_for_state(
                port, process, {"ready", "failed"}
            )
            assert status == 503 and "checksum mismatch" in body["reason"]
        finally:
            process.terminate()
            process.wait(timeout=10)
            process.stderr.close()

    def test_the_package_command_writes_the_folder(self, boosted, tmp_path):
        bundle = boosted[0]
        bundle.save(tmp_path / "bundle")

        code = cli.Registry.main(
            [
                "package",
                str(tmp_path / "bundle"),
                "--trusted",
                "--output",
                str(tmp_path / "svc"),
            ]
        )

        assert code == cli.EXIT_OK and (tmp_path / "svc" / "serve.py").exists()


class TestStopping(ServicePackage):
    """The generated run command gives the service time to stop cleanly."""

    def test_the_readme_waits_out_the_linger_and_the_drain(self, boosted):
        bundle, root = boosted[0], boosted[2]
        folder = packaging.Service.scaffold(bundle, root / "stopping")

        readme = (folder / "README.md").read_text(encoding="utf-8")
        found = re.search(r"--stop-timeout (\d+)", readme)

        assert found, readme
        assert int(found[1]) == runtime.GRACE
        assert runtime.GRACE >= runtime.WINDOW + runtime.DRAIN
