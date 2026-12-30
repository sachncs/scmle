"""The serve and export-onnx commands, and the server's refusals."""

import importlib.util
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request

import numpy
import pandas
import pytest
import support

from scmle import cli
import scmle.artifacts.bundle
from scmle.cli import delivery
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models import registry
from scmle.preparation import preprocessing
from scmle.serving import runtime
from scmle.serving import server


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    rng = numpy.random.default_rng(0)
    frame = pandas.DataFrame(
        {"a": rng.normal(size=400), "b": rng.normal(size=400)}
    )
    frame["y"] = (frame.a + frame.b > 0).astype(int)
    root = tmp_path_factory.mktemp("served")
    result = support.make_project(
        frame, "y", budget=300, directory=root / "runs"
    ).run()
    result.bundle.save(root / "bundle")
    frame.drop(columns="y").to_csv(root / "rows.csv", index=False)
    return root, result


def request(url, body, content_type):
    request = urllib.request.Request(url, body, {"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def post(url, body):
    return request(url, json.dumps(body).encode(), "application/json")


def test_the_server_rejects_schema_violations_with_422_and_a_reason(saved):
    root = saved[0]
    model = scmle.artifacts.bundle.Bundle.load(root / "bundle", trusted=True)
    adapter = server.Service(model)
    adapter.start()
    try:
        status, body = post(
            f"{adapter.address}/predict", {"records": [{"a": 1.0}]}
        )
    finally:
        adapter.stop()

    assert status == 422 and "missing" in body["details"]


def test_the_server_rejects_empty_prediction_requests(saved):
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model)
    adapter.start()
    try:
        status, body = post(f"{adapter.address}/predict", {"records": []})
    finally:
        adapter.stop()

    assert status == 400
    assert body["error"] == "malformed request: records must not be empty"
    assert body["category"] == "request"
    assert body["schema_version"] == "1" and body["request_id"]


@pytest.mark.parametrize(
    ("raised", "status", "category"),
    [
        (errors.InputError("bad value"), 400, "request"),
        (errors.KindError("bad kind"), 400, "request"),
        (errors.OrderError("not fitted"), 500, "internal"),
    ],
)
def test_an_input_error_while_scoring_keeps_its_old_status(
    saved, monkeypatch, raised, status, category
):
    # ERR-20: these were ValueError, TypeError and RuntimeError (400, 400,
    # 500); the DataError branch must not turn them into 422.
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model)

    def score(request):
        raise raised

    monkeypatch.setattr(adapter, "score", score)
    adapter.start()
    try:
        answer, body = post(
            f"{adapter.address}/predict",
            {"records": [{"a": 1.0, "b": 2.0}]},
        )
    finally:
        adapter.stop()

    assert (answer, body["category"]) == (status, category)


def test_the_server_refuses_oversized_bodies_with_413(saved):
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model, payload=10)
    adapter.start()
    try:
        status, body = post(
            f"{adapter.address}/predict", {"records": [{"a": 1.0, "b": 2.0}]}
        )
    finally:
        adapter.stop()

    assert status == 413 and body["category"] == "request"


def test_the_server_accepts_instance_request_bounds(saved):
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model, payload=10_000, batch=1)
    adapter.start()
    try:
        status, body = post(
            f"{adapter.address}/predict",
            {"records": [{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}]},
        )
    finally:
        adapter.stop()

    assert status == 413 and body["category"] == "request"


def test_the_server_refuses_too_many_records_with_413(saved):
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model, batch=1)
    adapter.start()
    try:
        status, body = post(
            f"{adapter.address}/predict",
            {"records": [{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}]},
        )
    finally:
        adapter.stop()

    assert status == 413 and body["category"] == "request"


def test_the_server_rejects_invalid_request_bounds(saved):
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )

    with pytest.raises(ValueError, match="request bounds"):
        server.Service(model, payload=0)

    with pytest.raises(ValueError, match="request bounds"):
        server.Service(model, batch=0)

    with pytest.raises(ValueError, match="timeout"):
        server.Service(model, timeout=0)


def test_the_server_classifies_malformed_and_internal_requests(
    saved, monkeypatch
):
    """The HTTP boundary emits stable classes for malformed failures."""
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model)
    adapter.start()

    def fail(records):
        raise RuntimeError("model failed")

    try:
        status, body = request(
            f"{adapter.address}/predict", b"{}", "text/plain"
        )
        assert status == 415 and body["category"] == "request"

        status, body = request(
            f"{adapter.address}/predict", b"not-json", "application/json"
        )
        assert status == 400 and body["category"] == "request"

        monkeypatch.setattr(adapter, "respond", fail)
        status, body = post(
            f"{adapter.address}/predict", {"records": [{"a": 1.0, "b": 2.0}]}
        )
        assert status == 500
        assert body["error"] == "internal serving failure"
        assert body["category"] == "internal"
        assert "model failed" not in json.dumps(body)
    finally:
        adapter.stop()


def test_health_reports_the_model_version_and_checksum(saved):
    root = saved[0]
    model = scmle.artifacts.bundle.Bundle.load(root / "bundle", trusted=True)
    adapter = server.Service(model)
    adapter.start()
    try:
        with urllib.request.urlopen(f"{adapter.address}/health") as response:
            health = json.loads(response.read())
            headers = response.headers
    finally:
        adapter.stop()

    assert health["model_version"] == model.info.version
    assert (
        health["model_sha256"]
        == model.info.files[scmle.artifacts.bundle.MODEL_FILE]
    )
    assert len(health["model_sha256"]) == 64
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Server"] == "scmle-reference"


def test_the_server_rejects_starting_twice(saved):
    """The serving lifecycle cannot replace a running socket silently."""
    model = scmle.artifacts.bundle.Bundle.load(
        saved[0] / "bundle", trusted=True
    )
    adapter = server.Service(model)
    adapter.start()
    try:
        with pytest.raises(errors.ScmleError, match="already running"):
            adapter.start()
    finally:
        adapter.stop()


def test_an_unsigned_bundle_is_not_served_unless_trusted(saved):
    root = saved[0]

    with pytest.raises(errors.ArtifactError, match="unauthenticated"):
        delivery.Serve().execute(
            cli.Registry.build().parse_args(["serve", str(root / "bundle")])
        )


def test_the_serve_command_starts_a_server_for_a_trusted_bundle(
    saved, monkeypatch
):
    root = saved[0]
    seen = {}
    real = server.Service

    def build(*args, **kwargs):
        adapter = real(*args, **kwargs)
        seen["adapter"] = adapter
        return adapter

    def drive():
        deadline = time.monotonic() + 30
        while "adapter" not in seen or seen["adapter"].httpd is None:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        seen["address"] = seen["adapter"].address
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(delivery.server, "Service", build)
    # No router sends to this server, so the default linger (36 s) only
    # slows the stop down.
    monkeypatch.setenv(runtime.LINGER, "0")
    driver = threading.Thread(target=drive)
    driver.start()
    code = cli.Registry.main(
        ["serve", str(root / "bundle"), "--trusted", "--port", "0"]
    )
    driver.join(30)

    assert code == 0
    assert seen["address"].startswith("http://127.0.0.1:")
    assert seen["adapter"].httpd is None and seen["adapter"].draining


@pytest.fixture(scope="module")
def exportable(tmp_path_factory):
    """A saved bundle of a model family the ONNX converter supports."""
    rng = numpy.random.default_rng(1)
    frame = pandas.DataFrame(
        {"a": rng.normal(size=300), "b": rng.normal(size=300)}
    )
    target = (frame.a + frame.b > 0).astype(int)
    plan = data.Blueprint(numeric=("a", "b"), categorical=())
    fitted = (
        preprocessing.Candidate(plan=plan)
        .instantiate(
            registry.Catalog.stock().get("logistic_regression"),
            tasks.Task.BINARY,
            0,
        )
        .fit(frame, target)
    )
    bundle = scmle.artifacts.bundle.Bundle.create(
        fitted, plan, frame, "y", "binary_classification", "roc_auc", "lr"
    )
    root = tmp_path_factory.mktemp("exportable")
    bundle.save(root / "bundle")
    frame.to_csv(root / "rows.csv", index=False)
    return root


needs_onnx = pytest.mark.skipif(
    importlib.util.find_spec("skl2onnx") is None
    or importlib.util.find_spec("onnxruntime") is None,
    reason="the onnx extra is not installed",
)


@needs_onnx
def test_export_onnx_command_writes_a_graph_that_matches_the_pipeline(
    exportable, tmp_path
):
    output = tmp_path / "m.onnx"

    code = cli.Registry.main(
        [
            "export-onnx",
            str(exportable / "bundle"),
            "--trusted",
            "--output",
            str(output),
            "--check",
            str(exportable / "rows.csv"),
        ]
    )

    assert code == cli.EXIT_OK and output.stat().st_size > 0


@needs_onnx
def test_a_plain_export_onnx_is_blocked_until_rows_verify_it(
    exportable, tmp_path
):
    output = tmp_path / "m.onnx"
    base = ["export-onnx", str(exportable / "bundle"), "--trusted"]

    blocked = cli.Registry.main([*base, "--output", str(output)])
    assert blocked == cli.EXIT_BLOCKED and not output.exists()

    skipped = cli.Registry.main(
        [*base, "--output", str(output), "--unverified"]
    )
    manifest = json.loads(output.with_name("m.onnx.manifest.json").read_text())
    assert skipped == cli.EXIT_OK and manifest["verified"] is False


@needs_onnx
def test_export_onnx_command_fails_cleanly_for_an_unsupported_model(
    saved, tmp_path, caplog
):
    root = saved[0]
    unsupported = scmle.artifacts.bundle.Bundle.load(
        root / "bundle", trusted=True
    )
    unsupported.pipeline = object()
    unsupported.save(tmp_path / "bundle")

    code = cli.Registry.main(
        [
            "export-onnx",
            str(tmp_path / "bundle"),
            "--trusted",
            "--output",
            str(tmp_path / "m.onnx"),
            "--check",
            str(root / "rows.csv"),
        ]
    )

    assert code == cli.EXIT_FAILED
    assert "not supported" in caplog.text
    assert not (tmp_path / "m.onnx").exists()
