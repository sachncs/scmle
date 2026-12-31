"""Reference HTTP serving tests for verified modality packages.

The package is a `kinds.package.Model`: one opted-in document run on the
shared engine (`project.Modality.run`), sealed once for the module.
"""

import json
import re
import threading
import time
from typing import cast
import urllib.error
import urllib.request

import pytest

from scmle.api import project
from scmle.contracts import errors
from scmle.data.modalities import document
from scmle.inference import guard
from scmle.pipeline.kinds import package
import scmle.pipeline.kinds.preparers.document
from scmle.serving import modality
import scmle.serving.modality


class DocumentDecoder(modality.Decoder):
    """Decode the deliberately small JSON document test contract."""

    def decode(self, payload: object) -> tuple[document.Sample, ...]:
        """Decode labelled document records from a request object."""
        if not isinstance(payload, dict) or not isinstance(
            payload.get("samples"), list
        ):
            raise TypeError("payload must contain a samples list")
        samples = []
        for record in payload["samples"]:
            if not isinstance(record, dict):
                raise TypeError("every sample must be an object")
            samples.append(
                document.Sample(
                    identifier=str(record["document_id"]),
                    content=str(record["content"]),
                    label=str(record.get("label", "unknown")),
                )
            )
        return tuple(samples)

    def schema(self) -> dict[str, object]:
        """Return the JSON sample contract."""
        return {
            "type": "object",
            "required": ["samples"],
            "sample_fields": ["document_id", "content", "label"],
        }


class ExplodingDecoder(DocumentDecoder):
    """Raise an unexpected decoder error for server-boundary testing."""

    def decode(self, payload: object) -> tuple[document.Sample, ...]:
        """Raise a representative unexpected decoder failure."""
        raise RuntimeError("decoder failed")


KEY = "serving-key"
BUDGET = 300
"""Engine seconds of the module's run: preparation alone took 64 to 90 s on
a shared, loaded machine, and the engine refuses a budget that leaves no
trial window, so the run gets room for that load rather than the 60 s
default."""


class ModalityServing:
    """Fixtures and helpers the modality serving tests share."""

    @staticmethod
    def adapter() -> scmle.pipeline.kinds.preparers.document.Document:
        """Build a labelled document corpus whose classes differ in length."""
        samples = tuple(
            document.Sample(
                identifier=f"document-{index}",
                content=("alpha " if index % 2 else "beta ")
                * ((index % 5) + (12 if index % 2 else 2)),
                label="alpha" if index % 2 else "beta",
            )
            for index in range(80)
        )
        return scmle.pipeline.kinds.preparers.document.Document(
            document.Dataset(samples=samples)
        )


SAMPLE_PAYLOAD = {
    "samples": [{"document_id": "d1", "content": "alpha beta", "label": "a"}]
}


class TestModalityServing:
    """The modality serving tests."""

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        """The sealed package directory of one run of `adapter`'s corpus."""
        root = tmp_path_factory.mktemp("serving")
        run = project.Modality(
            ModalityServing.adapter(),
            KEY,
            experimental_opt_in=True,
            directory=root,
        )
        run.run(BUDGET)
        return run.destination

    @staticmethod
    def request(
        url: str, body: bytes, content_type: str, request_id: str | None = None
    ) -> tuple[int, dict[str, object]]:
        """Send a request body and return status plus decoded JSON."""
        headers = {"Content-Type": content_type}
        if request_id is not None:
            headers["X-Request-ID"] = request_id
        request = urllib.request.Request(
            url,
            body,
            headers,
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    @staticmethod
    def post(
        url: str, payload: object, request_id: str | None = None
    ) -> tuple[int, dict[str, object]]:
        """Post JSON and return status plus decoded body."""
        return TestModalityServing.request(
            url,
            json.dumps(payload).encode(),
            "application/json",
            request_id=request_id,
        )

    def test_modality_http_serving_verifies_health_schema_and_predictions(
        self,
        trained,
    ):
        """A caller decoder can expose a signed modality package safely."""
        assert scmle.serving.modality.Service is modality.Service
        assert scmle.serving.modality.Decoder is modality.Decoder
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)
        serving = modality.Service(
            predictor,
            DocumentDecoder(),
            batch=2,
        )
        serving.start()
        try:
            with urllib.request.urlopen(
                f"{serving.address}/health"
            ) as response:
                health = json.loads(response.read())
            assert health["package_verified"] is True
            assert health["modality"] == "document"

            with urllib.request.urlopen(
                f"{serving.address}/schema"
            ) as response:
                schema = json.loads(response.read())
            assert schema["decoder"]["sample_fields"] == [
                "document_id",
                "content",
                "label",
            ]

            payload = {
                "samples": [
                    {
                        "document_id": "request-1",
                        "content": "alpha alpha",
                        "label": "alpha",
                    },
                    {
                        "document_id": "request-2",
                        "content": "beta beta beta",
                        "label": "beta",
                    },
                ]
            }
            status, body = self.post(f"{serving.address}/predict", payload)
            assert status == 200
            assert re.fullmatch(
                r"srv-[0-9a-f]{32}", cast("str", body["request_id"])
            )
            assert body["package_verified"] is True
            assert body["sample_count"] == 2
            assert len(cast("list[object]", body["predictions"])) == 2
            assert len(cast("list[object]", body["probabilities"])) == 2

            status, body = self.post(
                f"{serving.address}/predict", {"samples": []}
            )
            assert status == 422
            assert body["category"] == "samples"

            status, body = self.post(
                f"{serving.address}/predict",
                {"samples": [payload["samples"][0]] * 3},
            )
            assert status == 413
            assert body["category"] == "request"

            status, body = self.post(f"{serving.address}/unknown", {})
            assert status == 404
            assert body["error"] == "not found"

            status, body = self.request(
                f"{serving.address}/predict", b"{}", "text/plain"
            )
            assert status == 415
            assert body["category"] == "request"
            assert re.fullmatch(
                r"srv-[0-9a-f]{32}", cast("str", body["request_id"])
            )

            status, body = self.request(
                f"{serving.address}/predict", b"not-json", "application/json"
            )
            assert status == 400
            assert body["category"] == "request"
            assert re.fullmatch(
                r"srv-[0-9a-f]{32}", cast("str", body["request_id"])
            )
        finally:
            serving.stop()

        with pytest.raises(errors.ScmleError, match="not running"):
            print(serving.address)

    def test_release_bound_serving_rejects_unbound_predictor(self, trained):
        """The production-boundary mode must not accept package-only loading.

        A `kinds.package.Model` carries no verified run report (`report` is
        None), so audited serving refuses it.
        """
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)

        with pytest.raises(ValueError, match="verified lifecycle report"):
            modality.Service(
                predictor,
                DocumentDecoder(),
                audited=True,
            )

    def test_modality_http_serving_rejects_invalid_request_bounds(self):
        """The reference server refuses unsafe zero-sized request limits."""
        with pytest.raises(ValueError, match="request bounds"):
            modality.Service(
                predictor=cast("package.Model", None),
                decoder=DocumentDecoder(),
                payload=0,
            )

    def test_modality_http_serving_classifies_unexpected_decoder_errors(
        self, trained
    ):
        """Unexpected decoder errors become a bounded structured response."""
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)
        serving = modality.Service(
            predictor,
            ExplodingDecoder(),
        )
        serving.start()
        try:
            status, body = self.post(
                f"{serving.address}/predict",
                {"samples": [{"document_id": "request", "content": "alpha"}]},
            )
            assert status == 500
            assert body["error"] == "internal modality serving failure"
            assert body["category"] == "internal"
            assert re.fullmatch(
                r"srv-[0-9a-f]{32}", cast("str", body["request_id"])
            )
        finally:
            serving.stop()

    def test_modality_http_serving_echoes_valid_request_identity(self, trained):
        """A valid caller identity is echoed in the body and response header."""
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)
        serving = modality.Service(predictor, DocumentDecoder())
        serving.start()
        try:
            request = urllib.request.Request(
                f"{serving.address}/health",
                headers={"X-Request-ID": "caller.request-42"},
            )
            with urllib.request.urlopen(request) as response:
                body = json.loads(response.read())
                assert response.headers["X-Request-ID"] == "caller.request-42"
            assert body["request_id"] == "caller.request-42"
        finally:
            serving.stop()

    @pytest.mark.parametrize("request_id", ["", "bad value", "é", "x" * 129])
    def test_modality_http_serving_rejects_unsafe_request_identity(
        self, trained, request_id
    ):
        """Unsafe caller identities are rejected without echoing their contents."""
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)
        serving = modality.Service(predictor, DocumentDecoder())
        serving.start()
        try:
            status, body = self.post(
                f"{serving.address}/predict",
                {"samples": []},
                request_id=request_id,
            )
            assert status == 400
            assert body["category"] == "request"
            assert "request_id" in body
            if request_id:
                assert request_id not in json.dumps(body)
            assert re.fullmatch(
                r"srv-[0-9a-f]{32}", cast("str", body["request_id"])
            )
        finally:
            serving.stop()

    @staticmethod
    def started_modality_service(trained, limits=None):
        reference = ModalityServing.adapter()
        predictor = package.Model.load(reference, trained, KEY)
        service = modality.Service(predictor, DocumentDecoder())
        if limits:
            service.admission.close()
            service.admission = guard.Admission(*limits)
        service.start()
        return service, predictor

    def test_modality_service_has_liveness_readiness_and_identity(
        self, trained
    ):
        service, predictor = self.started_modality_service(trained)
        try:
            with urllib.request.urlopen(f"{service.address}/livez") as response:
                assert json.loads(response.read())["status"] == "alive"
            with urllib.request.urlopen(
                f"{service.address}/readyz"
            ) as response:
                ready = json.loads(response.read())
            assert ready["ready"] is True
            assert set(ready["completed"]) == {
                "verifying",
                "loading",
                "warming",
            }
            digest = "sha256:" + predictor.digest
            assert ready["artifact_digest"] == digest
            status, body = self.post(
                f"{service.address}/predict", SAMPLE_PAYLOAD
            )
            assert status == 200
            assert body["schema_version"] == "1"
            assert body["artifact_digest"] == digest
            assert body["model_version"] == digest
        finally:
            service.stop()

    def test_modality_service_limits_concurrency_and_time(
        self, trained, monkeypatch
    ):
        service = self.started_modality_service(trained, (1, 0.3))[0]
        gate = threading.Event()
        entered = threading.Event()
        original = service.response

        def slow(payload):
            entered.set()
            gate.wait(5)
            return original(payload)

        monkeypatch.setattr(service, "response", slow)
        holder = []
        try:
            worker = threading.Thread(
                target=lambda: holder.append(
                    self.post(f"{service.address}/predict", SAMPLE_PAYLOAD)
                )
            )
            worker.start()
            assert entered.wait(5)
            status, body = self.post(
                f"{service.address}/predict", SAMPLE_PAYLOAD
            )
            assert status == 429 and body["category"] == "overloaded"
            worker.join(10)
            assert holder[0][0] == 504 and holder[0][1]["category"] == "timeout"
        finally:
            gate.set()
            service.stop()

    @staticmethod
    def get(url: str) -> tuple[int, dict[str, object]]:
        """Get a probe and return status plus decoded body."""
        try:
            with urllib.request.urlopen(url) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_a_hung_modality_call_takes_the_replica_out_of_traffic(
        self, trained, monkeypatch
    ):
        # SRV-1: a timed-out call kept its worker while /readyz stayed 200 and
        # /livez was unconditional, so traffic kept arriving behind it.
        service = self.started_modality_service(trained, (2, 0.2, 1))[0]
        release = threading.Event()
        original = package.Model.predict

        def hung(self, samples):
            if not release.is_set():
                release.wait(20)
            return original(self, samples)

        monkeypatch.setattr(package.Model, "predict", hung)
        url = f"{service.address}/predict"
        try:
            assert self.post(url, SAMPLE_PAYLOAD)[0] == 504
            status, body = self.get(f"{service.address}/readyz")
            assert status == 503 and "still running" in str(body["reason"])
            status, body = self.post(url, SAMPLE_PAYLOAD)
            assert status == 503 and body["category"] == "not_ready"
            status, body = self.get(f"{service.address}/livez")
            assert status == 503 and body["status"] == "wedged"
            release.set()
            deadline = time.monotonic() + 10
            while (
                service.admission.state()["busy"]
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert self.get(f"{service.address}/readyz")[0] == 200
            assert self.post(url, SAMPLE_PAYLOAD)[0] == 200
            assert self.get(f"{service.address}/livez")[0] == 200
        finally:
            release.set()
            service.stop()

    def test_a_modality_predictor_scores_beside_a_hung_call(
        self, trained, monkeypatch
    ):
        # SRV-1: one lock serialized every call although the predictor is
        # read-only, so one hung call blocked every worker.
        service = self.started_modality_service(trained)[0]
        entered = threading.Event()
        release = threading.Event()
        original = package.Model.predict

        def predict(self, samples):
            if threading.current_thread().name == "hung":
                entered.set()
                release.wait(20)
            return original(self, samples)

        monkeypatch.setattr(package.Model, "predict", predict)
        hung = threading.Thread(
            target=service.response, args=(SAMPLE_PAYLOAD,), name="hung"
        )
        hung.start()
        try:
            assert entered.wait(10)
            done = []
            other = threading.Thread(
                target=lambda: done.append(service.response(SAMPLE_PAYLOAD))
            )
            other.start()
            other.join(10)
            assert done and done[0]["sample_count"] == 1
        finally:
            release.set()
            hung.join(10)
            service.stop()
